"""Amont worker CLI: seed from verified P2 frozen dataset OR run hourly live cycle (GitHub Actions / CPU)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from amont.anchoring import export_live_bundle, fetch_drand_beacon, rehydrate_seals_from_ledger
from amont.cloud_sync import hydrate_store
from amont.config import AppSettings, load_dam_catalog
from amont.conformal_online import replay_conformal_states
from amont.detector import check_dam_sensors
from amont.forecaster import DamForecaster
from amont.ingestion import fetch_open_meteo_grid, fetch_station_hourly, fetch_station_hourly_audited
from amont.kernel_bridge import QuarantineState
from amont.sealing import seal_forecast, utc_now_iso
from amont.store import AmontStore

_ORIG_FETCH_STATION_HOURLY = fetch_station_hourly


def seed_store_from_p2(settings: AppSettings, store: AmontStore, baseline_only: bool = True) -> dict[str, Any]:
    """Load the frozen 10-dam 28-day Hub'Eau + Open-Meteo P2 dataset and seal initial forecasts."""
    dams = load_dam_catalog(settings.dams_config_path)
    store.upsert_dams(dams)

    cat_path = settings.p2_data_dir / "p2_catalog.json"
    npz_path = settings.p2_data_dir / "p2_dataset.npz"
    if not cat_path.exists() or not npz_path.exists():
        raise FileNotFoundError(f"P2 dataset missing in {settings.p2_data_dir}")

    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path)
    grid_start = dt.datetime.fromisoformat(cat["grid_start_utc"])
    n_hours = int(cat["n_hours"])
    future_pad = int(cat.get("future_pad_hours", 24))
    forecaster = DamForecaster(model_id=settings.timestral_model, revision=settings.timestral_revision)
    sealed_at = utc_now_iso()

    obs_total = 0
    meteo_total = 0
    seals_total = 0
    checks_total = 0

    for dam in dams:
        dam_id = dam["id"]
        obs_rows = []
        target_arr = None
        target_code = ""
        aux_map: dict[str, np.ndarray] = {}

        for st in dam["stations"]:
            code = st["code_station"]
            g = st.get("grandeur", "Q")
            key = f"{dam_id}__{code}_{g}"
            if key not in npz:
                continue
            arr = npz[key][:n_hours]
            if g == "Q" and st.get("role") == "target":
                target_arr = arr
                target_code = code
            elif g == "Q":
                aux_map[code] = arr
            start_h = max(0, n_hours - 240)
            for h in range(start_h, n_hours):
                ts = (grid_start + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")
                v = None if not np.isfinite(arr[h]) else round(float(arr[h]), 4)
                obs_rows.append((dam_id, code, st["role"], g, ts, v))
        obs_total += store.upsert_observations(obs_rows)

        p_arr = npz[f"{dam_id}__meteo_precipitation"]
        s_arr = npz[f"{dam_id}__meteo_snowfall"]
        t_arr = npz[f"{dam_id}__meteo_temperature_2m"]
        meteo_rows = []
        start_h = max(0, n_hours - 240)
        for h in range(start_h, min(len(p_arr), n_hours + future_pad)):
            ts = (grid_start + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")
            is_fc = 1 if h >= n_hours else 0
            meteo_rows.append((
                dam_id,
                ts,
                is_fc,
                None if not np.isfinite(p_arr[h]) else round(float(p_arr[h]), 3),
                None if not np.isfinite(s_arr[h]) else round(float(s_arr[h]), 3),
                None if not np.isfinite(t_arr[h]) else round(float(t_arr[h]), 2),
            ))
        meteo_total += store.upsert_meteo(meteo_rows)

        if target_arr is None:
            continue

        chk = check_dam_sensors(target_arr, aux_map, window_hours=6)
        store.record_sensor_check(
            dam_id=dam_id,
            code_station=target_code,
            status=chk.status,
            reason_code=chk.reason_code,
            evidence=chk.evidence,
            is_simulation=False,
        )
        checks_total += 1

        # Frozen-dataset replay: ALL three origins (-24h, -12h, latest hour) are sealed after the fact, because the
        # dataset ends in the past. They are labelled `retrospective` and never count as forward seals.
        cov_full = np.stack([p_arr, t_arr, s_arr], axis=0)
        seal_items = []
        for offset in (24, 12, 0):
            o = n_hours - offset
            ctx_start = max(0, o - 336)
            t_ctx = target_arr[ctx_start:o]
            aux_ctxs = [a[ctx_start:o] for a in aux_map.values()]
            cov_slice = cov_full[:, ctx_start : o + 12] if o + 12 <= cov_full.shape[1] else None
            issued_dt = grid_start + dt.timedelta(hours=o - 1)
            issued_iso = issued_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            arms_res = forecaster.forecast_all_arms(
                t_ctx, aux_ctxs=aux_ctxs, known_cov=cov_slice, horizon=12, baseline_only=baseline_only
            )
            for arm_name, arm_data in arms_res.items():
                for step in arm_data["steps"]:
                    h_step = int(step["horizon_h"])
                    target_iso = (issued_dt + dt.timedelta(hours=h_step)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    seal_id, payload_json = seal_forecast(
                        dam_id=dam_id,
                        code_station=target_code,
                        arm=arm_name,
                        model_id=arm_data["model_id"],
                        issued_at=issued_iso,
                        target_time=target_iso,
                        horizon_h=h_step,
                        q10=step["q10"],
                        q50=step["q50"],
                        q90=step["q90"],
                        q10_conformal=step["q10_conformal"],
                        q90_conformal=step["q90_conformal"],
                        meteo_is_live=False,
                        sealed_at=sealed_at,
                        provenance="retrospective",
                    )
                    seal_items.append({
                        "seal_id": seal_id,
                        "dam_id": dam_id,
                        "code_station": target_code,
                        "arm": arm_name,
                        "model_id": arm_data["model_id"],
                        "issued_at": issued_iso,
                        "target_time": target_iso,
                        "horizon_h": h_step,
                        "q10": step["q10"],
                        "q50": step["q50"],
                        "q90": step["q90"],
                        "q10_conformal": step["q10_conformal"],
                        "q90_conformal": step["q90_conformal"],
                        "meteo_is_live": False,
                        "compute_ms": arm_data["compute_ms"],
                        "payload_json": payload_json,
                        "sealed_at": sealed_at,
                        "provenance": "retrospective",
                    })
        seals_total += store.insert_sealed_forecasts(seal_items)

    return {
        "dams": len(dams),
        "observations_rows": obs_total,
        "meteo_rows": meteo_total,
        "sealed_forecasts": seals_total,
        "sensor_checks": checks_total,
        "baseline_only": baseline_only,
    }


def _generate_hourly_mistral_briefs(
    settings: AppSettings,
    store: AmontStore,
    dams_ok: list[str],
) -> list[dict[str, Any]]:
    """Generate one EN + one FR read-only shift brief on the lead dam with real Langfuse trace IDs."""
    if not settings.mistral_api_key or not dams_ok:
        return []
    from amont.mistral_stack import MistralStackClient

    dam_id = "genissiat" if "genissiat" in dams_ok else dams_ok[0]
    dam = store.get_dam(dam_id)
    if not dam:
        return []
    series = store.get_dam_series(dam_id, limit_hours=48)
    context = {
        "dam_id": dam_id,
        "dam_name": dam["name"],
        "river": dam["river"],
        "sensor_check": series["latest_sensor_check"],
        "latest_prospective_forecasts": [
            f for f in series["latest_forecasts"] if f.get("provenance") == "prospective"
        ][:12],
    }
    client = MistralStackClient(
        api_key=settings.mistral_api_key,
        monthly_cap_eur=settings.mistral_monthly_cap_eur,
        timeout_ms=25000,
        spend_store=store,
    )
    briefs: list[dict[str, Any]] = []
    for lang, use_large in (("en", True), ("fr", False)):
        try:
            res = client.analyze_dam_situation(
                dam_name=dam["name"],
                summary_context=context,
                lang=lang,
                use_large=use_large,
                strict_grounding=True,
            )
            briefs.append({
                "dam_id": dam_id,
                "lang": lang,
                "ok": res.ok,
                "model": res.model,
                "trace_id": res.trace_id,
                "trace_url": res.trace_url,
                "langfuse_connected": res.langfuse_connected,
                "latency_ms": res.latency_ms,
                "estimated_cost_eur": res.estimated_cost_eur,
                "brief": res.data.get("brief", ""),
                "error_code": res.error_code,
                "generated_at_utc": utc_now_iso(),
            })
        except Exception as exc:  # noqa: BLE001
            briefs.append({
                "dam_id": dam_id,
                "lang": lang,
                "ok": False,
                "error_code": "BRIEF_RUNTIME_ERROR",
                "error_detail": f"{type(exc).__name__}: {exc}",
                "generated_at_utc": utc_now_iso(),
            })
    return briefs


def run_live_cycle(
    settings: AppSettings,
    store: AmontStore,
    days: int = 14,
    *,
    baseline_only: bool = False,
    export_dir: Path | None = None,
    use_drand: bool = False,
    refresh_vigicrues: bool = False,
    with_mistral_brief: bool = False,
    vigicrues_out: Path | None = None,
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hourly production worker: pull live Hub'Eau + Open-Meteo, run Timestral CPU, seal SHA-256 + drand.

    Fixes vs v1:
    - Ends the observation grid at `now_hour` (last closed hour = `now_hour - 1h`) and adapts the raw forecast
      horizon to each dam's real Hub'Eau lag so all 12 prospective hours (`+1h .. +12h` ahead of seal hour) are sealed.
    - Isolates every dam inside a `try/except` block so one flaky station never aborts the other 9 dams.
    - Enforces retry idempotency via `has_prospective_seal` so reruns inside the same hour never mint duplicate seals.
    - Embeds League of Entropy `drand` quicknet round (`not-before`) and exports a Merkle-chained JSONL bundle for
      keyless Sigstore OIDC/Rekor signing.
    """
    dams = load_dam_catalog(settings.dams_config_path)
    store.upsert_dams(dams)
    if store.ch is not None:
        hydrate_store(store, store.ch)
    rehydrated_seals = 0
    if export_dir is not None:
        rehydrated_seals = rehydrate_seals_from_ledger(store, Path(export_dir))

    now_exact = dt.datetime.now(dt.timezone.utc)
    now_hour = now_exact.replace(minute=0, second=0, microsecond=0)
    # Last completed hour is `now_hour - 1h` (grid covers `n_hours` buckets: grid_start .. now_hour - 1h).
    grid_end = now_hour
    n_hours = days * 24
    grid_start = grid_end - dt.timedelta(hours=n_hours)
    first_future_dt = now_hour + dt.timedelta(hours=1)

    drand_beacon = fetch_drand_beacon() if use_drand else {"available": False, "network": "quicknet", "round": None, "randomness": None, "beacon_time_utc": None, "disabled": True}
    drand_round = drand_beacon["round"] if drand_beacon.get("available") else None
    drand_rand = drand_beacon["randomness"] if drand_beacon.get("available") else None

    forecaster = DamForecaster(model_id=settings.timestral_model, revision=settings.timestral_revision, device="cpu")

    sealed_count = 0
    skipped_elapsed = 0
    skipped_duplicate = 0
    dams_ok: list[str] = []
    dams_failed: list[dict[str, str]] = []
    all_new_seals: list[dict[str, Any]] = []
    last_obs_global = grid_end - dt.timedelta(hours=1)

    for dam in dams:
        dam_id = dam["id"]
        try:
            meteo = fetch_open_meteo_grid(dam["meteo_lat"], dam["meteo_lon"], grid_start, n_hours, future_hours=36)
            meteo_rows = []
            for h in range(n_hours + 36):
                ts = (grid_start + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")
                meteo_rows.append((
                    dam_id, ts, 1 if h >= n_hours else 0,
                    None if not np.isfinite(meteo["precipitation"][h]) else float(meteo["precipitation"][h]),
                    None if not np.isfinite(meteo["snowfall"][h]) else float(meteo["snowfall"][h]),
                    None if not np.isfinite(meteo["temperature_2m"][h]) else float(meteo["temperature_2m"][h]),
                ))
            store.upsert_meteo(meteo_rows)

            target_arr = None
            target_code = ""
            target_neg_rejected = 0
            aux_map: dict[str, np.ndarray] = {}
            obs_rows = []

            def _pull_st(st: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray, int]:
                # Keep monkeypatch compatibility when unit tests patch `fetch_station_hourly` directly.
                if fetch_station_hourly is not _ORIG_FETCH_STATION_HOURLY:
                    return st, fetch_station_hourly(st["code_station"], st.get("grandeur", "Q"), grid_start, n_hours), 0
                arr_s, aud = fetch_station_hourly_audited(st["code_station"], st.get("grandeur", "Q"), grid_start, n_hours)
                return st, arr_s, int(aud.get("negative_rejected", 0))

            with ThreadPoolExecutor(max_workers=6) as pool:
                fetched_list = list(pool.map(_pull_st, dam["stations"]))

            for st, arr, neg_cnt in fetched_list:
                if st.get("grandeur", "Q") == "Q" and st.get("role") == "target":
                    target_arr = arr
                    target_code = st["code_station"]
                    target_neg_rejected = neg_cnt
                elif st.get("grandeur", "Q") == "Q":
                    aux_map[st["code_station"]] = arr
                for h in range(n_hours):
                    ts = (grid_start + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    obs_rows.append((
                        dam_id, st["code_station"], st["role"], st.get("grandeur", "Q"), ts,
                        None if not np.isfinite(arr[h]) else float(arr[h]),
                    ))
            store.upsert_observations(obs_rows)

            if target_arr is None:
                raise ValueError("TARGET_STATION_MISSING")
            finite_idx = np.where(np.isfinite(target_arr))[0]
            if len(finite_idx) == 0:
                raise ValueError("TARGET_SERIES_ALL_NAN")

            last_idx = int(finite_idx[-1])
            last_obs = grid_start + dt.timedelta(hours=last_idx)
            last_obs_global = last_obs

            ctx_len = last_idx + 1
            ctx_target = target_arr[:ctx_len]
            ctx_aux = {k: v[:ctx_len] for k, v in aux_map.items()}

            prior_row = store.get_quarantine_state(dam_id, target_code)
            prior_qs = (
                QuarantineState(
                    clean_baseline_milli=int(prior_row["clean_baseline_milli"]),
                    clean_count=int(prior_row["clean_count"]),
                    consecutive_anomalies=int(prior_row["consecutive_anomalies"]),
                    last_status=str(prior_row["last_status"]),
                )
                if prior_row
                else None
            )
            prior_anchor = prior_row.get("frozen_anchor") if prior_row else None

            chk = check_dam_sensors(
                ctx_target,
                ctx_aux,
                window_hours=6,
                negative_rejected_count=target_neg_rejected,
                prior_state=prior_qs,
                frozen_anchor=prior_anchor,
            )
            qs_out = chk.evidence.get("quarantine_state")
            if isinstance(qs_out, dict):
                store.upsert_quarantine_state(
                    dam_id=dam_id,
                    code_station=target_code,
                    clean_baseline_milli=int(qs_out["clean_baseline_milli"]),
                    clean_count=int(qs_out["clean_count"]),
                    consecutive_anomalies=int(qs_out["consecutive_anomalies"]),
                    last_status=str(qs_out["last_status"]),
                    frozen_anchor=chk.evidence.get("frozen_anchor") or prior_anchor or {},
                )
            store.record_sensor_check(
                dam_id=dam_id, code_station=target_code, status=chk.status,
                reason_code=chk.reason_code, evidence=chk.evidence, is_simulation=False,
            )

            # Compute exact horizon needed so all 12 future hours (now_hour + 1h .. now_hour + 12h) are covered.
            first_future_h = max(1, int(math.ceil((first_future_dt - last_obs).total_seconds() / 3600.0)))
            raw_horizon = min(24, first_future_h + 11)
            cov_end = min(n_hours + 36, ctx_len + raw_horizon)
            eff_horizon = max(1, cov_end - ctx_len)
            cov_full = np.stack([meteo["precipitation"], meteo["temperature_2m"], meteo["snowfall"]], axis=0)[:, :cov_end]

            conf_states = replay_conformal_states(store, dam_id)
            arms_res = forecaster.forecast_all_arms(
                ctx_target, aux_ctxs=list(ctx_aux.values()), known_cov=cov_full,
                horizon=eff_horizon, baseline_only=baseline_only, conformal_states=conf_states,
            )

            issued_iso = last_obs.strftime("%Y-%m-%dT%H:%M:%SZ")
            seal_items: list[dict[str, Any]] = []
            for arm_name, arm_data in arms_res.items():
                for step in arm_data["steps"]:
                    h_step = int(step["horizon_h"])
                    target_dt = last_obs + dt.timedelta(hours=h_step)
                    target_iso = target_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    if target_dt <= dt.datetime.now(dt.timezone.utc):
                        skipped_elapsed += 1
                        continue
                    lead_from_sealed_h = int(round((target_dt - now_hour).total_seconds() / 3600.0))
                    if lead_from_sealed_h > 12:
                        continue
                    if store.has_prospective_seal(
                        dam_id=dam_id, code_station=target_code, arm=arm_name,
                        issued_at=issued_iso, target_time=target_iso,
                    ):
                        skipped_duplicate += 1
                        continue
                    sealed_at = utc_now_iso()
                    seal_id, payload_json = seal_forecast(
                        dam_id=dam_id, code_station=target_code, arm=arm_name, model_id=arm_data["model_id"],
                        issued_at=issued_iso, target_time=target_iso, horizon_h=h_step,
                        q10=step["q10"], q50=step["q50"], q90=step["q90"],
                        q10_conformal=step["q10_conformal"], q90_conformal=step["q90_conformal"],
                        meteo_is_live=True, sealed_at=sealed_at, provenance="prospective",
                        drand_round=drand_round, drand_randomness=drand_rand,
                        sensor_status=chk.status, lead_from_sealed_h=lead_from_sealed_h,
                    )
                    item = {
                        "seal_id": seal_id, "dam_id": dam_id, "code_station": target_code, "arm": arm_name,
                        "model_id": arm_data["model_id"], "issued_at": issued_iso, "target_time": target_iso,
                        "horizon_h": h_step, "lead_from_sealed_h": lead_from_sealed_h,
                        "sensor_status": chk.status,
                        "q10": step["q10"], "q50": step["q50"], "q90": step["q90"],
                        "q10_conformal": step["q10_conformal"], "q90_conformal": step["q90_conformal"],
                        "meteo_is_live": True, "compute_ms": arm_data["compute_ms"], "payload_json": payload_json,
                        "sealed_at": sealed_at, "provenance": "prospective",
                    }
                    seal_items.append(item)
                    all_new_seals.append(item)

            sealed_count += store.insert_sealed_forecasts(seal_items)
            dams_ok.append(dam_id)
        except Exception as exc:  # noqa: BLE001
            dams_failed.append({"dam_id": dam_id, "error": f"{type(exc).__name__}: {exc}"})

    if not dams_ok:
        raise RuntimeError(f"ALL_DAMS_FAILED: {dams_failed}")

    vigicrues_snapshot: dict[str, Any] | None = None
    if refresh_vigicrues:
        try:
            from amont.vigicrues import fetch_vigicrues_snapshot

            vigicrues_snapshot = fetch_vigicrues_snapshot(dams, mistral_api_key=settings.mistral_api_key)
            if vigicrues_out is not None:
                vigicrues_out.parent.mkdir(parents=True, exist_ok=True)
                vigicrues_out.write_text(json.dumps(vigicrues_snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            vigicrues_snapshot = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "fetched_at_utc": utc_now_iso()}

    mistral_briefs: list[dict[str, Any]] = []
    if with_mistral_brief:
        mistral_briefs = _generate_hourly_mistral_briefs(settings, store, dams_ok)

    bundle_info: dict[str, Any] | None = None
    sealed_at_batch = utc_now_iso()
    batch_id = now_hour.strftime("%Y-%m-%dT%HZ")
    if export_dir is not None:
        meta = dict(run_meta or {})
        meta.setdefault("git_sha", os.environ.get("GITHUB_SHA", ""))
        meta.setdefault("github_run_id", os.environ.get("GITHUB_RUN_ID", ""))
        meta.setdefault("github_repository", os.environ.get("GITHUB_REPOSITORY", ""))
        if meta.get("github_repository") and meta.get("github_run_id"):
            meta.setdefault(
                "github_run_url",
                f"https://github.com/{meta['github_repository']}/actions/runs/{meta['github_run_id']}",
            )
        bundle_info = export_live_bundle(
            export_dir=Path(export_dir),
            batch_id=batch_id,
            sealed_at_utc=sealed_at_batch,
            new_seals=all_new_seals,
            drand_beacon=drand_beacon,
            dams_ok=dams_ok,
            dams_failed=dams_failed,
            store=store,
            run_meta=meta,
            vigicrues_snapshot=vigicrues_snapshot,
            mistral_briefs=mistral_briefs,
        )

    return {
        "batch_id": bundle_info["batch_id"] if bundle_info else batch_id,
        "dams": len(dams),
        "dams_ok": len(dams_ok),
        "dams_failed": dams_failed,
        "rehydrated_seals": rehydrated_seals,
        "sealed_forecasts": sealed_count,
        "skipped_already_elapsed": skipped_elapsed,
        "skipped_duplicate": skipped_duplicate,
        "issued_at": last_obs_global.isoformat(),
        "drand": drand_beacon,
        "vigicrues_refreshed": bool(vigicrues_snapshot and vigicrues_snapshot.get("ok", True) is not False),
        "mistral_briefs_count": len(mistral_briefs),
        "bundle": bundle_info,
    }


def build_store(settings: AppSettings) -> AmontStore:
    ch = None
    want_ch = settings.storage == "clickhouse" or (
        settings.storage == "auto" and bool(settings.clickhouse_host and settings.clickhouse_password)
    )
    if want_ch:
        from amont.clickhouse_sync import ClickHouseAdapter

        ch = ClickHouseAdapter(settings)
        schema_sql = Path(__file__).resolve().parents[2] / "sql" / "clickhouse_schema.sql"
        ch.apply_schema(schema_sql)
    return AmontStore(settings.sqlite_path, clickhouse_client=ch)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Amont worker CLI")
    ap.add_argument("command", choices=["seed-p2", "seed-p2-timestral", "run-live", "run-once"])
    ap.add_argument("--days", type=int, default=14, help="Trailing observation window in days (default: 14)")
    ap.add_argument("--export-dir", type=Path, default=None, help="Directory to export Merkle-chained JSONL ledger & snapshot")
    ap.add_argument("--baseline-only", action="store_true", help="Run persistence baseline only (skip Timestral weights)")
    ap.add_argument("--with-mistral-brief", action="store_true", help="Generate hourly EN+FR read-only shift briefs via Mistral API")
    ap.add_argument("--no-drand", action="store_true", help="Skip League of Entropy drand not-before beacon fetch")
    ap.add_argument("--no-vigicrues", action="store_true", help="Skip live Vigicrues snapshot refresh")
    ap.add_argument("--vigicrues-out", type=Path, default=None, help="Optional path to persist refreshed vigicrues_live_cache.json")
    args = ap.parse_args(argv)
    settings = AppSettings.from_env()
    store = build_store(settings)
    if args.command == "seed-p2":
        res = seed_store_from_p2(settings, store, baseline_only=True)
    elif args.command == "seed-p2-timestral":
        res = seed_store_from_p2(settings, store, baseline_only=False)
    else:
        res = run_live_cycle(
            settings,
            store,
            days=args.days,
            baseline_only=args.baseline_only,
            export_dir=args.export_dir,
            use_drand=not args.no_drand,
            refresh_vigicrues=not args.no_vigicrues,
            with_mistral_brief=args.with_mistral_brief,
            vigicrues_out=args.vigicrues_out,
        )
    if store.ch is not None:
        store.ch.close()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
