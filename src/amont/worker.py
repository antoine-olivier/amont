"""Amont worker CLI: seed from verified P2 frozen dataset OR run hourly live cycle (GCP CPU)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from amont.config import AppSettings, load_dam_catalog
from amont.detector import check_dam_sensors
from amont.forecaster import DamForecaster
from amont.ingestion import fetch_open_meteo_grid, fetch_station_hourly
from amont.cloud_sync import hydrate_store
from amont.conformal_online import replay_conformal_states
from amont.sealing import seal_forecast, utc_now_iso
from amont.store import AmontStore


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
        # Store observations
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
            # Store trailing 240 hours (10 days) in local SQLite for fast UI responsiveness
            start_h = max(0, n_hours - 240)
            for h in range(start_h, n_hours):
                ts = (grid_start + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")
                v = None if not np.isfinite(arr[h]) else round(float(arr[h]), 4)
                obs_rows.append((dam_id, code, st["role"], g, ts, v))
        obs_total += store.upsert_observations(obs_rows)

        # Store meteo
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

        # Run calibrated physical sensor check on trailing 6h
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


def run_live_cycle(settings: AppSettings, store: AmontStore, days: int = 14) -> dict[str, Any]:
    """Hourly production worker: pull live Hub'Eau + Open-Meteo, run Timestral CPU, seal SHA-256."""
    dams = load_dam_catalog(settings.dams_config_path)
    store.upsert_dams(dams)
    if store.ch is not None:
        # Cloud Run Job disks are empty at each start: pull recent seals + observations back from ClickHouse
        # so the online conformal replay sees the realized history.
        hydrate_store(store, store.ch)
    now_utc = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    grid_end = now_utc - dt.timedelta(hours=1)
    n_hours = days * 24
    grid_start = grid_end - dt.timedelta(hours=n_hours)
    last_obs = grid_end - dt.timedelta(hours=1)  # observations cover grid_start .. grid_end - 1 h
    forecaster = DamForecaster(model_id=settings.timestral_model, revision=settings.timestral_revision, device="cpu")

    sealed_count = 0
    skipped_elapsed = 0
    for dam in dams:
        dam_id = dam["id"]
        meteo = fetch_open_meteo_grid(dam["meteo_lat"], dam["meteo_lon"], grid_start, n_hours, future_hours=24)
        meteo_rows = []
        for h in range(n_hours + 24):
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
        aux_map: dict[str, np.ndarray] = {}
        obs_rows = []

        def _pull_st(st: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
            return st, fetch_station_hourly(st["code_station"], st.get("grandeur", "Q"), grid_start, n_hours)

        with ThreadPoolExecutor(max_workers=6) as pool:
            fetched_list = list(pool.map(_pull_st, dam["stations"]))

        for st, arr in fetched_list:
            if st.get("grandeur", "Q") == "Q" and st.get("role") == "target":
                target_arr = arr
                target_code = st["code_station"]
            elif st.get("grandeur", "Q") == "Q":
                aux_map[st["code_station"]] = arr
            for h in range(n_hours):
                ts = (grid_start + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")
                obs_rows.append((dam_id, st["code_station"], st["role"], st.get("grandeur", "Q"), ts, None if not np.isfinite(arr[h]) else float(arr[h])))
        store.upsert_observations(obs_rows)

        if target_arr is None:
            continue
        chk = check_dam_sensors(target_arr, aux_map, window_hours=6)
        store.record_sensor_check(dam_id=dam_id, code_station=target_code, status=chk.status, reason_code=chk.reason_code, evidence=chk.evidence, is_simulation=False)

        cov_full = np.stack([meteo["precipitation"], meteo["temperature_2m"], meteo["snowfall"]], axis=0)[:, : n_hours + 12]
        # Online conformal widening: replay realized prospective seals (idempotent, no persisted state to double count).
        conf_states = replay_conformal_states(store, dam_id)
        arms_res = forecaster.forecast_all_arms(
            target_arr, aux_ctxs=list(aux_map.values()), known_cov=cov_full, horizon=12, baseline_only=False,
            conformal_states=conf_states,
        )
        # The context ends at the LAST STORED observation (grid_end - 1 h): step h forecasts last_obs + h.
        # (Labelling from grid_end shifted every target one hour late, so scores met the wrong observation.)
        issued_iso = last_obs.strftime("%Y-%m-%dT%H:%M:%SZ")
        seal_items = []
        for arm_name, arm_data in arms_res.items():
            for step in arm_data["steps"]:
                h_step = int(step["horizon_h"])
                target_dt = last_obs + dt.timedelta(hours=h_step)
                target_iso = target_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                sealed_at = utc_now_iso()
                if target_dt <= dt.datetime.now(dt.timezone.utc):
                    # Already elapsed when the seal would be written (the first horizon is the current hour):
                    # it cannot be a forward seal, so it is not sealed at all.
                    skipped_elapsed += 1
                    continue
                seal_id, payload_json = seal_forecast(
                    dam_id=dam_id, code_station=target_code, arm=arm_name, model_id=arm_data["model_id"],
                    issued_at=issued_iso, target_time=target_iso, horizon_h=h_step,
                    q10=step["q10"], q50=step["q50"], q90=step["q90"],
                    q10_conformal=step["q10_conformal"], q90_conformal=step["q90_conformal"], meteo_is_live=True,
                    sealed_at=sealed_at, provenance="prospective",
                )
                seal_items.append({
                    "seal_id": seal_id, "dam_id": dam_id, "code_station": target_code, "arm": arm_name,
                    "model_id": arm_data["model_id"], "issued_at": issued_iso, "target_time": target_iso,
                    "horizon_h": h_step, "q10": step["q10"], "q50": step["q50"], "q90": step["q90"],
                    "q10_conformal": step["q10_conformal"], "q90_conformal": step["q90_conformal"],
                    "meteo_is_live": True, "compute_ms": arm_data["compute_ms"], "payload_json": payload_json,
                    "sealed_at": sealed_at, "provenance": "prospective",
                })
        sealed_count += store.insert_sealed_forecasts(seal_items)
    return {
        "dams": len(dams),
        "sealed_forecasts": sealed_count,
        "skipped_already_elapsed": skipped_elapsed,
        "issued_at": last_obs.isoformat(),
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
    ap.add_argument("command", choices=["seed-p2", "seed-p2-timestral", "run-live"])
    args = ap.parse_args(argv)
    settings = AppSettings.from_env()
    store = build_store(settings)
    if args.command == "seed-p2":
        res = seed_store_from_p2(settings, store, baseline_only=True)
    elif args.command == "seed-p2-timestral":
        res = seed_store_from_p2(settings, store, baseline_only=False)
    else:
        res = run_live_cycle(settings, store)
    if store.ch is not None:
        store.ch.close()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
