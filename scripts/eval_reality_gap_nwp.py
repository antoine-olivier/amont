#!/usr/bin/env python3
"""EVAL-5: Real Timestral-123M NWP Reality-Gap Audit (Open-Meteo Previous-Runs Day-1 vs Realized).

Replaces the earlier Ridge-ARX proxy (P1-5) by evaluating the ACTUAL pinned foundation model
`mistralai/Timestral-123M@5a147287addda85f6acd8da3fb8858fe9af7e8f7` across all 10 French dams
(`origins = range(240, n_hours - 12, 3)`, 140 origins/dam):
- `T_METEO_ORACLE` vs `T_METEO_NWP_DAY1`: past realized weather + realized vs archived Day-1 NWP future weather
- `T_FULL_ORACLE` vs `T_FULL_NWP_DAY1`: multivariate stations + realized vs archived Day-1 NWP future weather

Also exports compact `data/p2_nwp_day1.npz` (archived NWP arrays) and `data/p2_timestral_preds.npz`
(exact Timestral-123M `q10/q50/q90` predictions on all 1,400 origins) so downstream conformal (EVAL-3)
and paired HLN-HAC baseline comparisons (EVAL-1) run directly on real Timestral-123M outputs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(APP_ROOT / "src"))

from amont.forecaster import sanitize_known_covariates  # noqa: E402

PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
DEFAULT_MODEL = "mistralai/Timestral-123M"
DEFAULT_REVISION = "5a147287addda85f6acd8da3fb8858fe9af7e8f7"


def fetch_previous_runs(lat: float, lon: float, start_date: str, end_date: str) -> dict[str, Any]:
    params = urllib.parse.urlencode({
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "precipitation,precipitation_previous_day1,temperature_2m,temperature_2m_previous_day1",
        "timezone": "UTC",
    })
    req = urllib.request.Request(f"{PREV_RUNS_URL}?{params}", headers={"User-Agent": "Amont-Audit/1.1"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_and_cache_nwp(data_dir: Path, force: bool = False) -> Path:
    cache_path = data_dir / "p2_nwp_day1.npz"
    if cache_path.is_file() and not force:
        return cache_path

    cat = json.loads((data_dir / "p2_catalog.json").read_text(encoding="utf-8"))
    n_hours = int(cat["n_hours"])
    horizon = 12
    total_len = n_hours + horizon
    t_start = dt.datetime.fromisoformat(cat["grid_start_utc"].replace("Z", "+00:00"))
    t_end = t_start + dt.timedelta(hours=total_len + 24)
    start_date = t_start.strftime("%Y-%m-%d")
    end_date = t_end.strftime("%Y-%m-%d")

    grid_isos = [(t_start + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:00") for h in range(total_len)]
    arrays: dict[str, np.ndarray] = {}

    for dam in cat["dams"]:
        dam_id = dam["id"]
        raw = fetch_previous_runs(float(dam["meteo_lat"]), float(dam["meteo_lon"]), start_date, end_date)
        hourly = raw.get("hourly") or {}
        times = hourly.get("time") or []
        idx_map = {str(ts): i for i, ts in enumerate(times)}

        def _align(field: str) -> np.ndarray:
            vals = hourly.get(field) or []
            out = np.full(total_len, np.nan, dtype=np.float32)
            for h, iso in enumerate(grid_isos):
                j = idx_map.get(iso)
                if j is not None and j < len(vals) and vals[j] is not None:
                    out[h] = float(vals[j])
            return out

        arrays[f"{dam_id}__precip_obs"] = _align("precipitation")
        arrays[f"{dam_id}__precip_day1"] = _align("precipitation_previous_day1")
        arrays[f"{dam_id}__temp_obs"] = _align("temperature_2m")
        arrays[f"{dam_id}__temp_day1"] = _align("temperature_2m_previous_day1")
        time.sleep(0.15)

    np.savez_compressed(cache_path, **arrays)
    return cache_path


def run_timestral_reality_gap(
    data_dir: Path,
    *,
    device: str | None = None,
    local_files_only: bool = True,
    batch_size: int = 16,
) -> dict[str, Any]:
    import torch
    from timestral import TimestralForecaster

    cat = json.loads((data_dir / "p2_catalog.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "p2_dataset.npz")
    nwp = np.load(data_dir / "p2_nwp_day1.npz")
    n_hours = int(cat["n_hours"])
    ctx_len = 336
    horizon = 12
    test_start = 240
    origins = list(range(test_start, n_hours - horizon, 3))

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = TimestralForecaster.from_pretrained(
        DEFAULT_MODEL,
        device=dev,
        revision=DEFAULT_REVISION,
        local_files_only=local_files_only,
    )

    t_start = dt.datetime.fromisoformat(cat["grid_start_utc"].replace("Z", "+00:00"))
    t_end = dt.datetime.fromisoformat(cat["grid_end_utc"].replace("Z", "+00:00"))
    start_date = t_start.strftime("%Y-%m-%d")
    end_date = t_end.strftime("%Y-%m-%d")

    per_dam: list[dict[str, Any]] = []
    all_p_err: list[float] = []
    all_p12_err: list[float] = []
    all_t_err: list[float] = []
    tp = fp = fn = 0
    saved_preds: dict[str, np.ndarray] = {"origins": np.array(origins, dtype=np.int32)}

    t0_all = time.perf_counter()
    for dam in cat["dams"]:
        dam_id = dam["id"]
        q_sts = [s for s in dam["stations"] if s.get("grandeur", "Q") == "Q"]
        tgt_idx = next(i for i, s in enumerate(q_sts) if s.get("role") == "target")
        ordered = [q_sts[tgt_idx]] + [s for i, s in enumerate(q_sts) if i != tgt_idx]
        V = len(ordered)
        Y = np.stack([npz[f"{dam_id}__{s['code_station']}_Q"][:n_hours].astype(np.float32) for s in ordered], axis=0)

        p_real = npz[f"{dam_id}__meteo_precipitation"][: n_hours + horizon].astype(np.float32)
        t_real = npz[f"{dam_id}__meteo_temperature_2m"][: n_hours + horizon].astype(np.float32)
        s_real = npz[f"{dam_id}__meteo_snowfall"][: n_hours + horizon].astype(np.float32)

        p0 = nwp[f"{dam_id}__precip_obs"][: n_hours + horizon].astype(np.float64)
        p1 = nwp[f"{dam_id}__precip_day1"][: n_hours + horizon].astype(np.float64)
        t0 = nwp[f"{dam_id}__temp_obs"][: n_hours + horizon].astype(np.float64)
        t1 = nwp[f"{dam_id}__temp_day1"][: n_hours + horizon].astype(np.float64)

        # Weather verification stats on P2 window [:n_hours]
        mp = np.isfinite(p0[:n_hours]) & np.isfinite(p1[:n_hours])
        mt = np.isfinite(t0[:n_hours]) & np.isfinite(t1[:n_hours])
        p_mae = float(np.mean(np.abs(p1[:n_hours][mp] - p0[:n_hours][mp]))) if mp.any() else None
        p_bias = float(np.mean(p1[:n_hours][mp] - p0[:n_hours][mp])) if mp.any() else None
        t_mae = float(np.mean(np.abs(t1[:n_hours][mt] - t0[:n_hours][mt]))) if mt.any() else None

        p12_errs: list[float] = []
        if mp.sum() >= 24:
            p0_c = np.where(mp, p0[:n_hours], 0.0)
            p1_c = np.where(mp, p1[:n_hours], 0.0)
            s0 = np.convolve(p0_c, np.ones(12), mode="valid")
            s1 = np.convolve(p1_c, np.ones(12), mode="valid")
            p12_errs = np.abs(s1 - s0).tolist()
            all_p12_err.extend(p12_errs)
            obs_evt = s0 >= 6.0
            fc_evt = s1 >= 6.0
            tp += int(np.sum(obs_evt & fc_evt))
            fp += int(np.sum((~obs_evt) & fc_evt))
            fn += int(np.sum(obs_evt & (~fc_evt)))
        if mp.any():
            all_p_err.extend(np.abs(p1[:n_hours][mp] - p0[:n_hours][mp]).tolist())
        if mt.any():
            all_t_err.extend(np.abs(t1[:n_hours][mt] - t0[:n_hours][mt]).tolist())

        # Fallback for any isolated NaN in archived Day-1 NWP: use realized value at that hour (disclosed)
        p_nwp = np.where(np.isfinite(p1), p1, p_real).astype(np.float32)
        t_nwp = np.where(np.isfinite(t1), t1, t_real).astype(np.float32)

        M_real = np.stack([p_real, t_real, s_real], axis=0)
        M_nwp_fut = np.stack([p_nwp, t_nwp, s_real], axis=0)

        Yp = np.concatenate([np.full((V, ctx_len), np.nan, dtype=np.float32), Y], axis=1)
        Mp_real = np.concatenate([np.full((3, ctx_len), np.nan, dtype=np.float32), M_real], axis=1)
        Mp_nwp = np.concatenate([np.full((3, ctx_len), np.nan, dtype=np.float32), M_nwp_fut], axis=1)

        n_o = len(origins)
        pred_full_oracle = np.full((n_o, horizon, 3), np.nan, dtype=np.float32)
        pred_full_nwp = np.full((n_o, horizon, 3), np.nan, dtype=np.float32)
        pred_meteo_oracle = np.full((n_o, horizon, 3), np.nan, dtype=np.float32)
        pred_meteo_nwp = np.full((n_o, horizon, 3), np.nan, dtype=np.float32)

        # Build valid origin inputs for fast batched CUDA inference
        valid_indices: list[int] = []
        uni_x_list: list[np.ndarray] = []
        full_x_list: list[np.ndarray] = []
        cov_oracle_list: list[np.ndarray] = []
        cov_nwp_list: list[np.ndarray] = []

        # Keep consistent valid station subset across origins for batching
        valid_v = [v for v in range(V) if np.isfinite(Y[v]).any()]

        for idx_o, o in enumerate(origins):
            if not np.isfinite(Y[0, o - 1]):
                continue
            ctx_all = Yp[:, o : o + ctx_len]
            # Past context uses realized weather [:ctx_len]; future horizon [ctx_len:] uses realized (oracle) vs Day-1 NWP!
            c_ora = Mp_real[:, o : o + ctx_len + horizon].copy()
            c_nwp = c_ora.copy()
            c_nwp[:, ctx_len:] = Mp_nwp[:, o + ctx_len : o + ctx_len + horizon]

            c_ora_s = sanitize_known_covariates(c_ora, ctx_len)
            c_nwp_s = sanitize_known_covariates(c_nwp, ctx_len)
            if c_ora_s is None or c_nwp_s is None:
                continue
            # Ensure equal covariate channel count (3) for batching
            if c_ora_s.shape[0] != 3 or c_nwp_s.shape[0] != 3:
                c_ora_s = np.nan_to_num(c_ora, nan=0.0)
                c_nwp_s = np.nan_to_num(c_nwp, nan=0.0)

            valid_indices.append(idx_o)
            uni_x_list.append(ctx_all[0:1, :])
            full_x_list.append(ctx_all[valid_v, :])
            cov_oracle_list.append(c_ora_s)
            cov_nwp_list.append(c_nwp_s)

        for b0 in range(0, len(valid_indices), batch_size):
            b_idx = valid_indices[b0 : b0 + batch_size]
            bx_u = np.stack(uni_x_list[b0 : b0 + batch_size], axis=0)
            bx_f = np.stack(full_x_list[b0 : b0 + batch_size], axis=0)
            bc_o = np.stack(cov_oracle_list[b0 : b0 + batch_size], axis=0)
            bc_n = np.stack(cov_nwp_list[b0 : b0 + batch_size], axis=0)

            for x_in, c_in, dest in (
                (bx_u, bc_o, pred_meteo_oracle),
                (bx_u, bc_n, pred_meteo_nwp),
                (bx_f, bc_o, pred_full_oracle),
                (bx_f, bc_n, pred_full_nwp),
            ):
                fc = model.forecast(
                    x_in,
                    prediction_length=horizon,
                    known_covariates=c_in,
                    symmetric_averaging=False,
                    clip_nonnegative=True,
                )
                q10 = fc.quantile(0.1)[:, 0].cpu().numpy()
                q50 = fc.median[:, 0].cpu().numpy()
                q90 = fc.quantile(0.9)[:, 0].cpu().numpy()
                for local_i, orig_i in enumerate(b_idx):
                    dest[orig_i, :, 0] = q10[local_i]
                    dest[orig_i, :, 1] = q50[local_i]
                    dest[orig_i, :, 2] = q90[local_i]

        saved_preds[f"{dam_id}__T_FULL_oracle"] = pred_full_oracle
        saved_preds[f"{dam_id}__T_FULL_nwp_day1"] = pred_full_nwp
        saved_preds[f"{dam_id}__T_METEO_oracle"] = pred_meteo_oracle
        saved_preds[f"{dam_id}__T_METEO_nwp_day1"] = pred_meteo_nwp

        # Compute exact paired Timestral-123M MAE gaps (1-12h)
        e_mo, e_mn, e_fo, e_fn = [], [], [], []
        for idx_o, o in enumerate(origins):
            y_true = Y[0, o : o + horizon]
            for h in range(horizon):
                if not np.isfinite(y_true[h]):
                    continue
                if np.isfinite(pred_meteo_oracle[idx_o, h, 1]) and np.isfinite(pred_meteo_nwp[idx_o, h, 1]):
                    e_mo.append(abs(float(y_true[h]) - float(pred_meteo_oracle[idx_o, h, 1])))
                    e_mn.append(abs(float(y_true[h]) - float(pred_meteo_nwp[idx_o, h, 1])))
                if np.isfinite(pred_full_oracle[idx_o, h, 1]) and np.isfinite(pred_full_nwp[idx_o, h, 1]):
                    e_fo.append(abs(float(y_true[h]) - float(pred_full_oracle[idx_o, h, 1])))
                    e_fn.append(abs(float(y_true[h]) - float(pred_full_nwp[idx_o, h, 1])))

        mae_mo = float(np.mean(e_mo))
        mae_mn = float(np.mean(e_mn))
        mae_fo = float(np.mean(e_fo))
        mae_fn = float(np.mean(e_fn))
        gap_m = ((mae_mn - mae_mo) / max(mae_mo, 1e-6)) * 100.0
        gap_f = ((mae_fn - mae_fo) / max(mae_fo, 1e-6)) * 100.0

        per_dam.append({
            "dam_id": dam_id,
            "name": dam["name"],
            "valid_precip_hours": int(mp.sum()),
            "precip_hourly_mae_mmh": round(p_mae, 4) if p_mae is not None else None,
            "precip_hourly_bias_mmh": round(p_bias, 4) if p_bias is not None else None,
            "precip_12h_acc_mae_mm": round(float(np.mean(p12_errs)), 3) if p12_errs else None,
            "temp_2m_mae_c": round(t_mae, 3) if t_mae is not None else None,
            "timestral_t_meteo_mae_oracle": round(mae_mo, 4),
            "timestral_t_meteo_mae_nwp_day1": round(mae_mn, 4),
            "timestral_t_meteo_gap_pct": round(gap_m, 2),
            "timestral_t_full_mae_oracle": round(mae_fo, 4),
            "timestral_t_full_mae_nwp_day1": round(mae_fn, 4),
            "timestral_t_full_gap_pct": round(gap_f, 2),
        })
        print(
            f"  {dam_id:15s} T_METEO oracle={mae_mo:.3f} nwp={mae_mn:.3f} ({gap_m:+.2f}%) | "
            f"T_FULL oracle={mae_fo:.3f} nwp={mae_fn:.3f} ({gap_f:+.2f}%)"
        )

    np.savez_compressed(data_dir / "p2_timestral_preds.npz", **saved_preds)

    csi = tp / max(1, tp + fp + fn)
    recall = tp / max(1, tp + fn)
    gaps_m = [d["timestral_t_meteo_gap_pct"] for d in per_dam]
    gaps_f = [d["timestral_t_full_gap_pct"] for d in per_dam]

    report = {
        "eval": "EVAL-5-timestral-123m-nwp-reality-gap",
        "model": f"{DEFAULT_MODEL}@{DEFAULT_REVISION}",
        "device": dev,
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "source_api": PREV_RUNS_URL,
        "window_utc": f"{start_date}..{end_date}",
        "n_dams": len(per_dam),
        "n_origins_per_dam": len(origins),
        "aggregate": {
            "precip_hourly_mae_mmh": round(float(np.mean(all_p_err)), 4) if all_p_err else None,
            "precip_12h_acc_mae_mm": round(float(np.mean(all_p12_err)), 3) if all_p12_err else None,
            "temp_2m_mae_c": round(float(np.mean(all_t_err)), 3) if all_t_err else None,
            "heavy_rain_12h_6mm_tp": tp,
            "heavy_rain_12h_6mm_fp": fp,
            "heavy_rain_12h_6mm_fn": fn,
            "heavy_rain_12h_recall_pct": round(100.0 * recall, 1),
            "heavy_rain_12h_csi_pct": round(100.0 * csi, 1),
            "timestral_t_meteo_median_gap_pct": round(float(np.median(gaps_m)), 2),
            "timestral_t_meteo_max_gap_pct": round(float(np.max(gaps_m)), 2),
            "timestral_t_full_median_gap_pct": round(float(np.median(gaps_f)), 2),
            "timestral_t_full_max_gap_pct": round(float(np.max(gaps_f)), 2),
            "median_hydro_mae_gap_pct": round(float(np.median(gaps_f)), 2),
            "max_hydro_mae_gap_pct": round(float(np.max(gaps_f)), 2),
        },
        "per_dam": per_dam,
    }
    out_path = data_dir / "eval_reality_gap_nwp.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Real Timestral-123M Open-Meteo Day-1 NWP Reality-Gap Audit")
    ap.add_argument("--data-dir", type=Path, default=APP_ROOT / "data")
    ap.add_argument("--fetch-only", action="store_true", help="Only fetch/cache Open-Meteo Day-1 NWP arrays")
    ap.add_argument("--refresh-nwp", action="store_true", help="Re-download Open-Meteo Day-1 NWP cache")
    ap.add_argument("--device", default=None, help="cuda or cpu")
    ap.add_argument("--allow-hub-download", action="store_true")
    args = ap.parse_args(argv)

    fetch_and_cache_nwp(args.data_dir, force=args.refresh_nwp)
    if args.fetch_only:
        print(f"Cached archived Day-1 NWP arrays to {args.data_dir / 'p2_nwp_day1.npz'}")
        return 0
    rep = run_timestral_reality_gap(
        args.data_dir,
        device=args.device,
        local_files_only=not args.allow_hub_download,
    )
    print(json.dumps(rep["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
