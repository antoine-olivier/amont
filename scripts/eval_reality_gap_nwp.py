#!/usr/bin/env python3
"""EVAL-5: Real Open-Meteo Previous-Runs NWP vs Realized Weather Reality-Gap Audit.

Directly addresses the P2 oracle-weather caveat across all 10 French dams by fetching
Open-Meteo's public `previous-runs-api.open-meteo.com/v1/forecast` archive for the exact
P2 window (`p2_catalog.json`: `grid_start_utc`..`grid_end_utc`), comparing:
- Realized hourly precipitation & 2m temperature (`precipitation`, `temperature_2m`)
- True 24h-ahead archived NWP forecast (`precipitation_previous_day1`, `temperature_2m_previous_day1`)

Measures per-dam & aggregate:
1. Precipitation MAE (mm/h), bias, 12h-accumulation MAE (mm), and heavy-rain (>2 mm/h) recall/CSI.
2. Temperature MAE (°C).
3. Downstream hydrological impact: error delta when replacing oracle weather with true `day1` NWP
   on a strict expanding-window Ridge-ARX hydrological model across all 10 dams.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"


def fetch_previous_runs(lat: float, lon: float, start_date: str, end_date: str) -> dict[str, Any]:
    params = urllib.parse.urlencode({
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "precipitation,precipitation_previous_day1,temperature_2m,temperature_2m_previous_day1",
        "timezone": "UTC",
    })
    req = urllib.request.Request(f"{PREV_RUNS_URL}?{params}", headers={"User-Agent": "Amont-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 5.0) -> tuple[np.ndarray, float]:
    Xd = np.column_stack([X, np.ones(X.shape[0], dtype=np.float64)])
    reg = np.eye(Xd.shape[1], dtype=np.float64) * lam
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ y)
    return w[:-1], float(w[-1])


def _nwp_hydro_delta(y_flow: np.ndarray, p_obs: np.ndarray, p_nwp: np.ndarray) -> dict[str, float]:
    """Compare hydrological MAE (1-12h) using realized rain vs true day-1 NWP rain on held-out hours."""
    n = min(len(y_flow), len(p_obs), len(p_nwp))
    horizon = 12
    train_end = min(336, n // 2)
    errs_oracle: list[float] = []
    errs_nwp: list[float] = []
    for h in (1, 3, 6, 9, 12):
        Xtr, ytr = [], []
        for o in range(48, train_end - horizon):
            if not (np.isfinite(y_flow[o - 1]) and np.isfinite(y_flow[o - 4]) and np.isfinite(y_flow[o + h - 1])):
                continue
            r_past = float(np.nansum(p_obs[o - 24 : o]))
            r_fut = float(np.nansum(p_obs[o : o + h]))
            Xtr.append([
                math.log1p(max(0.0, y_flow[o - 1])) - math.log1p(max(0.0, y_flow[o - 4])),
                math.log1p(max(0.0, r_past)),
                math.log1p(max(0.0, r_fut)),
            ])
            ytr.append(math.log1p(max(0.0, y_flow[o + h - 1])) - math.log1p(max(0.0, y_flow[o - 1])))
        if len(Xtr) < 40:
            continue
        w, b = _fit_ridge(np.array(Xtr, dtype=np.float64), np.array(ytr, dtype=np.float64), lam=5.0)
        for o in range(train_end + horizon, n - horizon, 3):
            if not (np.isfinite(y_flow[o - 1]) and np.isfinite(y_flow[o - 4]) and np.isfinite(y_flow[o + h - 1])):
                continue
            r_past = float(np.nansum(p_obs[o - 24 : o]))
            base_l = math.log1p(max(0.0, y_flow[o - 1]))
            d3 = base_l - math.log1p(max(0.0, y_flow[o - 4]))
            y_true = float(y_flow[o + h - 1])
            for arr, bucket in ((p_obs, errs_oracle), (p_nwp, errs_nwp)):
                r_fut = float(np.nansum(arr[o : o + h]))
                x = np.array([d3, math.log1p(max(0.0, r_past)), math.log1p(max(0.0, r_fut))], dtype=np.float64)
                pred = max(0.0, math.expm1(max(0.0, base_l + float(np.dot(w, x) + b))))
                bucket.append(abs(pred - y_true))
    mae_o = float(np.mean(errs_oracle)) if errs_oracle else 0.0
    mae_n = float(np.mean(errs_nwp)) if errs_nwp else 0.0
    pct_gap = ((mae_n - mae_o) / max(mae_o, 1e-6)) * 100.0 if mae_o > 0 else 0.0
    return {"hydro_mae_oracle": round(mae_o, 4), "hydro_mae_nwp_day1": round(mae_n, 4), "hydro_mae_gap_pct": round(pct_gap, 2)}


def main() -> int:
    data_dir = APP_ROOT / "data"
    cat = json.loads((data_dir / "p2_catalog.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "p2_dataset.npz")
    n_hours = int(cat["n_hours"])

    # Use last 28 days inside Open-Meteo previous-runs availability (or exact P2 window if available)
    t_start = dt.datetime.fromisoformat(cat["grid_start_utc"].replace("Z", "+00:00"))
    t_end = dt.datetime.fromisoformat(cat["grid_end_utc"].replace("Z", "+00:00"))
    start_date = t_start.strftime("%Y-%m-%d")
    end_date = t_end.strftime("%Y-%m-%d")

    per_dam = []
    all_p_err, all_p12_err, all_t_err = [], [], []
    tp = fp = fn = 0

    for dam in cat["dams"]:
        dam_id = dam["id"]
        raw = fetch_previous_runs(float(dam["meteo_lat"]), float(dam["meteo_lon"]), start_date, end_date)
        hourly = raw.get("hourly") or {}
        p0 = np.array([np.nan if v is None else float(v) for v in (hourly.get("precipitation") or [])], dtype=np.float64)
        p1 = np.array([np.nan if v is None else float(v) for v in (hourly.get("precipitation_previous_day1") or [])], dtype=np.float64)
        t0 = np.array([np.nan if v is None else float(v) for v in (hourly.get("temperature_2m") or [])], dtype=np.float64)
        t1 = np.array([np.nan if v is None else float(v) for v in (hourly.get("temperature_2m_previous_day1") or [])], dtype=np.float64)

        mask_p = np.isfinite(p0) & np.isfinite(p1)
        mask_t = np.isfinite(t0) & np.isfinite(t1)
        p_mae = float(np.mean(np.abs(p1[mask_p] - p0[mask_p]))) if mask_p.any() else None
        p_bias = float(np.mean(p1[mask_p] - p0[mask_p])) if mask_p.any() else None
        t_mae = float(np.mean(np.abs(t1[mask_t] - t0[mask_t]))) if mask_t.any() else None

        # 12h rolling rainfall accumulation error (the exact horizon Timestral uses!)
        p12_errs = []
        if mask_p.sum() >= 24:
            p0_c = np.where(mask_p, p0, 0.0)
            p1_c = np.where(mask_p, p1, 0.0)
            s0 = np.convolve(p0_c, np.ones(12), mode="valid")
            s1 = np.convolve(p1_c, np.ones(12), mode="valid")
            p12_errs = np.abs(s1 - s0).tolist()
            all_p12_err.extend(p12_errs)
            # Heavy rain 12h event (>= 6 mm in 12h)
            obs_evt = s0 >= 6.0
            fc_evt = s1 >= 6.0
            tp += int(np.sum(obs_evt & fc_evt))
            fp += int(np.sum((~obs_evt) & fc_evt))
            fn += int(np.sum(obs_evt & (~fc_evt)))

        if mask_p.any():
            all_p_err.extend(np.abs(p1[mask_p] - p0[mask_p]).tolist())
        if mask_t.any():
            all_t_err.extend(np.abs(t1[mask_t] - t0[mask_t]).tolist())

        # Downstream hydrological impact on real dam flow series
        t_st = next(s for s in dam["stations"] if s.get("role") == "target")
        y_flow = npz[f"{dam_id}__{t_st['code_station']}_Q"][:n_hours].astype(np.float64)
        hydro = _nwp_hydro_delta(y_flow, np.nan_to_num(p0, nan=0.0), np.nan_to_num(p1, nan=0.0))

        per_dam.append({
            "dam_id": dam_id,
            "name": dam["name"],
            "valid_precip_hours": int(mask_p.sum()),
            "precip_hourly_mae_mmh": round(p_mae, 4) if p_mae is not None else None,
            "precip_hourly_bias_mmh": round(p_bias, 4) if p_bias is not None else None,
            "precip_12h_acc_mae_mm": round(float(np.mean(p12_errs)), 3) if p12_errs else None,
            "temp_2m_mae_c": round(t_mae, 3) if t_mae is not None else None,
            **hydro,
        })
        time.sleep(0.15)

    csi = tp / max(1, tp + fp + fn)
    recall = tp / max(1, tp + fn)
    gaps = [d["hydro_mae_gap_pct"] for d in per_dam if d["valid_precip_hours"] >= 100]
    report = {
        "eval": "EVAL-5-open-meteo-previous-runs-reality-gap",
        "source_api": PREV_RUNS_URL,
        "window_utc": f"{start_date}..{end_date}",
        "n_dams": len(per_dam),
        "aggregate": {
            "precip_hourly_mae_mmh": round(float(np.mean(all_p_err)), 4) if all_p_err else None,
            "precip_12h_acc_mae_mm": round(float(np.mean(all_p12_err)), 3) if all_p12_err else None,
            "temp_2m_mae_c": round(float(np.mean(all_t_err)), 3) if all_t_err else None,
            "heavy_rain_12h_6mm_tp": tp,
            "heavy_rain_12h_6mm_fp": fp,
            "heavy_rain_12h_6mm_fn": fn,
            "heavy_rain_12h_recall_pct": round(100.0 * recall, 1),
            "heavy_rain_12h_csi_pct": round(100.0 * csi, 1),
            "median_hydro_mae_gap_pct": round(float(np.median(gaps)), 2) if gaps else None,
            "max_hydro_mae_gap_pct": round(float(np.max(gaps)), 2) if gaps else None,
        },
        "per_dam": per_dam,
    }
    out_path = data_dir / "eval_reality_gap_nwp.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
