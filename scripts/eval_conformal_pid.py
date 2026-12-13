#!/usr/bin/env python3
"""EVAL-3: Strict Held-Out Evaluation of Log-CQR-PID on REAL Timestral-123M Quantiles + Day-1 NWP Rain.

Fixes every mismatch flagged in P1-3:
1. Evaluates directly on REAL `Timestral-123M` (`T_FULL_nwp_day1`) raw quantiles (`data/p2_timestral_preds.npz`),
   replacing the earlier Ridge AR(3) surrogate.
2. Uses EXACT production `HorizonPIDState()` defaults (`eta=0.04, k_i=0.08, theta_hi=(0.0, 0.10, 0.06)`).
3. Feeds strictly causal archived Open-Meteo Day-1 NWP rain (`data/p2_nwp_day1.npz`) into the unified
   `compute_regime_features(...)` (zero realized future rain).
4. Reports matched coverage, Winkler score, and width oscillation for each variant separately.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT / "src"))

from amont.conformal import (  # noqa: E402
    ConformalState,
    HorizonPIDState,
    apply_log_cqr_pid,
    calibrate_interval,
    compute_regime_features,
    update_conformal_state,
    update_horizon_pid_state,
    winkler_interval_score,
)


def run_conformal_eval(data_dir: Path) -> dict[str, Any]:
    cat = json.loads((data_dir / "p2_catalog.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "p2_dataset.npz")
    preds = np.load(data_dir / "p2_timestral_preds.npz")
    nwp = np.load(data_dir / "p2_nwp_day1.npz")
    n_hours = int(cat["n_hours"])
    horizon = 12

    origins = [int(x) for x in preds["origins"]]
    # Warm-up conformal states on hours 240..384, evaluate strictly held-out on hours 384..660
    eval_start = 384

    modes = ("RAW_TIMESTRAL", "C00_reactive_pooled", "LOG_CQR_PID_marginal", "LOG_CQR_PID_anticipatory")
    buckets = {
        m: {sl: {"y": [], "lo": [], "hi": [], "w_ratio": []} for sl in ("all", "rising_top20", "falling_top20", "calm")}
        for m in modes
    }
    osc_records: dict[str, list[float]] = {m: [] for m in modes}

    prod_defaults = HorizonPIDState()

    for dam in cat["dams"]:
        dam_id = dam["id"]
        q_sts = [s for s in dam["stations"] if s.get("grandeur", "Q") == "Q"]
        tgt_idx = next(i for i, s in enumerate(q_sts) if s.get("role") == "target")
        ordered = [q_sts[tgt_idx]] + [s for i, s in enumerate(q_sts) if i != tgt_idx]
        Y = np.stack([npz[f"{dam_id}__{s['code_station']}_Q"][:n_hours].astype(np.float64) for s in ordered], axis=0)
        # Strictly causal archived Day-1 NWP precipitation (fallback 0 if NaN, NEVER future realized rain!)
        precip_day1 = nwp[f"{dam_id}__precip_day1"][: n_hours + horizon].astype(np.float64)
        # REAL Timestral-123M T_FULL quantiles run with Day-1 NWP weather!
        t_preds = preds[f"{dam_id}__T_FULL_nwp_day1"].astype(np.float64)

        # Online states using EXACT production defaults (zero hyperparameter mismatch!)
        c00_state = ConformalState()
        pid_marg: dict[int, HorizonPIDState] = {
            h: HorizonPIDState(theta_hi=(0.0, 0.0, 0.0)) for h in range(1, horizon + 1)
        }
        pid_ant: dict[int, HorizonPIDState] = {h: HorizonPIDState() for h in range(1, horizon + 1)}

        pending_updates: list[dict[str, Any]] = []
        prev_width: dict[str, float | None] = {m: None for m in modes}

        # Held-out regime slice thresholds (evaluation grouping only, never seen by model)
        all_rises = []
        for idx_o, o in enumerate(origins):
            if o >= eval_start and np.isfinite(Y[0, o - 1]):
                for h in range(1, horizon + 1):
                    if np.isfinite(Y[0, o + h - 1]):
                        all_rises.append(float(Y[0, o + h - 1] - Y[0, o - 1]))
        arr_r = np.array(all_rises, dtype=np.float64)
        rise_thr = float(np.quantile(arr_r[arr_r > 0], 0.80)) if (arr_r > 0).sum() >= 10 else float("inf")
        fall_thr = float(np.quantile(arr_r[arr_r < 0], 0.20)) if (arr_r < 0).sum() >= 10 else float("-inf")

        for idx_o, o in enumerate(origins):
            # 1. Process strictly realized past predictions whose target_time <= o - 1
            still_pending = []
            for p in pending_updates:
                if p["t_idx"] <= o - 1:
                    y_real = float(Y[0, p["t_idx"]])
                    if np.isfinite(y_real):
                        h_p = p["h"]
                        c00_state = update_conformal_state(c00_state, y_real, p["c00_lo"], p["c00_hi"])
                        pid_marg[h_p] = update_horizon_pid_state(
                            pid_marg[h_p], y_true=y_real, q10_raw=p["q10"], q50_raw=p["q50"], q90_raw=p["q90"], phi=(1.0, 0.0, 0.0)
                        )
                        pid_ant[h_p] = update_horizon_pid_state(
                            pid_ant[h_p], y_true=y_real, q10_raw=p["q10"], q50_raw=p["q50"], q90_raw=p["q90"], phi=p["phi"]
                        )
                else:
                    still_pending.append(p)
            pending_updates = still_pending

            if not np.isfinite(Y[0, o - 1]):
                continue
            ctx_y = Y[0, max(0, o - 168) : o]
            ctx_aux = [Y[v, max(0, o - 168) : o] for v in range(1, Y.shape[0])]
            fut_p_nwp = precip_day1[o : o + horizon]

            for h in range(1, horizon + 1):
                t_idx = o + h - 1
                y_true = float(Y[0, t_idx])
                q10, q50, q90 = float(t_preds[idx_o, h - 1, 0]), float(t_preds[idx_o, h - 1, 1]), float(t_preds[idx_o, h - 1, 2])
                if not (np.isfinite(y_true) and np.isfinite(q10) and np.isfinite(q50) and np.isfinite(q90)):
                    continue

                phi = compute_regime_features(
                    ctx_y,
                    aux_flows=ctx_aux,
                    future_precip_mm=fut_p_nwp if np.isfinite(fut_p_nwp).any() else None,
                    q50_pred=q50,
                )

                c00_lo, c00_hi, _ = calibrate_interval(q10, q50, q90, recent_flows=ctx_y, state=c00_state)
                pm_lo, pm_hi, _ = apply_log_cqr_pid(q10, q50, q90, pid_marg[h], phi=(1.0, 0.0, 0.0))
                pa_lo, pa_hi, _ = apply_log_cqr_pid(q10, q50, q90, pid_ant[h], phi=phi)

                pending_updates.append({
                    "t_idx": t_idx, "h": h, "q10": q10, "q50": q50, "q90": q90,
                    "c00_lo": c00_lo, "c00_hi": c00_hi, "phi": phi,
                })

                if o >= eval_start:
                    delta = y_true - float(Y[0, o - 1])
                    if delta >= rise_thr:
                        sl = "rising_top20"
                    elif delta <= fall_thr:
                        sl = "falling_top20"
                    else:
                        sl = "calm"
                    raw_w = max(q90 - q10, 1e-6)
                    for m, (lo, hi) in (
                        ("RAW_TIMESTRAL", (q10, q90)),
                        ("C00_reactive_pooled", (c00_lo, c00_hi)),
                        ("LOG_CQR_PID_marginal", (pm_lo, pm_hi)),
                        ("LOG_CQR_PID_anticipatory", (pa_lo, pa_hi)),
                    ):
                        for target_sl in ("all", sl):
                            buckets[m][target_sl]["y"].append(y_true)
                            buckets[m][target_sl]["lo"].append(lo)
                            buckets[m][target_sl]["hi"].append(hi)
                            buckets[m][target_sl]["w_ratio"].append((hi - lo) / raw_w)
                        if h == 6:
                            cur_w = (hi - lo) / raw_w
                            if prev_width[m] is not None:
                                osc_records[m].append(abs(cur_w - prev_width[m]))
                            prev_width[m] = cur_w

    summary: dict[str, Any] = {}
    for m in modes:
        summary[m] = {
            "width_oscillation_mean_abs_delta_h6": round(float(np.mean(osc_records[m])), 4) if osc_records[m] else 0.0
        }
        for sl in ("all", "rising_top20", "falling_top20", "calm"):
            y_a = np.array(buckets[m][sl]["y"], dtype=np.float64)
            lo_a = np.array(buckets[m][sl]["lo"], dtype=np.float64)
            hi_a = np.array(buckets[m][sl]["hi"], dtype=np.float64)
            cov = 100.0 * float(np.mean((y_a >= lo_a) & (y_a <= hi_a)))
            miss_hi = 100.0 * float(np.mean(y_a > hi_a))
            wink = winkler_interval_score(y_a, lo_a, hi_a, alpha=0.20)
            w_med = float(np.median(buckets[m][sl]["w_ratio"]))
            summary[m][sl] = {
                "n_cells": int(len(y_a)),
                "cov_pct": round(cov, 1),
                "upper_miss_pct": round(miss_hi, 1),
                "winkler_80": round(wink, 3),
                "median_width_ratio_vs_raw": round(w_med, 3),
            }
    return {
        "eval": "EVAL-3-log-cqr-pid-real-timestral-nwp",
        "base_forecaster": "Timestral-123M T_FULL (with archived Open-Meteo Day-1 NWP covariates)",
        "rain_precursor_source": "Open-Meteo previous-runs-api Day-1 NWP forecast (zero realized future rain)",
        "production_defaults": {
            "eta": prod_defaults.eta,
            "k_i": prod_defaults.k_i,
            "theta_hi": list(prod_defaults.theta_hi),
            "target_tail_alpha": prod_defaults.target_tail_alpha,
        },
        "warmup_hours": "240..384",
        "heldout_hours": "384..660",
        "summary": summary,
    }


if __name__ == "__main__":
    res = run_conformal_eval(APP_ROOT / "data")
    (APP_ROOT / "data" / "eval_conformal_pid.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res["summary"], indent=2))
