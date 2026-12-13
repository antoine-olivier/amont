#!/usr/bin/env python3
"""EVAL-1: Leak-Free Competitive Baseline Frontier & HLN-HAC Dominance Audit for Amont.

Addresses the Mistral Evaluation Engineer critique: comparing Timestral-123M only against
flat persistence (`y(o-1)`) flatters performance on hydro-peaking rivers and hides where
simple tabular/seasonal models tie or beat zero-shot foundation models.

Protocol (strictly causal, zero future leakage, exact same origins & cells as P2):
- Dataset: `data/p2_dataset.npz` (2026-11-07 -> 2026-12-05, 100% post Timestral 2026-10-15 release).
- Test origins: `o in range(240, n_hours - 12, 3)` (140 overlapping origins/dam, horizons 1..12h).
- Expanding-window training with STRICT 12h purge before origin `o` (zero target overlap between
  training labels `t_train + h <= o - 1` and forecast origin `o`).
- Baselines evaluated on identical finite cells:
  1. `PERSIST`:        y_hat(o + h) = y(o - 1)
  2. `SEASONAL_24H`:   y_hat(o + h) = y(o + h - 24) (captures 24h hydroelectric peaking cycles)
  3. `RIDGE_ARX_LOG`:  direct per-horizon log1p-Ridge on target lags {1..6, 24, 48}, auxiliary lags,
                       hour-of-day sin/cos, and known weather (causal expanding window, 12h purge)
  4. `HGBT_DIRECT_Q`:  direct per-horizon multi-quantile HistGradientBoostingRegressor (q10/q50/q90,
                       causal expanding window, 12h purge, re-fitted every 24h for speed)
- Compared against `Timestral-123M` (`T_UNI`, `T_METEO`, `T_MULTI`, `T_FULL`) from `proof_p2_results.json`.
- Statistical rigor:
  - Modified Diebold-Mariano (Harvey-Leybourne-Newbold 1997) with Newey-West HAC truncation L=4
    (matching 3h origin step over 12h horizon overlap) + 24h block-bootstrap 95% CIs (B=1000).
  - Both MEDIAN across 10 dams AND POOLED flow-weighted ratios reported explicitly.
  - Physical regime stratification: 24h hydro-peaking periodicity P24 = ACF(24h) and
    Richards-Baker flashiness index I_RB = sum(|dQ|) / sum(Q).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

APP_ROOT = Path(__file__).resolve().parents[1]


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 2.0) -> tuple[np.ndarray, float]:
    Xd = np.column_stack([X, np.ones(X.shape[0], dtype=np.float64)])
    reg = np.eye(Xd.shape[1], dtype=np.float64) * lam
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ y)
    return w[:-1], float(w[-1])


def pinball_loss(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1.0) * d)))


def winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.20) -> float:
    width = hi - lo
    pen_lo = (2.0 / alpha) * np.maximum(0.0, lo - y)
    pen_hi = (2.0 / alpha) * np.maximum(0.0, y - hi)
    return float(np.mean(width + pen_lo + pen_hi))


def dm_hln_hac(loss_a: np.ndarray, loss_b: np.ndarray, lag_trunc: int = 4) -> dict[str, Any]:
    """Modified Diebold-Mariano test (Harvey-Leybourne-Newbold 1997) with Bartlett/Newey-West HAC."""
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 12:
        return {"n": n, "mean_diff": None, "dm_stat": None, "p_value_two_sided": None}
    mean_d = float(np.mean(d))
    dc = d - mean_d
    gamma0 = float(np.dot(dc, dc)) / n
    lrv = gamma0
    for k in range(1, min(lag_trunc + 1, n - 1)):
        w_k = 1.0 - k / (lag_trunc + 1.0)
        gk = float(np.dot(dc[k:], dc[:-k])) / n
        lrv += 2.0 * w_k * gk
    lrv = max(lrv, 1e-12)
    var_mean = lrv / n
    dm_raw = mean_d / math.sqrt(var_mean)
    # HLN finite-sample correction for horizon h = lag_trunc
    h_eff = max(1, lag_trunc)
    hln_factor = math.sqrt(max(1e-6, (n + 1.0 - 2.0 * h_eff + h_eff * (h_eff - 1.0) / n) / n))
    stat = dm_raw * hln_factor
    pval = float(2.0 * stats.t.sf(abs(stat), df=max(1, n - 1)))
    return {
        "n": n,
        "mean_diff": round(mean_d, 4),
        "dm_stat": round(stat, 3),
        "p_value_two_sided": round(pval, 6),
    }


def block_bootstrap_ratio_ci(
    abs_err_model: np.ndarray,
    abs_err_ref: np.ndarray,
    block_size: int = 8,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Circular block bootstrap 95% CI for MAE ratio (block_size=8 origins = 24h at 3h stride)."""
    n = len(abs_err_model)
    if n < block_size * 2:
        r = float(np.mean(abs_err_model) / max(np.mean(abs_err_ref), 1e-9))
        return round(r, 4), round(r, 4)
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_size)
    ratios = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_size)) % n for s in starts])[:n]
        ratios[b] = np.mean(abs_err_model[idx]) / max(np.mean(abs_err_ref[idx]), 1e-9)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return round(float(lo), 4), round(float(hi), 4)


def physical_regime_indices(y: np.ndarray) -> dict[str, float]:
    """Compute causal hydrological regime indices: 24h hydro-peaking ACF P24 and Richards-Baker I_RB."""
    fin = y[np.isfinite(y)]
    if len(fin) < 72:
        return {"acf_24h_peaking": 0.0, "richards_baker_flashiness": 0.0}
    # Detrended 24h autocorrelation on first differences / levels
    y0, y24 = y[:-24], y[24:]
    m = np.isfinite(y0) & np.isfinite(y24)
    if m.sum() >= 48 and np.std(y0[m]) > 1e-8 and np.std(y24[m]) > 1e-8:
        acf24 = float(np.corrcoef(y0[m], y24[m])[0, 1])
    else:
        acf24 = 0.0
    # Hourly Richards-Baker flashiness index
    dy = np.abs(np.diff(fin))
    denom = max(float(np.sum(np.maximum(fin[1:], 0.0))), 1e-9)
    rb = float(np.sum(dy) / denom)
    return {
        "acf_24h_peaking": round(acf24, 3),
        "richards_baker_flashiness": round(rb, 4),
    }


def build_feature_row(
    Y: np.ndarray,
    precip: np.ndarray,
    temp: np.ndarray,
    o: int,
    h: int,
) -> np.ndarray | None:
    """Strictly causal STATIONARY feature vector at origin `o` for horizon `h` (predicts log-delta `log1p(y_{o+h-1}) - log1p(y_{o-1})`)."""
    if o < 48 or not np.isfinite(Y[0, o - 1]):
        return None
    l0 = math.log1p(max(float(Y[0, o - 1]), 0.0))

    def _lag_log(arr: np.ndarray, idx: int, fallback: float) -> float:
        if 0 <= idx < len(arr) and np.isfinite(arr[idx]):
            return math.log1p(max(float(arr[idx]), 0.0))
        return fallback

    l1 = _lag_log(Y[0], o - 2, l0)
    l2 = _lag_log(Y[0], o - 3, l1)
    l3 = _lag_log(Y[0], o - 4, l2)
    l6 = _lag_log(Y[0], o - 7, l3)
    l12 = _lag_log(Y[0], o - 13, l6)
    l24 = _lag_log(Y[0], o - 25, l12)
    # 24h seasonal delta: how much flow changed between (t-24h) and (o-1-24h)
    s24_target = _lag_log(Y[0], o + h - 1 - 24, l24)
    s24_delta = s24_target - l24

    # Stationary log-differences on target (zero-mean, flood-extrapolative!)
    feats = [
        l0 - l1,         # 1h velocity
        l1 - l2,         # prior 1h velocity (acceleration signal)
        l0 - l3,         # 3h slope
        l0 - l6,         # 6h slope
        l0 - l12,        # 12h slope
        l0 - l24,        # 24h level shift
        s24_delta,       # diurnal 24h hydro-peaking delta!
    ]
    # Stationary log-differences on auxiliary upstream/neighbor stations
    if Y.shape[0] > 1:
        a_d1, a_d3, a_d6 = [], [], []
        for v in range(1, Y.shape[0]):
            if np.isfinite(Y[v, o - 1]):
                al0 = math.log1p(max(float(Y[v, o - 1]), 0.0))
                al1 = _lag_log(Y[v], o - 2, al0)
                al3 = _lag_log(Y[v], o - 4, al1)
                al6 = _lag_log(Y[v], o - 7, al3)
                a_d1.append(al0 - al1)
                a_d3.append(al0 - al3)
                a_d6.append(al0 - al6)
        feats.extend([
            float(np.mean(a_d1)) if a_d1 else 0.0,
            float(np.mean(a_d3)) if a_d3 else 0.0,
            float(np.mean(a_d6)) if a_d6 else 0.0,
        ])
    else:
        feats.extend([0.0, 0.0, 0.0])

    # Diurnal clock of target hour
    hour_mod = (o + h - 1) % 24
    feats.append(math.sin(2.0 * math.pi * hour_mod / 24.0))
    feats.append(math.cos(2.0 * math.pi * hour_mod / 24.0))
    # Known rainfall covariates (past 12h, future h)
    p_past = precip[max(0, o - 12) : o]
    p_fut = precip[o : o + h]
    feats.append(math.log1p(max(0.0, float(np.nansum(p_past)))))
    feats.append(math.log1p(max(0.0, float(np.nansum(p_fut)))))
    t_val = temp[o + h - 1] if (o + h - 1) < len(temp) and np.isfinite(temp[o + h - 1]) else 10.0
    feats.append(float(t_val) / 20.0)
    return np.array(feats, dtype=np.float64)


def run_eval(data_dir: Path, include_hgbt: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    cat = json.loads((data_dir / "p2_catalog.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "p2_dataset.npz")
    p2_res = json.loads((data_dir / "proof_p2_results.json").read_text(encoding="utf-8"))
    p2_by_dam = {d["id"]: d for d in p2_res.get("per_dam", p2_res.get("dams", []))}
    t_preds_path = data_dir / "p2_timestral_preds.npz"
    t_preds_npz = np.load(t_preds_path) if t_preds_path.is_file() else None
    t_origin_idx = {int(o): i for i, o in enumerate(t_preds_npz["origins"])} if t_preds_npz is not None else {}

    n_hours = int(cat["n_hours"])
    horizon = 12
    test_start = 240
    test_origins = list(range(test_start, n_hours - horizon, 3))

    arms = ["PERSIST", "SEASONAL_24H", "RIDGE_ARX_LOG"] + (["HGBT_DIRECT_Q"] if include_hgbt else [])
    if t_preds_npz is not None:
        arms.extend(["TIMESTRAL_T_FULL_ORACLE", "TIMESTRAL_T_FULL_NWP_DAY1"])

    # Pooled arrays across all 10 dams
    pooled = {
        band: {a: {"err": [], "y": [], "q10": [], "q50": [], "q90": []} for a in arms}
        for band in ("1_6h", "7_12h", "rising_top15")
    }
    origin_mae = {band: {a: [] for a in arms} for band in ("1_6h", "7_12h")}
    per_dam_out: list[dict[str, Any]] = []

    for dam in cat["dams"]:
        dam_id = dam["id"]
        q_sts = [s for s in dam["stations"] if s.get("grandeur", "Q") == "Q"]
        tgt_idx = next(i for i, s in enumerate(q_sts) if s.get("role") == "target")
        ordered = [q_sts[tgt_idx]] + [s for i, s in enumerate(q_sts) if i != tgt_idx]
        Y = np.stack([npz[f"{dam_id}__{s['code_station']}_Q"][:n_hours].astype(np.float64) for s in ordered], axis=0)
        precip = npz[f"{dam_id}__meteo_precipitation"][: n_hours + horizon].astype(np.float64)
        temp = npz[f"{dam_id}__meteo_temperature_2m"][: n_hours + horizon].astype(np.float64)

        regime = physical_regime_indices(Y[0, :test_start])

        # Precompute stationary feature matrix + log-delta target `log1p(y_{o+h-1}) - log1p(y_{o-1})`
        feats_by_h: dict[int, dict[int, tuple[np.ndarray, float]]] = {h: {} for h in range(1, horizon + 1)}
        for o in range(48, n_hours - horizon):
            if not np.isfinite(Y[0, o - 1]):
                continue
            l_last = math.log1p(max(float(Y[0, o - 1]), 0.0))
            for h in range(1, horizon + 1):
                y_tgt = Y[0, o + h - 1]
                if not np.isfinite(y_tgt):
                    continue
                frow = build_feature_row(Y, precip, temp, o, h)
                if frow is not None:
                    delta_log = math.log1p(max(float(y_tgt), 0.0)) - l_last
                    feats_by_h[h][o] = (frow, delta_log)

        # Cache HGBT models refitted every 48h (strictly causal: uses only train origins <= o - 12 - h)
        hgbt_cache: dict[tuple[int, int], tuple[Any, Any, Any]] = {}
        ridge_cache: dict[tuple[int, int], tuple[np.ndarray, float, float]] = {}

        dam_recs: list[dict[str, Any]] = []
        dam_orig_mae = {band: {a: [] for a in arms} for band in ("1_6h", "7_12h")}
        for o in test_origins:
            y_last = float(Y[0, o - 1])
            if not np.isfinite(y_last):
                continue
            refit_bucket = o // 96  # refit every 96h on strictly past purged observations
            recent_fin = Y[0, max(0, o - 48) : o]
            recent_fin = recent_fin[np.isfinite(recent_fin)]
            recent_std = float(np.std(recent_fin)) if len(recent_fin) >= 6 else max(0.05 * y_last, 0.1)

            orig_errs = {band: {a: [] for a in arms} for band in ("1_6h", "7_12h")}

            for h in range(1, horizon + 1):
                t_idx = o + h - 1
                y_true = float(Y[0, t_idx])
                if not np.isfinite(y_true):
                    continue
                if o not in feats_by_h[h]:
                    continue
                x_test, _ = feats_by_h[h][o]

                # 1. PERSIST
                sp_p = recent_std * math.sqrt(h / 6.0) * 1.28
                p_q10, p_q50, p_q90 = max(0.0, y_last - sp_p), y_last, y_last + sp_p

                # 2. SEASONAL_24H
                s24_val = float(Y[0, t_idx - 24]) if t_idx >= 24 and np.isfinite(Y[0, t_idx - 24]) else y_last
                s_q10, s_q50, s_q90 = max(0.0, s24_val - sp_p), s24_val, s24_val + sp_p

                # Strictly causal purged training set: target time `o_tr + h - 1 <= o - 1` -> `o_tr <= o - h`
                # PLUS extra purge margin -> `o_tr <= o - 12` guarantees ZERO overlap with any horizon!
                max_train_o = o - 12
                l_base = math.log1p(max(y_last, 0.0))
                key = (refit_bucket, h)
                if key not in ridge_cache:
                    tr_o = [ot for ot in sorted(feats_by_h[h]) if ot <= max_train_o]
                    X_tr = np.stack([feats_by_h[h][ot][0] for ot in tr_o], axis=0)
                    y_tr = np.array([feats_by_h[h][ot][1] for ot in tr_o], dtype=np.float64)
                    w, b = fit_ridge(X_tr, y_tr, lam=10.0)
                    res_tr = y_tr - (X_tr @ w + b)
                    q_lo_r = float(np.quantile(res_tr, 0.10))
                    q_hi_r = float(np.quantile(res_tr, 0.90))
                    ridge_cache[key] = (w, b, (q_lo_r, q_hi_r))
                w, b, (q_lo_r, q_hi_r) = ridge_cache[key]
                delta_hat = float(np.clip(np.dot(w, x_test) + b, -1.5, 1.5))
                pred_log = l_base + delta_hat
                r_q50 = max(0.0, math.expm1(max(0.0, pred_log)))
                r_q10 = min(r_q50, max(0.0, math.expm1(max(0.0, pred_log + q_lo_r))))
                r_q90 = max(r_q50, math.expm1(max(0.0, pred_log + q_hi_r)))

                preds_cell = {
                    "PERSIST": (p_q10, p_q50, p_q90),
                    "SEASONAL_24H": (s_q10, s_q50, s_q90),
                    "RIDGE_ARX_LOG": (r_q10, r_q50, r_q90),
                }

                if include_hgbt:
                    if key not in hgbt_cache:
                        tr_o = [ot for ot in sorted(feats_by_h[h]) if ot <= max_train_o]
                        X_tr = np.stack([feats_by_h[h][ot][0] for ot in tr_o], axis=0)
                        y_tr = np.array([feats_by_h[h][ot][1] for ot in tr_o], dtype=np.float64)
                        m10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, max_iter=40, max_depth=3, min_samples_leaf=15, l2_regularization=2.0, random_state=42)
                        m50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_iter=40, max_depth=3, min_samples_leaf=15, l2_regularization=2.0, random_state=42)
                        m90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_iter=40, max_depth=3, min_samples_leaf=15, l2_regularization=2.0, random_state=42)
                        m10.fit(X_tr, y_tr); m50.fit(X_tr, y_tr); m90.fit(X_tr, y_tr)
                        hgbt_cache[key] = (m10, m50, m90)
                    m10, m50, m90 = hgbt_cache[key]
                    x2 = x_test.reshape(1, -1)
                    d10 = float(np.clip(m10.predict(x2)[0], -1.5, 1.5))
                    d50 = float(np.clip(m50.predict(x2)[0], -1.5, 1.5))
                    d90 = float(np.clip(m90.predict(x2)[0], -1.5, 1.5))
                    hq50 = max(0.0, math.expm1(max(0.0, l_base + d50)))
                    hq10 = min(hq50, max(0.0, math.expm1(max(0.0, l_base + d10))))
                    hq90 = max(hq50, math.expm1(max(0.0, l_base + d90)))
                    preds_cell["HGBT_DIRECT_Q"] = (hq10, hq50, hq90)

                if t_preds_npz is not None and o in t_origin_idx:
                    ti = t_origin_idx[o]
                    for t_arm, npz_suffix in (
                        ("TIMESTRAL_T_FULL_ORACLE", "T_FULL_oracle"),
                        ("TIMESTRAL_T_FULL_NWP_DAY1", "T_FULL_nwp_day1"),
                    ):
                        row_q = t_preds_npz[f"{dam_id}__{npz_suffix}"][ti, h - 1]
                        if np.isfinite(row_q).all():
                            preds_cell[t_arm] = (float(row_q[0]), float(row_q[1]), float(row_q[2]))
                        else:
                            preds_cell[t_arm] = (p_q10, p_q50, p_q90)

                band = "1_6h" if h <= 6 else "7_12h"
                for a in arms:
                    q10, q50, q90 = preds_cell[a]
                    ae = abs(y_true - q50)
                    pooled[band][a]["err"].append(ae)
                    pooled[band][a]["y"].append(y_true)
                    pooled[band][a]["q10"].append(q10)
                    pooled[band][a]["q50"].append(q50)
                    pooled[band][a]["q90"].append(q90)
                    orig_errs[band][a].append(ae)

                dam_recs.append({"o": o, "h": h, "y": y_true, "y_last": y_last, "rise": y_true - y_last, "preds": preds_cell})

            for band in ("1_6h", "7_12h"):
                if orig_errs[band]["PERSIST"]:
                    for a in arms:
                        m_val = float(np.mean(orig_errs[band][a]))
                        origin_mae[band][a].append(m_val)
                        dam_orig_mae[band][a].append(m_val)

        # Dam-level summary + rising-only top 15% slice
        rises = np.array([r["rise"] for r in dam_recs])
        pos_rises = rises[rises > 0]
        rise_thr = float(np.quantile(pos_rises, 0.70)) if len(pos_rises) >= 10 else float("inf")
        for r in dam_recs:
            if r["rise"] >= rise_thr:
                for a in arms:
                    q10, q50, q90 = r["preds"][a]
                    pooled["rising_top15"][a]["err"].append(abs(r["y"] - q50))
                    pooled["rising_top15"][a]["y"].append(r["y"])
                    pooled["rising_top15"][a]["q10"].append(q10)
                    pooled["rising_top15"][a]["q50"].append(q50)
                    pooled["rising_top15"][a]["q90"].append(q90)

        sub16 = [r for r in dam_recs if r["h"] <= 6]
        sub712 = [r for r in dam_recs if r["h"] > 6]
        mae_p16 = float(np.mean([abs(r["y"] - r["preds"]["PERSIST"][1]) for r in sub16]))
        mae_p712 = float(np.mean([abs(r["y"] - r["preds"]["PERSIST"][1]) for r in sub712]))
        p2_dam = p2_by_dam.get(dam_id, {})
        t_full_16 = p2_dam.get("scores_1_6h", {}).get("T_FULL", {}).get("ratio_vs_persist")
        t_full_712 = p2_dam.get("scores_7_12h", {}).get("T_FULL", {}).get("ratio_vs_persist")

        dam_row: dict[str, Any] = {
            "id": dam_id,
            "name": dam["name"],
            "regime": dam["regime"],
            **regime,
            "MAE_PERSIST_1_6h": round(mae_p16, 3),
            "ratios_1_6h": {
                a: round(float(np.mean([abs(r["y"] - r["preds"][a][1]) for r in sub16])) / max(mae_p16, 1e-9), 4)
                for a in arms
            },
            "ratios_7_12h": {
                a: round(float(np.mean([abs(r["y"] - r["preds"][a][1]) for r in sub712])) / max(mae_p712, 1e-9), 4)
                for a in arms
            },
            "Timestral_T_FULL_1_6h_ratio": t_full_16,
            "Timestral_T_FULL_7_12h_ratio": t_full_712,
        }
        # Exact per-dam paired Timestral vs HGBT HLN-HAC DM test + 24h block-bootstrap CI (P1-4)
        if include_hgbt and t_preds_npz is not None:
            for band in ("1_6h", "7_12h"):
                tf_arr = np.array(dam_orig_mae[band]["TIMESTRAL_T_FULL_NWP_DAY1"], dtype=np.float64)
                hg_arr = np.array(dam_orig_mae[band]["HGBT_DIRECT_Q"], dtype=np.float64)
                ci_th = block_bootstrap_ratio_ci(tf_arr, hg_arr, block_size=8, n_boot=1000)
                dam_row[f"timestral_nwp_vs_hgbt_{band}"] = {
                    "ratio_mae": round(float(np.mean(tf_arr) / max(np.mean(hg_arr), 1e-9)), 4),
                    "ci95_blockboot": list(ci_th),
                    "dm_hln_hac": dm_hln_hac(tf_arr, hg_arr, lag_trunc=4),
                }
        # Identify honest winner on 1-6h among baselines + Timestral T_FULL
        all_16 = {**dam_row["ratios_1_6h"], **({"T_FULL": t_full_16} if t_full_16 is not None else {})}
        dam_row["best_1_6h"] = min(all_16, key=lambda k: all_16[k])
        per_dam_out.append(dam_row)

    # Aggregate median vs pooled + DM-HAC + block-bootstrap
    agg: dict[str, Any] = {}
    for band in ("1_6h", "7_12h"):
        band_out: dict[str, Any] = {}
        err_p = np.array(pooled[band]["PERSIST"]["err"], dtype=np.float64)
        orig_p = np.array(origin_mae[band]["PERSIST"], dtype=np.float64)
        for a in arms:
            err_a = np.array(pooled[band][a]["err"], dtype=np.float64)
            y_a = np.array(pooled[band][a]["y"], dtype=np.float64)
            q10_a = np.array(pooled[band][a]["q10"], dtype=np.float64)
            q50_a = np.array(pooled[band][a]["q50"], dtype=np.float64)
            q90_a = np.array(pooled[band][a]["q90"], dtype=np.float64)
            dam_ratios = [d[f"ratios_{band}"][a] for d in per_dam_out]
            orig_a = np.array(origin_mae[band][a], dtype=np.float64)
            ci_lo, ci_hi = block_bootstrap_ratio_ci(orig_a, orig_p, block_size=8, n_boot=1000)
            band_out[a] = {
                "median_ratio_vs_persist": round(float(np.median(dam_ratios)), 4),
                "pooled_ratio_vs_persist": round(float(np.mean(err_a) / max(np.mean(err_p), 1e-9)), 4),
                "origin_ratio_ci95_blockboot": [ci_lo, ci_hi],
                "dm_hln_hac_vs_persist": dm_hln_hac(orig_a, orig_p, lag_trunc=4),
                "cov_q10_q90_pct": round(100.0 * float(np.mean((y_a >= q10_a) & (y_a <= q90_a))), 1),
                "winkler_80": round(winkler_score(y_a, q10_a, q90_a, alpha=0.20), 3),
                "pinball": round((pinball_loss(y_a, q10_a, 0.1) + pinball_loss(y_a, q50_a, 0.5) + pinball_loss(y_a, q90_a, 0.9)) / 3.0, 3),
            }
        # Add Timestral reference from proof_p2_results.json (both median and pooled)
        t_med = p2_res["aggregate"][f"scores_{band}"]["T_FULL"]["median_ratio_vs_persist"]
        t_dams_mae = [p2_by_dam[d["id"]][f"scores_{band}"]["T_FULL"]["mae"] * p2_by_dam[d["id"]][f"scores_{band}"]["n_cells"] for d in per_dam_out]
        p_dams_mae = [p2_by_dam[d["id"]][f"scores_{band}"]["MAE_PERSIST"] * p2_by_dam[d["id"]][f"scores_{band}"]["n_cells"] for d in per_dam_out]
        band_out["Timestral_T_FULL_ref"] = {
            "median_ratio_vs_persist": t_med,
            "pooled_ratio_vs_persist": round(sum(t_dams_mae) / max(sum(p_dams_mae), 1e-9), 4),
            "wins_vs_ridge_arx_log": sum(1 for d in per_dam_out if d[f"Timestral_T_FULL_{band}_ratio"] < d[f"ratios_{band}"]["RIDGE_ARX_LOG"]),
            "wins_vs_seasonal_24h": sum(1 for d in per_dam_out if d[f"Timestral_T_FULL_{band}_ratio"] < d[f"ratios_{band}"]["SEASONAL_24H"]),
            "wins_vs_hgbt": sum(1 for d in per_dam_out if include_hgbt and d[f"Timestral_T_FULL_{band}_ratio"] < d[f"ratios_{band}"]["HGBT_DIRECT_Q"]),
        }
        if include_hgbt and t_preds_npz is not None:
            tf_nwp_o = np.array(origin_mae[band]["TIMESTRAL_T_FULL_NWP_DAY1"], dtype=np.float64)
            hg_o = np.array(origin_mae[band]["HGBT_DIRECT_Q"], dtype=np.float64)
            ci_p = block_bootstrap_ratio_ci(tf_nwp_o, hg_o, block_size=8, n_boot=1000)
            sig_wins = sum(
                1 for d in per_dam_out
                if d.get(f"timestral_nwp_vs_hgbt_{band}", {}).get("dm_hln_hac", {}).get("dm_stat", 0) < 0
                and (d.get(f"timestral_nwp_vs_hgbt_{band}", {}).get("dm_hln_hac", {}).get("p_value_two_sided") or 1.0) < 0.05
            )
            band_out["Timestral_T_FULL_NWP_vs_HGBT_paired"] = {
                "pooled_mae_ratio": round(float(np.mean(tf_nwp_o) / max(np.mean(hg_o), 1e-9)), 4),
                "ci95_blockboot": list(ci_p),
                "dm_hln_hac": dm_hln_hac(tf_nwp_o, hg_o, lag_trunc=4),
                "significant_dam_wins_p05": sig_wins,
            }
        agg[band] = band_out

    # Rising/flood regime separate scores (P1-4)
    rise_err_p = np.array(pooled["rising_top15"]["PERSIST"]["err"], dtype=np.float64)
    rising_out: dict[str, Any] = {}
    for a in arms:
        ea = np.array(pooled["rising_top15"][a]["err"], dtype=np.float64)
        ya = np.array(pooled["rising_top15"][a]["y"], dtype=np.float64)
        q10a = np.array(pooled["rising_top15"][a]["q10"], dtype=np.float64)
        q90a = np.array(pooled["rising_top15"][a]["q90"], dtype=np.float64)
        rising_out[a] = {
            "n_cells": int(len(ea)),
            "pooled_ratio_vs_persist": round(float(np.mean(ea) / max(np.mean(rise_err_p), 1e-9)), 4),
            "cov_q10_q90_pct": round(100.0 * float(np.mean((ya >= q10a) & (ya <= q90a))), 1),
            "winkler_80": round(winkler_score(ya, q10a, q90a, alpha=0.20), 3),
        }
    agg["rising_top15_flood_regime"] = rising_out

    return {
        "eval": "EVAL-1-leak-free-baselines-hac-v2",
        "window_disclosure": (
            "Single 28-day post-release window (2026-11-07..2026-12-05); local tabular baselines "
            "(Ridge, HGBT) are trained causally on 8-26 days per dam (12h purge). Multi-season "
            "evaluation is ongoing via the live hourly prospective ledger."
        ),
        "runtime_s": round(time.perf_counter() - t0, 2),
        "n_dams": len(per_dam_out),
        "purge_hours": 12,
        "aggregate": agg,
        "per_dam": per_dam_out,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EVAL-1: Leak-free competitive baselines + HLN-HAC benchmark")
    ap.add_argument("--data-dir", type=Path, default=APP_ROOT / "data")
    ap.add_argument("--out", type=Path, default=APP_ROOT / "data" / "eval_baselines_hac.json")
    ap.add_argument("--no-hgbt", action="store_true")
    args = ap.parse_args(argv)
    res = run_eval(args.data_dir, include_hgbt=not args.no_hgbt)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res["aggregate"], indent=2))
    print("--- PER DAM 1-6h BEST MODEL ---")
    for d in res["per_dam"]:
        print(f"  {d['id']:16s} P24={d['acf_24h_peaking']:+.2f} I_RB={d['richards_baker_flashiness']:.3f} | S24={d['ratios_1_6h']['SEASONAL_24H']:.3f} Ridge={d['ratios_1_6h']['RIDGE_ARX_LOG']:.3f} HGBT={d['ratios_1_6h'].get('HGBT_DIRECT_Q',0):.3f} Timestral={d['Timestral_T_FULL_1_6h_ratio']:.3f} -> BEST={d['best_1_6h']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
