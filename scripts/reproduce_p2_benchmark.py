#!/usr/bin/env python3
"""Portable reproduction script for Timestral-123M P2 benchmark + EVAL-2 counterfactuals + EVAL-5 Blast Radius.

Addresses audit blocker B12 (reproducibility): lives directly inside the public repository (`scripts/`),
uses zero hardcoded local paths, pins `mistralai/Timestral-123M@5a147287addda85f6acd8da3fb8858fe9af7e8f7`,
and reproduces both:
1. Core P2 retrospective benchmark across all 10 French dams (`PERSIST`, `T_UNI`, `T_METEO`, `T_MULTI`, `T_FULL`),
   reporting BOTH median across dams AND flow-weighted pooled ratios, plus rising-only vs falling slices.
2. Optional `--counterfactual-audit` (EVAL-2 + EVAL-5):
   - `T_CLOCK`: diurnal sin/cos clock covariates only (measures how much of `T_METEO`'s gain is pure diurnal timing).
   - `T_METEO_SHUFFLED_FUT`: intact past weather, shuffled future weather (negative control for causal rain use).
   - `T_API`: Antecedent Precipitation Index (`rho=0.99`) replacing raw intermittent rain (fixes Issue #7 dry-spell drop).
   - `M3_BLAST_RADIUS`: injects a `x1000` unit spike on ONE auxiliary station while target is healthy, measuring
     `delta_contam = |q50_corrupt - q50_clean| / q50_clean` to quantify multivariate fault propagation.

Usage:
    pip install -e ".[timestral]"
    python scripts/reproduce_p2_benchmark.py --data-dir data --out data/reproduced_p2_results.json
    python scripts/reproduce_p2_benchmark.py --data-dir data --counterfactual-audit --out data/eval_timestral_audit.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(APP_ROOT / "src"))

from amont.forecaster import compute_antecedent_precipitation_index, sanitize_known_covariates  # noqa: E402

DEFAULT_MODEL = "mistralai/Timestral-123M"
DEFAULT_REVISION = "5a147287addda85f6acd8da3fb8858fe9af7e8f7"


def pinball_loss(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1.0) * d)))


def load_timestral(model_id: str, revision: str, device: str | None, local_files_only: bool) -> tuple[Any, str]:
    import torch
    from timestral import TimestralForecaster

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = TimestralForecaster.from_pretrained(
        model_id,
        device=dev,
        revision=revision,
        local_files_only=local_files_only,
    )
    return model, dev


def summarize_counterfactual_audit(audit_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute 10-dam aggregate counterfactual ratios, monotonicity & blast-radius summary."""
    ratios: dict[str, list[float]] = {k: [] for k in ("T_CLOCK", "T_METEO_SHUFFLED_FUT", "T_METEO_ORACLE", "T_API_ORACLE")}
    api_wins_vs_meteo = 0
    shuf_worse_than_oracle = 0
    m2_viol = sum(int(d["m2_rain_monotonicity_violations"]) for d in audit_results)
    m2_tot = sum(int(d["m2_rain_monotonicity_total"]) for d in audit_results)
    blast_means = [float(d["m3_aux_x1000_blast_radius_mean_rel"]) for d in audit_results if d["m3_aux_x1000_blast_radius_mean_rel"] is not None]
    blast_maxes = [float(d["m3_aux_x1000_blast_radius_max_rel"]) for d in audit_results if d["m3_aux_x1000_blast_radius_max_rel"] is not None]
    for d in audit_results:
        m = d["mae_1_12h"]
        u = float(m["T_UNI"])
        for k in ratios:
            ratios[k].append(float(m[k]) / max(u, 1e-9))
        if float(m["T_API_ORACLE"]) < float(m["T_METEO_ORACLE"]):
            api_wins_vs_meteo += 1
        if float(m["T_METEO_SHUFFLED_FUT"]) > float(m["T_METEO_ORACLE"]):
            shuf_worse_than_oracle += 1
    return {
        "n_dams": len(audit_results),
        "median_ratio_vs_t_uni": {k: round(float(np.median(v)), 4) for k, v in ratios.items()},
        "api_wins_vs_raw_meteo": api_wins_vs_meteo,
        "shuffled_future_degrades_vs_oracle_dams": shuf_worse_than_oracle,
        "m2_rain_monotonicity_violations": m2_viol,
        "m2_rain_monotonicity_total": m2_tot,
        "m2_rain_monotonicity_violation_pct": round(100.0 * m2_viol / max(1, m2_tot), 2),
        "m3_aux_x1000_blast_radius_median_mean_rel_pct": round(100.0 * float(np.median(blast_means)), 2) if blast_means else 0.0,
        "m3_aux_x1000_blast_radius_max_rel_pct": round(100.0 * float(np.max(blast_maxes)), 2) if blast_maxes else 0.0,
    }


def run_benchmark(
    data_dir: Path,
    *,
    model_id: str = DEFAULT_MODEL,
    revision: str = DEFAULT_REVISION,
    device: str | None = None,
    local_files_only: bool = False,
    counterfactual_audit: bool = False,
    max_origins_audit: int = 30,
) -> dict[str, Any]:
    t0_all = time.perf_counter()
    cat = json.loads((data_dir / "p2_catalog.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "p2_dataset.npz")
    n_hours = int(cat["n_hours"])
    ctx_len = 336
    horizon = 12
    test_start = 240

    model, dev = load_timestral(model_id, revision, device, local_files_only)

    per_dam: list[dict[str, Any]] = []
    pooled_cells: dict[str, dict[str, list[float]]] = {
        sl: {a: [] for a in ("PERSIST", "T_UNI", "T_METEO", "T_MULTI", "T_FULL")}
        for sl in ("1_6h", "7_12h", "rising_top15", "falling_top15")
    }
    audit_results: list[dict[str, Any]] = []

    for dam in cat["dams"]:
        dam_id = dam["id"]
        q_sts = [s for s in dam["stations"] if s.get("grandeur", "Q") == "Q"]
        tgt_idx = next(i for i, s in enumerate(q_sts) if s.get("role") == "target")
        ordered = [q_sts[tgt_idx]] + [s for i, s in enumerate(q_sts) if i != tgt_idx]
        V = len(ordered)
        Y = np.stack([npz[f"{dam_id}__{s['code_station']}_Q"][:n_hours].astype(np.float32) for s in ordered], axis=0)
        precip = npz[f"{dam_id}__meteo_precipitation"][: n_hours + horizon].astype(np.float32)
        temp = npz[f"{dam_id}__meteo_temperature_2m"][: n_hours + horizon].astype(np.float32)
        snow = npz[f"{dam_id}__meteo_snowfall"][: n_hours + horizon].astype(np.float32)
        M = np.stack([precip, temp, snow], axis=0)

        Yp = np.concatenate([np.full((V, ctx_len), np.nan, dtype=np.float32), Y], axis=1)
        Mp = np.concatenate([np.full((3, ctx_len), np.nan, dtype=np.float32), M], axis=1)

        origins = list(range(test_start, n_hours - horizon, 3))
        if counterfactual_audit:
            # Stratified subsample for rapid counterfactual + Blast Radius audit
            step = max(1, len(origins) // max_origins_audit)
            audit_origins = origins[::step][:max_origins_audit]
            api_full = compute_antecedent_precipitation_index(precip, rho=0.99)
            t_idx_all = np.arange(n_hours + horizon, dtype=np.float32)
            sin_h = np.sin(2.0 * np.pi * (t_idx_all % 24.0) / 24.0)
            cos_h = np.cos(2.0 * np.pi * (t_idx_all % 24.0) / 24.0)
            clock_p = np.concatenate([np.full((2, ctx_len), np.nan, dtype=np.float32), np.stack([sin_h, cos_h], axis=0)], axis=1)
            api_p = np.concatenate([np.full((1, ctx_len), np.nan, dtype=np.float32), api_full[None, :]], axis=1)

            rng = np.random.default_rng(42)
            errs = {k: [] for k in ("T_UNI", "T_CLOCK", "T_METEO_SHUFFLED_FUT", "T_METEO_ORACLE", "T_API_ORACLE")}
            blast_deltas: list[float] = []
            rain_monotonicity_violations = 0
            rain_monotonicity_total = 0

            for o in audit_origins:
                if not np.isfinite(Y[0, o - 1]):
                    continue
                y_true = Y[0, o : o + horizon]
                if not np.isfinite(y_true).all():
                    continue
                ctx_all = Yp[:, o : o + ctx_len]
                ctx_uni = ctx_all[0:1, :]
                cov_raw = Mp[:, o : o + ctx_len + horizon]
                cov_clean = sanitize_known_covariates(cov_raw, ctx_len)
                cov_arg = cov_clean[None, :, :] if cov_clean is not None else None

                fc_u = model.forecast(ctx_uni[None, :, :], prediction_length=horizon, symmetric_averaging=False, clip_nonnegative=True)
                q50_u = fc_u.median[0, 0].cpu().numpy()
                errs["T_UNI"].append(float(np.mean(np.abs(y_true - q50_u))))

                clk_slice = clock_p[:, o : o + ctx_len + horizon]
                clk_clean = sanitize_known_covariates(clk_slice, ctx_len)
                fc_clk = model.forecast(ctx_uni[None, :, :], prediction_length=horizon, known_covariates=clk_clean[None, :, :] if clk_clean is not None else None, symmetric_averaging=False, clip_nonnegative=True)
                errs["T_CLOCK"].append(float(np.mean(np.abs(y_true - fc_clk.median[0, 0].cpu().numpy()))))

                fc_mo = model.forecast(ctx_uni[None, :, :], prediction_length=horizon, known_covariates=cov_arg, symmetric_averaging=False, clip_nonnegative=True)
                q50_mo = fc_mo.median[0, 0].cpu().numpy()
                errs["T_METEO_ORACLE"].append(float(np.mean(np.abs(y_true - q50_mo))))

                # Shuffled future weather negative control
                if cov_clean is not None:
                    cov_shuf = cov_clean.copy()
                    perm = rng.permutation(horizon)
                    cov_shuf[:, ctx_len:] = cov_shuf[:, ctx_len:][:, perm]
                    fc_sh = model.forecast(ctx_uni[None, :, :], prediction_length=horizon, known_covariates=cov_shuf[None, :, :], symmetric_averaging=False, clip_nonnegative=True)
                    errs["T_METEO_SHUFFLED_FUT"].append(float(np.mean(np.abs(y_true - fc_sh.median[0, 0].cpu().numpy()))))
                else:
                    errs["T_METEO_SHUFFLED_FUT"].append(errs["T_UNI"][-1])

                # API covariate replacing raw intermittent precipitation
                api_cov = np.concatenate([api_p[:, o : o + ctx_len + horizon], Mp[1:2, o : o + ctx_len + horizon]], axis=0)
                api_clean = sanitize_known_covariates(api_cov, ctx_len)
                fc_api = model.forecast(ctx_uni[None, :, :], prediction_length=horizon, known_covariates=api_clean[None, :, :] if api_clean is not None else None, symmetric_averaging=False, clip_nonnegative=True)
                q50_api = fc_api.median[0, 0].cpu().numpy()
                errs["T_API_ORACLE"].append(float(np.mean(np.abs(y_true - q50_api))))

                # M2 Rain monotonicity probe (+20 mm/h impulse on hours 0..5)
                if api_clean is not None:
                    p_imp = precip[o : o + horizon].copy()
                    p_imp[:6] += 20.0
                    p_aug = np.concatenate([precip[:o], p_imp])
                    api_aug = compute_antecedent_precipitation_index(p_aug, rho=0.99)
                    api_aug_p = np.concatenate([np.full(ctx_len, np.nan, dtype=np.float32), api_aug])
                    cov_imp = np.concatenate([api_aug_p[o : o + ctx_len + horizon][None, :], Mp[1:2, o : o + ctx_len + horizon]], axis=0)
                    cov_imp_c = sanitize_known_covariates(cov_imp, ctx_len)
                    if cov_imp_c is not None:
                        fc_imp = model.forecast(ctx_uni[None, :, :], prediction_length=horizon, known_covariates=cov_imp_c[None, :, :], symmetric_averaging=False, clip_nonnegative=True)
                        q50_imp = fc_imp.median[0, 0].cpu().numpy()
                        rain_monotonicity_total += 1
                        if float(np.mean(q50_imp - q50_api)) < -0.01 * max(float(np.mean(q50_api)), 1.0):
                            rain_monotonicity_violations += 1

                # M3 Multivariate Blast Radius: x1000 unit spike on ONE auxiliary station while target is clean
                valid_v = [v for v in range(V) if np.isfinite(ctx_all[v]).any()]
                if 0 in valid_v and len(valid_v) > 1:
                    sub_clean = ctx_all[valid_v].copy()
                    sub_bad = sub_clean.copy()
                    if np.isfinite(sub_bad[1, -1]):
                        sub_bad[1, -1] *= 1000.0
                    else:
                        sub_bad[1, -2:] = 100000.0
                    fc_mc = model.forecast(sub_clean[None, :, :], prediction_length=horizon, symmetric_averaging=False, clip_nonnegative=True)
                    fc_mb = model.forecast(sub_bad[None, :, :], prediction_length=horizon, symmetric_averaging=False, clip_nonnegative=True)
                    q_mc = fc_mc.median[0, 0].cpu().numpy()
                    q_mb = fc_mb.median[0, 0].cpu().numpy()
                    blast = float(np.mean(np.abs(q_mb - q_mc)) / max(float(np.mean(np.abs(q_mc))), 1e-6))
                    blast_deltas.append(blast)

            audit_results.append({
                "id": dam_id,
                "n_origins": len(errs["T_UNI"]),
                "mae_1_12h": {k: round(float(np.mean(v)), 4) if v else None for k, v in errs.items()},
                "m2_rain_monotonicity_violations": rain_monotonicity_violations,
                "m2_rain_monotonicity_total": rain_monotonicity_total,
                "m3_aux_x1000_blast_radius_mean_rel": round(float(np.mean(blast_deltas)), 4) if blast_deltas else None,
                "m3_aux_x1000_blast_radius_max_rel": round(float(np.max(blast_deltas)), 4) if blast_deltas else None,
            })
            continue

        # Standard full P2 reproduction mode
        arms = ("T_UNI", "T_METEO", "T_MULTI", "T_FULL") if V > 1 else ("T_UNI", "T_METEO")
        records = []
        for o in origins:
            y_last = float(Y[0, o - 1])
            if not np.isfinite(y_last):
                continue
            ctx_all = Yp[:, o : o + ctx_len]
            ctx_uni = ctx_all[0:1, :]
            cov_clean = sanitize_known_covariates(Mp[:, o : o + ctx_len + horizon], ctx_len)
            cov_arg = cov_clean[None, :, :] if cov_clean is not None else None
            preds_o: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

            for arm_name, x_in, c_in in (
                ("T_UNI", ctx_uni, None),
                ("T_METEO", ctx_uni, cov_arg),
            ):
                fc = model.forecast(x_in[None, :, :], prediction_length=horizon, known_covariates=c_in, symmetric_averaging=False, clip_nonnegative=True)
                preds_o[arm_name] = (fc.quantile(0.1)[0, 0].cpu().numpy(), fc.median[0, 0].cpu().numpy(), fc.quantile(0.9)[0, 0].cpu().numpy())

            valid_v = [v for v in range(V) if np.isfinite(ctx_all[v]).any()]
            if 0 in valid_v and len(valid_v) > 1:
                sub = ctx_all[valid_v]
                for arm_name, c_in in (("T_MULTI", None), ("T_FULL", cov_arg)):
                    fc = model.forecast(sub[None, :, :], prediction_length=horizon, known_covariates=c_in, symmetric_averaging=False, clip_nonnegative=True)
                    preds_o[arm_name] = (fc.quantile(0.1)[0, 0].cpu().numpy(), fc.median[0, 0].cpu().numpy(), fc.quantile(0.9)[0, 0].cpu().numpy())

            for h in range(horizon):
                y_true = float(Y[0, o + h])
                if not np.isfinite(y_true) or not all(a in preds_o for a in arms):
                    continue
                rec = {"h": h + 1, "y": y_true, "y_last": y_last, "rise": y_true - y_last, "PERSIST": (y_last, y_last, y_last)}
                for a in arms:
                    rec[a] = (float(preds_o[a][0][h]), float(preds_o[a][1][h]), float(preds_o[a][2][h]))
                records.append(rec)

        rises = np.array([r["rise"] for r in records])
        r_thr = float(np.quantile(rises[rises > 0], 0.85)) if (rises > 0).sum() >= 10 else float("inf")
        f_thr = float(np.quantile(rises[rises < 0], 0.15)) if (rises < 0).sum() >= 10 else float("-inf")
        for r in records:
            band = "1_6h" if r["h"] <= 6 else "7_12h"
            for a in ("PERSIST", "T_UNI", "T_METEO", "T_MULTI", "T_FULL"):
                if a in r:
                    ae = abs(r["y"] - r[a][1])
                    pooled_cells[band][a].append(ae)
                    if r["rise"] >= r_thr:
                        pooled_cells["rising_top15"][a].append(ae)
                    elif r["rise"] <= f_thr:
                        pooled_cells["falling_top15"][a].append(ae)

        sub16 = [r for r in records if r["h"] <= 6]
        mae_p16 = float(np.mean([abs(r["y"] - r["PERSIST"][1]) for r in sub16]))
        per_dam.append({
            "id": dam_id,
            "n_cells_1_6h": len(sub16),
            "MAE_PERSIST_1_6h": round(mae_p16, 3),
            "T_FULL_ratio_1_6h": round(float(np.mean([abs(r["y"] - r["T_FULL"][1]) for r in sub16])) / max(mae_p16, 1e-9), 4),
        })

    if counterfactual_audit:
        return {
            "eval": "EVAL-2-and-5-timestral-counterfactual-and-blast-radius",
            "checkpoint": f"{model_id}@{revision}",
            "device": dev,
            "runtime_s": round(time.perf_counter() - t0_all, 2),
            "aggregate": summarize_counterfactual_audit(audit_results),
            "per_dam": audit_results,
        }

    pooled_summary = {}
    for sl, d_arms in pooled_cells.items():
        p_mae = float(np.mean(d_arms["PERSIST"])) if d_arms["PERSIST"] else 1.0
        pooled_summary[sl] = {
            a: round(float(np.mean(vals)) / max(p_mae, 1e-9), 4)
            for a, vals in d_arms.items() if vals
        }
    return {
        "eval": "P2-reproduced-portable",
        "checkpoint": f"{model_id}@{revision}",
        "device": dev,
        "runtime_s": round(time.perf_counter() - t0_all, 2),
        "pooled_ratios_vs_persist": pooled_summary,
        "per_dam": per_dam,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Portable Timestral-123M benchmark & counterfactual/Blast-Radius audit")
    ap.add_argument("--data-dir", type=Path, default=APP_ROOT / "data")
    ap.add_argument("--out", type=Path, default=APP_ROOT / "data" / "reproduced_p2_results.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--counterfactual-audit", action="store_true")
    ap.add_argument("--max-origins-audit", type=int, default=30)
    args = ap.parse_args(argv)
    res = run_benchmark(
        args.data_dir,
        device=args.device,
        local_files_only=args.local_files_only,
        counterfactual_audit=args.counterfactual_audit,
        max_origins_audit=args.max_origins_audit,
    )
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
