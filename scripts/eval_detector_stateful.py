#!/usr/bin/env python3
"""EVAL-4: Strict Held-Out Stateful Contamination & Continuous Replay Benchmark (C00 vs Production detector.py).

Temporal split (zero leakage, zero tuning on held-out):
- Calibration / design split: hours 0 .. 336
- Strict held-out evaluation: hours 336 .. 672 (10 French dams)

Includes all hostile scenarios from Fable 5.2 audit (P0-3, P1-2, P2-14):
- Prolonged steps aged 24h, 48h, 168h (anti-self-poisoning verification)
- Noisy freezes (0.5% Gaussian noise and +-0.02 jitter over 72h)
- Gradual 240h drift (+0.4%/h -> x2.61)
- Continuous hourly stateful replay measuring true false alerts per dam per week
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT / "src"))
from amont.detector import _fit_ridge, check_dam_sensors, max_flat_run  # noqa: E402
from amont.kernel_bridge import QuarantineState  # noqa: E402


def check_dam_sensors_c00_ref(target_history: np.ndarray, aux_histories: dict[str, np.ndarray], window_hours: int = 6) -> bool:
    """Exact frozen C00 detector logic (rolling 192h calibration + 48h median bias recentering)."""
    y = np.asarray(target_history, dtype=np.float64)
    n = len(y)
    if n < window_hours + 24:
        return False
    o_start = n - window_hours
    y_win, y_past = y[o_start:], y[:o_start]
    past_fin = y_past[np.isfinite(y_past)]
    win_fin = y_win[np.isfinite(y_win)]
    if len(past_fin) < 24 or len(win_fin) == 0:
        return False
    if (win_fin < 0).any():
        return True
    y_prev = float(past_fin[-1])
    y_max = float(np.max(past_fin))
    pos_past = past_fin[past_fin > 0]
    y_min_pos = float(np.min(pos_past)) if len(pos_past) else 0.01
    ref_hi = max(y_max * 20.0, y_prev * 20.0, 10.0)
    if (win_fin > ref_hi).any() or ((win_fin > 0) & (win_fin < min(y_min_pos, y_prev) / 50.0)).any():
        return True

    cal_slice = y_past[-min(len(y_past), 192):]
    cal_fin = cal_slice[np.isfinite(cal_slice)]
    diffs_cal = np.abs(np.diff(cal_fin)) if len(cal_fin) > 1 else np.array([1.0])
    flat_eps = max(1e-4, float(np.quantile(diffs_cal, 0.01)) * 0.05)
    cal_max_flat = max_flat_run(cal_slice, flat_eps)
    flat_run_thr = max(5, cal_max_flat + 2)
    win_flat = max_flat_run(y_win, flat_eps)
    if flat_run_thr <= window_hours and win_flat >= flat_run_thr:
        for a_arr in aux_histories.values():
            if len(a_arr) >= n:
                av = np.asarray(a_arr[o_start:n], dtype=np.float64)
                if np.isfinite(av).all() and (np.max(av) - np.min(av)) > 0.01 * max(float(np.median(av)), 1.0):
                    return True
        if not aux_histories:
            return True

    w0, w1 = max(4, o_start - 192), o_start - 1
    votes, evaluated = 0, 0
    for a_raw in aux_histories.values():
        a_arr = np.asarray(a_raw, dtype=np.float64)
        if len(a_arr) < n:
            continue
        Xr, tr = [], []
        for t in range(w0, w1):
            if not np.isfinite(y[t]):
                continue
            seg = a_arr[t - 3 : t + 1]
            if not np.isfinite(seg).all():
                continue
            Xr.append(np.log1p(np.maximum(seg, 0.0)))
            tr.append(np.log1p(max(y[t], 0.0)))
        if len(Xr) < 72:
            continue
        Xc, yc = np.array(Xr), np.array(tr)
        w, b = _fit_ridge(Xc, yc, lam=1.0)
        res = yc - (Xc @ w + b)
        bias = float(np.median(res[-48:]))
        res_adj = np.abs(res - bias)
        r2 = 1.0 - float(np.sum((yc - (Xc @ w + b + bias)) ** 2)) / max(float(np.sum((yc - np.mean(yc)) ** 2)), 1e-12)
        if r2 < 0.70:
            continue
        res_3h = np.convolve(res_adj, np.ones(3) / 3.0, mode="valid")
        thr_3h = max(float(np.quantile(res_3h, 0.995)) * 1.45, 0.16)
        errs = []
        for idx_h in range(window_hours):
            t = o_start + idx_h
            if not np.isfinite(y[t]):
                continue
            seg = a_arr[t - 3 : t + 1]
            if not np.isfinite(seg).all():
                continue
            p_log = float(np.dot(w, np.log1p(np.maximum(seg, 0.0))) + b + bias)
            errs.append(abs(float(np.log1p(max(y[t], 0.0))) - p_log))
        if len(errs) >= 3:
            evaluated += 1
            if float(np.mean(errs[-3:])) > thr_3h:
                votes += 1
    needed = evaluated if evaluated <= 2 else max(2, int(np.ceil(evaluated * 0.67)))
    return evaluated > 0 and votes >= needed


def run_benchmark(data_dir: Path) -> dict[str, Any]:
    cat = json.loads((data_dir / "p2_catalog.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "p2_dataset.npz")
    n_hours = int(cat["n_hours"])
    test_start = 336
    rng = np.random.default_rng(20261213)

    scenario_keys = (
        "clean_heldout", "clean_surge_heldout",
        "FROZEN_6H", "FROZEN_24H_stateful", "FROZEN_72H_stateful",
        "FROZEN_72H_noise_0.5pct", "FROZEN_72H_jitter_0.02",
        "STEP_X2_24H", "STEP_X2_48H", "STEP_X2_168H",
        "SLOW_DRIFT_0.4PCT_240H",
        "DRIFT_30PCT_6H", "DRIFT_30PCT_24H_stateful",
        "UNIT_1000X_1H", "NEGATIVE_MINUS5", "ZERO_COLLAPSE",
    )
    metrics = {ver: {k: [0, 0] for k in scenario_keys} for ver in ("C00_ref", "prod_quarantined_page_cusum")}
    per_dam = []

    # Continuous hourly stateful replay (P2-14): step hour-by-hour with persisted QuarantineState & frozen_anchor!
    cont_clean_alerts = 0
    cont_clean_episodes = 0
    cont_clean_hours = 0

    for dam in cat["dams"]:
        dam_id = dam["id"]
        q_sts = [s for s in dam["stations"] if s.get("grandeur", "Q") == "Q"]
        tgt = next(s for s in q_sts if s.get("role") == "target")
        aux_sts = [s for s in q_sts if s != tgt]
        y0 = npz[f"{dam_id}__{tgt['code_station']}_Q"][:n_hours].astype(np.float64)
        aux_all = {s["code_station"]: npz[f"{dam_id}__{s['code_station']}_Q"][:n_hours].astype(np.float64) for s in aux_sts}

        origins = [o for o in range(test_start, n_hours - 6, 12) if np.isfinite(y0[o - 1]) and np.isfinite(y0[o : o + 6]).all()]
        jumps = [float(np.max(y0[o : o + 6]) - y0[o - 1]) for o in origins]
        surge_thr = float(np.quantile(jumps, 0.85)) if len(jumps) >= 6 else float("inf")
        dam_rec: dict[str, Any] = {"dam_id": dam_id, "C00_frozen_72h": [0, 0], "prod_frozen_72h": [0, 0], "prod_step_x2_48h": [0, 0]}

        for o in origins:
            t_end = o + 6
            aux_cut = {k: v[:t_end] for k, v in aux_all.items()}
            is_surge = (float(np.max(y0[o:t_end]) - y0[o - 1]) >= surge_thr)

            for ver_name, fn in (
                ("C00_ref", lambda y: check_dam_sensors_c00_ref(y, aux_cut, 6)),
                ("prod_quarantined_page_cusum", lambda y: check_dam_sensors(y, aux_cut, 6).is_anomaly),
            ):
                hit = int(bool(fn(y0[:t_end])))
                metrics[ver_name]["clean_heldout"][0] += hit; metrics[ver_name]["clean_heldout"][1] += 1
                if is_surge:
                    metrics[ver_name]["clean_surge_heldout"][0] += hit; metrics[ver_name]["clean_surge_heldout"][1] += 1

                for key, mut in (
                    ("FROZEN_6H", lambda a: (a.__setitem__(slice(o, t_end), y0[o - 1]), a)[1]),
                    ("DRIFT_30PCT_6H", lambda a: (a.__setitem__(slice(o, t_end), a[o:t_end] * 1.30), a)[1]),
                    ("UNIT_1000X_1H", lambda a: (a.__setitem__(t_end - 1, a[t_end - 1] * 1000.0), a)[1]),
                    ("NEGATIVE_MINUS5", lambda a: (a.__setitem__(t_end - 1, -5.0), a)[1]),
                    ("ZERO_COLLAPSE", lambda a: (a.__setitem__(t_end - 1, 0.0), a)[1]),
                ):
                    ym = mut(y0[:t_end].copy())
                    metrics[ver_name][key][0] += int(bool(fn(ym))); metrics[ver_name][key][1] += 1

                if o >= 360:
                    y_fr24 = y0[:t_end].copy(); y_fr24[t_end - 24 : t_end] = y0[t_end - 25]
                    metrics[ver_name]["FROZEN_24H_stateful"][0] += int(bool(fn(y_fr24))); metrics[ver_name]["FROZEN_24H_stateful"][1] += 1

                    y_fr72 = y0[:t_end].copy(); y_fr72[t_end - 72 : t_end] = y0[t_end - 73]
                    h72 = int(bool(fn(y_fr72)))
                    metrics[ver_name]["FROZEN_72H_stateful"][0] += h72; metrics[ver_name]["FROZEN_72H_stateful"][1] += 1
                    dam_rec["C00_frozen_72h" if ver_name == "C00_ref" else "prod_frozen_72h"][0] += h72
                    dam_rec["C00_frozen_72h" if ver_name == "C00_ref" else "prod_frozen_72h"][1] += 1

                    y_dr24 = y0[:t_end].copy(); y_dr24[t_end - 24 : t_end] *= 1.30
                    metrics[ver_name]["DRIFT_30PCT_24H_stateful"][0] += int(bool(fn(y_dr24))); metrics[ver_name]["DRIFT_30PCT_24H_stateful"][1] += 1

        # End-of-series prolonged fault checks (exact Fable 5.2 R8 + P1-2 fault suite across all 10 dams)
        for ver_name, fn in (
            ("C00_ref", lambda y: check_dam_sensors_c00_ref(y, aux_all, 6)),
            ("prod_quarantined_page_cusum", lambda y: check_dam_sensors(y, aux_all, 6).is_anomaly),
        ):
            y_n72 = y0.copy(); y_n72[-72:] = y0[-73] * (1.0 + 0.005 * rng.standard_normal(72))
            y_j72 = y0.copy(); y_j72[-72:] = y0[-73] + rng.uniform(-0.02, 0.02, 72)
            y_s24 = y0.copy(); y_s24[-24:] *= 2.0
            y_s48 = y0.copy(); y_s48[-48:] *= 2.0
            y_s168 = y0.copy(); y_s168[-168:] *= 2.0
            y_sl240 = y0.copy(); y_sl240[-240:] *= (1.004 ** np.arange(1, 241))
            for key, arr in (
                ("FROZEN_72H_noise_0.5pct", y_n72),
                ("FROZEN_72H_jitter_0.02", y_j72),
                ("STEP_X2_24H", y_s24),
                ("STEP_X2_48H", y_s48),
                ("STEP_X2_168H", y_s168),
                ("SLOW_DRIFT_0.4PCT_240H", y_sl240),
            ):
                h = int(bool(fn(arr)))
                metrics[ver_name][key][0] += h; metrics[ver_name][key][1] += 1
                if ver_name == "prod_quarantined_page_cusum" and key == "STEP_X2_48H":
                    dam_rec["prod_step_x2_48h"][0] += h; dam_rec["prod_step_x2_48h"][1] += 1

        # Continuous HOURLY stateful replay across held-out 14 days (hours 336..672, true 1h worker cadence -> 336 ticks/dam)
        qs: QuarantineState | None = None
        anc: dict[str, Any] | None = None
        prev_anom = False
        dam_cont_alerts = 0
        dam_cont_episodes = 0
        for t_end in range(test_start + 1, n_hours + 1, 1):
            res = check_dam_sensors(
                y0[:t_end], {k: v[:t_end] for k, v in aux_all.items()}, 6,
                prior_state=qs, frozen_anchor=anc,
            )
            q_d = res.evidence.get("quarantine_state")
            if isinstance(q_d, dict):
                qs = QuarantineState(
                    clean_baseline_milli=int(q_d["clean_baseline_milli"]),
                    clean_count=int(q_d["clean_count"]),
                    consecutive_anomalies=int(q_d["consecutive_anomalies"]),
                    last_status=str(q_d["last_status"]),
                )
            anc = res.evidence.get("frozen_anchor") or anc
            cont_clean_hours += 1
            if res.is_anomaly:
                cont_clean_alerts += 1
                dam_cont_alerts += 1
                if not prev_anom:
                    cont_clean_episodes += 1
                    dam_cont_episodes += 1
            prev_anom = res.is_anomaly

        dam_rec["continuous_clean_alert_ticks_1h"] = dam_cont_alerts
        dam_rec["continuous_clean_episodes_14d"] = dam_cont_episodes
        per_dam.append(dam_rec)

    dam_weeks = cont_clean_hours / 168.0
    summary = {
        ver: {k: {"hits": v[0], "total": v[1], "pct": round(100.0 * v[0] / max(v[1], 1), 1)} for k, v in m.items()}
        for ver, m in metrics.items()
    }
    return {
        "eval": "EVAL-4-stateful-contamination-heldout-v2",
        "split": "hours_336_to_672",
        "continuous_replay": {
            "cadence_hours": 1,
            "total_dam_hours": cont_clean_hours,
            "total_dam_weeks": round(dam_weeks, 2),
            "alert_ticks_1h": cont_clean_alerts,
            "alert_tick_rate_pct": round(100.0 * cont_clean_alerts / max(cont_clean_hours, 1), 2),
            "distinct_alert_episodes": cont_clean_episodes,
            "episodes_per_dam_week": round(cont_clean_episodes / max(dam_weeks, 1e-6), 2),
        },
        "summary": summary,
        "per_dam": per_dam,
    }


if __name__ == "__main__":
    res = run_benchmark(APP_ROOT / "data")
    out_path = APP_ROOT / "data" / "eval_detector_stateful.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"continuous_replay": res["continuous_replay"], "summary": res["summary"]["prod_quarantined_page_cusum"]}, indent=2))
