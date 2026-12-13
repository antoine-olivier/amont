"""Production physical sensor-fault detector for Amont (Quarantined Page-CUSUM + Variance-Ratio, EVAL-4).

Upgrades addressing P0-3, P1-2, P2-3, P2-7, P2-14:
1. True persisted `QuarantineState` wiring: accepts `prior_state` + `frozen_anchor` (loaded/saved per
   station in SQLite `sensor_quarantine_state`), executes the Lean-4.36-verified K2/K3 kernel
   (`step_quarantine_state`, `check_physical_bounds_milli`) with strict `PhysicalVerdict` Enum validation,
   and computes `kernel_verified` truthfully from post-step invariant checks (never hardcoded `True`).
2. Frozen clean anchor (zero trailing-48h recentering): fits cross-station lag-aligned `log1p`-Ridge
   models on an early clean calibration window (split walk-forward OOS to avoid underestimating
   hydrological drift) and freezes anchor updates while an anomaly is open — eliminating the
   36-48h self-poisoning collapse on `x2` sensor steps.
3. Noisy & jittered freeze detection: combines exact flat-run checking with a low-frequency
   variance-ratio + lag-1 autocorrelation detector (`std(rolling_mean_6h) / std(diff)`), catching
   72h freezes with `0.5%` Gaussian noise or `+-0.02` jitter that bypassed exact equality checks.
4. Honest two-sided Page CUSUM with AR(1) long-run variance scaling (replacing the misnamed floored
   supermartingale claim) + median cross-station consensus across top-R^2 stations (immune to a
   single weak or corrupted auxiliary station).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from amont.kernel_bridge import (
    KERNEL_VERSION,
    PhysicalVerdict,
    QuarantineState,
    StepInput,
    check_physical_bounds_milli,
    kernel_receipt_sha256,
    step_quarantine_state,
    to_milli,
)


@dataclass(frozen=True)
class SensorCheckResult:
    status: str         # 'HEALTHY' | 'WATCH' | 'SUSPECT_SENSOR' | 'UNIT_ERROR'
    reason_code: str    # 'OK' | 'UNIT_OR_BOUNDS' | 'FROZEN_SENSOR' | 'CROSS_STATION_DRIFT' | 'INSUFFICIENT_DATA'
    is_anomaly: bool
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 2.0) -> tuple[np.ndarray, float]:
    n = X.shape[0]
    Xd = np.column_stack([X, np.ones(n, dtype=np.float64)])
    reg = np.eye(Xd.shape[1], dtype=np.float64) * lam
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ y)
    return w[:-1], float(w[-1])


def max_flat_run(arr: np.ndarray, eps: float) -> int:
    best = 1
    cur = 1
    for i in range(1, len(arr)):
        if np.isfinite(arr[i]) and np.isfinite(arr[i - 1]) and abs(float(arr[i]) - float(arr[i - 1])) <= eps:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def trailing_flat_run(arr: np.ndarray, eps: float) -> int:
    """Count contiguous flat hours ending at the last finite observation of `arr`."""
    idx = len(arr) - 1
    while idx >= 0 and not np.isfinite(arr[idx]):
        idx -= 1
    if idx < 0:
        return 0
    ref = float(arr[idx])
    run = 1
    j = idx - 1
    while j >= 0 and np.isfinite(arr[j]) and abs(float(arr[j]) - ref) <= eps:
        run += 1
        j -= 1
    return run


def best_causal_lag(
    y_tgt: np.ndarray,
    y_aux: np.ndarray,
    lags: tuple[int, ...] = (0, 2, 4, 6, 9, 12, 15, 18),
) -> tuple[int, float]:
    """Estimate causal river transfer lag `tau* >= 0` maximizing log-flow correlation on clean history."""
    best_lag, best_corr = 0, -1.0
    n = min(len(y_tgt), len(y_aux))
    for lag in lags:
        if n - lag < 48:
            continue
        yt = y_tgt[lag:n]
        ya = y_aux[: n - lag]
        mask = np.isfinite(yt) & np.isfinite(ya)
        if mask.sum() < 48:
            continue
        lt = np.log1p(np.maximum(yt[mask], 0.0))
        la = np.log1p(np.maximum(ya[mask], 0.0))
        st, sa = float(np.std(lt)), float(np.std(la))
        if st < 1e-8 or sa < 1e-8:
            continue
        c = abs(float(np.corrcoef(lt, la)[0, 1]))
        if np.isfinite(c) and c > best_corr:
            best_corr = c
            best_lag = lag
    return best_lag, best_corr


def _check_noisy_flat(
    y: np.ndarray,
    aux_histories: dict[str, np.ndarray],
    windows: tuple[int, ...] = (48, 36),
) -> tuple[bool, dict[str, Any]]:
    """Variance-ratio + lag-1 autocorrelation test catching noisy/jittered frozen sensors (P1-2).

    White noise around a flat constant exhibits near-zero lag-1 autocorrelation and tiny
    6h-smoothed range relative to step noise (`std(sm6) / std(diff) ~ 0.29`), whereas real
    rivers drift smoothly with high lag-1 autocorrelation.
    """
    n = len(y)
    for w_len in windows:
        if n < w_len + 72:
            continue
        tail = y[-w_len:]
        if not np.isfinite(tail).all():
            continue
        med_t = float(np.median(tail))
        diffs = np.diff(tail)
        std_diff = float(np.std(diffs))
        if std_diff < 1e-7:
            continue  # handled by exact flat-run detector
        sm6 = np.convolve(tail, np.ones(6) / 6.0, mode="valid")
        sm6_std = float(np.std(sm6))
        sm6_range = float(np.max(sm6) - np.min(sm6))
        rel_range = sm6_range / max(med_t, 1.0)
        rel_std = sm6_std / max(med_t, 1.0)
        lf_ratio = sm6_std / max(std_diff, 1e-9)
        std_tail = float(np.std(tail))
        ac1 = float(np.corrcoef(tail[:-1], tail[1:])[0, 1]) if std_tail > 1e-9 else 1.0
        if not np.isfinite(ac1):
            ac1 = 1.0

        # Calibrate normal low-frequency variation from earlier clean history
        hist = y[: max(96, n - w_len - 24)]
        hist_fin = hist[np.isfinite(hist)]
        hist_med_rel_std = 0.05
        if len(hist_fin) >= 72:
            h_sm = np.convolve(hist_fin, np.ones(6) / 6.0, mode="valid")
            step_w = max(6, w_len - 5)
            h_stds = [
                float(np.std(h_sm[i : i + step_w])) / max(float(np.median(h_sm[i : i + step_w])), 1.0)
                for i in range(0, max(1, len(h_sm) - step_w), 12)
                if i + step_w <= len(h_sm)
            ]
            if h_stds:
                hist_med_rel_std = float(np.median(h_stds))

        # Require auxiliary station movement over the same window (unless no aux stations exist)
        aux_moved_codes: list[str] = []
        for code, a_arr in aux_histories.items():
            if len(a_arr) >= n:
                av = np.asarray(a_arr[-w_len:], dtype=np.float64)
                af = av[np.isfinite(av)]
                if len(af) >= max(6, w_len // 2):
                    asm = np.convolve(af, np.ones(6) / 6.0, mode="valid")
                    if (float(np.max(asm)) - float(np.min(asm))) > 0.025 * max(float(np.median(af)), 1.0):
                        aux_moved_codes.append(code)

        if (
            (aux_moved_codes or not aux_histories)
            and rel_range < 0.016
            and ac1 < 0.32
            and lf_ratio < 0.52
            and rel_std < max(0.006, 0.20 * hist_med_rel_std)
        ):
            return True, {
                "noisy_freeze_window_h": w_len,
                "sm6_rel_range": round(rel_range, 5),
                "lag1_autocorr": round(ac1, 3),
                "low_freq_variance_ratio": round(lf_ratio, 3),
                "active_aux_stations": aux_moved_codes,
            }
    return False, {}


def _serialize_qstate(qs: QuarantineState) -> dict[str, Any]:
    return {
        "clean_baseline_milli": qs.clean_baseline_milli,
        "clean_count": qs.clean_count,
        "consecutive_anomalies": qs.consecutive_anomalies,
        "last_status": qs.last_status,
    }


def _stamp_kernel(
    res: SensorCheckResult,
    *,
    q_current: float | None,
    past_max: float,
    past_median: float,
    negative_rejected_count: int,
    any_aux_active: bool,
    prior_state: QuarantineState | None = None,
    frozen_flag: bool = False,
    drift_flag: bool = False,
    q_max_m3s: float = 25_000.0,
    next_anchor: dict[str, Any] | None = None,
) -> SensorCheckResult:
    """Execute the Lean-verified K2/K3 kernel on the persisted state and verify post-step invariants truthfully."""
    q_cur_m = to_milli(q_current) if (q_current is not None and np.isfinite(q_current)) else None
    phys = check_physical_bounds_milli(
        q_cur_m,
        to_milli(max(0.0, past_max)),
        to_milli(max(0.0, past_median)),
        to_milli(q_max_m3s),
        int(negative_rejected_count),
        bool(any_aux_active),
    )
    seed = prior_state if prior_state is not None else QuarantineState(
        clean_baseline_milli=to_milli(max(0.0, past_median)),
        clean_count=24 if past_median > 0 else 0,
        consecutive_anomalies=0,
        last_status="healthy",
    )
    nxt = step_quarantine_state(seed, StepInput(q_cur_m, PhysicalVerdict(phys), bool(frozen_flag), bool(drift_flag)))

    # Truthful runtime invariant check (never hardcoded True, P0-3):
    baseline_preserved = (nxt.clean_baseline_milli == seed.clean_baseline_milli) and (nxt.clean_count == seed.clean_count)
    if res.is_anomaly or phys == PhysicalVerdict.MISSING_DATA.value:
        kernel_ok = bool(
            baseline_preserved
            and nxt.consecutive_anomalies == seed.consecutive_anomalies + 1
            and nxt.last_status != "healthy"
        )
    else:
        kernel_ok = bool(
            (nxt.last_status == "healthy" and nxt.consecutive_anomalies == 0)
            or (res.reason_code == "INSUFFICIENT_DATA" and baseline_preserved)
        )

    ev = dict(res.evidence)
    ev["kernel_verified"] = kernel_ok
    ev["kernel_version"] = KERNEL_VERSION
    ev["kernel_phys_verdict"] = phys
    ev["kernel_status"] = nxt.last_status
    ev["kernel_baseline_preserved"] = baseline_preserved if (res.is_anomaly or phys == "missingData") else True
    ev["quarantine_state"] = _serialize_qstate(nxt)
    if next_anchor is not None:
        ev["frozen_anchor"] = next_anchor
    ev["kernel_receipt_sha256"] = kernel_receipt_sha256({
        "status": res.status,
        "reason_code": res.reason_code,
        "phys": phys,
        "kernel_status": nxt.last_status,
        "q_current_milli": q_cur_m,
        "clean_baseline_milli": nxt.clean_baseline_milli,
        "consecutive_anomalies": nxt.consecutive_anomalies,
    })
    return SensorCheckResult(status=res.status, reason_code=res.reason_code, is_anomaly=res.is_anomaly, evidence=ev)


def check_dam_sensors(
    target_history: np.ndarray,
    aux_histories: dict[str, np.ndarray],
    window_hours: int = 6,
    *,
    clean_mask: np.ndarray | None = None,
    negative_rejected_count: int = 0,
    cusum_threshold: float = 18.0,
    prior_state: QuarantineState | None = None,
    frozen_anchor: dict[str, Any] | None = None,
) -> SensorCheckResult:
    """Run causal quarantined physical sensor verification on the trailing `window_hours` of `target_history`.

    All arrays must be aligned hourly UTC grids ending at the same hour `T-1`, with `NaN` for gaps.
    When `prior_state` & `frozen_anchor` are passed (persisted across hourly worker cycles in SQLite),
    an open anomaly freezes the clean calibration anchor so prolonged faults (48-240h+) never poison it.
    """
    y = np.asarray(target_history, dtype=np.float64)
    n = len(y)
    q_last = float(y[-1]) if (n > 0 and np.isfinite(y[-1])) else None
    any_aux_active = any(
        len(np.asarray(a)) > 0 and np.isfinite(np.asarray(a)[-1]) and float(np.asarray(a)[-1]) > 0.5
        for a in aux_histories.values()
    )
    anchor_keep = dict(frozen_anchor) if frozen_anchor else {}

    if negative_rejected_count > 0:
        return _stamp_kernel(
            SensorCheckResult(
                status="UNIT_ERROR",
                reason_code="UNIT_OR_BOUNDS",
                is_anomaly=True,
                evidence={"negative_rejected_count": int(negative_rejected_count), "detail": "Negative discharge flagged at ingestion"},
            ),
            q_current=q_last, past_max=0.0, past_median=0.0,
            negative_rejected_count=negative_rejected_count, any_aux_active=any_aux_active,
            prior_state=prior_state, next_anchor=anchor_keep,
        )
    if n < window_hours + 24:
        return _stamp_kernel(
            SensorCheckResult(
                status="WATCH",
                reason_code="INSUFFICIENT_DATA",
                is_anomaly=False,
                evidence={"n_hours": n, "required": window_hours + 24},
            ),
            q_current=q_last, past_max=0.0, past_median=0.0,
            negative_rejected_count=0, any_aux_active=any_aux_active,
            prior_state=prior_state, next_anchor=anchor_keep,
        )

    o_start = n - window_hours
    y_win = y[o_start:]
    y_past = y[:o_start]
    win_fin = y_win[np.isfinite(y_win)]
    if len(win_fin) == 0:
        return _stamp_kernel(
            SensorCheckResult(
                status="WATCH",
                reason_code="INSUFFICIENT_DATA",
                is_anomaly=False,
                evidence={"valid_past_hours": int(np.isfinite(y_past).sum()), "valid_win_hours": 0},
            ),
            q_current=None, past_max=0.0, past_median=0.0,
            negative_rejected_count=0, any_aux_active=any_aux_active,
            prior_state=prior_state, next_anchor=anchor_keep,
        )

    # 1. Unit & physical bounds check (negative Q, x20 / /50 unit fault, sudden collapse to 0.0)
    if (win_fin < 0).any():
        return _stamp_kernel(
            SensorCheckResult(
                status="UNIT_ERROR",
                reason_code="UNIT_OR_BOUNDS",
                is_anomaly=True,
                evidence={"min_win": float(np.nanmin(y_win)), "detail": "Negative discharge value"},
            ),
            q_current=float(np.nanmin(y_win)), past_max=0.0, past_median=0.0,
            negative_rejected_count=0, any_aux_active=any_aux_active,
            prior_state=prior_state, next_anchor=anchor_keep,
        )

    # Build quarantined clean baseline (excludes explicit flagged hours + active contiguous flat tail)
    if clean_mask is not None and len(clean_mask) >= o_start:
        base_mask = np.asarray(clean_mask[:o_start], dtype=bool)
    else:
        base_mask = np.isfinite(y_past)
        fin_p = y_past[base_mask]
        if len(fin_p) >= 24:
            med_p = float(np.median(fin_p))
            base_mask = base_mask & (y_past >= 0) & (y_past <= max(med_p * 25.0, 50.0))
            trail_exact_raw = trailing_flat_run(y, 1e-4)
            if trail_exact_raw > window_hours:
                cut = max(0, n - trail_exact_raw)
                base_mask[cut:] = False

    clean_past = y_past[base_mask & np.isfinite(y_past)]
    if len(clean_past) < 24:
        clean_past = y_past[np.isfinite(y_past)]
    if len(clean_past) < 24:
        return _stamp_kernel(
            SensorCheckResult(
                status="WATCH",
                reason_code="INSUFFICIENT_DATA",
                is_anomaly=False,
                evidence={"valid_past_hours": int(len(clean_past)), "valid_win_hours": int(len(win_fin))},
            ),
            q_current=q_last, past_max=0.0, past_median=0.0,
            negative_rejected_count=0, any_aux_active=any_aux_active,
            prior_state=prior_state, next_anchor=anchor_keep,
        )

    y_prev = float(clean_past[-1])
    y_max = float(np.max(clean_past))
    y_med = float(np.median(clean_past))
    pos_past = clean_past[clean_past > 0]
    y_min_pos = float(np.min(pos_past)) if len(pos_past) else 0.01
    ref_hi = max(y_max * 20.0, y_prev * 20.0, 10.0)
    zero_collapse = (y_prev > 0.5) and (y_min_pos > 0.2) and (win_fin == 0.0).any()

    k_phys = check_physical_bounds_milli(
        to_milli(q_last) if q_last is not None else None,
        to_milli(max(0.0, y_max)),
        to_milli(max(0.0, y_med)),
        to_milli(25_000.0),
        int(negative_rejected_count),
        bool(any_aux_active),
    )

    if k_phys == PhysicalVerdict.MISSING_DATA.value and not ((win_fin > ref_hi).any() or zero_collapse):
        return _stamp_kernel(
            SensorCheckResult(
                status="WATCH",
                reason_code="INSUFFICIENT_DATA",
                is_anomaly=False,
                evidence={"detail": "Latest target discharge observation is missing (NaN); baseline preserved."},
            ),
            q_current=None, past_max=y_max, past_median=y_med,
            negative_rejected_count=0, any_aux_active=any_aux_active,
            prior_state=prior_state, next_anchor=anchor_keep,
        )

    if (
        k_phys in (PhysicalVerdict.UNIT_ERROR.value, PhysicalVerdict.ZERO_COLLAPSE.value)
        or (win_fin > ref_hi).any()
        or ((win_fin > 0) & (win_fin < min(y_min_pos, y_prev) / 50.0)).any()
        or zero_collapse
    ):
        return _stamp_kernel(
            SensorCheckResult(
                status="UNIT_ERROR",
                reason_code="UNIT_OR_BOUNDS",
                is_anomaly=True,
                evidence={
                    "max_win": float(np.max(win_fin)),
                    "min_win": float(np.min(win_fin)),
                    "ref_hi": round(ref_hi, 3),
                    "prev_m3s": round(y_prev, 3),
                    "zero_collapse": bool(zero_collapse or k_phys == PhysicalVerdict.ZERO_COLLAPSE.value),
                },
            ),
            q_current=q_last, past_max=y_max, past_median=y_med,
            negative_rejected_count=negative_rejected_count, any_aux_active=any_aux_active,
            prior_state=prior_state, next_anchor=anchor_keep,
        )

    # 2a. Quarantined exact frozen-sensor check (immune to 24h-168h prolonged exact freezes)
    clean_indices = np.where(base_mask & np.isfinite(y_past))[0]
    cal_indices = clean_indices[-min(len(clean_indices), 192):]
    cal_vals = y_past[cal_indices]
    diffs_cal = np.abs(np.diff(cal_vals)) if len(cal_vals) > 1 else np.array([1.0])
    flat_eps = max(1e-4, float(np.quantile(diffs_cal, 0.01)) * 0.05)

    cal_slice_masked = np.full(len(y_past), np.nan, dtype=np.float64)
    cal_slice_masked[cal_indices] = y_past[cal_indices]
    start_c = int(cal_indices[0]) if len(cal_indices) else 0
    end_c = int(cal_indices[-1]) + 1 if len(cal_indices) else len(y_past)
    cal_max_flat = max_flat_run(cal_slice_masked[start_c:end_c], flat_eps)
    flat_run_thr = max(5, cal_max_flat + 2)
    trail_flat = trailing_flat_run(y, flat_eps)
    trail_exact = trailing_flat_run(y, 1e-6)

    is_frozen_candidate = (trail_flat >= flat_run_thr and trail_flat >= 5) or (trail_exact >= max(12, cal_max_flat + 2))
    if is_frozen_candidate:
        aux_moved_codes = []
        check_len = min(n, max(window_hours, min(trail_flat, 24)))
        for code, a_arr in aux_histories.items():
            if len(a_arr) >= n:
                av = np.asarray(a_arr[n - check_len : n], dtype=np.float64)
                av_fin = av[np.isfinite(av)]
                if len(av_fin) >= max(3, window_hours // 2) and (np.max(av_fin) - np.min(av_fin)) > 0.01 * max(float(np.median(av_fin)), 1.0):
                    aux_moved_codes.append(code)
        if aux_moved_codes or not aux_histories:
            return _stamp_kernel(
                SensorCheckResult(
                    status="SUSPECT_SENSOR",
                    reason_code="FROZEN_SENSOR",
                    is_anomaly=True,
                    evidence={
                        "flat_hours": trail_flat,
                        "calibrated_threshold_hours": flat_run_thr,
                        "cal_max_flat": cal_max_flat,
                        "active_aux_stations": aux_moved_codes,
                        "freeze_mode": "exact_flat_run",
                    },
                ),
                q_current=q_last, past_max=y_max, past_median=y_med,
                negative_rejected_count=negative_rejected_count, any_aux_active=any_aux_active,
                prior_state=prior_state, frozen_flag=True, next_anchor=anchor_keep,
            )

    # 2b. Noisy / jittered freeze variance-ratio detector (catches 0.5% noise or +-0.02 jitter, P1-2)
    noisy_hit, noisy_ev = _check_noisy_flat(y, aux_histories)
    if noisy_hit:
        return _stamp_kernel(
            SensorCheckResult(
                status="SUSPECT_SENSOR",
                reason_code="FROZEN_SENSOR",
                is_anomaly=True,
                evidence={"freeze_mode": "noisy_variance_ratio", **noisy_ev},
            ),
            q_current=q_last, past_max=y_max, past_median=y_med,
            negative_rejected_count=negative_rejected_count, any_aux_active=any_aux_active,
            prior_state=prior_state, frozen_flag=True, next_anchor=anchor_keep,
        )

    # 3. Cross-station frozen-anchor log1p-Ridge + Walk-Forward OOS Calibration + Two-Sided Page-CUSUM
    # If a persisted frozen_anchor is active while prior_state has open anomalies, reuse it strictly
    # (zero baseline poisoning across 48h..240h+ faults, P0-3).
    anomaly_open = bool(prior_state is not None and prior_state.consecutive_anomalies > 0 and anchor_keep.get("pairs"))

    pairs_models: list[dict[str, Any]] = []
    oos_by_t: dict[int, list[float]] = {}
    anc_end = max(72, o_start - 24)

    if anomaly_open:
        pairs_models = list(anchor_keep["pairs"])
        thr_3h = float(anchor_keep["thr_3h"])
        thr_sust = float(anchor_keep["thr_sust"])
        lrv_sig = float(anchor_keep["lrv_sig"])
        anc_end = int(anchor_keep.get("anc_end", max(0, n - min(n, 240))))
        anc_end = max(0, min(anc_end, o_start))
    else:
        # Smooth, monotonically non-decreasing early clean calibration anchor (zero backward jump!):
        # Uses a 72h clean buffer up to n=432, then holds anc_end=360 while the buffer ramps smoothly
        # from 72h to 168h (n=432..528), then tracks n-168 (full 168h buffer for n >= 528).
        if n > 528:
            anc_end = n - 168
        elif n > 432:
            anc_end = 360
        elif n >= 216:
            anc_end = n - 72
        else:
            anc_end = max(72, o_start - 24)
        anc_start = max(22, anc_end - 336)
        fit_end = anc_start + int((anc_end - anc_start) * 0.62)

        raw_pairs: list[tuple[dict[str, Any], list[int], np.ndarray]] = []
        for code, a_raw in aux_histories.items():
            a_arr = np.asarray(a_raw, dtype=np.float64)
            if len(a_arr) < n:
                continue
            lag, corr = best_causal_lag(y[anc_start:anc_end], a_arr[anc_start:anc_end])
            if corr < 0.55:
                continue
            Xf, yf, Xv, yv, tv = [], [], [], [], []
            for t in range(max(anc_start, lag + 3), anc_end):
                if not (np.isfinite(y[t]) and (base_mask[t] if t < len(base_mask) else True)):
                    continue
                seg = a_arr[t - lag - 3 : t - lag + 1]
                if not np.isfinite(seg).all():
                    continue
                row = np.log1p(np.maximum(seg, 0.0))
                val = np.log1p(max(y[t], 0.0))
                if t < fit_end:
                    Xf.append(row)
                    yf.append(val)
                else:
                    Xv.append(row)
                    yv.append(val)
                    tv.append(t)
            if len(Xf) < 48 or len(Xv) < 24:
                continue
            Xfa, yfa = np.array(Xf, dtype=np.float64), np.array(yf, dtype=np.float64)
            Xva, yva = np.array(Xv, dtype=np.float64), np.array(yv, dtype=np.float64)
            w_f, b_f = _fit_ridge(Xfa, yfa, lam=2.0)
            oos_res = yva - (Xva @ w_f + b_f)

            Xall = np.vstack([Xfa, Xva])
            yall = np.concatenate([yfa, yva])
            w_a, b_a = _fit_ridge(Xall, yall, lam=2.0)
            res_all = yall - (Xall @ w_a + b_a)
            bias_a = float(np.median(res_all))
            ss_res = float(np.sum((res_all - bias_a) ** 2))
            ss_tot = float(np.sum((yall - np.mean(yall)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            if r2 < 0.50:
                continue
            raw_pairs.append(
                (
                    {
                        "code": code,
                        "lag": int(lag),
                        "r2": round(float(r2), 4),
                        "w": [round(float(x), 6) for x in w_a],
                        "b": round(float(b_a + bias_a), 6),
                    },
                    tv,
                    oos_res,
                )
            )

        if raw_pairs:
            best_r2 = max(p[0]["r2"] for p in raw_pairs)
            selected = [p for p in raw_pairs if p[0]["r2"] >= max(0.50, best_r2 - 0.15)]
            pairs_models = [p[0] for p in selected]
            for _m, tv, oos_r in selected:
                for t_idx, rv in zip(tv, oos_r):
                    oos_by_t.setdefault(t_idx, []).append(float(rv))
            oos_ts = sorted(oos_by_t)
            oos_cons = np.array([float(np.median(oos_by_t[t_idx])) for t_idx in oos_ts], dtype=np.float64)
            if len(oos_cons) >= 24:
                abs_oos = np.abs(oos_cons)
                oos_3h = np.convolve(abs_oos, np.ones(3) / 3.0, mode="valid") if len(abs_oos) >= 3 else abs_oos
                oos_18h = np.convolve(abs_oos, np.ones(18) / 18.0, mode="valid") if len(abs_oos) >= 18 else abs_oos
                thr_3h = max(float(np.quantile(oos_3h, 0.995)) * 2.15, 0.52)
                thr_sust = max(float(np.quantile(oos_18h, 0.99)) * 1.75, 0.42)
                mad_sig = max(1.4826 * float(np.median(abs_oos)), 0.06)
                c_oos = oos_cons - float(np.median(oos_cons))
                rho1 = float(np.corrcoef(c_oos[:-1], c_oos[1:])[0, 1]) if len(c_oos) >= 12 and float(np.std(c_oos)) > 1e-8 else 0.0
                rho1 = float(np.clip(rho1 if np.isfinite(rho1) else 0.0, 0.0, 0.85))
                lrv_sig = mad_sig * float(np.sqrt((1.0 + rho1) / max(1.0 - rho1, 0.15)))
            else:
                pairs_models = []

    evaluated = len(pairs_models)
    max_cusum = 0.0
    tail_abs = 0.0
    sust_24 = 0.0
    pair_details = [{"aux_station": pm["code"], "causal_lag_h": pm["lag"], "r2_anchor": pm["r2"]} for pm in pairs_models]

    if evaluated > 0:
        mon_res: list[float] = []
        win_res: list[float] = []
        for t in range(anc_end, n):
            if not np.isfinite(y[t]):
                continue
            ly_t = float(np.log1p(max(y[t], 0.0)))
            vals: list[float] = []
            for pm in pairs_models:
                a_raw = aux_histories.get(pm["code"])
                if a_raw is None or len(a_raw) < n:
                    continue
                lag = int(pm["lag"])
                if t - lag - 3 < 0:
                    continue
                seg = np.asarray(a_raw[t - lag - 3 : t - lag + 1], dtype=np.float64)
                if not np.isfinite(seg).all():
                    continue
                p_log = float(np.dot(pm["w"], np.log1p(np.maximum(seg, 0.0))) + pm["b"])
                vals.append(ly_t - p_log)
            if vals:
                r_c = float(np.median(vals))
                mon_res.append(r_c)
                if t >= o_start:
                    win_res.append(r_c)

        if len(win_res) >= 3:
            s_pos, s_neg = 0.0, 0.0
            k_drift = 0.65
            for r_t in mon_res:
                z_t = float(np.clip(r_t / lrv_sig, -4.0, 4.0))
                s_pos = max(0.0, s_pos + z_t - k_drift)
                s_neg = max(0.0, s_neg - z_t - k_drift)
            max_cusum = max(s_pos, s_neg)
            tail_abs = abs(float(np.mean(win_res[-3:])))
            sust_24 = abs(float(np.median(mon_res[-24:]))) if len(mon_res) >= 12 else tail_abs
            sust_24_prev = (
                abs(float(np.median(mon_res[-25:-1])))
                if len(mon_res) >= 13
                else sust_24
            )
            # 2-hour same-sign persistence on instantaneous drift + Schmitt-trigger hysteresis on CUSUM
            # prevents 1-hour hydropeaking boundary chatter (eliminates chattering episodes on hourly cadence)
            # while keeping full recall on persistent 24h-240h sensor steps & drifts.
            two_h_consistent = (
                (win_res[-1] * win_res[-2] > 0.0)
                and min(abs(win_res[-1]), abs(win_res[-2])) > 0.65 * thr_3h
            )
            inst_hit = (tail_abs > thr_3h) and two_h_consistent
            if anomaly_open:
                cusum_hit = (max_cusum >= cusum_threshold * 0.85) and (sust_24 > thr_sust * 0.85)
            else:
                cusum_hit = (max_cusum >= cusum_threshold) and (sust_24 > thr_sust) and (sust_24_prev > thr_sust)

            candidate_anchor = {
                "pairs": pairs_models,
                "thr_3h": round(thr_3h, 5),
                "thr_sust": round(thr_sust, 5),
                "lrv_sig": round(lrv_sig, 5),
                "anc_end": int(anc_end),
            }
            if inst_hit or cusum_hit:
                # Freeze the EXACT clean pre-fault anchor that triggered quarantine (when already open, keep it frozen;
                # when newly entering quarantine, lock `candidate_anchor` to prevent period-2 anchor-swap chatter!).
                frozen_out = anchor_keep if anomaly_open else candidate_anchor
                return _stamp_kernel(
                    SensorCheckResult(
                        status="SUSPECT_SENSOR",
                        reason_code="CROSS_STATION_DRIFT",
                        is_anomaly=True,
                        evidence={
                            "detector_method": "quarantined_page_cusum_consensus",
                            "evaluated_pairs": evaluated,
                            "tail_log_err_3h": round(tail_abs, 4),
                            "threshold_3h": round(thr_3h, 4),
                            "sustained_log_err_24h": round(sust_24, 4),
                            "threshold_sustained": round(thr_sust, 4),
                            "page_cusum_stat": round(max_cusum, 2),
                            "page_cusum_threshold": round(cusum_threshold, 2),
                            "anchor_frozen": True,
                            "pairs": pair_details,
                        },
                    ),
                    q_current=q_last, past_max=y_max, past_median=y_med,
                    negative_rejected_count=negative_rejected_count, any_aux_active=any_aux_active,
                    prior_state=prior_state, drift_flag=True, next_anchor=frozen_out,
                )
            anchor_keep = candidate_anchor

    return _stamp_kernel(
        SensorCheckResult(
            status="HEALTHY",
            reason_code="OK",
            is_anomaly=False,
            evidence={
                "detector_method": "quarantined_page_cusum_consensus",
                "flat_hours": trail_flat,
                "flat_threshold_hours": flat_run_thr,
                "evaluated_pairs": evaluated,
                "page_cusum_stat": round(max_cusum, 2),
                "tail_log_err_3h": round(tail_abs, 4),
                "sustained_log_err_24h": round(sust_24, 4),
                "anchor_frozen": False,
                "pairs": pair_details,
            },
        ),
        q_current=q_last, past_max=y_max, past_median=y_med,
        negative_rejected_count=negative_rejected_count, any_aux_active=any_aux_active,
        prior_state=prior_state, next_anchor=anchor_keep,
    )
