"""Horizon-decoupled asymmetric Log-CQR-PID conformal interval calibrator (EVAL-3).

Root-cause fixes vs C00 (which collapsed to 31.9% rising-flow coverage, pooled 10 correlated
horizons into 1 state causing 10x bang-bang oscillation, and broke when q90 == q50):
1. Additive asymmetric nonconformity scores in `log1p(y)` space (CQR, Romano et al. 2019):
   - Lower tail score: `s_lo = log1p(q10_raw) - log1p(y)` (target alpha/2 = 0.10)
   - Upper tail score: `s_hi = log1p(y) - log1p(q90_raw)` (target alpha/2 = 0.10)
   Immune to `q90 == q50` zero-width collapse and naturally scale-invariant across 5..1500 m3/s.
2. Strictly decoupled per horizon `h in 1..24` (`HorizonPIDState`): eliminates the 10x horizon-pooling shock.
3. Anticipatory causal regime vector `phi(x_o) = (1, active_rise, precursor_rise_or_rain)`:
   widens the upper tail proactively when upstream stations rise or forecast rain arrives,
   combining Conformal PID (Angelopoulos-Candes-Tibshirani 2023) with group-conditional
   quantile tracking (Gibbs-Cherian-Candes 2025).
4. Strictly replays from RAW `q10`/`q90` (never from already-widened `q10_conformal`/`q90_conformal`),
   eliminating closed-loop replay inversion.
5. Guarantees `0.0 <= q10_cal <= q50 <= q90_cal` by construction without altering `q50`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from amont.kernel_bridge import (
    PidParamsMicro,
    enforce_conformal_bounds,
    from_micro,
    to_micro,
    update_pid_bounds_micro,
)


@dataclass
class HorizonPIDState:
    """Asymmetric additive log-space Conformal PID state for a single horizon `h`.

    `theta_lo` / `theta_hi` hold `(marginal_intercept, active_rise_weight, precursor_weight)`
    in `log1p(y)` units. `integ_surge` tracks the separate leaky integral on the flood-precursor
    group (`phi_1 > 0` or `phi_2 > 0`) so calm-hour coverage never erodes rising-flow protection
    (Gibbs-Cherian-Candes 2025 conditional coverage + Angelopoulos et al. 2023 Conformal PID).
    """

    target_tail_alpha: float = 0.10  # 0.10 lower + 0.10 upper = 0.20 total -> 80% nominal
    eta: float = 0.015               # smooth quantile tracker step size in log1p units (low oscillation on Timestral)
    k_i: float = 0.03                # bounded integral gain (Conformal PID)
    theta_lo: tuple[float, float, float] = (0.0, 0.0, 0.0)
    theta_hi: tuple[float, float, float] = (0.0, 0.08, 0.05)
    integ_lo: float = 0.0
    integ_hi: float = 0.0
    integ_surge: float = 0.0
    n_updates: int = 0
    emp_cov_ewma: float = 0.80


@dataclass
class ConformalState:
    """Per-arm conformal state holding both legacy summary fields and decoupled per-horizon PID states."""

    target_alpha: float = 0.20  # nominal 80% coverage for [q10, q90]
    gamma: float = 0.05         # online learning rate (kept for backward compatibility)
    scale_factor: float = 1.0   # summary multiplicative equivalent (bounded [0.85, 2.8])
    n_updates: int = 0
    empirical_cov_ewma: float = 0.80
    horizons: dict[int, HorizonPIDState] = field(default_factory=dict)


def compute_regime_features(
    recent_flows: np.ndarray | None = None,
    aux_flows: list[np.ndarray] | None = None,
    future_precip_mm: np.ndarray | None = None,
    q50_pred: float | None = None,
) -> tuple[float, float, float]:
    """Build strictly causal regime vector `phi = (1.0, active_rise, precursor)` known at origin `o`.

    - `active_rise` in [0, 1]: target station rose over trailing 3h/6h OR the forecaster's own median
      predicts a positive surge relative to the last observed flow (`q50_pred > y_last`).
    - `precursor`   in [0, 1]: any upstream/auxiliary station rose over trailing 6h OR forecast
      cumulative rain over the next 12 hours exceeds 3 mm.
    """
    active_rise = 0.0
    if recent_flows is not None:
        fin = np.asarray(recent_flows, dtype=np.float64)
        fin = fin[np.isfinite(fin)]
        if len(fin) >= 4:
            d3 = math.log1p(max(0.0, float(fin[-1]))) - math.log1p(max(0.0, float(fin[-4])))
            if d3 >= 0.025:
                active_rise = max(active_rise, min(1.0, (d3 - 0.01) / 0.14))
        if len(fin) >= 7:
            d6 = math.log1p(max(0.0, float(fin[-1]))) - math.log1p(max(0.0, float(fin[-7])))
            if d6 >= 0.04:
                active_rise = max(active_rise, min(1.0, (d6 - 0.02) / 0.18))
        if q50_pred is not None and len(fin) >= 1:
            d_pred = math.log1p(max(0.0, float(q50_pred))) - math.log1p(max(0.0, float(fin[-1])))
            if d_pred >= 0.03:
                active_rise = max(active_rise, min(1.0, (d_pred - 0.015) / 0.16))

    precursor = 0.0
    if aux_flows:
        for arr in aux_flows:
            af = np.asarray(arr, dtype=np.float64)
            af = af[np.isfinite(af)]
            if len(af) >= 7:
                d_aux = math.log1p(max(0.0, float(af[-1]))) - math.log1p(max(0.0, float(af[-7])))
                if d_aux >= 0.03:
                    precursor = max(precursor, min(1.0, (d_aux - 0.015) / 0.18))
    if future_precip_mm is not None:
        pf = np.asarray(future_precip_mm, dtype=np.float64)
        pf = pf[np.isfinite(pf)]
        if len(pf) > 0:
            rain_sum = float(np.sum(np.maximum(pf, 0.0)))
            if rain_sum >= 3.0:
                precursor = max(precursor, min(1.0, (rain_sum - 1.5) / 12.0))

    return (1.0, round(active_rise, 4), round(precursor, 4))


def _pid_margin(
    theta: tuple[float, float, float],
    integ: float,
    k_i: float,
    phi: tuple[float, float, float],
    *,
    is_upper: bool = False,
    integ_surge: float = 0.0,
) -> float:
    base = theta[0] * phi[0] + k_i * math.tanh(integ)
    # Protective safety-first conformal envelope: never shrink below Timestral's native [q10, q90]
    # during dry/calm stretches (prevents falling-limb and sudden-surge coverage collapse).
    if not is_upper:
        return float(np.clip(base, 0.0, 1.40))
    surge_act = max(phi[1], phi[2])
    if surge_act <= 0.0:
        return float(np.clip(base, 0.0, 1.40))
    surge_add = theta[1] * phi[1] + theta[2] * phi[2] + (k_i * 1.5) * max(0.0, math.tanh(integ_surge)) * surge_act
    margin = max(0.0, base) + surge_add
    return float(np.clip(margin, 0.0, 1.40))


def apply_log_cqr_pid(
    q10: float,
    q50: float,
    q90: float,
    h_state: HorizonPIDState,
    phi: tuple[float, float, float] = (1.0, 0.0, 0.0),
    *,
    nonnegative: bool = True,
) -> tuple[float, float, float]:
    """Apply asymmetric additive log-CQR-PID margins, guaranteeing `0 <= q10_cal <= q50 <= q90_cal`.

    Raises `ValueError` loudly on any non-finite input (`NaN`/`Inf`, P2-5).
    """
    fq10, fq50, fq90 = float(q10), float(q50), float(q90)
    if not (math.isfinite(fq10) and math.isfinite(fq50) and math.isfinite(fq90)):
        raise ValueError(f"Non-finite forecast quantiles rejected: q10={q10!r}, q50={q50!r}, q90={q90!r}")

    q50_c = max(0.0, fq50) if nonnegative else fq50
    q10_r = min(max(0.0, fq10), q50_c) if nonnegative else min(fq10, q50_c)
    q90_r = max(fq90, q50_c)

    m_lo = _pid_margin(h_state.theta_lo, h_state.integ_lo, h_state.k_i, phi, is_upper=False)
    m_hi = _pid_margin(
        h_state.theta_hi, h_state.integ_hi, h_state.k_i, phi, is_upper=True, integ_surge=h_state.integ_surge
    )

    log_q10 = math.log1p(max(0.0, q10_r))
    log_q50 = math.log1p(max(0.0, q50_c))
    log_q90 = math.log1p(max(0.0, q90_r))

    cal_log_lo = min(log_q50, max(0.0, log_q10 - m_lo))
    cal_log_hi = max(log_q50, log_q90 + m_hi)

    q10_cal = max(0.0, math.expm1(cal_log_lo)) if nonnegative else math.expm1(cal_log_lo)
    q90_cal = max(q50_c, math.expm1(cal_log_hi))
    q10_cal = min(q10_cal, q50_c)
    if nonnegative:
        # Lean-verified fixed-point K1a kernel + exact float ordering guard (zero sub-milli inversion, P2-6)
        k_lo, _k_mid, k_hi = enforce_conformal_bounds(q10_cal, q50_c, q90_cal)
        q10_cal = max(0.0, min(k_lo, q50_c))
        q90_cal = max(k_hi, q50_c)

    raw_w = max(q90_r - q10_r, 1e-6)
    eff_mult = round(float(np.clip((q90_cal - q10_cal) / raw_w, 0.5, 5.0)), 3)
    return float(q10_cal), float(q90_cal), eff_mult


def update_horizon_pid_state(
    h_state: HorizonPIDState,
    *,
    y_true: float,
    q10_raw: float,
    q50_raw: float,
    q90_raw: float,
    phi: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> HorizonPIDState:
    """Strictly causal post-realization Log-CQR-PID update from RAW quantiles (eliminates replay inversion)."""
    q10_cal, q90_cal, _ = apply_log_cqr_pid(q10_raw, q50_raw, q90_raw, h_state, phi=phi)
    y_val = max(0.0, float(y_true))
    miss_lo = 1.0 if y_val < q10_cal else 0.0
    miss_hi = 1.0 if y_val > q90_cal else 0.0
    covered = 1.0 if (miss_lo == 0.0 and miss_hi == 0.0) else 0.0

    err_lo = miss_lo - h_state.target_tail_alpha
    err_hi = miss_hi - h_state.target_tail_alpha
    overshoot_hi = max(0.0, min(0.60, math.log1p(y_val) - math.log1p(max(0.0, q90_cal)))) if miss_hi > 0.0 else 0.0
    surge_err = err_hi + 2.0 * overshoot_hi

    # Lean-verified K1b/K1c micro-unit fixed-point PID parameter bounds kernel (guarantees theta_hi[1..2] >= 0,
    # bounded integral windup, calm-hour surge-integral preservation, and zero floor-division bias, P2-4).
    k_st = PidParamsMicro(
        theta_lo_0=to_micro(h_state.theta_lo[0]),
        theta_hi_0=to_micro(h_state.theta_hi[0]),
        theta_hi_1=to_micro(h_state.theta_hi[1]),
        theta_hi_2=to_micro(h_state.theta_hi[2]),
        integ_lo=to_micro(h_state.integ_lo),
        integ_hi=to_micro(h_state.integ_hi),
        integ_surge=to_micro(h_state.integ_surge),
    )
    k_nxt = update_pid_bounds_micro(
        k_st,
        err_lo_micro=to_micro(err_lo),
        err_hi_micro=to_micro(err_hi),
        surge_err_micro=to_micro(surge_err),
        phi1_micro=to_micro(phi[1]),
        phi2_micro=to_micro(phi[2]),
        eta_micro=to_micro(h_state.eta),
        surge_lr_micro=to_micro(h_state.eta * 2.5),
    )
    new_t_lo = (round(from_micro(k_nxt.theta_lo_0), 6), 0.0, 0.0)
    new_t_hi = (
        round(from_micro(k_nxt.theta_hi_0), 6),
        round(from_micro(k_nxt.theta_hi_1), 6),
        round(from_micro(k_nxt.theta_hi_2), 6),
    )
    new_i_lo = round(from_micro(k_nxt.integ_lo), 6)
    new_i_hi = round(from_micro(k_nxt.integ_hi), 6)
    new_i_surge = round(from_micro(k_nxt.integ_surge), 6)
    ewma = round(0.92 * h_state.emp_cov_ewma + 0.08 * covered, 4)
    return HorizonPIDState(
        target_tail_alpha=h_state.target_tail_alpha,
        eta=h_state.eta,
        k_i=h_state.k_i,
        theta_lo=new_t_lo,
        theta_hi=new_t_hi,
        integ_lo=new_i_lo,
        integ_hi=new_i_hi,
        integ_surge=new_i_surge,
        n_updates=h_state.n_updates + 1,
        emp_cov_ewma=ewma,
    )


def winkler_interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.20) -> float:
    """Proper scoring rule for prediction intervals (lower is better; penalizes both width and misses)."""
    y_a = np.asarray(y, dtype=np.float64)
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    return float(np.mean((hi_a - lo_a) + (2.0 / alpha) * np.maximum(0.0, lo_a - y_a) + (2.0 / alpha) * np.maximum(0.0, y_a - hi_a)))


def calibrate_interval(
    q10: float,
    q50: float,
    q90: float,
    recent_flows: np.ndarray | None = None,
    state: ConformalState | None = None,
    nonnegative: bool = True,
    *,
    horizon_h: int | None = None,
    aux_flows: list[np.ndarray] | None = None,
    future_precip_mm: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return `(q10_cal, q90_cal, effective_multiplier)` without moving `q50`.

    When `horizon_h` is provided and the state carries per-horizon Log-CQR-PID parameters,
    applies the decoupled asymmetric log-space PID controller; otherwise applies the
    bounded causal surge-aware multiplier (preserving backward compatibility).
    """
    fq10, fq50, fq90 = float(q10), float(q50), float(q90)
    if not (math.isfinite(fq10) and math.isfinite(fq50) and math.isfinite(fq90)):
        raise ValueError(f"Non-finite forecast quantiles rejected: q10={q10!r}, q50={q50!r}, q90={q90!r}")
    st = state or ConformalState()
    if horizon_h is not None and horizon_h in st.horizons:
        phi = compute_regime_features(recent_flows, aux_flows=aux_flows, future_precip_mm=future_precip_mm, q50_pred=q50)
        return apply_log_cqr_pid(q10, q50, q90, st.horizons[horizon_h], phi=phi, nonnegative=nonnegative)

    surge_mult = 1.0
    if recent_flows is not None:
        fin = recent_flows[np.isfinite(recent_flows)]
        if len(fin) >= 12:
            recent_swing = float(np.max(fin[-6:]) - np.min(fin[-6:]))
            base_std = float(np.std(fin))
            if base_std > 1e-6:
                z_slope = recent_swing / (base_std + 1e-6)
                if z_slope > 1.2:
                    surge_mult = min(1.55, 1.0 + 0.22 * (z_slope - 1.2))

    eff = float(np.clip(st.scale_factor * surge_mult, 0.85, 2.8))
    lo_half = max(0.0, q50 - q10)
    hi_half = max(0.0, q90 - q50)
    q10_cal = q50 - lo_half * eff
    q90_cal = q50 + hi_half * eff
    if nonnegative:
        q10_cal = max(0.0, q10_cal)
    return float(q10_cal), float(q90_cal), round(eff, 3)


def update_conformal_state(state: ConformalState, y_true: float, q10_cal: float, q90_cal: float) -> ConformalState:
    """Strictly causal post-realization scalar ACI update (retained for unit-level summary compatibility)."""
    covered = 1.0 if (q10_cal <= y_true <= q90_cal) else 0.0
    err = 1.0 - covered
    step = state.gamma * (err - state.target_alpha)
    new_scale = float(np.clip(state.scale_factor * np.exp(step), 0.85, 2.8))
    ewma = 0.92 * state.empirical_cov_ewma + 0.08 * covered
    return ConformalState(
        target_alpha=state.target_alpha,
        gamma=state.gamma,
        scale_factor=round(new_scale, 4),
        n_updates=state.n_updates + 1,
        empirical_cov_ewma=round(ewma, 4),
        horizons=dict(state.horizons),
    )
