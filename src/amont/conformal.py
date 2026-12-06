"""Adaptive online conformal interval calibrator (ACI / surge-aware widening).

Addresses the empirical P2 finding: Timestral's raw [q10, q90] band achieves ~82.7%
overall coverage across 10 dams, but drops to 61-67% during top-15% active flood rises.

Uses strictly causal past realized miscoverage (`alpha_t` update, Gibbs & Candès 2021)
plus a smooth volatility multiplier proportional to recent flow slope so intervals widen
automatically when a flood starts rising, without altering the median `q50`.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class ConformalState:
    target_alpha: float = 0.20  # nominal 80% coverage for [q10, q90]
    gamma: float = 0.05         # online learning rate
    scale_factor: float = 1.0   # multiplicative half-width factor (bounded [0.85, 2.8])
    n_updates: int = 0
    empirical_cov_ewma: float = 0.80


def calibrate_interval(
    q10: float,
    q50: float,
    q90: float,
    recent_flows: np.ndarray | None = None,
    state: ConformalState | None = None,
    nonnegative: bool = True,
) -> tuple[float, float, float]:
    """Return `(q10_cal, q90_cal, effective_multiplier)` without moving `q50`."""
    st = state or ConformalState()
    surge_mult = 1.0
    if recent_flows is not None:
        fin = recent_flows[np.isfinite(recent_flows)]
        if len(fin) >= 12:
            # Compare last 6h swing to trailing baseline swing (strictly causal)
            recent_swing = float(np.max(fin[-6:]) - np.min(fin[-6:]))
            base_std = float(np.std(fin))
            if base_std > 1e-6:
                z_slope = recent_swing / (base_std + 1e-6)
                if z_slope > 1.2:
                    # Smooth bounded widening up to +55% during steep hydrograph surges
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
    """Strictly causal post-realization update once `y_true` is observed."""
    covered = 1.0 if (q10_cal <= y_true <= q90_cal) else 0.0
    err = 1.0 - covered
    # Multiplicative ACI update: widen when miscovering, gently tighten when overcovering
    step = state.gamma * (err - state.target_alpha)
    new_scale = float(np.clip(state.scale_factor * np.exp(step), 0.85, 2.8))
    ewma = 0.92 * state.empirical_cov_ewma + 0.08 * covered
    return ConformalState(
        target_alpha=state.target_alpha,
        gamma=state.gamma,
        scale_factor=round(new_scale, 4),
        n_updates=state.n_updates + 1,
        empirical_cov_ewma=round(ewma, 4),
    )
