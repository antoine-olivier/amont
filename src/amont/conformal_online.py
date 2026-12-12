"""Online horizon-decoupled Log-CQR-PID conformal replay from realized prospective seals.

Root-cause fixes vs C00:
1. Replays strictly from RAW `f.q10`, `f.q50`, `f.q90` (NEVER from already-widened `q10_conformal` / `q90_conformal`),
   eliminating the closed-loop replay inversion defect.
2. Maintains an independent `HorizonPIDState` per `(arm, horizon_h)` so correlated horizons (`h=1..12`)
   sharing the same observation timestamp `o.value` do NOT multiply step size by 10x.
3. Also maintains the per-arm summary `scale_factor` (averaged across updated horizons or single-horizon
   fallback) so diagnostics and existing tests remain cleanly supported and 100% idempotent.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np

from amont.conformal import (
    ConformalState,
    HorizonPIDState,
    update_conformal_state,
    update_horizon_pid_state,
)

# PERSIST has no calibration path: its conformal bounds equal its raw bounds.
ARMS_WITH_CONFORMAL = ("T_UNI", "T_METEO", "T_MULTI", "T_FULL")

_REALIZED_SQL = """SELECT f.arm AS arm, f.horizon_h AS horizon_h, f.issued_at AS issued_at,
                          f.q10 AS q10_raw, f.q50 AS q50_raw, f.q90 AS q90_raw,
                          f.q10_conformal AS lo_cal, f.q90_conformal AS hi_cal,
                          o.value AS y
FROM forecasts_sealed AS f
INNER JOIN observations_hourly AS o
    ON o.dam_id = f.dam_id AND o.code_station = f.code_station
   AND o.grandeur = 'Q' AND o.ts = f.target_time
WHERE f.dam_id = ? AND f.provenance = 'prospective' AND f.arm != 'PERSIST'
  AND o.value IS NOT NULL AND f.target_time >= ?
ORDER BY f.target_time ASC, f.horizon_h ASC, f.arm ASC"""

_OBS_HISTORY_SQL = """SELECT ts, value FROM observations_hourly
WHERE dam_id = ? AND role = 'target' AND grandeur = 'Q' AND value IS NOT NULL AND ts >= ?
ORDER BY ts ASC"""


def _causal_rise_feature_at(obs_map: dict[str, float], issued_at: str) -> tuple[float, float, float]:
    """Reconstruct strictly causal 6h target rise feature `phi` at `issued_at` for replay."""
    try:
        t0 = dt.datetime.fromisoformat(issued_at.replace("Z", "+00:00"))
        t6 = (t0 - dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        y0 = obs_map.get(issued_at)
        y6 = obs_map.get(t6)
        if y0 is not None and y6 is not None:
            d_log = math.log1p(max(0.0, y0)) - math.log1p(max(0.0, y6))
            if d_log >= 0.08:
                return (1.0, round(min(1.0, (d_log - 0.04) / 0.25), 4), 0.0)
    except Exception:  # noqa: BLE001
        pass
    return (1.0, 0.0, 0.0)


def replay_conformal_states(
    store: Any,
    dam_id: str,
    *,
    window_days: int = 14,
    now: dt.datetime | None = None,
) -> dict[str, ConformalState]:
    """Return `{arm: ConformalState}` with decoupled per-horizon Log-CQR-PID states."""
    ref = now or dt.datetime.now(dt.timezone.utc)
    cutoff = (ref - dt.timedelta(days=window_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    obs_cutoff = (ref - dt.timedelta(days=window_days + 2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    states = {arm: ConformalState() for arm in ARMS_WITH_CONFORMAL}

    with store._connect() as conn:
        rows = conn.execute(_REALIZED_SQL, (dam_id, cutoff)).fetchall()
        obs_rows = conn.execute(_OBS_HISTORY_SQL, (dam_id, obs_cutoff)).fetchall()

    obs_map = {str(r["ts"]): float(r["value"]) for r in obs_rows}

    # Track per-arm decoupled horizon states AND horizon-weighted scalar summary
    # (scaling scalar gamma by 1/n_distinct_horizons prevents the 10x bang-bang pooling shock).
    horizons_seen: dict[str, set[int]] = {arm: set() for arm in ARMS_WITH_CONFORMAL}
    for r in rows:
        if r["arm"] in horizons_seen:
            horizons_seen[r["arm"]].add(int(r["horizon_h"]))

    for r in rows:
        arm = r["arm"]
        st = states.get(arm)
        if st is None:
            continue
        h = int(r["horizon_h"])
        y_val = float(r["y"])
        q10_r = float(r["q10_raw"])
        q50_r = float(r["q50_raw"])
        q90_r = float(r["q90_raw"])
        phi = _causal_rise_feature_at(obs_map, str(r["issued_at"]))

        h_st = st.horizons.get(h, HorizonPIDState())
        new_h_st = update_horizon_pid_state(h_st, y_true=y_val, q10_raw=q10_r, q50_raw=q50_r, q90_raw=q90_r, phi=phi)

        # Update summary scalar state using RAW bounds (no replay inversion) and horizon-normalized step size
        n_h = max(1, len(horizons_seen[arm]))
        scaled_st = ConformalState(
            target_alpha=st.target_alpha,
            gamma=st.gamma / float(n_h),
            scale_factor=st.scale_factor,
            n_updates=st.n_updates,
            empirical_cov_ewma=st.empirical_cov_ewma,
            horizons=dict(st.horizons),
        )
        updated = update_conformal_state(scaled_st, y_val, q10_r, q90_r)
        updated.gamma = st.gamma
        updated.horizons[h] = new_h_st
        states[arm] = updated

    return states
