"""Online horizon-decoupled Log-CQR-PID conformal replay from realized prospective seals.

Root-cause guarantees:
1. Replays strictly from RAW `f.q10`, `f.q50`, `f.q90` (NEVER from already-widened `q10_conformal` / `q90_conformal`),
   eliminating the closed-loop replay inversion defect.
2. Maintains an independent `HorizonPIDState` per `(arm, horizon_h)` so correlated horizons (`h=1..12`)
   sharing the same observation timestamp `o.value` do NOT multiply step size by 10x.
3. Uses the EXACT SAME `compute_regime_features` function from `conformal.py` for both replay and serving
   (eliminating the replay/serving regime mismatch flagged in P1-3).
4. Excludes `SUSPECT_SENSOR` / `UNIT_ERROR` seals from conformal calibration updates.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np

from amont.conformal import (
    ConformalState,
    HorizonPIDState,
    compute_regime_features,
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
  AND COALESCE(f.sensor_status, 'HEALTHY') = 'HEALTHY'
  AND o.value IS NOT NULL AND f.target_time >= ?
ORDER BY f.target_time ASC, f.horizon_h ASC, f.arm ASC"""

_OBS_HISTORY_SQL = """SELECT code_station, role, ts, value FROM observations_hourly
WHERE dam_id = ? AND grandeur = 'Q' AND value IS NOT NULL AND ts >= ?
ORDER BY ts ASC"""

_METEO_FORECAST_SQL = """SELECT ts, precipitation FROM meteo_hourly
WHERE dam_id = ? AND is_forecast = 1 AND precipitation IS NOT NULL AND ts >= ?
ORDER BY ts ASC"""


def _causal_phi_at(
    target_map: dict[str, float],
    aux_maps: dict[str, dict[str, float]],
    fc_precip_map: dict[str, float],
    issued_at: str,
    q50_pred: float,
) -> tuple[float, float, float]:
    """Reconstruct strictly causal regime vector via the exact production `compute_regime_features`."""
    try:
        t0 = dt.datetime.fromisoformat(issued_at.replace("Z", "+00:00"))
    except Exception:  # noqa: BLE001
        return (1.0, 0.0, 0.0)

    def _window(mp: dict[str, float], hours_back: int = 7) -> np.ndarray:
        vals = []
        for k in range(hours_back - 1, -1, -1):
            ts_k = (t0 - dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M:%SZ")
            vals.append(mp.get(ts_k, np.nan))
        return np.array(vals, dtype=np.float64)

    recent_t = _window(target_map, 7)
    aux_list = [_window(am, 7) for am in aux_maps.values()]
    fut_rain = np.array(
        [
            fc_precip_map.get((t0 + dt.timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M:%SZ"), np.nan)
            for k in range(1, 13)
        ],
        dtype=np.float64,
    )
    return compute_regime_features(
        recent_flows=recent_t,
        aux_flows=aux_list if aux_list else None,
        future_precip_mm=fut_rain if np.isfinite(fut_rain).any() else None,
        q50_pred=q50_pred,
    )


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
        meteo_rows = conn.execute(_METEO_FORECAST_SQL, (dam_id, obs_cutoff)).fetchall()

    target_map: dict[str, float] = {}
    aux_maps: dict[str, dict[str, float]] = {}
    for r in obs_rows:
        ts_s = str(r["ts"])
        val = float(r["value"])
        if str(r["role"]) == "target":
            target_map[ts_s] = val
        else:
            aux_maps.setdefault(str(r["code_station"]), {})[ts_s] = val
    fc_precip_map = {str(r["ts"]): float(r["precipitation"]) for r in meteo_rows}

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
        phi = _causal_phi_at(target_map, aux_maps, fc_precip_map, str(r["issued_at"]), q50_r)

        h_st = st.horizons.get(h, HorizonPIDState())
        new_h_st = update_horizon_pid_state(h_st, y_true=y_val, q10_raw=q10_r, q50_raw=q50_r, q90_raw=q90_r, phi=phi)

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
