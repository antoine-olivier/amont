"""Online conformal widening, wired from realized prospective seals.

`update_conformal_state` (conformal.py) was only exercised by a unit test. The live worker now
rebuilds one `ConformalState` per `(dam, arm)` before each forecast by replaying, in time order,
the prospective seals of the last `window_days` whose target hour already has an observation.

Why a replay and not a stored state:
- Cloud Run Job disks are empty at each start, so a persisted state would be lost or double counted.
- A replay over the same seals and observations always returns the same state (idempotent), and a
  second call without new observations changes nothing.

Limits (no coverage claim is made from this module):
- The stored `q10_conformal` / `q90_conformal` of old seals were computed with the state of that
  time, so the replay approximates the live trajectory of the feedback loop, it does not reproduce it.
- A seal whose observation never arrived is skipped for good.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

from amont.conformal import ConformalState, update_conformal_state

# PERSIST has no calibration path: its conformal bounds equal its raw bounds.
ARMS_WITH_CONFORMAL = ("T_UNI", "T_METEO", "T_MULTI", "T_FULL")

_REALIZED_SQL = """SELECT f.arm AS arm, f.q10_conformal AS lo, f.q90_conformal AS hi, o.value AS y
FROM forecasts_sealed AS f
INNER JOIN observations_hourly AS o
    ON o.dam_id = f.dam_id AND o.code_station = f.code_station
   AND o.grandeur = 'Q' AND o.ts = f.target_time
WHERE f.dam_id = ? AND f.provenance = 'prospective' AND f.arm != 'PERSIST'
  AND o.value IS NOT NULL AND f.target_time >= ?
ORDER BY f.target_time ASC, f.horizon_h ASC, f.arm ASC"""


def replay_conformal_states(
    store: Any,
    dam_id: str,
    *,
    window_days: int = 14,
    now: dt.datetime | None = None,
) -> dict[str, ConformalState]:
    """Return `{arm: ConformalState}` after replaying realized prospective seals of `dam_id`."""
    ref = now or dt.datetime.now(dt.timezone.utc)
    cutoff = (ref - dt.timedelta(days=window_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    states = {arm: ConformalState() for arm in ARMS_WITH_CONFORMAL}
    with store._connect() as conn:
        rows = conn.execute(_REALIZED_SQL, (dam_id, cutoff)).fetchall()
    for r in rows:
        st = states.get(r["arm"])
        if st is None:
            continue
        states[r["arm"]] = update_conformal_state(st, float(r["y"]), float(r["lo"]), float(r["hi"]))
    return states
