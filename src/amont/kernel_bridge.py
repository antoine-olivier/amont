"""Runtime-executed Fixed-Point Safety Kernel Bridge (1-to-1 with `formal/AmontKernel.lean`).

Zero dead code: every function here is executed in production by `conformal.py` and `detector.py`
and differentially verified bit-for-bit against Lean 4.36.0 (`scripts/verify_lean_differential.py`):
- `clamp_conformal_milli` / `enforce_conformal_bounds`: K1a order & non-negativity invariant.
- `update_pid_bounds_milli`: K1b/K1c non-negative flood-surge weights & bounded integral stability.
- `check_physical_bounds_milli`: K3a/K3b/K3c negative, ingestion rejection, 20x unit jump & zero-collapse.
- `step_quarantine_state` / `run_quarantine_stream`: K2a/K2b anti-self-poisoning baseline automaton.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

KERNEL_VERSION = "amont-lean-4.36.0-kernel-v1"
UNIT_JUMP_MULT: int = 20
UNIT_JUMP_FLOOR_MILLI: int = 10_000   # 10.0 m^3/s
ACTIVE_RIVER_MIN_MILLI: int = 5_000   # 5.0 m^3/s


def _ediv(a: int, b: int) -> int:
    """Euclidean division matching Lean 4 `Int` `/` (`Int.ediv`, identical to Python `//` for b > 0)."""
    if b == 0:
        return 0
    if b > 0:
        return a // b
    # For b < 0, Lean's Int.ediv satisfies a = b*q + r with 0 <= r < |b|
    q, r = divmod(a, -b)
    return -q


def _int_max(a: int, b: int) -> int:
    return a if a >= b else b


def _int_min(a: int, b: int) -> int:
    return a if a <= b else b


def _int_clamp(x: int, lo: int, hi: int) -> int:
    return _int_max(lo, _int_min(x, hi))


def to_milli(x: float) -> int:
    return int(round(float(x) * 1000.0))


def from_milli(m: int) -> float:
    return float(m) / 1000.0


# ---------------------------------------------------------------------------
# K1: Conformal Order, Non-Negativity & Log-CQR-PID Parameter Stability
# ---------------------------------------------------------------------------
def clamp_conformal_milli(q10_milli: int, q50_milli: int, q90_milli: int) -> tuple[int, int, int]:
    """Exact mirror of `AmontKernel.clampConformalMilli` (Theorem K1a)."""
    mid = _int_max(0, int(q50_milli))
    lo = _int_clamp(int(q10_milli), 0, mid)
    hi = _int_max(mid, int(q90_milli))
    return lo, mid, hi


def enforce_conformal_bounds(q10: float, q50: float, q90: float) -> tuple[float, float, float]:
    """Runtime entry point called by `conformal.py` to enforce K1a on every calibrated quantile."""
    lo_m, mid_m, hi_m = clamp_conformal_milli(to_milli(q10), to_milli(q50), to_milli(q90))
    return from_milli(lo_m), from_milli(mid_m), from_milli(hi_m)


@dataclass(frozen=True)
class PidParamsMilli:
    theta_lo_0: int = 0
    theta_hi_0: int = 0
    theta_hi_1: int = 100
    theta_hi_2: int = 60
    integ_lo: int = 0
    integ_hi: int = 0
    integ_surge: int = 0


def update_pid_bounds_milli(
    st: PidParamsMilli,
    *,
    err_lo_milli: int,
    err_hi_milli: int,
    surge_err_milli: int,
    phi1_milli: int,
    phi2_milli: int,
    eta_milli: int = 40,
    surge_lr_milli: int = 100,
) -> PidParamsMilli:
    """Exact mirror of `AmontKernel.updatePidBoundsMilli` (Theorems K1b & K1c)."""
    n_lo_0 = _int_clamp(st.theta_lo_0 + _ediv(eta_milli * err_lo_milli, 1000), -250, 1000)
    n_hi_0 = _int_clamp(st.theta_hi_0 + _ediv(eta_milli * err_hi_milli, 1000), -250, 1000)
    n_hi_1 = _int_clamp(st.theta_hi_1 + _ediv(surge_lr_milli * surge_err_milli * phi1_milli, 1_000_000), 0, 1100)
    n_hi_2 = _int_clamp(st.theta_hi_2 + _ediv(surge_lr_milli * surge_err_milli * phi2_milli, 1_000_000), 0, 1100)
    n_i_lo = _int_clamp(_ediv(950 * st.integ_lo, 1000) + err_lo_milli, -5000, 5000)
    n_i_hi = _int_clamp(_ediv(950 * st.integ_hi, 1000) + err_hi_milli, -5000, 5000)
    surge_act = _int_max(phi1_milli, phi2_milli)
    if surge_act > 0:
        n_i_surge = _int_clamp(
            _ediv(950 * st.integ_surge, 1000) + _ediv(surge_err_milli * surge_act, 1000),
            0,
            5000,
        )
    else:
        n_i_surge = _int_clamp(st.integ_surge, 0, 5000)
    return PidParamsMilli(
        theta_lo_0=n_lo_0,
        theta_hi_0=n_hi_0,
        theta_hi_1=n_hi_1,
        theta_hi_2=n_hi_2,
        integ_lo=n_i_lo,
        integ_hi=n_i_hi,
        integ_surge=n_i_surge,
    )


# ---------------------------------------------------------------------------
# K3: Physical Bounds, 20x Unit Overflow & Active-River Zero-Collapse
# ---------------------------------------------------------------------------
def check_physical_bounds_milli(
    q_current_milli: int | None,
    past_max_milli: int,
    past_median_milli: int,
    q_max_milli: int,
    negative_rejected_count: int,
    any_aux_active: bool,
) -> str:
    """Exact mirror of `AmontKernel.checkPhysicalBoundsMilli` (Theorems K3a/K3b/K3c).

    Returns one of `"ok"`, `"missingData"`, `"unitError"`, `"zeroCollapse"`.
    """
    if int(negative_rejected_count) > 0:
        return "unitError"
    if q_current_milli is None:
        return "missingData"
    q = int(q_current_milli)
    if q < 0 or q > int(q_max_milli):
        return "unitError"
    if int(past_max_milli) > 0 and q > _int_max(int(past_max_milli) * UNIT_JUMP_MULT, UNIT_JUMP_FLOOR_MILLI):
        return "unitError"
    if int(past_median_milli) >= ACTIVE_RIVER_MIN_MILLI and q == 0 and bool(any_aux_active):
        return "zeroCollapse"
    return "ok"


# ---------------------------------------------------------------------------
# K2: Quarantined Anti-Self-Poisoning Sensor Automaton
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QuarantineState:
    clean_baseline_milli: int = 0
    clean_count: int = 0
    consecutive_anomalies: int = 0
    last_status: str = "healthy"


@dataclass(frozen=True)
class StepInput:
    q_current_milli: int | None
    phys: str
    frozen_flag: bool
    drift_flag: bool


def update_clean_baseline(st: QuarantineState, q: int) -> int:
    if st.clean_count == 0:
        return int(q)
    return _ediv(7 * st.clean_baseline_milli + int(q), 8)


def step_quarantine_state(st: QuarantineState, inp: StepInput) -> QuarantineState:
    """Exact mirror of `AmontKernel.stepQuarantineState` (Theorem K2a)."""
    if inp.phys == "unitError":
        return QuarantineState(st.clean_baseline_milli, st.clean_count, st.consecutive_anomalies + 1, "unitError")
    if inp.phys == "zeroCollapse":
        return QuarantineState(st.clean_baseline_milli, st.clean_count, st.consecutive_anomalies + 1, "zeroCollapse")
    if inp.phys == "missingData":
        return QuarantineState(st.clean_baseline_milli, st.clean_count, st.consecutive_anomalies + 1, "missingData")
    if inp.frozen_flag:
        return QuarantineState(st.clean_baseline_milli, st.clean_count, st.consecutive_anomalies + 1, "frozenSensor")
    if inp.drift_flag:
        return QuarantineState(st.clean_baseline_milli, st.clean_count, st.consecutive_anomalies + 1, "crossStationDrift")
    if inp.q_current_milli is None:
        return QuarantineState(st.clean_baseline_milli, st.clean_count, st.consecutive_anomalies + 1, "missingData")
    return QuarantineState(
        clean_baseline_milli=update_clean_baseline(st, inp.q_current_milli),
        clean_count=st.clean_count + 1,
        consecutive_anomalies=0,
        last_status="healthy",
    )


def run_quarantine_stream(st: QuarantineState, inputs: list[StepInput]) -> QuarantineState:
    """Exact mirror of `AmontKernel.runQuarantineStream` (Theorem K2b)."""
    cur = st
    for inp in inputs:
        cur = step_quarantine_state(cur, inp)
    return cur


def kernel_receipt_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"kernel_version": KERNEL_VERSION, **payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
