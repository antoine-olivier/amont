"""Runtime-executed Fixed-Point Safety Kernel Bridge (1-to-1 with `formal/AmontKernel.lean`).

Zero dead code: every function here is executed in production by `conformal.py` and `detector.py`
and differentially verified bit-for-bit against Lean 4.36.0 (`scripts/verify_lean_differential.py`):
- `clamp_conformal_milli` / `enforce_conformal_bounds`: K1a order & non-negativity invariant.
- `update_pid_bounds_micro`: K1b/K1c micro-unit (`10^-6`) symmetric-truncation flood-surge bounds
  (zero floor-division bias on negative steps, P2-4).
- `check_physical_bounds_milli`: K3a/K3b/K3c negative, ingestion rejection, 20x unit jump & zero-collapse.
- `step_quarantine_state` / `run_quarantine_stream`: K2a/K2b anti-self-poisoning baseline automaton
  with strict `PhysicalVerdict` Enum validation (rejects unknown strings with `ValueError`, P2-7).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

KERNEL_VERSION = "amont-lean-4.36.0-kernel-v2"
UNIT_JUMP_MULT: int = 20
UNIT_JUMP_FLOOR_MILLI: int = 10_000   # 10.0 m^3/s
ACTIVE_RIVER_MIN_MILLI: int = 5_000   # 5.0 m^3/s


class PhysicalVerdict(str, Enum):
    OK = "ok"
    MISSING_DATA = "missingData"
    UNIT_ERROR = "unitError"
    ZERO_COLLAPSE = "zeroCollapse"


VALID_PHYSICAL_VERDICTS = frozenset(v.value for v in PhysicalVerdict)


def _ediv(a: int, b: int) -> int:
    """Euclidean division matching Lean 4 `Int` `/` (`Int.ediv`, identical to Python `//` for b > 0)."""
    if b == 0:
        return 0
    if b > 0:
        return a // b
    q, _r = divmod(a, -b)
    return -q


def _div_zero(a: int, b: int) -> int:
    """Exact mirror of `AmontKernel.divZero`: symmetric integer truncation toward zero."""
    if a >= 0:
        return _ediv(a, b)
    return -_ediv(-a, b)


def _int_max(a: int, b: int) -> int:
    return a if a >= b else b


def _int_min(a: int, b: int) -> int:
    return a if a <= b else b


def _int_clamp(x: int, lo: int, hi: int) -> int:
    return _int_max(lo, _int_min(x, hi))


def to_milli(x: float) -> int:
    fx = float(x)
    if not math.isfinite(fx):
        raise ValueError(f"Non-finite value for to_milli: {x!r}")
    return int(round(fx * 1000.0))


def from_milli(m: int) -> float:
    return float(m) / 1000.0


def to_micro(x: float) -> int:
    fx = float(x)
    if not math.isfinite(fx):
        raise ValueError(f"Non-finite value for to_micro: {x!r}")
    return int(round(fx * 1_000_000.0))


def from_micro(m: int) -> float:
    return float(m) / 1_000_000.0


# ---------------------------------------------------------------------------
# K1: Conformal Order, Non-Negativity & Log-CQR-PID Micro-Unit Stability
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
class PidParamsMicro:
    theta_lo_0: int = 0
    theta_hi_0: int = 0
    theta_hi_1: int = 100_000
    theta_hi_2: int = 60_000
    integ_lo: int = 0
    integ_hi: int = 0
    integ_surge: int = 0


def update_pid_bounds_micro(
    st: PidParamsMicro,
    *,
    err_lo_micro: int,
    err_hi_micro: int,
    surge_err_micro: int,
    phi1_micro: int,
    phi2_micro: int,
    eta_micro: int = 40_000,
    surge_lr_micro: int = 100_000,
) -> PidParamsMicro:
    """Exact mirror of `AmontKernel.updatePidBoundsMicro` (Theorems K1b & K1c, symmetric `divZero`)."""
    n_lo_0 = _int_clamp(st.theta_lo_0 + _div_zero(eta_micro * err_lo_micro, 1_000_000), -250_000, 1_000_000)
    n_hi_0 = _int_clamp(st.theta_hi_0 + _div_zero(eta_micro * err_hi_micro, 1_000_000), -250_000, 1_000_000)
    n_hi_1 = _int_clamp(
        st.theta_hi_1 + _div_zero(surge_lr_micro * surge_err_micro * phi1_micro, 1_000_000_000_000),
        0,
        1_100_000,
    )
    n_hi_2 = _int_clamp(
        st.theta_hi_2 + _div_zero(surge_lr_micro * surge_err_micro * phi2_micro, 1_000_000_000_000),
        0,
        1_100_000,
    )
    n_i_lo = _int_clamp(_div_zero(950 * st.integ_lo, 1000) + err_lo_micro, -5_000_000, 5_000_000)
    n_i_hi = _int_clamp(_div_zero(950 * st.integ_hi, 1000) + err_hi_micro, -5_000_000, 5_000_000)
    surge_act = _int_max(phi1_micro, phi2_micro)
    if surge_act > 0:
        n_i_surge = _int_clamp(
            _div_zero(950 * st.integ_surge, 1000) + _div_zero(surge_err_micro * surge_act, 1_000_000),
            0,
            5_000_000,
        )
    else:
        n_i_surge = _int_clamp(st.integ_surge, 0, 5_000_000)
    return PidParamsMicro(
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

    Returns one of `PhysicalVerdict` values: `"ok"`, `"missingData"`, `"unitError"`, `"zeroCollapse"`.
    """
    if int(negative_rejected_count) > 0:
        return PhysicalVerdict.UNIT_ERROR.value
    if q_current_milli is None:
        return PhysicalVerdict.MISSING_DATA.value
    q = int(q_current_milli)
    if q < 0 or q > int(q_max_milli):
        return PhysicalVerdict.UNIT_ERROR.value
    if int(past_max_milli) > 0 and q > _int_max(int(past_max_milli) * UNIT_JUMP_MULT, UNIT_JUMP_FLOOR_MILLI):
        return PhysicalVerdict.UNIT_ERROR.value
    if int(past_median_milli) >= ACTIVE_RIVER_MIN_MILLI and q == 0 and bool(any_aux_active):
        return PhysicalVerdict.ZERO_COLLAPSE.value
    return PhysicalVerdict.OK.value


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
    phys: PhysicalVerdict | str
    frozen_flag: bool
    drift_flag: bool


def _coerce_physical_verdict(phys: PhysicalVerdict | str) -> PhysicalVerdict:
    if isinstance(phys, PhysicalVerdict):
        return phys
    if isinstance(phys, str) and phys in VALID_PHYSICAL_VERDICTS:
        return PhysicalVerdict(phys)
    raise ValueError(f"Unknown PhysicalVerdict {phys!r}; allowed={sorted(VALID_PHYSICAL_VERDICTS)}")


def update_clean_baseline(st: QuarantineState, q: int) -> int:
    if st.clean_count == 0:
        return int(q)
    return _ediv(7 * st.clean_baseline_milli + int(q), 8)


def step_quarantine_state(st: QuarantineState, inp: StepInput) -> QuarantineState:
    """Exact mirror of `AmontKernel.stepQuarantineState` (Theorem K2a, strict Enum validation)."""
    pv = _coerce_physical_verdict(inp.phys)
    if pv is PhysicalVerdict.UNIT_ERROR:
        return QuarantineState(st.clean_baseline_milli, st.clean_count, st.consecutive_anomalies + 1, "unitError")
    if pv is PhysicalVerdict.ZERO_COLLAPSE:
        return QuarantineState(st.clean_baseline_milli, st.clean_count, st.consecutive_anomalies + 1, "zeroCollapse")
    if pv is PhysicalVerdict.MISSING_DATA:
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
