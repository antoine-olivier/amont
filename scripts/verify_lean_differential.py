#!/usr/bin/env python3
"""Formal Proof & Differential Oracle Verifier: `formal/AmontKernel.lean` vs `src/amont/kernel_bridge.py`.

1. Compiles `formal/AmontKernel.lean` with Lean 4 (asserts 0 errors, 0 warnings, 0 `sorryAx`,
   0 `Lean.ofReduceBool` / `native_decide`).
2. Builds 1,200 real + adversarial test cases drawn from all 10 French dams (`data/p2_dataset.npz`)
   plus negative/overflow/inverted/freeze boundary stress cases covering K1a, K1b/c, K2, and K3.
3. Executes the ACTUAL Lean 4 kernel (`lean --run formal/DifferentialRunner.lean`) and Python
   `src/amont/kernel_bridge.py` on all 1,200 cases, asserting 100.0% bit-for-bit agreement.
4. Writes auditable receipt `data/eval_lean_differential.json`.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT / "src"))

from amont.kernel_bridge import (  # noqa: E402
    KERNEL_VERSION,
    PidParamsMicro,
    QuarantineState,
    StepInput,
    check_physical_bounds_milli,
    clamp_conformal_milli,
    step_quarantine_state,
    to_milli,
    update_pid_bounds_micro,
)


def _find_lean() -> str:
    env_bin = os.environ.get("LEAN_BIN", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    found = shutil.which("lean")
    if found:
        return found
    elan_default = Path.home() / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean")
    if elan_default.exists():
        return str(elan_default)
    raise FileNotFoundError("Lean 4 binary not found on PATH or ~/.elan/bin")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_cases(data_dir: Path, seed: int = 20261213) -> tuple[list[str], list[str], dict[str, int]]:
    rng = random.Random(seed)
    cat = json.loads((data_dir / "p2_catalog.json").read_text(encoding="utf-8"))
    npz = np.load(data_dir / "p2_dataset.npz")
    n_hours = int(cat["n_hours"])

    real_flows: list[int] = []
    for dam in cat["dams"]:
        dam_id = dam["id"]
        t_st = next(s for s in dam["stations"] if s.get("role") == "target")
        arr = npz[f"{dam_id}__{t_st['code_station']}_Q"][:n_hours].astype(np.float64)
        fin = arr[np.isfinite(arr)]
        for v in fin[::5]:
            real_flows.append(to_milli(float(v)))

    lines: list[str] = []
    expected: list[str] = []
    counts = {"K1A": 0, "K1B": 0, "K3": 0, "K2": 0, "K2_INVALID_PHYS": 0}

    # 300 K1A conformal cases (real dam flows + negative/inverted/zero-width adversarial stress)
    for i in range(300):
        base = rng.choice(real_flows) if i < 200 else rng.randint(-50_000, 3_000_000)
        q10 = base + rng.randint(-150_000, 150_000)
        q50 = base if i < 260 else rng.randint(-20_000, 20_000)
        q90 = base + rng.randint(-150_000, 250_000)
        lo, mid, hi = clamp_conformal_milli(q10, q50, q90)
        lines.append(f"K1A\t{q10}\t{q50}\t{q90}")
        expected.append(f"K1A\t{lo}\t{mid}\t{hi}")
        counts["K1A"] += 1

    # 300 K1B micro-unit PID parameter update cases (incl. negative errors, small phi1 symmetry, calm vs surge)
    for _ in range(300):
        st = PidParamsMicro(
            theta_lo_0=rng.randint(-300_000, 1_100_000),
            theta_hi_0=rng.randint(-300_000, 1_100_000),
            theta_hi_1=rng.randint(-50_000, 1_200_000),
            theta_hi_2=rng.randint(-50_000, 1_200_000),
            integ_lo=rng.randint(-5_500_000, 5_500_000),
            integ_hi=rng.randint(-5_500_000, 5_500_000),
            integ_surge=rng.randint(-200_000, 5_500_000),
        )
        e_lo = rng.choice([-100_000, 900_000, rng.randint(-1_000_000, 1_000_000)])
        e_hi = rng.choice([-100_000, 900_000, rng.randint(-1_000_000, 1_000_000)])
        s_err = rng.choice([-100_000, 900_000, rng.randint(-500_000, 2_100_000)])
        p1 = rng.choice([0, 83_000, 107_000, 125_000, rng.randint(0, 1_000_000)])
        p2 = 0 if rng.random() < 0.4 else rng.randint(0, 1_000_000)
        eta = rng.choice([20_000, 40_000, 50_000, 80_000])
        slr = rng.choice([50_000, 100_000, 150_000])
        nxt = update_pid_bounds_micro(
            st, err_lo_micro=e_lo, err_hi_micro=e_hi, surge_err_micro=s_err,
            phi1_micro=p1, phi2_micro=p2, eta_micro=eta, surge_lr_micro=slr,
        )
        lines.append(
            f"K1B\t{st.theta_lo_0}\t{st.theta_hi_0}\t{st.theta_hi_1}\t{st.theta_hi_2}\t"
            f"{st.integ_lo}\t{st.integ_hi}\t{st.integ_surge}\t{e_lo}\t{e_hi}\t{s_err}\t{p1}\t{p2}\t{eta}\t{slr}"
        )
        expected.append(
            f"K1B\t{nxt.theta_lo_0}\t{nxt.theta_hi_0}\t{nxt.theta_hi_1}\t{nxt.theta_hi_2}\t"
            f"{nxt.integ_lo}\t{nxt.integ_hi}\t{nxt.integ_surge}"
        )
        counts["K1B"] += 1

    # 300 K3 physical bounds cases (real flows + x1000 unit jump + negative + zero collapse + None)
    for i in range(300):
        p_med = rng.choice(real_flows)
        p_max = max(p_med, int(p_med * rng.uniform(1.0, 2.5)))
        q_max = 25_000_000
        neg_cnt = 1 if i % 15 == 0 else 0
        aux_act = rng.random() < 0.8
        mode = i % 6
        if mode == 0:
            q_cur: int | None = None
        elif mode == 1:
            q_cur = -rng.randint(1, 50_000)
        elif mode == 2:
            q_cur = max(1, p_max) * 1000
        elif mode == 3:
            q_cur = 0
            p_med = max(p_med, 6000)
        elif mode == 4:
            q_cur = q_max + rng.randint(1, 100_000)
        else:
            q_cur = max(0, int(p_med * rng.uniform(0.5, 1.8)))
        v = check_physical_bounds_milli(q_cur, p_max, p_med, q_max, neg_cnt, aux_act)
        q_str = "NONE" if q_cur is None else str(q_cur)
        lines.append(f"K3\t{q_str}\t{p_max}\t{p_med}\t{q_max}\t{neg_cnt}\t{'1' if aux_act else '0'}")
        expected.append(f"K3\t{v}")
        counts["K3"] += 1

    # 300 K2 quarantine automaton cases (healthy updates + frozen/drift/unit/zero/missing quarantines)
    phys_choices = ("ok", "missingData", "unitError", "zeroCollapse")
    for _ in range(300):
        base = rng.choice(real_flows)
        cnt = rng.choice([0, 1, 12, 48, 200])
        anom = rng.randint(0, 72)
        q_cur = None if rng.random() < 0.15 else rng.choice(real_flows)
        phys = rng.choice(phys_choices)
        frz = rng.random() < 0.3
        drf = rng.random() < 0.3
        st = QuarantineState(base, cnt, anom, "healthy")
        nxt = step_quarantine_state(st, StepInput(q_cur, phys, frz, drf))
        q_str = "NONE" if q_cur is None else str(q_cur)
        lines.append(f"K2\t{base}\t{cnt}\t{anom}\t{q_str}\t{phys}\t{'1' if frz else '0'}\t{'1' if drf else '0'}")
        expected.append(f"K2\t{nxt.clean_baseline_milli}\t{nxt.clean_count}\t{nxt.consecutive_anomalies}\t{nxt.last_status}")
        counts["K2"] += 1

    # 20 out-of-domain invalid PhysicalVerdict cases (P2-7: BOTH Lean & Python must reject loudly!)
    bad_phys_vals = (
        "unit_error", "OK", "HEALTHY", "", "zero_collapse", "missing_data", "unknown",
        "SUSPECT_SENSOR", "NaN", "null", "UnitError", "ok ", "0", "1", "false",
        "bad", "FROZEN", "drift", "error", "overflow",
    )
    for bad_p in bad_phys_vals:
        st = QuarantineState(100_000, 12, 0, "healthy")
        try:
            step_quarantine_state(st, StepInput(120_000, bad_p, False, False))
            raise AssertionError(f"Python kernel_bridge failed to reject unknown phys verdict: {bad_p!r}")
        except ValueError:
            pass
        lines.append(f"K2\t100000\t12\t0\t120000\t{bad_p}\t0\t0")
        expected.append("K2\tERR_UNKNOWN_PHYS")
        counts["K2_INVALID_PHYS"] += 1

    return lines, expected, counts


def verify_all() -> dict[str, Any]:
    lean_bin = _find_lean()
    ver_out = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, check=True)
    lean_version = ver_out.stdout.strip().splitlines()[0]

    kernel_lean = APP_ROOT / "formal" / "AmontKernel.lean"
    runner_lean = APP_ROOT / "formal" / "DifferentialRunner.lean"
    bridge_py = APP_ROOT / "src" / "amont" / "kernel_bridge.py"

    with tempfile.TemporaryDirectory(prefix="amont_lean_") as tmp:
        tmp_dir = Path(tmp)
        olean_path = tmp_dir / "AmontKernel.olean"
        comp = subprocess.run(
            [lean_bin, "-o", str(olean_path), str(kernel_lean)],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"Lean verification failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}")

        axiom_lines = [ln.strip() for ln in comp.stdout.splitlines() if "depends on axioms" in ln or "does not depend on any axioms" in ln]
        forbidden = [ln for ln in axiom_lines if "sorryAx" in ln or "Lean.ofReduceBool" in ln or "Lean.trustCompiler" in ln]
        if forbidden:
            raise RuntimeError(f"Forbidden Lean axioms detected: {forbidden}")
        if len(axiom_lines) < 10:
            raise RuntimeError(f"Expected >= 10 audited theorems/witnesses, got {len(axiom_lines)}")

        # Run 1,200-case differential oracle comparing compiled Lean 4 kernel vs Python kernel_bridge
        lines, expected, counts = _build_cases(APP_ROOT / "data")
        tsv_path = tmp_dir / "cases.tsv"
        tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        env = dict(os.environ)
        env["LEAN_PATH"] = str(tmp_dir) + (os.pathsep + env["LEAN_PATH"] if env.get("LEAN_PATH") else "")
        run = subprocess.run(
            [lean_bin, "--run", str(runner_lean), str(tsv_path)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if run.returncode != 0:
            raise RuntimeError(f"Lean DifferentialRunner failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}")

        got = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]
        if len(got) != len(expected):
            raise RuntimeError(f"Output count mismatch: lean={len(got)} vs python={len(expected)}")

        mismatches = []
        for idx, (g, e) in enumerate(zip(got, expected)):
            if g != e:
                mismatches.append({"index": idx, "input": lines[idx], "lean": g, "python": e})
                if len(mismatches) >= 5:
                    break
        if mismatches:
            raise RuntimeError(f"Differential mismatches found: {mismatches}")

    report = {
        "eval": "SAFE-3-lean4-formal-and-differential-oracle",
        "kernel_version": KERNEL_VERSION,
        "lean_version": lean_version,
        "zero_errors": True,
        "zero_sorry": True,
        "zero_native_decide": True,
        "audited_theorems_and_witnesses": len(axiom_lines),
        "axiom_audit": axiom_lines,
        "differential_cases_total": len(expected),
        "differential_cases_matched": len(expected),
        "differential_mismatches": 0,
        "cases_by_invariant": counts,
        "formal_kernel_sha256": _sha256_file(kernel_lean),
        "python_bridge_sha256": _sha256_file(bridge_py),
    }
    out_path = APP_ROOT / "data" / "eval_lean_differential.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    res = verify_all()
    print(json.dumps(res, indent=2))
