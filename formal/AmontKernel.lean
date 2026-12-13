/-
  Amont Formal Safety Kernel (Lean 4.36.0 Core — `Init` only).
  Zero `Mathlib`, zero `sorry`, zero `native_decide`, zero custom axioms.

  1-to-1 formalization of the runtime-executed kernel in `src/amont/kernel_bridge.py`
  (invoked directly by `conformal.py`, `detector.py`, and `api.py` — zero dead code):
  - K1: Fixed-point `Log-CQR-PID` quantile order, non-negativity, non-negative surge weights,
        bounded integral windup, and calm-hour surge-integral preservation.
  - K2: Quarantined anti-self-poisoning sensor automaton (single-step + inductive multi-step
        stream invariance proving anomalous/frozen data can never corrupt the clean baseline).
  - K3: Physical bounds soundness (negative discharge, ingestion rejections, 20x unit overflow,
        and active-river zero-collapse detection).

  Verified locally & in CI via:
    lean formal/AmontKernel.lean
    python scripts/verify_lean_differential.py
-/

namespace AmontKernel

/-! ### Exact Fixed-Point Primitives (milli-m^3/s and milli-log units) -/

def intMax (a b : Int) : Int := if a ≥ b then a else b
def intMin (a b : Int) : Int := if a ≤ b then a else b
def intClamp (x lo hi : Int) : Int := intMax lo (intMin x hi)

/-- Symmetric integer division toward zero (eliminates floor-division downward drift on negative steps). -/
def divZero (a b : Int) : Int :=
  if a ≥ 0 then a / b else -((-a) / b)

theorem theorem_divZero_symmetric (a b : Int) : divZero (-a) b = -(divZero a b) := by
  unfold divZero
  by_cases ha : a = 0
  · subst ha; simp
  · split <;> split
    · omega
    · simp
    · simp
    · omega

theorem intMax_ge_left (a b : Int) : a ≤ intMax a b := by
  unfold intMax; split <;> omega

theorem intMax_ge_right (a b : Int) : b ≤ intMax a b := by
  unfold intMax; split <;> omega

theorem intMin_le_left (a b : Int) : intMin a b ≤ a := by
  unfold intMin; split <;> omega

theorem intMin_le_right (a b : Int) : intMin a b ≤ b := by
  unfold intMin; split <;> omega

theorem intClamp_bounds (x lo hi : Int) (h : lo ≤ hi) :
    lo ≤ intClamp x lo hi ∧ intClamp x lo hi ≤ hi := by
  unfold intClamp intMax intMin
  split <;> split <;> omega

theorem intClamp_id (x lo hi : Int) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    intClamp x lo hi = x := by
  unfold intClamp intMax intMin
  split <;> split <;> omega

/-! ### K1: Fixed-Point Log-CQR-PID Order, Non-Negativity & Surge-Weight Stability -/

/-- Enforce `0 <= q10_cal <= q50 <= q90_cal` without altering `q50 >= 0`. -/
def clampConformalMilli (q10 q50 q90 : Int) : Int × Int × Int :=
  let mid := intMax 0 q50
  let lo := intClamp q10 0 mid
  let hi := intMax mid q90
  (lo, mid, hi)

/-- Fixed-point micro-unit (`10^-6`) mirror of `HorizonPIDState` parameter bounds update (zero quantization drift). -/
structure PidParamsMicro where
  thetaLo0   : Int  -- [-250000, 1000000]
  thetaHi0   : Int  -- [-250000, 1000000]
  thetaHi1   : Int  -- [0, 1100000]  (active-rise surge weight: strictly >= 0)
  thetaHi2   : Int  -- [0, 1100000]  (upstream/rain precursor weight: strictly >= 0)
  integLo    : Int  -- [-5000000, 5000000]
  integHi    : Int  -- [-5000000, 5000000]
  integSurge : Int  -- [0, 5000000]  (separate flood-surge integral: strictly >= 0)
  deriving DecidableEq, Repr

def updatePidBoundsMicro
    (st : PidParamsMicro)
    (errLo errHi surgeErr phi1 phi2 etaMicro surgeLrMicro : Int) : PidParamsMicro :=
  let nLo0 := intClamp (st.thetaLo0 + divZero (etaMicro * errLo) 1000000) (-250000) 1000000
  let nHi0 := intClamp (st.thetaHi0 + divZero (etaMicro * errHi) 1000000) (-250000) 1000000
  let nHi1 := intClamp (st.thetaHi1 + divZero (surgeLrMicro * surgeErr * phi1) 1000000000000) 0 1100000
  let nHi2 := intClamp (st.thetaHi2 + divZero (surgeLrMicro * surgeErr * phi2) 1000000000000) 0 1100000
  let nILo := intClamp (divZero (950 * st.integLo) 1000 + errLo) (-5000000) 5000000
  let nIHi := intClamp (divZero (950 * st.integHi) 1000 + errHi) (-5000000) 5000000
  let surgeAct := intMax phi1 phi2
  let nISurge :=
    if surgeAct > 0 then
      intClamp (divZero (950 * st.integSurge) 1000 + divZero (surgeErr * surgeAct) 1000000) 0 5000000
    else
      intClamp st.integSurge 0 5000000
  { thetaLo0 := nLo0
    thetaHi0 := nHi0
    thetaHi1 := nHi1
    thetaHi2 := nHi2
    integLo := nILo
    integHi := nIHi
    integSurge := nISurge }

/-- Theorem K1a: For ANY raw inputs (even negative or inverted), conformal clamping guarantees
    `0 <= lo <= mid <= hi` and leaves non-negative `q50` invariant. -/
theorem theorem_K1a_conformal_order_and_nonneg (q10 q50 q90 : Int) :
    let res := clampConformalMilli q10 q50 q90
    0 ≤ res.1 ∧ res.1 ≤ res.2.1 ∧ res.2.1 ≤ res.2.2 ∧ res.2.1 = intMax 0 q50 := by
  dsimp [clampConformalMilli]
  have hmid : 0 ≤ intMax 0 q50 := intMax_ge_left 0 q50
  have hlo := intClamp_bounds q10 0 (intMax 0 q50) hmid
  have hhi := intMax_ge_left (intMax 0 q50) q90
  exact ⟨hlo.1, hlo.2, hhi, rfl⟩

/-- Theorem K1b: For ALL states and arbitrary error/feature signals, micro-unit PID parameter bounds hold
    unconditionally (surge weights `thetaHi1`, `thetaHi2` and `integSurge` can NEVER go negative). -/
theorem theorem_K1b_pid_surge_nonneg_and_bounded
    (st : PidParamsMicro) (errLo errHi surgeErr phi1 phi2 etaMicro surgeLrMicro : Int) :
    let n := updatePidBoundsMicro st errLo errHi surgeErr phi1 phi2 etaMicro surgeLrMicro
    (-250000 ≤ n.thetaLo0 ∧ n.thetaLo0 ≤ 1000000) ∧
    (-250000 ≤ n.thetaHi0 ∧ n.thetaHi0 ≤ 1000000) ∧
    (0 ≤ n.thetaHi1 ∧ n.thetaHi1 ≤ 1100000) ∧
    (0 ≤ n.thetaHi2 ∧ n.thetaHi2 ≤ 1100000) ∧
    (-5000000 ≤ n.integLo ∧ n.integLo ≤ 5000000) ∧
    (-5000000 ≤ n.integHi ∧ n.integHi ≤ 5000000) ∧
    (0 ≤ n.integSurge ∧ n.integSurge ≤ 5000000) := by
  dsimp [updatePidBoundsMicro]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact intClamp_bounds _ (-250000) 1000000 (by omega)
  · exact intClamp_bounds _ (-250000) 1000000 (by omega)
  · exact intClamp_bounds _ 0 1100000 (by omega)
  · exact intClamp_bounds _ 0 1100000 (by omega)
  · exact intClamp_bounds _ (-5000000) 5000000 (by omega)
  · exact intClamp_bounds _ (-5000000) 5000000 (by omega)
  · split
    · exact intClamp_bounds _ 0 5000000 (by omega)
    · exact intClamp_bounds _ 0 5000000 (by omega)

/-- Theorem K1c: Calm hours (`phi1 <= 0` and `phi2 <= 0`) NEVER erode a valid surge integral. -/
theorem theorem_K1c_calm_preserves_surge_integral
    (st : PidParamsMicro) (errLo errHi surgeErr phi1 phi2 etaMicro surgeLrMicro : Int)
    (h1 : phi1 ≤ 0) (h2 : phi2 ≤ 0)
    (hlo : 0 ≤ st.integSurge) (hhi : st.integSurge ≤ 5000000) :
    (updatePidBoundsMicro st errLo errHi surgeErr phi1 phi2 etaMicro surgeLrMicro).integSurge
      = st.integSurge := by
  dsimp [updatePidBoundsMicro]
  have hact : ¬(intMax phi1 phi2 > 0) := by
    unfold intMax; split <;> omega
  simp only [hact, ite_false]
  exact intClamp_id st.integSurge 0 5000000 hlo hhi

/-! ### K3: Physical Bounds, 20x Unit Overflow & Active-River Zero-Collapse Soundness -/

inductive PhysicalVerdict where
  | ok
  | missingData
  | unitError
  | zeroCollapse
  deriving DecidableEq, Repr

def unitJumpMult       : Int := 20
def unitJumpFloorMilli : Int := 10000   -- 10.0 m^3/s
def activeRiverMinMilli : Int := 5000   -- 5.0 m^3/s

def checkPhysicalBoundsMilli
    (qCurrentMilli : Option Int)
    (pastMaxMilli pastMedianMilli qMaxMilli : Int)
    (negativeRejectedCount : Nat)
    (anyAuxActive : Bool) : PhysicalVerdict :=
  if negativeRejectedCount > 0 then
    PhysicalVerdict.unitError
  else
    match qCurrentMilli with
    | none => PhysicalVerdict.missingData
    | some q =>
      if q < 0 || q > qMaxMilli then
        PhysicalVerdict.unitError
      else if pastMaxMilli > 0 && q > intMax (pastMaxMilli * unitJumpMult) unitJumpFloorMilli then
        PhysicalVerdict.unitError
      else if pastMedianMilli ≥ activeRiverMinMilli && q == 0 && anyAuxActive then
        PhysicalVerdict.zeroCollapse
      else
        PhysicalVerdict.ok

/-- Theorem K3a: Any negative discharge reading OR upstream ingestion rejection ALWAYS triggers `unitError`. -/
theorem theorem_K3a_negative_or_rejected_caught
    (qCur : Option Int) (pastMax pastMed qMax : Int) (negCnt : Nat) (auxAct : Bool)
    (h : negCnt > 0 ∨ (∃ q, qCur = some q ∧ q < 0)) :
    checkPhysicalBoundsMilli qCur pastMax pastMed qMax negCnt auxAct = PhysicalVerdict.unitError := by
  unfold checkPhysicalBoundsMilli
  cases h with
  | inl hNegCnt =>
    simp [hNegCnt]
  | inr hNegQ =>
    rcases hNegQ with ⟨q, hEq, hLt⟩
    by_cases hCnt : negCnt > 0
    · simp [hCnt]
    · simp [hCnt, hEq, hLt]

/-- Theorem K3b: Any `> 20x` (and `> 10 m^3/s`) unit jump (e.g. m^3/s -> L/s x1000 bug) ALWAYS triggers `unitError`. -/
theorem theorem_K3b_unit_jump_20x_caught
    (q pastMax pastMed qMax : Int) (negCnt : Nat) (auxAct : Bool)
    (hPast : pastMax > 0)
    (hJump : q > intMax (pastMax * unitJumpMult) unitJumpFloorMilli) :
    checkPhysicalBoundsMilli (some q) pastMax pastMed qMax negCnt auxAct = PhysicalVerdict.unitError := by
  unfold checkPhysicalBoundsMilli
  by_cases hCnt : negCnt > 0
  · simp [hCnt]
  · by_cases hBnd : q < 0 ∨ q > qMax
    · rcases hBnd with h1 | h2
      · simp [hCnt, h1]
      · simp [hCnt, h2]
    · have hNotNeg : ¬(q < 0) := fun hc => hBnd (Or.inl hc)
      have hNotOver : ¬(q > qMax) := fun hc => hBnd (Or.inr hc)
      simp [hCnt, hNotNeg, hNotOver, hPast, hJump]

/-- Theorem K3c: Sudden drop to `0.0 m^3/s` on an active river (`pastMedian >= 5 m^3/s`) with active
    auxiliary stations is NEVER classified `ok` (returns `zeroCollapse` when clean of unit errors). -/
theorem theorem_K3c_zero_collapse_caught
    (pastMax pastMed qMax : Int) (negCnt : Nat)
    (hCnt : negCnt = 0)
    (hqMax : 0 ≤ qMax)
    (hMed : pastMed ≥ activeRiverMinMilli) :
    checkPhysicalBoundsMilli (some 0) pastMax pastMed qMax negCnt true = PhysicalVerdict.zeroCollapse := by
  unfold checkPhysicalBoundsMilli unitJumpFloorMilli activeRiverMinMilli
  unfold activeRiverMinMilli at hMed
  have hMaxGe : intMax (pastMax * unitJumpMult) 10000 ≥ 10000 := intMax_ge_right _ 10000
  have hNotJump : ¬((0 : Int) > intMax (pastMax * unitJumpMult) 10000) := by omega
  have hNotOver : ¬((0 : Int) > qMax) := by omega
  simp [hCnt, hNotOver, hNotJump]
  omega

/-! ### K2: Quarantined Anti-Self-Poisoning Sensor Automaton -/

inductive KernelSensorStatus where
  | healthy
  | missingData
  | unitError
  | zeroCollapse
  | frozenSensor
  | crossStationDrift
  deriving DecidableEq, Repr

structure QuarantineState where
  cleanBaselineMilli   : Int
  cleanCount           : Nat
  consecutiveAnomalies : Nat
  lastStatus           : KernelSensorStatus
  deriving DecidableEq, Repr

structure StepInput where
  qCurrentMilli : Option Int
  phys          : PhysicalVerdict
  frozenFlag    : Bool
  driftFlag     : Bool
  deriving DecidableEq, Repr

/-- Exact EWMA baseline update (alpha = 1/8) executed ONLY on verified healthy ticks. -/
def updateCleanBaseline (st : QuarantineState) (q : Int) : Int :=
  if st.cleanCount == 0 then q else (7 * st.cleanBaselineMilli + q) / 8

def stepQuarantineState (st : QuarantineState) (inp : StepInput) : QuarantineState :=
  match inp.phys with
  | PhysicalVerdict.unitError =>
    { st with consecutiveAnomalies := st.consecutiveAnomalies + 1, lastStatus := KernelSensorStatus.unitError }
  | PhysicalVerdict.zeroCollapse =>
    { st with consecutiveAnomalies := st.consecutiveAnomalies + 1, lastStatus := KernelSensorStatus.zeroCollapse }
  | PhysicalVerdict.missingData =>
    { st with consecutiveAnomalies := st.consecutiveAnomalies + 1, lastStatus := KernelSensorStatus.missingData }
  | PhysicalVerdict.ok =>
    if inp.frozenFlag then
      { st with consecutiveAnomalies := st.consecutiveAnomalies + 1, lastStatus := KernelSensorStatus.frozenSensor }
    else if inp.driftFlag then
      { st with consecutiveAnomalies := st.consecutiveAnomalies + 1, lastStatus := KernelSensorStatus.crossStationDrift }
    else
      match inp.qCurrentMilli with
      | none =>
        { st with consecutiveAnomalies := st.consecutiveAnomalies + 1, lastStatus := KernelSensorStatus.missingData }
      | some q =>
        { cleanBaselineMilli := updateCleanBaseline st q
          cleanCount := st.cleanCount + 1
          consecutiveAnomalies := 0
          lastStatus := KernelSensorStatus.healthy }

def runQuarantineStream (st : QuarantineState) : List StepInput → QuarantineState
  | [] => st
  | inp :: rest => runQuarantineStream (stepQuarantineState st inp) rest

def isAnomalousInput (inp : StepInput) : Prop :=
  inp.phys ≠ PhysicalVerdict.ok ∨ inp.frozenFlag = true ∨ inp.driftFlag = true ∨ inp.qCurrentMilli = none

/-- Theorem K2a (Single-step anti-self-poisoning): ANY non-healthy tick leaves the clean baseline
    and clean sample count strictly invariant and increments `consecutiveAnomalies`. -/
theorem theorem_K2a_quarantine_no_self_poisoning (st : QuarantineState) (inp : StepInput)
    (hAnom : isAnomalousInput inp) :
    let nxt := stepQuarantineState st inp
    nxt.cleanBaselineMilli = st.cleanBaselineMilli ∧
    nxt.cleanCount = st.cleanCount ∧
    nxt.consecutiveAnomalies = st.consecutiveAnomalies + 1 ∧
    nxt.lastStatus ≠ KernelSensorStatus.healthy := by
  unfold stepQuarantineState
  cases hP : inp.phys
  · -- ok
    rcases hAnom with hNotOk | hFrz | hDrf | hNone
    · exact False.elim (hNotOk hP)
    · simp [hFrz]
    · by_cases hf : inp.frozenFlag = true
      · simp [hf]
      · simp [hf, hDrf]
    · by_cases hf : inp.frozenFlag = true
      · simp [hf]
      · by_cases hd : inp.driftFlag = true
        · simp [hf, hd]
        · simp [hf, hd, hNone]
  · simp
  · simp
  · simp

/-- Theorem K2b (Inductive multi-step stream invariance): ANY arbitrarily long sequence of
    anomalous/frozen/drifting/missing ticks (24h, 72h, ... N hours) NEVER corrupts `cleanBaselineMilli`
    or `cleanCount` and escalates `consecutiveAnomalies` by exactly `inputs.length`. -/
theorem theorem_K2b_multi_step_freeze_invariance (st : QuarantineState) (inputs : List StepInput)
    (hAll : ∀ inp ∈ inputs, isAnomalousInput inp) :
    let finalSt := runQuarantineStream st inputs
    finalSt.cleanBaselineMilli = st.cleanBaselineMilli ∧
    finalSt.cleanCount = st.cleanCount ∧
    finalSt.consecutiveAnomalies = st.consecutiveAnomalies + inputs.length := by
  induction inputs generalizing st with
  | nil =>
    simp [runQuarantineStream]
  | cons head tail ih =>
    have hHead : isAnomalousInput head := hAll head (by simp)
    have hTail : ∀ inp ∈ tail, isAnomalousInput inp := fun inp hm => hAll inp (by simp [hm])
    have hStep := theorem_K2a_quarantine_no_self_poisoning st head hHead
    have hRec := ih (stepQuarantineState st head) hTail
    simp only [runQuarantineStream, List.length_cons]
    refine ⟨?_, ?_, ?_⟩
    · exact hRec.1.trans hStep.1
    · exact hRec.2.1.trans hStep.2.1
    · omega

/-! ### Non-Vacuity Witnesses (Pure Kernel `decide`, ZERO `native_decide`) -/

def seedState : QuarantineState :=
  { cleanBaselineMilli := 420000, cleanCount := 48, consecutiveAnomalies := 0, lastStatus := KernelSensorStatus.healthy }

theorem witness_healthy_updates_baseline :
    let nxt := stepQuarantineState seedState
      { qCurrentMilli := some 428000, phys := PhysicalVerdict.ok, frozenFlag := false, driftFlag := false }
    nxt.cleanBaselineMilli = 421000 ∧ nxt.cleanCount = 49 ∧ nxt.lastStatus = KernelSensorStatus.healthy := by
  decide

theorem witness_72h_freeze_preserves_baseline :
    let frozenTick : StepInput :=
      { qCurrentMilli := some 420000, phys := PhysicalVerdict.ok, frozenFlag := true, driftFlag := false }
    let after3 := runQuarantineStream seedState [frozenTick, frozenTick, frozenTick]
    after3.cleanBaselineMilli = 420000 ∧ after3.cleanCount = 48 ∧ after3.consecutiveAnomalies = 3 := by
  decide

theorem witness_zero_collapse_caught :
    checkPhysicalBoundsMilli (some 0) 420000 410000 3000000 0 true = PhysicalVerdict.zeroCollapse := by
  decide

theorem witness_inverted_conformal_repaired :
    clampConformalMilli 500000 400000 350000 = (400000, 400000, 400000) := by
  decide

/-! ### Axiom Audit (verified in CI: zero `sorryAx`, zero `Lean.ofReduceBool`) -/

#print axioms theorem_divZero_symmetric
#print axioms theorem_K1a_conformal_order_and_nonneg
#print axioms theorem_K1b_pid_surge_nonneg_and_bounded
#print axioms theorem_K1c_calm_preserves_surge_integral
#print axioms theorem_K3a_negative_or_rejected_caught
#print axioms theorem_K3b_unit_jump_20x_caught
#print axioms theorem_K3c_zero_collapse_caught
#print axioms theorem_K2a_quarantine_no_self_poisoning
#print axioms theorem_K2b_multi_step_freeze_invariance
#print axioms witness_healthy_updates_baseline
#print axioms witness_72h_freeze_preserves_baseline
#print axioms witness_zero_collapse_caught
#print axioms witness_inverted_conformal_repaired

end AmontKernel
