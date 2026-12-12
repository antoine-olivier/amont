import AmontKernel

open AmontKernel

def cleanStr (s : String) : String :=
  String.ofList (s.toList.filter fun c => c ≠ '\r' && c ≠ ' ')

def parseInt! (s : String) : Int :=
  match (cleanStr s).toInt? with
  | some v => v
  | none => 0

def parseNat! (s : String) : Nat :=
  match (cleanStr s).toNat? with
  | some v => v
  | none => 0

def parseOptInt (s : String) : Option Int :=
  let c := cleanStr s
  if c == "NONE" then none else c.toInt?

def parseBool (s : String) : Bool :=
  let c := cleanStr s
  c == "1" || c == "true"

def parsePhys (s : String) : PhysicalVerdict :=
  match cleanStr s with
  | "ok" => PhysicalVerdict.ok
  | "missingData" => PhysicalVerdict.missingData
  | "unitError" => PhysicalVerdict.unitError
  | "zeroCollapse" => PhysicalVerdict.zeroCollapse
  | _ => PhysicalVerdict.missingData

def showPhys : PhysicalVerdict → String
  | PhysicalVerdict.ok => "ok"
  | PhysicalVerdict.missingData => "missingData"
  | PhysicalVerdict.unitError => "unitError"
  | PhysicalVerdict.zeroCollapse => "zeroCollapse"

def showStatus : KernelSensorStatus → String
  | KernelSensorStatus.healthy => "healthy"
  | KernelSensorStatus.missingData => "missingData"
  | KernelSensorStatus.unitError => "unitError"
  | KernelSensorStatus.zeroCollapse => "zeroCollapse"
  | KernelSensorStatus.frozenSensor => "frozenSensor"
  | KernelSensorStatus.crossStationDrift => "crossStationDrift"

def evalLine (line : String) : String :=
  let cols := line.splitOn "\t"
  match cols with
  | "K1A" :: q10 :: q50 :: q90 :: _ =>
    let (lo, mid, hi) := clampConformalMilli (parseInt! q10) (parseInt! q50) (parseInt! q90)
    s!"K1A\t{lo}\t{mid}\t{hi}"
  | "K1B" :: tLo0 :: tHi0 :: tHi1 :: tHi2 :: iLo :: iHi :: iS :: eLo :: eHi :: sErr :: p1 :: p2 :: eta :: slr :: _ =>
    let st : PidParamsMilli :=
      { thetaLo0 := parseInt! tLo0
        thetaHi0 := parseInt! tHi0
        thetaHi1 := parseInt! tHi1
        thetaHi2 := parseInt! tHi2
        integLo := parseInt! iLo
        integHi := parseInt! iHi
        integSurge := parseInt! iS }
    let n := updatePidBoundsMilli st
      (parseInt! eLo) (parseInt! eHi) (parseInt! sErr)
      (parseInt! p1) (parseInt! p2) (parseInt! eta) (parseInt! slr)
    s!"K1B\t{n.thetaLo0}\t{n.thetaHi0}\t{n.thetaHi1}\t{n.thetaHi2}\t{n.integLo}\t{n.integHi}\t{n.integSurge}"
  | "K3" :: qCur :: pMax :: pMed :: qMax :: negCnt :: auxAct :: _ =>
    let v := checkPhysicalBoundsMilli (parseOptInt qCur) (parseInt! pMax) (parseInt! pMed) (parseInt! qMax) (parseNat! negCnt) (parseBool auxAct)
    s!"K3\t{showPhys v}"
  | "K2" :: base :: cnt :: anom :: qCur :: phys :: frz :: drf :: _ =>
    let st : QuarantineState :=
      { cleanBaselineMilli := parseInt! base
        cleanCount := parseNat! cnt
        consecutiveAnomalies := parseNat! anom
        lastStatus := KernelSensorStatus.healthy }
    let inp : StepInput :=
      { qCurrentMilli := parseOptInt qCur
        phys := parsePhys phys
        frozenFlag := parseBool frz
        driftFlag := parseBool drf }
    let n := stepQuarantineState st inp
    s!"K2\t{n.cleanBaselineMilli}\t{n.cleanCount}\t{n.consecutiveAnomalies}\t{showStatus n.lastStatus}"
  | _ => "ERR"

def main (args : List String) : IO Unit := do
  match args with
  | [path] =>
    let content ← IO.FS.readFile path
    for line in content.splitOn "\n" do
      let t := cleanStr line
      if !t.isEmpty then
        IO.println (evalLine t)
  | _ =>
    IO.eprintln "Usage: lean --run DifferentialRunner.lean <cases.tsv>"
    IO.Process.exit 2
