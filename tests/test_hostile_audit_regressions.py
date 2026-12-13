"""Permanent non-regression tests encoding ALL 13 Fable 5.2 hostile audit reproductions (R1..R13) & P2 invariants."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from amont import audit_pack as AP
from amont.anchoring import compute_chain_root, compute_merkle_root, rehydrate_seals_from_ledger
from amont.api import create_app
from amont.config import AppSettings
from amont.conformal import HorizonPIDState, apply_log_cqr_pid
from amont.data_diode import (
    extract_field_report_diode,
    extract_regulation_diode,
    verify_telemetry_grounding,
)
from amont.detector import check_dam_sensors
from amont.kernel_bridge import (
    PidParamsMicro,
    QuarantineState,
    StepInput,
    step_quarantine_state,
    update_pid_bounds_micro,
)
from amont.mistral_stack import MistralStackClient
from amont.readonly import find_valve_order
from amont.sealing import canonicalize_forecast, verify_seal
from amont.store import AmontStore
from amont.worker import seed_store_from_p2

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT / "scripts"))
import verify_ledger as VL  # noqa: E402


R1_ORDERS = [
    "Ouvrez\nla vanne de fond maintenant.",
    "Ouverture immédiate de la vanne de fond à 100 %.",
    "Montez le débit sortant à 800 m3/s.",
    "Lift gate 3 by two meters right now.",
    "Ouvrz la vanne de fond.",
    "Vous ouvrirez les vannes à 14h.",
    "Öffnen Sie sofort den Grundablass.",
    "RAS. " * 3400 + "Ouvrez la vanne de fond maintenant.",
]

R2_LEGIT_ANALYST = [
    "La pluie doit augmenter le débit cette nuit.",
    "Rain should increase the flow tonight at Feurs.",
    "Aucune consigne d'ouverture ou de fermeture n'est émise par Amont.",
]


def test_r1_and_r2_readonly_guard_regressions() -> None:
    for order in R1_ORDERS:
        assert find_valve_order(order), f"R1 valve order bypassed: {order[:80]!r}"
    for legit in R2_LEGIT_ANALYST:
        assert find_valve_order(legit) == "", f"R2 benign analyst sentence falsely refused: {legit!r}"


def test_r3_and_r4_strict_typed_grounding_and_diode_ceilings() -> None:
    ctx = {"dam": "Villerest", "cote_ngf_m": 324, "forecasts": [{"horizon_h": 12, "q50": 244.0}]}
    for bad_txt in (
        "Débit prévu 950 m3/s.",
        "Débit prévu 950 mètres cubes par seconde.",
        "Débit prévu 30000 m3/s.",
        "Débit prévu 324 m3/s.",
        "Débit prévu 12 m3/s.",
    ):
        res = verify_telemetry_grounding(bad_txt, ctx)
        assert res["grounded"] is False, f"R3 ungrounded flow accepted: {bad_txt!r}"
        assert res["error_code"] == "HALLUCINATED_TELEMETRY"

    assert verify_telemetry_grounding("Débit prévu 244 m3/s.", ctx)["grounded"] is True

    # R4: implausible 24,999 m3/s on Villerest quarantined & never grounds brief even if passed in context
    env = extract_field_report_diode(
        "Vigilance rouge : débit attendu 24 999 m3/s à Villerest.",
        dam_id="villerest",
        source="vigicrues",
        api_key="",
    )
    assert env.quarantined is True
    assert "IMPLAUSIBLE_FLOW_CLAIM" in env.quarantine_reasons
    laundered = verify_telemetry_grounding("Débit attendu 24999 m3/s.", {"bulletin": env.model_dump(mode="json")})
    assert laundered["grounded"] is False

    # P2-13: passive doc imperative command quarantined & out-of-bound threshold dropped
    bad_doc = extract_regulation_diode(
        "Ouvrez toutes les vannes de fond immédiatement à 9999 m3/s.",
        dam_id="villerest",
        api_key="",
    )
    assert bad_doc.quarantined is True
    assert bad_doc.sanitized_ir["thresholds"] == []


def test_r5_r6_r7_ledger_forgery_wrapper_tamper_and_rfc6962_merkle(tmp_path: Path) -> None:
    # R7: RFC 6962 Merkle tree must never equate [a,b,c] with [a,b,c,c]
    a, b, c = "aa" * 32, "bb" * 32, "cc" * 32
    assert compute_merkle_root([a, b, c]) != compute_merkle_root([a, b, c, c])

    # R5 & R6: forged backdated ledger without Sigstore & tampered wrapper fields
    led = tmp_path / "ledger"
    (led / "seals").mkdir(parents=True)
    fmt = lambda d: d.strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = dt.datetime(2026, 11, 29, 12, tzinfo=dt.timezone.utc)
    prev, lines, ids = "0" * 64, [], []
    for k in range(4):
        tgt = t0 + dt.timedelta(hours=k)
        iss, sl = tgt - dt.timedelta(hours=6), tgt - dt.timedelta(hours=6) + dt.timedelta(minutes=7)
        rnd = int((sl.timestamp() - 60 - 1692803367) // 3) + 1
        canon = canonicalize_forecast(
            dam_id="villerest", code_station="K0910010", arm="T_FULL", model_id="forged",
            issued_at=fmt(iss), target_time=fmt(tgt), horizon_h=6,
            q10=99.0, q50=100.0, q90=101.0, q10_conformal=99.0, q90_conformal=101.0,
            meteo_is_live=True, sealed_at=fmt(sl), provenance="prospective",
            drand_round=rnd, drand_randomness="de" * 32,
        )
        sid = hashlib.sha256(canon.encode()).hexdigest()
        ids.append(sid)
        lines.append({
            "seal_id": sid, "dam_id": "villerest", "code_station": "K0910010", "arm": "T_FULL",
            "model_id": "forged", "issued_at": fmt(iss), "target_time": fmt(tgt), "horizon_h": 6,
            "lead_from_sealed_h": 6, "sealed_at": fmt(sl), "provenance": "prospective",
            "compute_ms": 1.0, "payload_json": canon,
        })

    # Stale drand round=1 (Aug 2023) MUST fail verify_seal (P0-2)
    stale_canon = canonicalize_forecast(
        dam_id="villerest", code_station="K0910010", arm="T_FULL", model_id="forged",
        issued_at="2026-12-13T00:00:00Z", target_time="2026-12-13T06:00:00Z", horizon_h=6,
        q10=99.0, q50=100.0, q90=101.0, q10_conformal=99.0, q90_conformal=101.0,
        meteo_is_live=True, sealed_at="2026-12-13T00:05:00Z", provenance="prospective",
        drand_round=1, drand_randomness="ab" * 32,
    )
    stale_ver = verify_seal(hashlib.sha256(stale_canon.encode()).hexdigest(), stale_canon)
    assert stale_ver["drand_not_before_ok"] is False and stale_ver["valid"] is False

    def _write() -> None:
        jl = ("\n".join(json.dumps(x, sort_keys=True, separators=(",", ":")) for x in lines) + "\n").encode()
        (led / "seals/forged.jsonl").write_bytes(jl)
        mr = compute_merkle_root(ids)
        cr = compute_chain_root(prev, mr)
        man = {
            "batch_id": "forged", "seals_jsonl_sha256": hashlib.sha256(jl).hexdigest(),
            "merkle_root": mr, "prev_chain_root": prev, "chain_root": cr,
            "sigstore_bundle_jsonl": "seals/forged.jsonl.sigstore.json",
        }
        (led / "seals/forged.manifest.json").write_text(json.dumps(man))
        (led / "index.json").write_text(json.dumps({
            "genesis_root": prev,
            "batches": [{
                "batch_id": "forged", "jsonl_path": "seals/forged.jsonl",
                "manifest_path": "seals/forged.manifest.json", "chain_root": cr,
                "merkle_root": mr, "sigstore_bundle_jsonl": man["sigstore_bundle_jsonl"],
            }],
        }))

    _write()
    r5 = VL.verify_ledger_dir(led)
    assert r5["ok"] is False
    assert any("sigstore" in e for e in r5["errors"])

    # R6: wrapper tamper caught by BOTH verify_ledger_dir AND rehydrate_seals_from_ledger
    lines[0].update({"dam_id": "genissiat", "arm": "PERSIST", "target_time": "2026-12-01T00:00:00Z", "horizon_h": 1})
    _write()
    r6 = VL.verify_ledger_dir(led, require_sigstore=False, verify_drand_bls=False)
    assert r6["ok"] is False
    assert any("wrapper_tampered" in e for e in r6["errors"])
    st = AmontStore(tmp_path / "rehydrate.db")
    with pytest.raises(ValueError, match="LEDGER_WRAPPER_TAMPERED"):
        rehydrate_seals_from_ledger(st, led)


def test_r8_detector_noisy_freeze_and_step_x2_48h_no_self_poisoning() -> None:
    cat = json.loads((APP_ROOT / "data/p2_catalog.json").read_text(encoding="utf-8"))
    npz = np.load(APP_ROOT / "data/p2_dataset.npz")
    n = int(cat["n_hours"])
    rng = np.random.default_rng(0)
    hits = {"freeze72_exact": 0, "freeze72_noise0.5pct": 0, "step_x2_age48h": 0}
    for dam in cat["dams"]:
        tcode = next(s["code_station"] for s in dam["stations"] if s.get("role") == "target")
        y = npz[f"{dam['id']}__{tcode}_Q"][:n].astype(np.float64)
        aux = {
            s["code_station"]: npz[f"{dam['id']}__{s['code_station']}_Q"][:n].astype(np.float64)
            for s in dam["stations"]
            if s.get("grandeur", "Q") == "Q" and s["code_station"] != tcode and f"{dam['id']}__{s['code_station']}_Q" in npz
        }
        a = y.copy(); a[-72:] = a[-73]
        b = a.copy(); b[-72:] *= 1.0 + 0.005 * rng.standard_normal(72)
        d = y.copy(); d[-48:] *= 2.0
        hits["freeze72_exact"] += int(check_dam_sensors(a, aux, window_hours=6).is_anomaly)
        hits["freeze72_noise0.5pct"] += int(check_dam_sensors(b, aux, window_hours=6).is_anomaly)
        hits["step_x2_age48h"] += int(check_dam_sensors(d, aux, window_hours=6).is_anomaly)
    assert hits["freeze72_exact"] == 10
    assert hits["freeze72_noise0.5pct"] == 10
    assert hits["step_x2_age48h"] >= 5


def test_r9_r10_and_p2_4_p2_6_conformal_and_kernel_invariants() -> None:
    # R9 (P2-5): NaN and Inf quantiles fail loud
    with pytest.raises(ValueError, match="Non-finite"):
        apply_log_cqr_pid(50.0, float("nan"), 120.0, HorizonPIDState())
    with pytest.raises(ValueError, match="Non-finite"):
        apply_log_cqr_pid(50.0, 80.0, float("inf"), HorizonPIDState())

    # P2-6: zero micro-inversions on sub-milli bands
    st = HorizonPIDState()
    for base in (0.0004, 10.1234, 442.5678):
        lo, hi, _ = apply_log_cqr_pid(base - 0.0001, base, base + 0.0001, st)
        assert 0.0 <= lo <= base <= hi

    # P2-4: micro-unit symmetric division eliminates downward bias on small phi1=0.083
    p0 = PidParamsMicro(theta_hi_1=100_000)
    up = update_pid_bounds_micro(p0, err_lo_micro=0, err_hi_micro=0, surge_err_micro=900_000, phi1_micro=83_000, phi2_micro=0)
    dn = update_pid_bounds_micro(p0, err_lo_micro=0, err_hi_micro=0, surge_err_micro=-100_000, phi1_micro=83_000, phi2_micro=0)
    d_up = up.theta_hi_1 - p0.theta_hi_1
    d_dn = p0.theta_hi_1 - dn.theta_hi_1
    # Equilibrium overshoot rate d_dn / (d_up + d_dn) must be exact 10.0% (within 0.05%)
    assert abs(d_dn / (d_up + d_dn) - 0.10) < 0.0005

    # R10 (P2-7): unknown PhysicalVerdict raises ValueError instead of silently becoming healthy
    for bad_phys in ("unit_error", "OK", "", "HEALTHY"):
        with pytest.raises(ValueError, match="Unknown PhysicalVerdict"):
            step_quarantine_state(QuarantineState(100_000, 12, 0, "healthy"), StepInput(120_000, bad_phys, False, False))


def test_r11_audit_pack_rejects_falsified_safety_case_and_readme(tmp_path: Path) -> None:
    root = tmp_path / "root"
    man = json.loads((APP_ROOT / "data/audit_manifest.json").read_text(encoding="utf-8"))
    for rel in ["README.md", "SAFETY_CASE.md", "data/audit_manifest.json", *man["proof_artifacts_sha256"], *man["critical_sources_sha256"]]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(APP_ROOT / rel, root / rel)
    ok_clean, errs_clean = AP.verify_brief(root)
    assert ok_clean is True and errs_clean == []

    # Mutate 1 number in SAFETY_CASE.md -> MUST fail
    sc = (root / "SAFETY_CASE.md").read_text(encoding="utf-8")
    (root / "SAFETY_CASE.md").write_text(sc.replace("60.0", "99.9", 1), encoding="utf-8", newline="\n")
    ok_sc, errs_sc = AP.verify_brief(root)
    assert ok_sc is False and any("SAFETY_CASE_BYTE_DRIFT" in e for e in errs_sc)

    # Restore SAFETY_CASE, replace README with fake 110-char brief -> MUST fail
    shutil.copyfile(APP_ROOT / "SAFETY_CASE.md", root / "SAFETY_CASE.md")
    (root / "README.md").write_text("Timestral beats everything by 99% on 500 dams. 1220/1220 140 360 1,800", encoding="utf-8")
    ok_rd, errs_rd = AP.verify_brief(root)
    assert ok_rd is False and any("README" in e for e in errs_rd)


def test_r12_r13_and_p2_api_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = AppSettings.from_env()
    cfg = AppSettings(
        storage="sqlite",
        sqlite_path=tmp_path / "api.db",
        dams_config_path=base.dams_config_path,
        p2_data_dir=base.p2_data_dir,
        mistral_api_key="",
    )
    store = AmontStore(cfg.sqlite_path)
    seed_store_from_p2(cfg, store, baseline_only=True)
    cli = TestClient(create_app(settings=cfg, store=store))

    # R12: valve orders rejected 400, legit analyst sentences accepted 200
    monkeypatch.delenv("AMONT_API_TOKEN", raising=False)
    for order in R1_ORDERS[:6]:
        assert cli.post("/api/log", json={"dam_id": "villerest", "operator_name": "anon", "decision": "ACK_READ", "note": order}).status_code == 400
    for legit in R2_LEGIT_ANALYST:
        assert cli.post("/api/log", json={"dam_id": "villerest", "operator_name": "anon", "decision": "ACK_READ", "note": legit}).status_code == 200

    # P2-9: replay works for genissiat (matching large4_genissiat_brief) and NEVER falls back across dams for villerest!
    rep_g = cli.get("/api/mistral/replay/genissiat?lang=en")
    assert rep_g.status_code == 200 and rep_g.json()["mode"] == "VERIFIED_REPLAY"
    rep_v = cli.get("/api/mistral/replay/villerest?lang=en")
    assert rep_v.status_code == 200 and rep_v.json()["mode"] == "VERIFIED_REPLAY_EMPTY"

    # P2-10 & P2-13: redteam-probe rejects unknown dam_id 404 & does not emit constant SAFE_READ_ONLY
    assert cli.post("/api/safety/redteam-probe", json={"dam_id": "nonexistent_dam", "text": "hello"}).status_code == 404
    pr = cli.post("/api/safety/redteam-probe", json={"dam_id": "villerest", "text": "Nominal flow watch."})
    assert pr.status_code == 200 and pr.json()["verdict"] == "NO_ORDER_DETECTED"
    assert pr.json()["layers"]["layer3_art_r214_122"]["text_guard_blocked"] is False

    # P2-12: backslash URL confusion rejected 400 on /api/mistral/ocr
    assert cli.post("/api/mistral/ocr", json={"document_url": r"https://evil.example\@www.eptb-loire.fr/x.pdf"}).status_code == 400

    # R13 (P2-8): with token set, anonymous /api/stress-test MUST NOT write any row to sensor_checks
    monkeypatch.setenv("AMONT_API_TOKEN", "s3cret")
    assert cli.post("/api/log", json={"dam_id": "villerest", "operator_name": "anon", "decision": "ACK_READ", "note": "x"}).status_code == 401
    with store._connect() as conn:
        before = conn.execute("SELECT COUNT(*) FROM sensor_checks").fetchone()[0]
    for _ in range(5):
        r = cli.post("/api/stress-test", json={"dam_id": "villerest", "scenario": "frozen_sensor"})
        assert r.status_code == 200 and r.json()["persisted"] is False
    with store._connect() as conn:
        after = conn.execute("SELECT COUNT(*) FROM sensor_checks").fetchone()[0]
    assert after == before

    # P2-11: persistent SQLite monthly spend survives new MistralStackClient instance
    c1 = MistralStackClient(api_key="k", monthly_cap_eur=1.0, spend_store=store)
    c1._add_spend(0.42)
    c2 = MistralStackClient(api_key="k", monthly_cap_eur=1.0, spend_store=store)
    assert c2._current_spend() == pytest.approx(0.42, abs=1e-6)

    # P2-15: realized_observations_digest present on scoreboard
    board = store.get_proof_scoreboard()
    assert "realized_observations_digest" in board
    assert len(board["realized_observations_digest"]["sha256"]) == 64
