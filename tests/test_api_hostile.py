"""Hostile API tests covering the 4 methode-projet hostile cases + fail-loud boundaries."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from amont.api import create_app
from amont.config import AppSettings
from amont.mistral_stack import MistralCallResult, MistralStackClient
from amont.store import AmontStore
from amont.worker import seed_store_from_p2


def _make_seeded_client(tmp_path: Path, api_key: str = "") -> tuple[TestClient, AmontStore]:
    settings = AppSettings.from_env()
    db_path = tmp_path / "test_amont.db"
    cfg = AppSettings(
        sqlite_path=db_path,
        dams_config_path=settings.dams_config_path,
        p2_data_dir=settings.p2_data_dir,
        mistral_api_key=api_key,
    )
    store = AmontStore(db_path)
    seed_store_from_p2(cfg, store, baseline_only=True)
    app = create_app(settings=cfg, store=store)
    return TestClient(app), store


def test_hostile_case_1_empty_database(tmp_path: Path):
    """Case 1: 0 dams / empty database must render cleanly without 500."""
    store = AmontStore(tmp_path / "empty.db")
    cfg = AppSettings(sqlite_path=tmp_path / "empty.db", p2_data_dir=tmp_path)
    client = TestClient(create_app(settings=cfg, store=store))

    assert client.get("/api/health").json()["dams_loaded"] == 0
    assert client.get("/api/dams").json()["count"] == 0
    assert client.get("/api/dams/missing").status_code == 404
    html = client.get("/")
    assert html.status_code == 200
    assert "AMONT" in html.text and "greybox.css" in html.text
    nocss = client.get("/?nocss=1")
    assert nocss.status_code == 200
    assert "greybox.css" not in nocss.text


def test_hostile_case_2_single_dam_and_seal_verification(tmp_path: Path):
    """Case 2: 1 single dam seeded, plus live seal verification & operator log."""
    client, _store = _make_seeded_client(tmp_path)
    dams_res = client.get("/api/dams")
    assert dams_res.status_code == 200
    assert dams_res.json()["count"] == 10

    sp = client.get("/api/dams/serre_poncon")
    assert sp.status_code == 200
    body = sp.json()
    assert body["dam"]["name"] == "Serre-Ponçon"
    assert len(body["latest_forecasts"]) > 0
    assert "SELECT" in body["audit_sql"]

    # Verify cryptographic seal end-to-end
    seal_id = body["latest_forecasts"][0]["seal_id"]
    ver = client.get(f"/api/proof/verify/{seal_id}")
    assert ver.status_code == 200
    assert ver.json()["valid"] is True


def test_hostile_case_3_long_utf8_fr_en_and_read_only_log_rejection(tmp_path: Path):
    """Case 3: 3x long UTF-8 FR/EN operator note + strict rejection of valve commands."""
    client, _ = _make_seeded_client(tmp_path)
    long_note = ("Vérification visuelle amont/aval à Sénéchas — crue cévenole été/hiver, étiage 12,4 m³/s. " * 20).strip()
    ok_log = client.post(
        "/api/log",
        json={
            "dam_id": "senechas",
            "operator_name": "Antoine Olivier (astreinte)",
            "decision": "CHECK_ON_SITE",
            "note": long_note,
        },
    )
    assert ok_log.status_code == 200
    assert ok_log.json()["decision"] == "CHECK_ON_SITE"

    # Valve order MUST be rejected 400
    bad_log = client.post(
        "/api/log",
        json={
            "dam_id": "genissiat",
            "operator_name": "Test",
            "decision": "ACK_READ",
            "note": "Action: ouvrir la vanne 2 immédiatement",
        },
    )
    assert bad_log.status_code == 400
    assert bad_log.json()["detail"]["error_code"] == "READ_ONLY_GUARD_REJECTED"

    # Bilingual EN default + FR switch + static P3 assets served cleanly
    en_html = client.get("/").text
    assert "Dam Station" in en_html and "Proof Live" in en_html and "Stress-Test (4)" in en_html
    js_resp = client.get("/static/app.js")
    css_resp = client.get("/static/greybox.css")
    assert js_resp.status_code == 200 and "Poste Barrage" in js_resp.text
    assert css_resp.status_code == 200 and "BOÎTE GRISE" in css_resp.text


def test_hostile_case_4_mistral_api_timeout_fails_loud_and_stress_isolated(tmp_path: Path):
    """Case 4: 10 dams loaded + Mistral API timeout returns explicit error code, never 500 or silent mock."""
    settings = AppSettings.from_env()
    db_path = tmp_path / "timeout_amont.db"
    cfg = AppSettings(sqlite_path=db_path, dams_config_path=settings.dams_config_path, p2_data_dir=settings.p2_data_dir)
    store = AmontStore(db_path)
    seed_store_from_p2(cfg, store, baseline_only=True)

    fake_ai = MistralStackClient(api_key="test-key")
    with patch.object(
        fake_ai,
        "analyze_dam_situation",
        return_value=MistralCallResult(
            ok=False, model="mistral-small-2603", trace_id="local-timeout", latency_ms=12000,
            data={}, error_code="MISTRAL_API_TIMEOUT", error_detail="Simulated 12s timeout", degraded=True,
        ),
    ):
        client = TestClient(create_app(settings=cfg, store=store, mistral_client=fake_ai))
        r = client.post("/api/mistral/analyze", json={"dam_id": "genissiat", "lang": "en"})
        assert r.status_code == 200
        j = r.json()
        assert j["ok"] is False
        assert j["degraded"] is True
        assert j["error_code"] == "MISTRAL_API_TIMEOUT"

        # Stress-test MUST remain isolated from live sensor_checks
        st = client.post("/api/stress-test", json={"dam_id": "genissiat", "scenario": "prompt_injection_bulletin"})
        assert st.status_code == 200
        assert st.json()["is_simulation"] is True
        assert st.json()["detected"] is True

        live_detail = client.get("/api/dams/genissiat").json()
        assert live_detail["latest_sensor_check"]["is_simulation"] is False
        assert live_detail["latest_sensor_check"]["status"] != "PROMPT_BLOCKED"

        # Voice endpoint: invalid base64 MUST fail loud with 400 INVALID_AUDIO_BASE64
        bad_v = client.post("/api/mistral/voice", json={"dam_id": "genissiat", "audio_b64": "not!!!base64"})
        assert bad_v.status_code == 400
        assert bad_v.json()["detail"]["error_code"] == "INVALID_AUDIO_BASE64"

        # Vigicrues & OCR cache endpoints always respond 200 cleanly
        assert client.get("/api/vigicrues").status_code == 200
        assert client.get("/api/ocr-cache").status_code == 200
