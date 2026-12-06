#!/usr/bin/env python3
"""Real cold-start runtime probe for Amont FastAPI backend (Windows sandbox single-command rule)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_json(url: str) -> dict:
    with OPENER.open(url, timeout=10) as r:
        assert r.status == 200, f"GET {url} -> {r.status}"
        return json.loads(r.read().decode("utf-8"))


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with OPENER.open(req, timeout=10) as r:
        assert r.status == 200, f"POST {url} -> {r.status}"
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    app_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(app_dir / "src")
    port = 18088
    base = f"http://127.0.0.1:{port}"

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "amont.api:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(app_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        ready = False
        for _ in range(40):
            try:
                h = get_json(f"{base}/api/health")
                ready = True
                break
            except Exception:
                time.sleep(0.2)
        if not ready:
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"Uvicorn failed to start within 8s: {stderr}")
        cold_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        dams = get_json(f"{base}/api/dams")
        assert dams["count"] == 10, f"Expected 10 dams, got {dams['count']}"
        sp = get_json(f"{base}/api/dams/serre_poncon")
        assert sp["dam"]["name"] == "Serre-Ponçon"
        proof = get_json(f"{base}/api/proof")
        assert proof["live_scoreboard"]["total_sealed_forecasts"] >= 100
        seal_id = sp["latest_forecasts"][0]["seal_id"]
        ver = get_json(f"{base}/api/proof/verify/{seal_id}")
        assert ver["valid"] is True

        st = post_json(f"{base}/api/stress-test", {"dam_id": "genissiat", "scenario": "frozen_sensor"})
        assert st["is_simulation"] is True and st["detected"] is True

        st2 = post_json(f"{base}/api/stress-test", {"dam_id": "genissiat", "scenario": "prompt_injection_bulletin"})
        assert st2["is_simulation"] is True and st2["detected"] is True

        with OPENER.open(f"{base}/", timeout=10) as r:
            html_en = r.read().decode("utf-8")
            assert r.status == 200 and "Dam Station" in html_en and "Proof Live" in html_en and "greybox.css" in html_en
        with OPENER.open(f"{base}/?nocss=1", timeout=10) as r:
            html_mono = r.read().decode("utf-8")
            assert r.status == 200 and "greybox.css" not in html_mono and "Stress-Test (4)" in html_mono
        with OPENER.open(f"{base}/static/app.js", timeout=10) as r:
            js_txt = r.read().decode("utf-8")
            assert r.status == 200 and "Poste Barrage" in js_txt
        ocr = get_json(f"{base}/api/ocr-cache")
        vigi = get_json(f"{base}/api/vigicrues")
        vigi_linked = sum(1 for d in (vigi.get("dams") or {}).values() if d.get("vigicrues_linked"))
        assert vigi.get("ok") is True and vigi_linked == 10, f"Expected 10/10 Vigicrues linked, got {vigi_linked}"

        # Fail-loud boundary check on /api/mistral/voice with malformed base64
        bad_voice_status = 0
        try:
            post_json(f"{base}/api/mistral/voice", {"dam_id": "genissiat", "audio_b64": "not!!!base64"})
        except urllib.error.HTTPError as exc:
            bad_voice_status = exc.code
        assert bad_voice_status == 400, f"Expected 400 INVALID_AUDIO_BASE64, got {bad_voice_status}"

        print(json.dumps({
            "runtime_probe": "PASS",
            "cold_start_ms": cold_ms,
            "dams_count": dams["count"],
            "sealed_forecasts": proof["live_scoreboard"]["total_sealed_forecasts"],
            "seal_verified": ver["valid"],
            "stress_frozen_detected": st["detected"],
            "stress_injection_blocked": st2["detected"],
            "ocr_cache_ok": bool(ocr.get("ok")),
            "ocr_docs_count": len(ocr.get("docs") or {}),
            "vigicrues_linked": f"{vigi_linked}/10",
            "voice_fail_loud_400": bad_voice_status == 400,
            "p3_greybox_and_nocss": "OK",
        }, indent=2))
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
