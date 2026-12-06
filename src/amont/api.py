"""Amont FastAPI backend + P3 unstyled greybox HTML harness (EN default + FR toggle)."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from amont.config import AppSettings
from amont.mistral_stack import MistralStackClient
from amont.sealing import verify_seal
from amont.store import AmontStore
from amont.stress_test import SCENARIOS, run_stress_scenario


class StressTestRequest(BaseModel):
    dam_id: str = "genissiat"
    scenario: str = "frozen_sensor"


class OperatorLogRequest(BaseModel):
    dam_id: str
    operator_name: str = Field(min_length=1, max_length=80)
    decision: str
    note: str = Field(min_length=1, max_length=2000)
    is_simulation: bool = False
    seal_ref: str = ""
    trace_id: str = ""


class AnalyzeRequest(BaseModel):
    dam_id: str
    lang: str = "en"
    use_large: bool = False


class OcrRequest(BaseModel):
    document_url: str


class VoiceRequest(BaseModel):
    dam_id: str = "genissiat"
    audio_b64: str = Field(min_length=8)
    file_name: str = "field.webm"
    lang: str | None = None


def create_app(
    settings: AppSettings | None = None,
    store: AmontStore | None = None,
    mistral_client: MistralStackClient | None = None,
) -> FastAPI:
    cfg = settings or AppSettings.from_env()
    db = store or AmontStore(cfg.sqlite_path)
    ai = mistral_client or MistralStackClient(
        api_key=cfg.mistral_api_key,
        monthly_cap_eur=cfg.mistral_monthly_cap_eur,
    )

    app = FastAPI(title="Amont — French Dam Hydrology Watch & Forward-Sealed Timestral Benchmark", version="0.1.0")
    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/api/ocr-cache")
    def get_ocr_cache() -> dict[str, Any]:
        docs_p = cfg.p2_data_dir / "ocr_docs_cache.json"
        if docs_p.exists():
            docs = json.loads(docs_p.read_text(encoding="utf-8"))
            v_risk = docs.get("villerest_risk") or {}
            return {"ok": any(d.get("ok") for d in docs.values()), "docs": docs, **v_risk}
        p = cfg.p2_data_dir / "ocr_villerest_cache.json"
        if not p.exists():
            return {"ok": False, "reason": "NO_OCR_CACHE", "docs": {}}
        return {"docs": {"villerest_risk": json.loads(p.read_text(encoding="utf-8"))}, **json.loads(p.read_text(encoding="utf-8"))}

    @app.get("/api/vigicrues")
    def get_vigicrues() -> dict[str, Any]:
        p = cfg.p2_data_dir / "vigicrues_live_cache.json"
        if not p.exists():
            return {"ok": False, "reason": "NO_VIGICRUES_CACHE", "dams": {}}
        return {"ok": True, **json.loads(p.read_text(encoding="utf-8"))}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        dams = db.list_dams()
        proof = db.get_proof_scoreboard()
        return {
            "status": "ok",
            "read_only_enforced": True,
            "dams_loaded": len(dams),
            "sealed_forecasts": proof["total_sealed_forecasts"],
            "mistral_api_configured": bool(ai.api_key),
            "storage": cfg.storage,
        }

    @app.get("/api/dams")
    def list_dams() -> dict[str, Any]:
        dams = db.list_dams()
        items = []
        for d in dams:
            series = db.get_dam_series(d["id"], limit_hours=24)
            target_code = next((s["code_station"] for s in d.get("stations", []) if s.get("role") == "target"), "")
            q_pts = [p for p in series["stations"].get(f"{target_code}_Q", []) if p["value"] is not None]
            latest_q = q_pts[-1] if q_pts else None
            chk = series["latest_sensor_check"]
            items.append({
                "id": d["id"],
                "name": d["name"],
                "river": d["river"],
                "operator": d["operator"],
                "regime": d["regime"],
                "dam_type": d["dam_type"],
                "capacity_hm3": d["capacity_hm3"],
                "lat": d["lat"],
                "lon": d["lon"],
                "target_station": target_code,
                "latest_q_m3s": latest_q["value"] if latest_q else None,
                "latest_ts": latest_q["ts"] if latest_q else None,
                "sensor_status": chk["status"] if chk else "UNKNOWN",
                "has_public_regulation": d.get("regulation", {}).get("has_public_regulation", False),
            })
        return {"count": len(items), "dams": items}

    @app.get("/api/dams/{dam_id}")
    def get_dam_detail(dam_id: str, hours: int = Query(default=168, ge=6, le=720)) -> dict[str, Any]:
        dam = db.get_dam(dam_id)
        if not dam:
            raise HTTPException(status_code=404, detail={"error_code": "DAM_NOT_FOUND", "dam_id": dam_id})
        series = db.get_dam_series(dam_id, limit_hours=hours)
        return {"dam": dam, **series}

    @app.get("/api/proof")
    def get_proof() -> dict[str, Any]:
        live_board = db.get_proof_scoreboard()
        p2_path = cfg.p2_data_dir / "proof_p2_results.json"
        p2_summary = None
        if p2_path.exists():
            raw = json.loads(p2_path.read_text(encoding="utf-8"))
            p2_summary = {
                "checkpoint": raw.get("checkpoint"),
                "grid_start_utc": raw.get("grid_start_utc"),
                "grid_end_utc": raw.get("grid_end_utc"),
                "aggregate": raw.get("aggregate"),
                "caveat_en": "P2 offline backtest uses realized Open-Meteo past_days weather (upper bound). Live sealed runs below measure true NWP forecast error.",
                "caveat_fr": "Le backtest P2 utilise la météo réalisée Open-Meteo past_days (borne haute). Les runs scellés en direct mesurent la vraie erreur sur météo prévue.",
            }
        return {"live_scoreboard": live_board, "p2_benchmark": p2_summary}

    @app.get("/api/proof/verify/{seal_id}")
    def verify_sealed(seal_id: str) -> dict[str, Any]:
        rec = db.get_sealed_forecast(seal_id)
        if not rec:
            raise HTTPException(status_code=404, detail={"error_code": "SEAL_NOT_FOUND", "seal_id": seal_id})
        return verify_seal(rec["seal_id"], rec["payload_json"])

    @app.post("/api/stress-test")
    def stress_test(req: StressTestRequest) -> dict[str, Any]:
        if req.scenario not in SCENARIOS:
            raise HTTPException(status_code=400, detail={"error_code": "UNKNOWN_SCENARIO", "allowed": sorted(SCENARIOS)})
        dam = db.get_dam(req.dam_id)
        if not dam:
            raise HTTPException(status_code=404, detail={"error_code": "DAM_NOT_FOUND", "dam_id": req.dam_id})
        series = db.get_dam_series(req.dam_id, limit_hours=240)
        target_code = next((s["code_station"] for s in dam.get("stations", []) if s.get("role") == "target"), "")
        t_pts = series["stations"].get(f"{target_code}_Q", [])
        t_arr = np.array([np.nan if p["value"] is None else float(p["value"]) for p in t_pts], dtype=np.float64)
        aux_map = {}
        for st in dam.get("stations", []):
            if st.get("grandeur", "Q") == "Q" and st["code_station"] != target_code:
                pts = series["stations"].get(f"{st['code_station']}_Q", [])
                if len(pts) == len(t_pts) and len(pts) > 0:
                    aux_map[st["code_station"]] = np.array([np.nan if p["value"] is None else float(p["value"]) for p in pts], dtype=np.float64)
        try:
            out = run_stress_scenario(
                scenario=req.scenario,
                dam_id=req.dam_id,
                target_series=t_arr,
                aux_series=aux_map,
                api_key=ai.api_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={"error_code": "STRESS_TEST_PRECONDITION", "detail": str(exc)}) from exc
        db.record_sensor_check(
            dam_id=req.dam_id,
            code_station=target_code or "SIM",
            status=out["status"],
            reason_code=out["reason_code"],
            evidence=out["evidence"],
            is_simulation=True,
        )
        return out

    @app.post("/api/log")
    def create_log(req: OperatorLogRequest) -> dict[str, Any]:
        if not db.get_dam(req.dam_id):
            raise HTTPException(status_code=404, detail={"error_code": "DAM_NOT_FOUND", "dam_id": req.dam_id})
        try:
            return db.add_operator_log(
                dam_id=req.dam_id,
                operator_name=req.operator_name,
                decision=req.decision,
                note=req.note,
                is_simulation=req.is_simulation,
                trace_id=req.trace_id,
                seal_ref=req.seal_ref,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"error_code": "READ_ONLY_GUARD_REJECTED", "detail": str(exc)}) from exc

    @app.post("/api/mistral/analyze")
    def mistral_analyze(req: AnalyzeRequest) -> dict[str, Any]:
        dam = db.get_dam(req.dam_id)
        if not dam:
            raise HTTPException(status_code=404, detail={"error_code": "DAM_NOT_FOUND", "dam_id": req.dam_id})
        detail = db.get_dam_series(req.dam_id, limit_hours=48)
        summary_ctx = {
            "dam": dam["name"],
            "river": dam["river"],
            "latest_sensor_check": detail["latest_sensor_check"],
            "regulation": dam.get("regulation"),
            "latest_forecasts_sample": detail["latest_forecasts"][:6],
        }
        res = ai.analyze_dam_situation(dam_name=dam["name"], summary_context=summary_ctx, lang=req.lang, use_large=req.use_large)
        if not res.ok:
            return {
                "ok": False,
                "degraded": True,
                "error_code": res.error_code,
                "error_detail": res.error_detail,
                "model": res.model,
                "trace_id": res.trace_id,
            }
        return {
            "ok": True,
            "degraded": False,
            "model": res.model,
            "trace_id": res.trace_id,
            "latency_ms": res.latency_ms,
            "estimated_cost_eur": res.estimated_cost_eur,
            **res.data,
        }

    @app.post("/api/mistral/ocr")
    def mistral_ocr(req: OcrRequest) -> dict[str, Any]:
        res = ai.parse_regulation_pdf(req.document_url)
        return {
            "ok": res.ok,
            "degraded": res.degraded,
            "model": res.model,
            "trace_id": res.trace_id,
            "error_code": res.error_code,
            "error_detail": res.error_detail,
            "data": res.data,
        }

    @app.post("/api/mistral/voice")
    def mistral_voice(req: VoiceRequest) -> dict[str, Any]:
        try:
            raw_bytes = base64.b64decode(req.audio_b64, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail={"error_code": "INVALID_AUDIO_BASE64", "detail": str(exc)}) from exc
        if len(raw_bytes) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail={"error_code": "AUDIO_TOO_LARGE", "max_bytes": 10 * 1024 * 1024})
        dams = db.list_dams()
        bias = [d["name"] for d in dams] + ["Surjoux", "Chautagne", "Hub'Eau", "Vigicrues", "Ubaye", "Durance"]
        res = ai.transcribe_voice_note(raw_bytes, file_name=req.file_name, context_bias=bias, language=req.lang)
        return {
            "ok": res.ok,
            "degraded": res.degraded,
            "model": res.model,
            "trace_id": res.trace_id,
            "latency_ms": res.latency_ms,
            "error_code": res.error_code,
            "error_detail": res.error_detail,
            "read_only_note": "Transcript pre-fills human shift form only; never executes commands.",
            **res.data,
        }

    @app.get("/.well-known/security.txt")
    def security_txt() -> FileResponse:
        sec_file = static_dir / ".well-known" / "security.txt"
        if not sec_file.is_file():
            raise HTTPException(status_code=404, detail={"error_code": "SECURITY_TXT_MISSING"})
        return FileResponse(str(sec_file), media_type="text/plain; charset=utf-8")

    @app.get("/", response_class=HTMLResponse)
    def greybox_root(lang: str = "en", nocss: int = 0) -> str:
        """P3 Greybox Hybrid Double View (View 1 Synoptic + View 2 Sealed Ledger), mono-safe."""
        index_file = static_dir / "index.html"
        if index_file.is_file():
            html = index_file.read_text(encoding="utf-8")
            if nocss:
                html = html.replace('<link id="p3-css" rel="stylesheet" href="/static/greybox.css">', "")
            return html
        return "<!doctype html><html><body><h1>Amont</h1><p>Static UI missing</p></body></html>"

    return app


app = create_app()
