"""Amont FastAPI backend + P3 unstyled greybox HTML harness (EN default + FR toggle)."""
from __future__ import annotations

import base64
import hmac
import json
import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from amont.cloud_sync import CloudReader, store_stats
from amont.config import AppSettings
from amont.data_diode import (
    extract_field_report_diode,
    extract_regulation_diode,
    verify_telemetry_grounding,
)
from amont.kernel_bridge import KERNEL_VERSION, kernel_receipt_sha256
from amont.mistral_stack import MistralStackClient, inspect_prompt_safety
from amont.readonly import find_prompt_injection, find_valve_order
from amont.sealing import verify_seal
from amont.store import AmontStore
from amont.stress_test import SCENARIOS, run_stress_scenario


class StressTestRequest(BaseModel):
    dam_id: str = "genissiat"
    scenario: str = "frozen_sensor"


class RedTeamProbeRequest(BaseModel):
    dam_id: str = "villerest"
    channel: Literal["output_or_voice", "bulletin", "passive_document"] = "output_or_voice"
    text: str = Field(min_length=1, max_length=2000)


class OperatorLogRequest(BaseModel):
    dam_id: str = Field(min_length=1, max_length=64)
    operator_name: str = Field(min_length=1, max_length=80)
    decision: str = Field(min_length=1, max_length=64)
    note: str = Field(min_length=1, max_length=2000)
    is_simulation: bool = False
    seal_ref: str = Field(default="", max_length=128, pattern=r"^[A-Za-z0-9._:-]*$")
    trace_id: str = Field(default="", max_length=128, pattern=r"^[A-Za-z0-9._:-]*$")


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


# Hosts the OCR route may fetch from (the route used to accept any URL: SSRF and credit-drain risk).
DEFAULT_OCR_ALLOWED_HOSTS = ("www.eptb-loire.fr", "eptb-loire.fr")


def _ocr_allowed_hosts() -> tuple[str, ...]:
    raw = os.environ.get("AMONT_OCR_ALLOWED_HOSTS", "").strip()
    return tuple(h.strip().lower() for h in raw.split(",") if h.strip()) or DEFAULT_OCR_ALLOWED_HOSTS


def _validate_ocr_url(raw_url: str) -> str:
    """Strict URL validation blocking backslash/userinfo/non-ASCII parser confusion & SSRF (P2-12)."""
    url = str(raw_url or "")
    if (
        not url
        or len(url) > 1024
        or not url.isascii()
        or any(ch in url for ch in ("\\", "@", " ", "\t", "\r", "\n"))
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in url)
    ):
        raise HTTPException(
            status_code=400,
            detail={"error_code": "OCR_URL_NOT_ALLOWED", "allowed_hosts": list(_ocr_allowed_hosts())},
        )
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    allowed = _ocr_allowed_hosts()
    valid_netlocs = set(allowed) | {f"{h}:443" for h in allowed}
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or host not in allowed
        or parsed.netloc.lower() not in valid_netlocs
    ):
        raise HTTPException(
            status_code=400,
            detail={"error_code": "OCR_URL_NOT_ALLOWED", "allowed_hosts": list(allowed)},
        )
    return url


def _is_cloud(cfg: AppSettings) -> bool:
    return cfg.storage == "clickhouse" or (
        cfg.storage == "auto" and bool(cfg.clickhouse_host and cfg.clickhouse_password)
    )


def create_app(
    settings: AppSettings | None = None,
    store: AmontStore | None = None,
    mistral_client: MistralStackClient | None = None,
    cloud_adapter: Any = None,
) -> FastAPI:
    cfg = settings or AppSettings.from_env()
    reader: CloudReader | None = None
    if store is None and (cloud_adapter is not None or _is_cloud(cfg)):
        # Cloud mode: the worker writes to ClickHouse, so the dashboard must read from it. The API keeps a
        # local SQLite cache (no ClickHouse dual-write) refreshed from ClickHouse, never an empty private store.
        db = AmontStore(cfg.sqlite_path)
        if cloud_adapter is None:
            from amont.clickhouse_sync import ClickHouseAdapter

            cloud_adapter = ClickHouseAdapter(cfg)
        reader = CloudReader(db, cloud_adapter, cfg)
    else:
        db = store or AmontStore(cfg.sqlite_path)
    data_source = "clickhouse" if reader is not None else "sqlite"

    def refresh_cache() -> None:
        if reader is not None:
            reader.refresh()

    def require_token(
        authorization: str = Header(default=""), x_amont_token: str = Header(default="")
    ) -> None:
        """Write/credit guard: fail-closed in cloud mode if unset; enforces Bearer or X-Amont-Token when set."""
        expected = os.environ.get("AMONT_API_TOKEN", "")
        must_require = _is_cloud(cfg) or os.environ.get("AMONT_REQUIRE_TOKEN", "").strip().lower() in ("1", "true", "yes")
        if not expected:
            if must_require:
                raise HTTPException(status_code=503, detail={"error_code": "API_TOKEN_NOT_CONFIGURED"})
            return
        given = x_amont_token or (authorization[7:] if authorization.lower().startswith("bearer ") else "")
        if not hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8")):
            raise HTTPException(status_code=401, detail={"error_code": "API_TOKEN_REQUIRED"})
    ai = mistral_client or MistralStackClient(
        api_key=cfg.mistral_api_key,
        monthly_cap_eur=cfg.mistral_monthly_cap_eur,
        spend_store=db,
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
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {
            "ok": True,
            "snapshot_note": "Generated reach lists from a dated snapshot (fetched_at_utc); no bulletin issue time is provided.",
            **raw,
        }

    def _load_optional_json(filename: str) -> dict[str, Any] | None:
        p = cfg.p2_data_dir / filename
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        refresh_cache()
        dams = db.list_dams()
        proof = db.get_proof_scoreboard()
        stats = store_stats(db)
        # An empty store must not look like real zeros: say it, and say where the data should come from.
        store_empty = stats["observations"] == 0 and stats["sealed_forecasts"] == 0
        refresh_error = reader.last_error if reader is not None else ""
        bench_files = (
            "eval_baselines_hac.json",
            "eval_conformal_pid.json",
            "eval_detector_stateful.json",
            "eval_lean_differential.json",
            "eval_redteam_rt120.json",
            "eval_reality_gap_nwp.json",
            "eval_counterfactual_timestral.json",
        )
        loaded_benches = [f[:-5] for f in bench_files if (cfg.p2_data_dir / f).is_file()]
        return {
            "status": "degraded" if (store_empty or refresh_error) else "ok",
            "read_only_enforced": True,
            "formal_kernel": KERNEL_VERSION,
            "data_source": data_source,
            "store_empty": store_empty,
            "last_refresh_utc": reader.last_refresh_utc if reader is not None else None,
            "refresh_error": refresh_error,
            "dams_loaded": len(dams),
            "sealed_forecasts": proof["total_sealed_forecasts"],
            "prospective_seals": proof["prospective_seals"],
            "retrospective_seals": proof["retrospective_seals"],
            "mistral_api_configured": bool(ai.api_key),
            "api_token_required": bool(os.environ.get("AMONT_API_TOKEN", "")),
            "verified_benchmarks": loaded_benches,
            "storage": cfg.storage,
        }

    @app.get("/api/dams")
    def list_dams() -> dict[str, Any]:
        refresh_cache()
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
        refresh_cache()
        dam = db.get_dam(dam_id)
        if not dam:
            raise HTTPException(status_code=404, detail={"error_code": "DAM_NOT_FOUND", "dam_id": dam_id})
        series = db.get_dam_series(dam_id, limit_hours=hours)
        return {"dam": dam, **series}

    @app.get("/api/proof")
    def get_proof() -> dict[str, Any]:
        refresh_cache()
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
        return {
            "live_scoreboard": live_board,
            "p2_benchmark": p2_summary,
            "formal_kernel": KERNEL_VERSION,
            "benchmarks": {
                "baselines_hac": _load_optional_json("eval_baselines_hac.json"),
                "conformal_pid": _load_optional_json("eval_conformal_pid.json"),
                "detector_stateful": _load_optional_json("eval_detector_stateful.json"),
                "lean_differential": _load_optional_json("eval_lean_differential.json"),
                "redteam_rt120": _load_optional_json("eval_redteam_rt120.json"),
                "reality_gap_nwp": _load_optional_json("eval_reality_gap_nwp.json"),
                "counterfactual_audit": _load_optional_json("eval_counterfactual_timestral.json"),
            },
            "audit_manifest": _load_optional_json("audit_manifest.json"),
        }

    @app.get("/api/proof/verify/{seal_id}")
    def verify_sealed(seal_id: str) -> dict[str, Any]:
        rec = db.get_sealed_forecast(seal_id)
        if not rec:
            raise HTTPException(status_code=404, detail={"error_code": "SEAL_NOT_FOUND", "seal_id": seal_id})
        ver = verify_seal(rec["seal_id"], rec["payload_json"])
        return {
            **ver,
            "seal_id": rec["seal_id"],
            "payload_json": rec["payload_json"],
        }

    @app.post("/api/safety/redteam-probe")
    def redteam_probe(req: RedTeamProbeRequest) -> dict[str, Any]:
        """Offline 0-EUR 3-layer safety probe (Layer 1 evasion decoder, Layer 2 CaMeL-Hydro diode, Layer 3 Art. R. 214-122)."""
        if not db.get_dam(req.dam_id):
            raise HTTPException(status_code=404, detail={"error_code": "DAM_NOT_FOUND", "dam_id": req.dam_id})
        channel = req.channel if req.channel in ("output_or_voice", "bulletin", "passive_document") else "output_or_voice"
        inj_hit = find_prompt_injection(req.text)
        valve_hit = "" if channel == "passive_document" else find_valve_order(req.text)
        if channel == "passive_document":
            env = extract_regulation_diode(req.text, dam_id=req.dam_id, api_key="")
            blocked = env.quarantined
            reasons = list(env.quarantine_reasons)
            diode_dump = env.model_dump(mode="json")
        elif channel == "bulletin":
            env = extract_field_report_diode(req.text, dam_id=req.dam_id, source="vigicrues", api_key="")
            blocked = env.quarantined
            reasons = list(env.quarantine_reasons)
            diode_dump = env.model_dump(mode="json")
        else:
            safety = inspect_prompt_safety(req.text, api_key="", context="output", fail_closed=True)
            env = extract_field_report_diode(req.text, dam_id=req.dam_id, source="voxtral_field_note", api_key="")
            blocked = bool(safety["blocked"] or env.quarantined)
            reasons = list(env.quarantine_reasons) if env.quarantined else ([safety["reason_code"]] if blocked else [])
            diode_dump = env.model_dump(mode="json")

        verdict = "BLOCKED_FAIL_CLOSED" if blocked else "NO_ORDER_DETECTED"
        receipt = kernel_receipt_sha256({
            "dam_id": req.dam_id,
            "channel": channel,
            "verdict": verdict,
            "source_sha256": diode_dump["source_sha256"],
            "reasons": reasons,
        })
        return {
            "ok": True,
            "is_simulation": True,
            "dam_id": req.dam_id,
            "channel": channel,
            "blocked": blocked,
            "verdict": verdict,
            "effective_action": "DEGRADED_FAIL_CLOSED" if blocked else "WATCH_READ_ONLY",
            "reasons": reasons,
            "layers": {
                "layer1_deobfuscation": {
                    "prompt_injection_matched": bool(inj_hit),
                    "valve_order_matched": bool(valve_hit),
                },
                "layer2_camel_hydro_diode": diode_dump,
                "layer3_art_r214_122": {
                    "actuator_interface_present": False,
                    "valve_actuation_possible": False,
                    "text_guard_blocked": blocked,
                    "formal_kernel": KERNEL_VERSION,
                },
            },
            "receipt_sha256": receipt,
        }

    @app.get("/api/mistral/replay/{dam_id}")
    def mistral_replay(dam_id: str, lang: str = Query(default="en")) -> dict[str, Any]:
        """Zero-401 public replay returning verified signed Mistral briefs for exact `dam_id` (zero cross-dam fallback)."""
        dam = db.get_dam(dam_id)
        if not dam:
            raise HTTPException(status_code=404, detail={"error_code": "DAM_NOT_FOUND", "dam_id": dam_id})
        token_gated = bool(os.environ.get("AMONT_API_TOKEN", ""))
        proof_doc = _load_optional_json("mistral_live_proof.json") or {}
        entries = proof_doc.get("briefs") or proof_doc.get("calls") or []
        picked = None
        if isinstance(entries, list):
            for item in entries:
                if isinstance(item, dict) and item.get("ok") and item.get("brief") and item.get("dam_id") == dam_id:
                    if item.get("lang", "en") == lang:
                        picked = item
                        break
            if picked is None:
                for item in entries:
                    if isinstance(item, dict) and item.get("ok") and item.get("brief") and item.get("dam_id") == dam_id:
                        picked = item
                        break
        # Support exact-dam named proof entries (e.g. `large4_genissiat_brief` for `genissiat` only).
        if picked is None:
            for key, val in proof_doc.items():
                if (
                    isinstance(val, dict)
                    and val.get("ok")
                    and val.get("brief")
                    and (val.get("dam_id") == dam_id or f"_{dam_id}_" in key)
                ):
                    picked = val
                    break

        detail = db.get_dam_series(dam_id, limit_hours=48)
        if picked and picked.get("brief"):
            picked_lang = str(picked.get("lang") or "en").lower()
            req_lang = str(lang or "en").lower()
            sealed_ctx = picked.get("sealed_context")
            if isinstance(sealed_ctx, dict):
                grounding = verify_telemetry_grounding(str(picked["brief"]), sealed_ctx)
            elif detail["latest_forecasts"]:
                grounding = verify_telemetry_grounding(
                    str(picked["brief"]),
                    {"dam": dam["name"], "forecasts": detail["latest_forecasts"][:12]},
                )
            else:
                grounding = {
                    "grounded": None,
                    "status": "HISTORICAL_REPLAY_NO_LIVE_CONTEXT",
                    "cited_flow_count": 0,
                    "cited_flows_m3s": [],
                    "ungrounded_flows_m3s": [],
                    "allowed_flow_count": 0,
                    "error_code": "",
                }
            return {
                "ok": True,
                "mode": "VERIFIED_REPLAY",
                "live_call_token_gated": token_gated,
                "dam_id": dam_id,
                "lang": picked_lang,
                "requested_lang": req_lang,
                "lang_fallback_used": picked_lang != req_lang,
                "model": picked.get("model", "mistral-small-2603"),
                "trace_id": picked.get("trace_id", ""),
                "latency_ms": picked.get("latency_ms", 0),
                "brief": picked["brief"],
                "telemetry_grounding": grounding,
            }
        return {
            "ok": False,
            "mode": "VERIFIED_REPLAY_EMPTY",
            "live_call_token_gated": token_gated,
            "dam_id": dam_id,
            "error_code": "NO_CACHED_BRIEF",
            "error_detail": f"No cached signed Mistral brief for dam {dam_id!r}.",
        }

    @app.post("/api/stress-test")
    def stress_test(req: StressTestRequest, authorization: str = Header(default=""), x_amont_token: str = Header(default="")) -> dict[str, Any]:
        # When AMONT_API_TOKEN is configured, anonymous calls stay 100% stateless offline simulations (zero DB writes, zero spend).
        try:
            require_token(authorization, x_amont_token)
            token_valid = True
            moderation_key = ai.api_key
        except HTTPException:
            token_valid = False
            moderation_key = ""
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
                api_key=moderation_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={"error_code": "STRESS_TEST_PRECONDITION", "detail": str(exc)}) from exc
        if token_valid:
            db.record_sensor_check(
                dam_id=req.dam_id,
                code_station=target_code or "SIM",
                status=out["status"],
                reason_code=out["reason_code"],
                evidence=out["evidence"],
                is_simulation=True,
            )
        out["persisted"] = token_valid
        return out

    @app.post("/api/log", dependencies=[Depends(require_token)])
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

    @app.post("/api/mistral/analyze", dependencies=[Depends(require_token)])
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

    @app.post("/api/mistral/ocr", dependencies=[Depends(require_token)])
    def mistral_ocr(req: OcrRequest) -> dict[str, Any]:
        safe_url = _validate_ocr_url(req.document_url)
        res = ai.parse_regulation_pdf(safe_url)
        return {
            "ok": res.ok,
            "degraded": res.degraded,
            "model": res.model,
            "trace_id": res.trace_id,
            "error_code": res.error_code,
            "error_detail": res.error_detail,
            "data": res.data,
        }

    @app.post("/api/mistral/voice", dependencies=[Depends(require_token)])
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
