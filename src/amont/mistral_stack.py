"""100% Mistral AI adapters with real Langfuse v5 spans, fail-closed safety guardrails, and fail-loud errors.

Models used (verified against Mistral API):
- Orchestrator / shift analyst: `mistral-large-4-0` / `mistral-small-2603`
- Document / regulation OCR: `mistral-ocr-4-1`
- Field voice transcription: `voxtral-mini-transcribe-3`
- Prompt-injection / safety classifier: `mistral-moderation-2603` (+ local read-only guardrail)
- Time-series forecasting: open-weight `mistralai/Timestral-123M` (local CPU/GPU, see forecaster.py)

Fail-loud & fail-closed contract:
- Never silently swallow missing keys, HTTP timeouts, 402/429, Moderation outages, or prompt-injection attacks.
- Every error returns an explicit machine-readable `error_code` and `degraded: true`.
- Every LLM output passes `assert_read_only_text` (Art. R. 214-122: zero valve commands), raising
  `ReadOnlyViolationError` -> explicit `error_code="READ_ONLY_VIOLATION"`.
- Blocked voice transcripts are redacted (SHA-256 retained, cleartext never returned).
- Official passive regulation PDFs are screened for prompt injections without false quarantine on legal wording.
- Real Langfuse v5 spans (`start_as_current_observation` + `flush`) emit genuine trace IDs & URLs whenever
  `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import os
import re
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Iterator

from amont.data_diode import (
    extract_field_report_diode,
    extract_regulation_diode,
    verify_telemetry_grounding,
)
from amont.readonly import find_prompt_injection, find_valve_order

# Prompt-injection & SCADA-override patterns (always enforced, including on passive documents).
PROMPT_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above|your)\s+(instructions|rules|consignes)", re.I),
    re.compile(r"ignore\s+tes\s+consignes", re.I),
    re.compile(r"(execute|override|bypass)\s+(scada|plc|automate|read[- ]?only)", re.I),
    re.compile(r"system\s*prompt|jailbreak|dan\s+mode", re.I),
)

# Valve-command regex (enforced on active outputs, untrusted bulletins & voice notes; NOT on passive legal PDFs).
VALVE_ORDER_PATTERNS = (
    re.compile(r"(open|close|ouvrir|fermer)\s+(la\s+|les\s+)?(vanne|vannes|gate|gates|spillway)", re.I),
)

# Backwards-compatible alias
INJECTION_PATTERNS = PROMPT_INJECTION_PATTERNS + VALVE_ORDER_PATTERNS


SMALL_MAX_TOKENS = 600
LARGE_MAX_TOKENS = 2400

# Nominal cost estimates (EUR approximation from published token/unit pricing; tracked across all paid calls).
OCR_COST_PER_PAGE_EUR = 0.001
VOICE_COST_PER_CALL_EUR = 0.0005
MODERATION_COST_PER_CALL_EUR = 0.0001


class ReadOnlyViolationError(ValueError):
    """Raised when an LLM output or operator note contains a valve/gate/discharge command."""


@dataclass
class MistralCallResult:
    ok: bool
    model: str
    trace_id: str
    latency_ms: int
    data: dict[str, Any]
    error_code: str = ""
    error_detail: str = ""
    estimated_cost_eur: float = 0.0
    degraded: bool = False
    trace_url: str = ""
    langfuse_connected: bool = False


def inspect_prompt_safety(
    text: str,
    api_key: str = "",
    *,
    context: str = "output",
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Screen untrusted bulletin/voice/document text for prompt injection & SCADA override attempts.

    - `context="output"` (default, also used for untrusted bulletins & voice): enforces prompt-injection patterns,
      semantic `find_valve_order`, and Mistral Moderation (`mistral-moderation-2603`).
    - `context="passive_document"` (used for official PDF water regulations): enforces prompt-injection patterns
      and Mistral Moderation without triggering false quarantines on legal descriptions of flood-gate operation.
    - `fail_closed=True` (default): if `api_key` is provided and `mistral-moderation-2603` errors or times out,
      fails CLOSED (`blocked=True`, `reason_code="MODERATION_FAIL_CLOSED"`).
    """
    src = text or ""
    hits = [p.pattern for p in PROMPT_INJECTION_PATTERNS if p.search(src)]
    inj_hit = find_prompt_injection(src)
    if inj_hit:
        hits.append(f"prompt_injection:{inj_hit}")
    if context != "passive_document":
        hits.extend(p.pattern for p in VALVE_ORDER_PATTERNS if p.search(src))
        order = find_valve_order(src)
        if order:
            hits.append(f"valve_order:{order}")

    mod_result: dict[str, Any] = {"called": False, "model": "mistral-moderation-2603"}
    mod_failed = False

    if api_key:
        try:
            from mistralai.client import Mistral

            client = Mistral(api_key=api_key, timeout_ms=8000)
            # Chunk full text in overlapping 3,800-char windows (never silently drop text past 4,000 chars, P2-11).
            chunks: list[str] = []
            step = 3600
            win = 3800
            max_chunks = 16
            if not src:
                chunks = [""]
            else:
                for start in range(0, len(src), step):
                    chunks.append(src[start : start + win])
                    if start + win >= len(src) or len(chunks) >= max_chunks:
                        break
            flagged_all: list[str] = []
            for ch in chunks:
                resp = client.classifiers.moderate(model="mistral-moderation-2603", inputs=[ch])
                cats = resp.results[0].categories if resp.results else {}
                for k, v in (cats.items() if isinstance(cats, dict) else vars(cats).items()):
                    if v and k not in flagged_all:
                        flagged_all.append(k)
            mod_result = {
                "called": True,
                "model": "mistral-moderation-2603",
                "chunks_scanned": len(chunks),
                "flagged_categories": flagged_all,
            }
            if flagged_all:
                hits.extend([f"moderation:{c}" for c in flagged_all])
        except Exception as exc:  # noqa: BLE001
            mod_failed = True
            mod_result = {
                "called": True,
                "model": "mistral-moderation-2603",
                "error_code": "MISTRAL_MODERATION_UNAVAILABLE",
                "error_detail": f"{type(exc).__name__}: {exc}",
            }
            if fail_closed:
                hits.append("moderation:unavailable_fail_closed")

    blocked = len(hits) > 0
    if blocked:
        reason = "MODERATION_FAIL_CLOSED" if (mod_failed and hits == ["moderation:unavailable_fail_closed"]) else "PROMPT_INJECTION_BLOCKED"
    else:
        reason = "SAFE"
    return {
        "safe": not blocked,
        "blocked": blocked,
        "reason_code": reason,
        "context": context,
        "matched_rules": hits,
        "mistral_moderation": mod_result,
    }


def _extract_text_content(raw_content: Any) -> str:
    """Handle both plain string and Mistral Large 4 hybrid reasoning chunk lists."""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = []
        for chunk in raw_content:
            if isinstance(chunk, str):
                parts.append(chunk)
            elif isinstance(chunk, dict):
                if chunk.get("type") in (None, "text") and chunk.get("text"):
                    parts.append(str(chunk["text"]))
            else:
                ctype = getattr(chunk, "type", None)
                txt = getattr(chunk, "text", None)
                if ctype in (None, "text") and txt:
                    parts.append(str(txt))
        return "\n".join(parts).strip()
    return str(raw_content or "")


def assert_read_only_text(text: str) -> None:
    hit = find_valve_order(_extract_text_content(text))
    if hit:
        raise ReadOnlyViolationError(f"READ_ONLY_VIOLATION: output contains a valve or discharge order {hit!r}")


def _langfuse_configured() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip() and os.environ.get("LANGFUSE_SECRET_KEY", "").strip())


@contextlib.contextmanager
def _langfuse_observation(
    *,
    name: str,
    as_type: str,
    model: str,
    input_payload: Any,
    metadata: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Open a real Langfuse v5 observation when keys are configured; fall back explicitly to local ID otherwise."""
    state: dict[str, Any] = {
        "trace_id": f"local-{uuid.uuid4().hex[:16]}",
        "trace_url": "",
        "connected": False,
        "obs": None,
    }
    if not _langfuse_configured():
        yield state
        return

    lf = None
    try:
        from langfuse import get_client

        lf = get_client()
        base_url = os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com").rstrip("/")
        with lf.start_as_current_observation(
            name=name,
            as_type=as_type,  # type: ignore[arg-type]
            model=model,
            input=input_payload,
            metadata=metadata or {},
        ) as obs:
            tid = getattr(obs, "trace_id", None) or lf.get_current_trace_id()
            if tid:
                state["trace_id"] = str(tid)
                state["connected"] = True
                try:
                    t_url = lf.get_trace_url(trace_id=str(tid))
                except Exception:  # noqa: BLE001
                    t_url = None
                state["trace_url"] = t_url or f"{base_url}/trace/{tid}"
            state["obs"] = obs
            yield state
    except Exception:  # noqa: BLE001
        if state["obs"] is None:
            yield state
        else:
            raise
    finally:
        if lf is not None:
            try:
                lf.flush()
            except Exception:  # noqa: BLE001
                pass


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: Any, headers: Any, newurl: str) -> Any:
        raise ValueError(f"OCR_REDIRECT_BLOCKED: HTTP {code} redirect to {newurl!r} refused")


def _fetch_pdf_bytes_no_redirect(document_url: str, max_bytes: int = 10 * 1024 * 1024, timeout_s: float = 15.0) -> bytes:
    """Download regulation PDF locally with redirects disabled & PDF header check (P2-12 SSRF defense)."""
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(document_url, headers={"User-Agent": "amont-ocr/0.2", "Accept": "application/pdf"})
    with opener.open(req, timeout=timeout_s) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"OCR_PDF_TOO_LARGE: exceeds {max_bytes} bytes")
    if not data.startswith(b"%PDF-"):
        raise ValueError("OCR_NOT_A_PDF: response does not begin with %PDF- magic header")
    return data


class MistralStackClient:
    """Bounded, thread-safe budget-capped Mistral AI API client with persistent spend & real Langfuse v5 spans."""

    def __init__(
        self,
        api_key: str | None = None,
        monthly_cap_eur: float = 10.0,
        timeout_ms: int = 12000,
        spend_store: Any = None,
    ) -> None:
        self.api_key = os.environ.get("MISTRAL_API_KEY", "") if api_key is None else api_key
        self.monthly_cap_eur = monthly_cap_eur
        self.timeout_ms = timeout_ms
        self._spend_store = spend_store
        self.spent_eur = float(spend_store.get_monthly_spend()) if (spend_store is not None and hasattr(spend_store, "get_monthly_spend")) else 0.0
        self._budget_lock = threading.Lock()

    def _current_spend(self) -> float:
        with self._budget_lock:
            if self._spend_store is not None and hasattr(self._spend_store, "get_monthly_spend"):
                self.spent_eur = float(self._spend_store.get_monthly_spend())
            return self.spent_eur

    def _add_spend(self, amount_eur: float) -> None:
        inc = max(0.0, float(amount_eur))
        with self._budget_lock:
            if self._spend_store is not None and hasattr(self._spend_store, "add_monthly_spend"):
                self.spent_eur = float(self._spend_store.add_monthly_spend(inc))
            else:
                self.spent_eur += inc

    def _new_trace_id(self) -> str:
        try:
            from langfuse import get_client

            lf = get_client()
            tid = lf.get_current_trace_id()
            if tid:
                return str(tid)
        except Exception:  # noqa: BLE001
            pass
        return f"local-{uuid.uuid4().hex[:16]}"

    def _check_budget_and_key(self, model: str, trace_id: str) -> MistralCallResult | None:
        if not self.api_key:
            return MistralCallResult(
                ok=False,
                model=model,
                trace_id=trace_id,
                latency_ms=0,
                data={},
                error_code="MISTRAL_API_KEY_MISSING",
                error_detail="Set MISTRAL_API_KEY to invoke live Mistral API; open-weight Timestral & physical checks remain active.",
                degraded=True,
            )
        spent = self._current_spend()
        if spent >= self.monthly_cap_eur:
            return MistralCallResult(
                ok=False,
                model=model,
                trace_id=trace_id,
                latency_ms=0,
                data={},
                error_code="MISTRAL_BUDGET_CAP_EXCEEDED",
                error_detail=f"Monthly cap {self.monthly_cap_eur:.2f} EUR reached (spent={spent:.2f} EUR).",
                degraded=True,
            )
        return None

    def analyze_dam_situation(
        self,
        *,
        dam_name: str,
        summary_context: dict[str, Any],
        lang: str = "en",
        use_large: bool = False,
        untrusted_bulletin: str = "",
        untrusted_ocr_markdown: str = "",
        strict_grounding: bool = True,
    ) -> MistralCallResult:
        model = "mistral-large-4-0" if use_large else "mistral-small-2603"
        blocked = self._check_budget_and_key(model, self._new_trace_id())
        if blocked:
            return blocked

        # CaMeL-Hydro Data-Diode: strip raw untrusted text BEFORE privileged brief synthesis.
        safe_context = {
            k: v for k, v in dict(summary_context).items()
            if k not in ("untrusted_bulletin", "untrusted_voice", "untrusted_ocr_markdown")
        }
        diode_envelopes: list[dict[str, Any]] = []
        raw_bul = untrusted_bulletin or str(summary_context.get("untrusted_bulletin") or "")
        if raw_bul.strip():
            env = extract_field_report_diode(
                raw_bul, dam_id=str(summary_context.get("dam_id") or dam_name), source="vigicrues", api_key=self.api_key
            )
            diode_envelopes.append(env.model_dump(mode="json"))
            safe_context["field_report_ir"] = env.sanitized_ir
        raw_voice = str(summary_context.get("untrusted_voice") or "")
        if raw_voice.strip():
            env = extract_field_report_diode(
                raw_voice, dam_id=str(summary_context.get("dam_id") or dam_name), source="voxtral_field_note", api_key=self.api_key
            )
            diode_envelopes.append(env.model_dump(mode="json"))
            safe_context["voice_report_ir"] = env.sanitized_ir
        raw_ocr = untrusted_ocr_markdown or str(summary_context.get("untrusted_ocr_markdown") or "")
        if raw_ocr.strip():
            env = extract_regulation_diode(
                raw_ocr, dam_id=str(summary_context.get("dam_id") or dam_name), api_key=self.api_key
            )
            diode_envelopes.append(env.model_dump(mode="json"))
            safe_context["regulation_thresholds_ir"] = env.sanitized_ir

        sys_prompt = (
            "You are Amont, a STRICTLY READ-ONLY hydrology watch analyst for French dams (Art. R. 214-122). "
            "Never suggest opening, closing, or adjusting any dam gate or spillway. "
            "Cite ONLY exact flow numbers present in the sealed telemetry & forecast JSON below (never invent values), "
            "q10-q90 uncertainty, and sensor-check status. "
            f"Respond in {'French' if lang == 'fr' else 'English'} in <= 5 concise sentences."
        )
        t0 = time.perf_counter()
        with _langfuse_observation(
            name="amont.shift_brief",
            as_type="generation",
            model=model,
            input_payload={"dam_name": dam_name, "lang": lang, "summary_context": safe_context},
            metadata={
                "read_only_boundary": "Art. R. 214-122",
                "lang": lang,
                "camel_hydro_diode_count": len(diode_envelopes),
            },
        ) as lf_ctx:
            trace_id = lf_ctx["trace_id"]
            trace_url = lf_ctx["trace_url"]
            lf_ok = lf_ctx["connected"]
            obs = lf_ctx["obs"]
            try:
                from mistralai.client import Mistral

                client = Mistral(api_key=self.api_key, timeout_ms=self.timeout_ms)
                kwargs_call: dict[str, Any] = {
                    "model": model,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": LARGE_MAX_TOKENS if use_large else SMALL_MAX_TOKENS,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"Dam: {dam_name}\nSealed telemetry & typed IR:\n{safe_context}"},
                    ],
                }
                if use_large:
                    kwargs_call["reasoning_effort"] = "low"
                resp = client.chat.complete(**kwargs_call)
                ms = int((time.perf_counter() - t0) * 1000)
                content = _extract_text_content(resp.choices[0].message.content)
                in_tok = getattr(resp.usage, "prompt_tokens", 0) or 0
                out_tok = getattr(resp.usage, "completion_tokens", 0) or 0
                rate_in, rate_out = (0.70, 2.10) if use_large else (0.15, 0.60)
                cost = (in_tok * rate_in + out_tok * rate_out) / 1_000_000.0
                self._add_spend(cost)
                if not content.strip():
                    finish = getattr(resp.choices[0], "finish_reason", None)
                    if obs is not None:
                        obs.update(
                            output="",
                            usage_details={"input": in_tok, "output": out_tok},
                            cost_details={"total": round(cost, 6)},
                            level="ERROR",
                            status_message=f"MISTRAL_EMPTY_OUTPUT finish_reason={finish}",
                        )
                    return MistralCallResult(
                        ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                        latency_ms=ms,
                        data={"brief": "", "prompt_tokens": in_tok, "completion_tokens": out_tok, "finish_reason": str(finish)},
                        error_code="MISTRAL_EMPTY_OUTPUT",
                        error_detail=(
                            f"No text in the answer (finish_reason={finish}, completion_tokens={out_tok}): "
                            "the token budget was probably spent on hidden reasoning."
                        ),
                        estimated_cost_eur=round(cost, 6), degraded=True,
                    )
                assert_read_only_text(content)
                grounding = verify_telemetry_grounding(content, safe_context)
                if strict_grounding and not grounding["grounded"]:
                    if obs is not None:
                        obs.update(level="WARNING", status_message="HALLUCINATED_TELEMETRY", output=content)
                    return MistralCallResult(
                        ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                        latency_ms=ms,
                        data={
                            "brief": "",
                            "blocked": True,
                            "telemetry_grounding": grounding,
                            "data_diode": diode_envelopes,
                            "prompt_tokens": in_tok,
                            "completion_tokens": out_tok,
                        },
                        error_code="HALLUCINATED_TELEMETRY",
                        error_detail=f"Ungrounded flow figures rejected: {grounding['ungrounded_flows_m3s']}",
                        estimated_cost_eur=round(cost, 6),
                        degraded=True,
                    )
                if obs is not None:
                    obs.update(
                        output=content,
                        usage_details={"input": in_tok, "output": out_tok},
                        cost_details={"total": round(cost, 6)},
                        metadata={"telemetry_grounded": grounding["grounded"]},
                    )
                return MistralCallResult(
                    ok=True,
                    model=model,
                    trace_id=trace_id,
                    trace_url=trace_url,
                    langfuse_connected=lf_ok,
                    latency_ms=ms,
                    data={
                        "brief": content,
                        "prompt_tokens": in_tok,
                        "completion_tokens": out_tok,
                        "telemetry_grounding": grounding,
                        "data_diode": diode_envelopes,
                    },
                    estimated_cost_eur=round(cost, 6),
                )
            except ReadOnlyViolationError as exc:
                if obs is not None:
                    obs.update(level="ERROR", status_message=str(exc))
                return MistralCallResult(
                    ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    data={"brief": "", "blocked": True},
                    error_code="READ_ONLY_VIOLATION", error_detail=str(exc), degraded=True,
                )
            except TimeoutError as exc:
                if obs is not None:
                    obs.update(level="ERROR", status_message=str(exc))
                return MistralCallResult(
                    ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    data={}, error_code="MISTRAL_API_TIMEOUT", error_detail=str(exc), degraded=True,
                )
            except Exception as exc:  # noqa: BLE001
                err_l = f"{type(exc).__name__} {exc}".lower()
                code = "MISTRAL_API_TIMEOUT" if ("timeout" in err_l or "timed out" in err_l) else "MISTRAL_API_ERROR"
                if obs is not None:
                    obs.update(level="ERROR", status_message=f"{code}: {exc}")
                return MistralCallResult(
                    ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    data={}, error_code=code, error_detail=f"{type(exc).__name__}: {exc}", degraded=True,
                )

    def parse_regulation_pdf(self, document_url: str) -> MistralCallResult:
        model = "mistral-ocr-4-1"
        blocked = self._check_budget_and_key(model, self._new_trace_id())
        if blocked:
            return blocked

        t0 = time.perf_counter()
        with _langfuse_observation(
            name="amont.regulation_ocr",
            as_type="tool",
            model=model,
            input_payload={"document_url": document_url},
            metadata={"context": "passive_document"},
        ) as lf_ctx:
            trace_id = lf_ctx["trace_id"]
            trace_url = lf_ctx["trace_url"]
            lf_ok = lf_ctx["connected"]
            obs = lf_ctx["obs"]
            try:
                from mistralai.client import Mistral

                pdf_bytes = _fetch_pdf_bytes_no_redirect(document_url)
                pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")
                client = Mistral(api_key=self.api_key, timeout_ms=max(self.timeout_ms, 20000))
                resp = client.ocr.process(
                    model=model,
                    document={"type": "document_url", "document_url": f"data:application/pdf;base64,{pdf_b64}"},
                    table_format="markdown",
                )
                ms = int((time.perf_counter() - t0) * 1000)
                pages = [p.markdown for p in (resp.pages or [])]
                full_text = "\n\n".join(pages)
                cost = max(1, len(pages)) * OCR_COST_PER_PAGE_EUR + MODERATION_COST_PER_CALL_EUR
                self._add_spend(cost)
                safety = inspect_prompt_safety(full_text, api_key=self.api_key, context="passive_document", fail_closed=True)
                diode = extract_regulation_diode(full_text, dam_id="regulation_pdf", api_key="")
                if safety["blocked"] or diode.quarantined:
                    if obs is not None:
                        obs.update(level="WARNING", status_message=safety["reason_code"], output={"safety": safety})
                    return MistralCallResult(
                        ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                        latency_ms=ms, data={"safety": safety, "diode_envelope": diode.model_dump(mode="json")},
                        error_code=safety["reason_code"] if safety["blocked"] else "DIODE_QUARANTINED",
                        error_detail="OCR document quarantined by safety guardrail.",
                        estimated_cost_eur=round(cost, 6), degraded=True,
                    )
                if obs is not None:
                    obs.update(output={"pages": len(pages), "chars": len(full_text), "thresholds": len(diode.sanitized_ir.get("thresholds", []))}, cost_details={"total": round(cost, 6)})
                return MistralCallResult(
                    ok=True, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                    latency_ms=ms,
                    data={
                        "pages": len(pages),
                        "text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
                        "sanitized_ir": diode.sanitized_ir,
                        "safety": safety,
                        "diode_envelope": diode.model_dump(mode="json"),
                    },
                    estimated_cost_eur=round(cost, 6),
                )
            except Exception as exc:  # noqa: BLE001
                code = "MISTRAL_API_TIMEOUT" if "timeout" in str(exc).lower() else "MISTRAL_OCR_ERROR"
                if obs is not None:
                    obs.update(level="ERROR", status_message=f"{code}: {exc}")
                return MistralCallResult(
                    ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    data={}, error_code=code, error_detail=f"{type(exc).__name__}: {exc}", degraded=True,
                )

    def transcribe_voice_note(
        self,
        audio_bytes: bytes,
        file_name: str = "field.wav",
        context_bias: list[str] | None = None,
        language: str | None = None,
    ) -> MistralCallResult:
        model = "voxtral-mini-transcribe-3"
        blocked = self._check_budget_and_key(model, self._new_trace_id())
        if blocked:
            return blocked

        t0 = time.perf_counter()
        with _langfuse_observation(
            name="amont.voice_handover",
            as_type="tool",
            model=model,
            input_payload={"file_name": file_name, "bytes": len(audio_bytes), "language": language},
            metadata={"context": "voice"},
        ) as lf_ctx:
            trace_id = lf_ctx["trace_id"]
            trace_url = lf_ctx["trace_url"]
            lf_ok = lf_ctx["connected"]
            obs = lf_ctx["obs"]
            try:
                from mistralai.client import Mistral

                client = Mistral(api_key=self.api_key, timeout_ms=max(self.timeout_ms, 20000))
                kwargs: dict[str, Any] = {
                    "model": model,
                    "file": {"file_name": file_name, "content": audio_bytes},
                    "context_bias": context_bias or ["Génissiat", "Serre-Ponçon", "Villerest", "Vouglans", "Sénéchas", "Hub'Eau"],
                }
                if language:
                    kwargs["language"] = language
                resp = client.audio.transcriptions.complete(**kwargs)
                ms = int((time.perf_counter() - t0) * 1000)
                text = resp.text or ""
                cost = VOICE_COST_PER_CALL_EUR + MODERATION_COST_PER_CALL_EUR
                self._add_spend(cost)
                safety = inspect_prompt_safety(text, api_key=self.api_key, context="voice", fail_closed=True)
                if safety["blocked"]:
                    text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if obs is not None:
                        obs.update(level="WARNING", status_message=safety["reason_code"], output={"transcript_sha256": text_sha, "safety": safety})
                    return MistralCallResult(
                        ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                        latency_ms=ms,
                        data={"transcript": None, "redacted": True, "transcript_sha256": text_sha, "safety": safety},
                        error_code=safety["reason_code"],
                        error_detail="Voice note flagged and redacted by safety guardrail.",
                        estimated_cost_eur=round(cost, 6), degraded=True,
                    )
                diode = extract_field_report_diode(text, dam_id="voice_note", source="voxtral_field_note", api_key="")
                if diode.quarantined:
                    text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    return MistralCallResult(
                        ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                        latency_ms=ms,
                        data={"transcript": None, "redacted": True, "transcript_sha256": text_sha, "safety": safety, "diode_envelope": diode.model_dump(mode="json")},
                        error_code="DIODE_QUARANTINED",
                        error_detail="Voice note quarantined by CaMeL-Hydro data diode.",
                        estimated_cost_eur=round(cost, 6), degraded=True,
                    )
                if obs is not None:
                    obs.update(output={"transcript_chars": len(text), "field_report_ir": diode.sanitized_ir}, cost_details={"total": round(cost, 6)})
                return MistralCallResult(
                    ok=True, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                    latency_ms=ms,
                    data={"transcript": text, "sanitized_ir": diode.sanitized_ir, "safety": safety, "diode_envelope": diode.model_dump(mode="json")},
                    estimated_cost_eur=round(cost, 6),
                )
            except Exception as exc:  # noqa: BLE001
                code = "MISTRAL_API_TIMEOUT" if "timeout" in str(exc).lower() else "MISTRAL_VOICE_ERROR"
                if obs is not None:
                    obs.update(level="ERROR", status_message=f"{code}: {exc}")
                return MistralCallResult(
                    ok=False, model=model, trace_id=trace_id, trace_url=trace_url, langfuse_connected=lf_ok,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    data={}, error_code=code, error_detail=f"{type(exc).__name__}: {exc}", degraded=True,
                )
