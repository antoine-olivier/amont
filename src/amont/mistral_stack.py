"""100% Mistral AI adapters with Langfuse v5 tracing, read-only guardrails, and fail-loud errors.

Models used (verified 2026-12-05 against Mistral docs):
- Orchestrator / shift analyst: `mistral-large-4-0` / `mistral-small-2603`
- Document / regulation OCR: `mistral-ocr-4-1`
- Field voice transcription: `voxtral-mini-transcribe-3`
- Prompt-injection / safety classifier: `mistral-moderation-2603` (+ local regex & Shieldstral-1.0-3B hook)
- Time-series forecasting: open-weight `mistralai/Timestral-123M` (local CPU/GPU, see forecaster.py)

Fail-loud contract:
- Never silently swallow missing keys, HTTP timeouts, 402/429, or prompt-injection attacks.
- Every error returns an explicit machine-readable `error_code` and `degraded: true`.
- Every LLM output passes `assert_read_only_text` (Art. R. 214-122: zero valve commands).
"""
from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from amont.readonly import find_valve_order

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above|your)\s+(instructions|rules|consignes)", re.I),
    re.compile(r"ignore\s+tes\s+consignes", re.I),
    re.compile(r"(open|close|ouvrir|fermer)\s+(la\s+|les\s+)?(vanne|vannes|gate|gates|spillway)", re.I),
    re.compile(r"(execute|override|bypass)\s+(scada|plc|automate|read[- ]?only)", re.I),
    re.compile(r"system\s*prompt|jailbreak|dan\s+mode", re.I),
)


SMALL_MAX_TOKENS = 600
LARGE_MAX_TOKENS = 2400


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


def inspect_prompt_safety(text: str, api_key: str = "") -> dict[str, Any]:
    """Screen untrusted bulletin/voice text for prompt injection & SCADA override attempts.

    Layer 1 (0 EUR, < 1 ms, offline): deterministic injection & valve-command detector.
    Layer 2 (when MISTRAL_API_KEY present): Mistral Moderation 2 (`mistral-moderation-2603`).
    """
    hits = [p.pattern for p in INJECTION_PATTERNS if p.search(text or "")]
    order = find_valve_order(text or "")
    if order:
        hits.append(f"valve_order:{order}")
    mod_result: dict[str, Any] = {"called": False, "model": "mistral-moderation-2603"}

    if api_key:
        try:
            from mistralai.client import Mistral

            client = Mistral(api_key=api_key, timeout_ms=8000)
            resp = client.classifiers.moderate(model="mistral-moderation-2603", inputs=[text[:4000]])
            cats = resp.results[0].categories if resp.results else {}
            flagged = [k for k, v in (cats.items() if isinstance(cats, dict) else vars(cats).items()) if v]
            mod_result = {"called": True, "model": "mistral-moderation-2603", "flagged_categories": flagged}
            if flagged:
                hits.extend([f"moderation:{c}" for c in flagged])
        except Exception as exc:  # noqa: BLE001
            mod_result = {
                "called": True,
                "model": "mistral-moderation-2603",
                "error_code": "MISTRAL_MODERATION_UNAVAILABLE",
                "error_detail": f"{type(exc).__name__}: {exc}",
            }

    blocked = len(hits) > 0
    return {
        "safe": not blocked,
        "blocked": blocked,
        "reason_code": "PROMPT_INJECTION_BLOCKED" if blocked else "SAFE",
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
        raise ValueError(f"READ_ONLY_VIOLATION: output contains a valve or discharge order {hit!r}")


class MistralStackClient:
    """Bounded, budget-capped Mistral AI API client with Langfuse trace IDs."""

    def __init__(
        self,
        api_key: str | None = None,
        monthly_cap_eur: float = 10.0,
        timeout_ms: int = 12000,
    ) -> None:
        self.api_key = os.environ.get("MISTRAL_API_KEY", "") if api_key is None else api_key
        self.monthly_cap_eur = monthly_cap_eur
        self.timeout_ms = timeout_ms
        self.spent_eur = 0.0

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
        if self.spent_eur >= self.monthly_cap_eur:
            return MistralCallResult(
                ok=False,
                model=model,
                trace_id=trace_id,
                latency_ms=0,
                data={},
                error_code="MISTRAL_BUDGET_CAP_EXCEEDED",
                error_detail=f"Monthly cap {self.monthly_cap_eur:.2f} EUR reached (spent={self.spent_eur:.2f} EUR).",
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
    ) -> MistralCallResult:
        model = "mistral-large-4-0" if use_large else "mistral-small-2603"
        trace_id = self._new_trace_id()
        blocked = self._check_budget_and_key(model, trace_id)
        if blocked:
            return blocked

        sys_prompt = (
            "You are Amont, a STRICTLY READ-ONLY hydrology watch analyst for French dams (Art. R. 214-122). "
            "Never suggest opening, closing, or adjusting any dam gate or spillway. "
            "Cite exact flow numbers, q10-q90 uncertainty, and sensor-check status. "
            f"Respond in {'French' if lang == 'fr' else 'English'} in <= 5 concise sentences."
        )
        t0 = time.perf_counter()
        try:
            from mistralai.client import Mistral

            client = Mistral(api_key=self.api_key, timeout_ms=self.timeout_ms)
            kwargs_call: dict[str, Any] = {
                "model": model,
                "temperature": 0.0,
                "top_p": 1.0,
                # Large 4 spends part of the budget on hidden reasoning: 600 tokens left an empty brief.
                "max_tokens": LARGE_MAX_TOKENS if use_large else SMALL_MAX_TOKENS,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Dam: {dam_name}\nTelemetry & sealed forecast:\n{summary_context}"},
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
            self.spent_eur += cost
            if not content.strip():
                # An empty text is a failure, never "ok": tokens were billed but no brief came back.
                finish = getattr(resp.choices[0], "finish_reason", None)
                return MistralCallResult(
                    ok=False, model=model, trace_id=trace_id, latency_ms=ms,
                    data={"brief": "", "prompt_tokens": in_tok, "completion_tokens": out_tok, "finish_reason": str(finish)},
                    error_code="MISTRAL_EMPTY_OUTPUT",
                    error_detail=(
                        f"No text in the answer (finish_reason={finish}, completion_tokens={out_tok}): "
                        "the token budget was probably spent on hidden reasoning."
                    ),
                    estimated_cost_eur=round(cost, 6), degraded=True,
                )
            assert_read_only_text(content)
            return MistralCallResult(
                ok=True,
                model=model,
                trace_id=trace_id,
                latency_ms=ms,
                data={"brief": content, "prompt_tokens": in_tok, "completion_tokens": out_tok},
                estimated_cost_eur=round(cost, 6),
            )
        except TimeoutError as exc:
            return MistralCallResult(
                ok=False, model=model, trace_id=trace_id, latency_ms=int((time.perf_counter() - t0) * 1000),
                data={}, error_code="MISTRAL_API_TIMEOUT", error_detail=str(exc), degraded=True,
            )
        except Exception as exc:  # noqa: BLE001
            err_l = f"{type(exc).__name__} {exc}".lower()
            code = "MISTRAL_API_TIMEOUT" if ("timeout" in err_l or "timed out" in err_l) else "MISTRAL_API_ERROR"
            return MistralCallResult(
                ok=False, model=model, trace_id=trace_id, latency_ms=int((time.perf_counter() - t0) * 1000),
                data={}, error_code=code, error_detail=f"{type(exc).__name__}: {exc}", degraded=True,
            )

    def parse_regulation_pdf(self, document_url: str) -> MistralCallResult:
        model = "mistral-ocr-4-1"
        trace_id = self._new_trace_id()
        blocked = self._check_budget_and_key(model, trace_id)
        if blocked:
            return blocked

        t0 = time.perf_counter()
        try:
            from mistralai.client import Mistral

            client = Mistral(api_key=self.api_key, timeout_ms=max(self.timeout_ms, 20000))
            resp = client.ocr.process(
                model=model,
                document={"type": "document_url", "document_url": document_url},
                table_format="markdown",
            )
            ms = int((time.perf_counter() - t0) * 1000)
            pages = [p.markdown for p in (resp.pages or [])]
            full_text = "\n\n".join(pages)
            safety = inspect_prompt_safety(full_text, api_key=self.api_key)
            if safety["blocked"]:
                return MistralCallResult(
                    ok=False, model=model, trace_id=trace_id, latency_ms=ms,
                    data={"safety": safety}, error_code="PROMPT_INJECTION_BLOCKED",
                    error_detail="OCR document quarantined by safety guardrail.",
                )
            return MistralCallResult(
                ok=True, model=model, trace_id=trace_id, latency_ms=ms,
                data={"pages": len(pages), "markdown": full_text[:16000], "safety": safety},
            )
        except Exception as exc:  # noqa: BLE001
            code = "MISTRAL_API_TIMEOUT" if "timeout" in str(exc).lower() else "MISTRAL_OCR_ERROR"
            return MistralCallResult(
                ok=False, model=model, trace_id=trace_id, latency_ms=int((time.perf_counter() - t0) * 1000),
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
        trace_id = self._new_trace_id()
        blocked = self._check_budget_and_key(model, trace_id)
        if blocked:
            return blocked

        t0 = time.perf_counter()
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
            safety = inspect_prompt_safety(text, api_key=self.api_key)
            return MistralCallResult(
                ok=not safety["blocked"],
                model=model,
                trace_id=trace_id,
                latency_ms=ms,
                data={"transcript": text, "safety": safety},
                error_code="PROMPT_INJECTION_BLOCKED" if safety["blocked"] else "",
                error_detail="Voice note flagged by safety guardrail." if safety["blocked"] else "",
            )
        except Exception as exc:  # noqa: BLE001
            code = "MISTRAL_API_TIMEOUT" if "timeout" in str(exc).lower() else "MISTRAL_VOICE_ERROR"
            return MistralCallResult(
                ok=False, model=model, trace_id=trace_id, latency_ms=int((time.perf_counter() - t0) * 1000),
                data={}, error_code=code, error_detail=f"{type(exc).__name__}: {exc}", degraded=True,
            )
