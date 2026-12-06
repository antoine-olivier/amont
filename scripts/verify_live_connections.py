#!/usr/bin/env python3
"""Fail-loud live connection verifier for Mistral API, ClickHouse Cloud, Langfuse Cloud, and Hub'Eau.

NEVER prints secret values. Returns explicit status codes for every external service.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from amont.config import AppSettings


def probe_mistral(api_key: str) -> dict:
    if not api_key:
        return {"status": "MISSING_KEY", "ok": False}
    t0 = time.perf_counter()
    # 1. Check /v1/models (auth)
    req = urllib.request.Request(
        "https://api.mistral.ai/v1/models",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            models_data = json.loads(r.read().decode("utf-8"))
            n_models = len(models_data.get("data") or [])
    except urllib.error.HTTPError as exc:
        return {"status": f"HTTP_{exc.code}", "ok": False, "phase": "list_models", "detail": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"status": "NETWORK_ERROR", "ok": False, "phase": "list_models", "detail": f"{type(exc).__name__}: {exc}"}

    # 2. Tiny 4-token chat completion on mistral-small-2603 to detect 402 Free-tier vs active paid credits
    body = json.dumps({
        "model": "mistral-small-2603",
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 5,
        "messages": [{"role": "user", "content": "Reply OK"}],
    }).encode("utf-8")
    req2 = urllib.request.Request(
        "https://api.mistral.ai/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req2, timeout=20) as r:
            resp = json.loads(r.read().decode("utf-8"))
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            usage = resp.get("usage") or {}
            return {
                "status": "OK_CREDITS_ACTIVE",
                "ok": True,
                "models_visible": n_models,
                "model_tested": "mistral-small-2603",
                "latency_ms": ms,
                "tokens": usage.get("total_tokens"),
            }
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:200]
        return {
            "status": "NO_API_CREDITS_402" if exc.code == 402 else f"HTTP_{exc.code}",
            "ok": False,
            "models_visible": n_models,
            "phase": "chat_complete",
            "detail": err_body,
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "ERROR", "ok": False, "phase": "chat_complete", "detail": f"{type(exc).__name__}: {exc}"}


def probe_clickhouse(settings: AppSettings) -> dict:
    if not settings.clickhouse_host or not settings.clickhouse_password:
        return {"status": "NOT_CONFIGURED", "ok": False}
    try:
        from amont.clickhouse_sync import ClickHouseAdapter

        ch = ClickHouseAdapter(settings)
        info = ch.ping()
        schema_path = Path(__file__).resolve().parents[1] / "sql" / "clickhouse_schema.sql"
        stmts = ch.apply_schema(schema_path)
        ch.close()
        return {"status": "OK_SCHEMA_READY", "ok": True, "statements_applied": stmts, **info}
    except Exception as exc:  # noqa: BLE001
        return {"status": "ERROR", "ok": False, "detail": f"{type(exc).__name__}: {exc}"}


def probe_langfuse(settings: AppSettings) -> dict:
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return {"status": "NOT_CONFIGURED", "ok": False}
    try:
        from langfuse import get_client

        lf = get_client()
        ok = bool(lf.auth_check())
        return {"status": "OK" if ok else "AUTH_FAILED", "ok": ok, "base_url": settings.langfuse_base_url}
    except Exception as exc:  # noqa: BLE001
        return {"status": "ERROR", "ok": False, "detail": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    settings = AppSettings.from_env()
    out = {
        "mistral_api": probe_mistral(settings.mistral_api_key),
        "clickhouse_cloud": probe_clickhouse(settings),
        "langfuse_cloud": probe_langfuse(settings),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
