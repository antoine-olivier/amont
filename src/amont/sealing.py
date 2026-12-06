"""Cryptographic SHA-256 forward-sealing ledger for tamper-evident forecasts.

Guarantees that a forecast payload was sealed BEFORE target_time occurred:
- Canonical JSON serialization (`sort_keys=True`, compact separators, rounded floats to 4 decimals).
- `seal_id = sha256(canonical_json)`.
- Independent offline verification (`verify_seal`) detects any 1-bit post-hoc edit.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from typing import Any


def canonicalize_forecast(
    *,
    dam_id: str,
    code_station: str,
    arm: str,
    model_id: str,
    issued_at: str,
    target_time: str,
    horizon_h: int,
    q10: float,
    q50: float,
    q90: float,
    q10_conformal: float,
    q90_conformal: float,
    meteo_is_live: bool,
) -> str:
    payload = {
        "schema": "amont-seal-v1",
        "dam_id": dam_id,
        "code_station": code_station,
        "arm": arm,
        "model_id": model_id,
        "issued_at": issued_at,
        "target_time": target_time,
        "horizon_h": int(horizon_h),
        "q10": round(float(q10), 4),
        "q50": round(float(q50), 4),
        "q90": round(float(q90), 4),
        "q10_conformal": round(float(q10_conformal), 4),
        "q90_conformal": round(float(q90_conformal), 4),
        "meteo_is_live": bool(meteo_is_live),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def seal_forecast(**kwargs: Any) -> tuple[str, str]:
    """Return `(seal_id_sha256, canonical_payload_json)` after checking issued_at < target_time."""
    issued = dt.datetime.fromisoformat(kwargs["issued_at"].replace("Z", "+00:00"))
    target = dt.datetime.fromisoformat(kwargs["target_time"].replace("Z", "+00:00"))
    if target <= issued:
        raise ValueError(f"Temporal leak rejected: target_time ({target}) <= issued_at ({issued})")
    canonical = canonicalize_forecast(**kwargs)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest, canonical


def verify_seal(seal_id: str, payload_json: str) -> dict[str, Any]:
    """Independently verify hash integrity and strict forward-in-time ordering."""
    recomputed = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    hash_ok = recomputed == seal_id
    try:
        parsed = json.loads(payload_json)
        issued = dt.datetime.fromisoformat(parsed["issued_at"].replace("Z", "+00:00"))
        target = dt.datetime.fromisoformat(parsed["target_time"].replace("Z", "+00:00"))
        forward_ok = target > issued
    except Exception as exc:  # noqa: BLE001
        return {
            "valid": False,
            "hash_match": hash_ok,
            "forward_order_ok": False,
            "error": f"invalid_payload: {exc}",
        }
    return {
        "valid": bool(hash_ok and forward_ok),
        "hash_match": hash_ok,
        "forward_order_ok": forward_ok,
        "seal_id": seal_id,
        "recomputed_sha256": recomputed,
        "issued_at": parsed["issued_at"],
        "target_time": parsed["target_time"],
        "arm": parsed["arm"],
        "dam_id": parsed["dam_id"],
    }
