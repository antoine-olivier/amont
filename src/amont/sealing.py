"""Cryptographic SHA-256 forward-sealing ledger for tamper-evident forecasts.

What a seal proves, and what it does not:
- The hash proves the content did not change after sealing (`verify_seal` detects any 1-bit edit).
- `issued_at < target_time` is a check on the declared payload only.
- Schema `amont-seal-v2` also hashes `sealed_at` (the writer's UTC clock) and `provenance`:
  `prospective` (sealed strictly before its target, enforced at seal time) or
  `retrospective` (frozen-dataset replay, made after its target, never counted as forward).
- A local clock cannot prove "before" to an outside reader. Only an external timestamp can
  (see `ledger_digest` in `store.py`, meant to be published in a dated public commit).
- Payloads without `provenance` (schema v1, legacy) stay verifiable and are never counted as forward.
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
    sealed_at: str | None = None,
    provenance: str | None = None,
) -> str:
    payload = {
        "schema": "amont-seal-v2" if provenance else "amont-seal-v1",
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
    if provenance:
        payload["sealed_at"] = sealed_at
        payload["provenance"] = provenance
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


PROVENANCES = ("prospective", "retrospective")


def _parse_utc(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def seal_forecast(**kwargs: Any) -> tuple[str, str]:
    """Return `(seal_id_sha256, canonical_payload_json)`.

    Always checks issued_at < target_time. With `provenance="prospective"` it also requires
    `sealed_at < target_time` (defaults to the UTC clock now): a seal made after its target is refused.
    With `provenance="retrospective"` the seal is accepted but labelled as a replay.
    """
    issued = _parse_utc(kwargs["issued_at"])
    target = _parse_utc(kwargs["target_time"])
    if target <= issued:
        raise ValueError(f"Temporal leak rejected: target_time ({target}) <= issued_at ({issued})")
    prov = kwargs.get("provenance")
    if prov is not None:
        if prov not in PROVENANCES:
            raise ValueError(f"Unknown provenance {prov!r}; allowed={PROVENANCES}")
        if not kwargs.get("sealed_at"):
            kwargs["sealed_at"] = utc_now_iso()
        sealed = _parse_utc(kwargs["sealed_at"])
        if prov == "prospective" and sealed >= target:
            raise ValueError(
                f"Prospective seal rejected: sealed_at ({sealed}) is not before target_time ({target}); "
                "label it provenance='retrospective' if it replays past data"
            )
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
        provenance = parsed.get("provenance")
        sealed_raw = parsed.get("sealed_at")
        prospective = bool(
            provenance == "prospective"
            and sealed_raw
            and dt.datetime.fromisoformat(sealed_raw.replace("Z", "+00:00")) < target
        )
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
        "provenance": provenance or "legacy",
        "sealed_at": sealed_raw,
        "prospective": prospective,
        "seal_id": seal_id,
        "recomputed_sha256": recomputed,
        "issued_at": parsed["issued_at"],
        "target_time": parsed["target_time"],
        "arm": parsed["arm"],
        "dam_id": parsed["dam_id"],
    }
