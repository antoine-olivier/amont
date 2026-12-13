"""Cryptographic SHA-256 forward-sealing ledger for tamper-evident forecasts.

What a seal proves, and what it does not:
- The hash proves the content did not change after sealing (`verify_seal` detects any 1-bit edit).
- `issued_at < target_time` is a check on the declared payload only.
- Schema `amont-seal-v2` also hashes `sealed_at` (the writer's UTC clock), `provenance`:
  `prospective` (sealed strictly before its target, enforced at seal time) or
  `retrospective` (frozen-dataset replay, made after its target, never counted as forward),
  and optionally the League of Entropy `drand` quicknet beacon (`drand_round`, `drand_randomness`)
  providing a cryptographic not-before anchor.
- A local clock alone cannot prove "before" to an outside reader. External anchoring combines
  `drand` (not-before) + GitHub Actions Sigstore OIDC/Rekor (not-after + SLSA execution proof).
- Payloads without `provenance` (schema v1, legacy) stay verifiable and are never counted as forward.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from typing import Any

from amont.anchoring import drand_round_to_utc

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
# Maximum allowed lag between drand beacon time and sealed_at for a fresh not-before anchor (10 min).
DRAND_MAX_STALE_SECONDS = 600
DRAND_MAX_FUTURE_SKEW_SECONDS = 60


def _require_finite(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite forecast value for {name}: {val!r}")
    return f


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
    drand_round: int | None = None,
    drand_randomness: str | None = None,
    sensor_status: str | None = None,
    lead_from_sealed_h: int | None = None,
) -> str:
    payload: dict[str, Any] = {
        "schema": "amont-seal-v2" if provenance else "amont-seal-v1",
        "dam_id": dam_id,
        "code_station": code_station,
        "arm": arm,
        "model_id": model_id,
        "issued_at": issued_at,
        "target_time": target_time,
        "horizon_h": int(horizon_h),
        "q10": round(_require_finite("q10", q10), 4),
        "q50": round(_require_finite("q50", q50), 4),
        "q90": round(_require_finite("q90", q90), 4),
        "q10_conformal": round(_require_finite("q10_conformal", q10_conformal), 4),
        "q90_conformal": round(_require_finite("q90_conformal", q90_conformal), 4),
        "meteo_is_live": bool(meteo_is_live),
    }
    if provenance:
        payload["sealed_at"] = sealed_at
        payload["provenance"] = provenance
    if drand_round is not None:
        payload["drand_round"] = int(drand_round)
    if drand_randomness:
        payload["drand_randomness"] = str(drand_randomness).lower()
    if sensor_status:
        payload["sensor_status"] = str(sensor_status)
    if lead_from_sealed_h is not None:
        payload["lead_from_sealed_h"] = int(lead_from_sealed_h)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


PROVENANCES = ("prospective", "retrospective")


def _parse_utc(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp must include explicit UTC timezone: {value!r}")
    return parsed.astimezone(dt.timezone.utc)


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
    """Independently verify hash integrity, strict forward-in-time ordering, quantiles, and optional drand anchor."""
    recomputed = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    hash_ok = recomputed == seal_id
    try:
        parsed = json.loads(payload_json)
        issued = _parse_utc(parsed["issued_at"])
        target = _parse_utc(parsed["target_time"])
        forward_ok = target > issued
        provenance = parsed.get("provenance")
        sealed_raw = parsed.get("sealed_at")
        sealed_dt = _parse_utc(sealed_raw) if sealed_raw else None
        prospective = bool(
            provenance == "prospective"
            and sealed_dt is not None
            and sealed_dt < target
        )
        q10, q50, q90 = float(parsed["q10"]), float(parsed["q50"]), float(parsed["q90"])
        q10_c, q90_c = float(parsed["q10_conformal"]), float(parsed["q90_conformal"])
        quantiles_finite = all(math.isfinite(x) for x in (q10, q50, q90, q10_c, q90_c))
        quantiles_bounded = all(0.0 <= x <= 50_000.0 for x in (q10, q50, q90, q10_c, q90_c))
        quantiles_ok = (
            quantiles_finite
            and quantiles_bounded
            and q10 <= q50 + 1e-4
            and q50 <= q90 + 1e-4
            and q10_c <= q50 + 1e-4
            and q50 <= q90_c + 1e-4
        )
        drand_round = parsed.get("drand_round")
        drand_randomness = parsed.get("drand_randomness")
        drand_time_utc = None
        drand_ok = True
        if drand_round is not None:
            drand_dt = drand_round_to_utc(int(drand_round))
            drand_time_utc = drand_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            rand_ok = isinstance(drand_randomness, str) and bool(_HEX64_RE.match(drand_randomness.lower()))
            # Tight not-before window: drand round must closely precede sealed_at (rejects ancient round=1
            # backdating as well as future rounds) AND strictly precede target_time.
            if sealed_dt is not None:
                lag_s = (sealed_dt - drand_dt).total_seconds()
                drand_ok = (
                    rand_ok
                    and (-DRAND_MAX_FUTURE_SKEW_SECONDS <= lag_s <= DRAND_MAX_STALE_SECONDS)
                    and drand_dt < target
                )
            else:
                drand_ok = rand_ok and drand_dt < target
        horizon_h = int(parsed["horizon_h"])
        horizon_matches_delta = horizon_h > 0 and (target - issued) == dt.timedelta(hours=horizon_h)
        lead_from_sealed_ok = True
        if "lead_from_sealed_h" in parsed and parsed["lead_from_sealed_h"] is not None:
            lfs = int(parsed["lead_from_sealed_h"])
            lead_from_sealed_ok = lfs >= 0 and lfs <= horizon_h + 1
            if sealed_dt is not None and prospective:
                actual_lead_h = int((target - sealed_dt).total_seconds() // 3600)
                lead_from_sealed_ok = lead_from_sealed_ok and abs(lfs - max(0, actual_lead_h)) <= 1
    except Exception as exc:  # noqa: BLE001
        return {
            "valid": False,
            "hash_match": hash_ok,
            "forward_order_ok": False,
            "error": f"invalid_payload: {exc}",
        }

    # A prospective seal whose sealed_at is not strictly before target_time is invalid.
    provenance_order_ok = (provenance != "prospective") or prospective
    return {
        "valid": bool(
            hash_ok
            and forward_ok
            and horizon_matches_delta
            and lead_from_sealed_ok
            and provenance_order_ok
            and quantiles_ok
            and drand_ok
        ),
        "hash_match": hash_ok,
        "forward_order_ok": forward_ok,
        "quantiles_ok": quantiles_ok,
        "horizon_matches_delta": horizon_matches_delta,
        "provenance": provenance or "legacy",
        "sealed_at": sealed_raw,
        "prospective": prospective,
        "drand_round": drand_round,
        "drand_randomness": drand_randomness,
        "drand_time_utc": drand_time_utc,
        "drand_not_before_ok": drand_ok,
        "seal_id": seal_id,
        "recomputed_sha256": recomputed,
        "issued_at": parsed["issued_at"],
        "target_time": parsed["target_time"],
        "arm": parsed["arm"],
        "dam_id": parsed["dam_id"],
    }
