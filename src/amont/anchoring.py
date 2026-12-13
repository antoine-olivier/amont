"""External cryptographic time-anchoring (drand quicknet + Merkle chain + Sigstore-ready JSONL bundles).

Design goal: make every prospective forecast verifiable by an outside reader without trusting
the Amont server or the author's local clock:
- Not-before proof: League of Entropy `drand` quicknet randomness beacon round embedded INSIDE
  the canonically hashed `amont-seal-v2` payload (`beacon_time_utc <= sealed_at`).
- Inclusion & tamper-evidence: canonical sorted SHA-256 binary Merkle tree over each hourly
  prospective batch, linked to `prev_chain_root` (`chain_root = sha256(prev_chain_root:merkle_root)`).
- Not-after + execution provenance proof: GitHub Actions keyless Sigstore OIDC (`cosign sign-blob`)
  recorded in the public Rekor transparency log + SLSA build provenance (`integratedTime < target_time`).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

# League of Entropy `quicknet` (unchained, 3-second period, BLS12-381 G2 pubkey / G1 sig, RFC 9380)
DRAND_QUICKNET_CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
DRAND_QUICKNET_GENESIS = 1692803367  # 2023-08-23T15:09:27Z
DRAND_QUICKNET_PERIOD = 3
DRAND_QUICKNET_PUBKEY_HEX = (
    "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c"
    "8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb"
    "5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"
)
DRAND_QUICKNET_DST = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"

# Wrapper fields in JSONL that MUST match the hashed `payload_json` identically.
WRAPPER_PAYLOAD_FIELDS = (
    "dam_id",
    "code_station",
    "arm",
    "model_id",
    "issued_at",
    "target_time",
    "horizon_h",
    "sealed_at",
    "provenance",
)

DRAND_ENDPOINTS = (
    f"https://api.drand.sh/{DRAND_QUICKNET_CHAIN_HASH}/public/latest",
    f"https://drand.cloudflare.com/{DRAND_QUICKNET_CHAIN_HASH}/public/latest",
    f"https://api2.drand.sh/{DRAND_QUICKNET_CHAIN_HASH}/public/latest",
)

UA = "amont-anchor/0.2 (public hydrology watch)"


def drand_round_to_utc(
    round_num: int,
    genesis: int = DRAND_QUICKNET_GENESIS,
    period: int = DRAND_QUICKNET_PERIOD,
) -> dt.datetime:
    """Compute exact UTC timestamp of a drand quicknet round."""
    if round_num < 1:
        raise ValueError(f"Invalid drand round: {round_num}")
    ts = genesis + (int(round_num) - 1) * period
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)


def fetch_drand_beacon(timeout: int = 8) -> dict[str, Any]:
    """Fetch latest public randomness round from League of Entropy quicknet.

    Never throws on transient network failure: returns `available=False` with explicit error
    so the hourly forecast job still runs and discloses the missing not-before beacon loudly.
    """
    errors: list[str] = []
    for url in DRAND_ENDPOINTS:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rnd = int(data["round"])
            rand_hex = str(data["randomness"]).lower()
            sig_hex = str(data.get("signature", "")).lower()
            if rnd < 1 or len(rand_hex) != 64:
                raise ValueError(f"Malformed drand payload: round={rnd}, len(randomness)={len(rand_hex)}")
            beacon_dt = drand_round_to_utc(rnd)
            return {
                "available": True,
                "network": "quicknet",
                "chain_hash": DRAND_QUICKNET_CHAIN_HASH,
                "round": rnd,
                "randomness": rand_hex,
                "signature": sig_hex,
                "beacon_time_utc": beacon_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source_url": url,
            }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
    return {
        "available": False,
        "network": "quicknet",
        "chain_hash": DRAND_QUICKNET_CHAIN_HASH,
        "round": None,
        "randomness": None,
        "beacon_time_utc": None,
        "error": "; ".join(errors),
    }


def verify_drand_quicknet_bls(round_num: int, signature_hex: str, randomness_hex: str) -> tuple[bool, str]:
    """Cryptographically verify a League of Entropy quicknet beacon offline (BLS12-381 + SHA-256).

    Checks:
    1. `signature_hex` is a valid 48-byte compressed G1 point in the prime-order subgroup.
    2. `sha256(signature) == randomness_hex` (drand randomness derivation).
    3. BLS12-381 pairing `e(sig, G2) == e(H_G1(sha256(round_be64), DST), pk_quicknet)`.
    """
    try:
        sig_bytes = bytes.fromhex(str(signature_hex or ""))
        if len(sig_bytes) != 48:
            return False, f"invalid_signature_length:{len(sig_bytes)}"
        expected_rand = hashlib.sha256(sig_bytes).hexdigest()
        if expected_rand != str(randomness_hex or "").lower():
            return False, "randomness_sha256_mismatch"
        from py_ecc.bls.g2_primitives import pubkey_to_G1, signature_to_G2, subgroup_check
        from py_ecc.bls.hash_to_curve import hash_to_G1
        from py_ecc.optimized_bls12_381 import G2, pairing

        pk_point = signature_to_G2(bytes.fromhex(DRAND_QUICKNET_PUBKEY_HEX))
        sig_point = pubkey_to_G1(sig_bytes)
        if not subgroup_check(sig_point):
            return False, "signature_not_in_g1_subgroup"
        msg = hashlib.sha256(int(round_num).to_bytes(8, "big")).digest()
        hm_point = hash_to_G1(msg, DRAND_QUICKNET_DST, hashlib.sha256)
        if pairing(G2, sig_point) != pairing(pk_point, hm_point):
            return False, "bls12_381_pairing_failed"
        return True, "ok"
    except ImportError:
        return False, "py_ecc_not_installed"
    except Exception as exc:  # noqa: BLE001
        return False, f"drand_bls_error:{type(exc).__name__}:{exc}"


def _sha256_pair_v1(left_hex: str, right_hex: str) -> str:
    return hashlib.sha256(bytes.fromhex(left_hex) + bytes.fromhex(right_hex)).hexdigest()


def compute_merkle_root_v1(leaf_hashes_hex: list[str]) -> str:
    """Legacy v1 Merkle root retained ONLY to verify historical `amont-batch-manifest-v1` batches."""
    if not leaf_hashes_hex:
        return hashlib.sha256(b"").hexdigest()
    level = sorted(h.lower() for h in leaf_hashes_hex)
    while len(level) > 1:
        nxt: list[str] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(_sha256_pair_v1(left, right))
        level = nxt
    return level[0]


def _rfc6962_leaf(leaf_hex: str) -> bytes:
    return hashlib.sha256(b"\x00" + bytes.fromhex(leaf_hex.lower())).digest()


def _rfc6962_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def _largest_pow2_lt(n: int) -> int:
    return 1 << ((n - 1).bit_length() - 1)


def _mth_bytes(sorted_leaves: list[str]) -> bytes:
    n = len(sorted_leaves)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return _rfc6962_leaf(sorted_leaves[0])
    k = _largest_pow2_lt(n)
    return _rfc6962_node(_mth_bytes(sorted_leaves[:k]), _mth_bytes(sorted_leaves[k:]))


def compute_merkle_root(leaf_hashes_hex: list[str]) -> str:
    """RFC 6962 §2.1 domain-separated SHA-256 Merkle root (`0x00` leaf, `0x01` node, zero odd duplication)."""
    if not leaf_hashes_hex:
        return hashlib.sha256(b"").hexdigest()
    sorted_leaves = sorted(h.lower() for h in leaf_hashes_hex)
    return _mth_bytes(sorted_leaves).hex()


def _audit_path(sorted_leaves: list[str], idx: int) -> list[dict[str, str]]:
    n = len(sorted_leaves)
    if n <= 1:
        return []
    k = _largest_pow2_lt(n)
    if idx < k:
        path = _audit_path(sorted_leaves[:k], idx)
        path.append({"position": "right", "hash": _mth_bytes(sorted_leaves[k:]).hex()})
        return path
    path = _audit_path(sorted_leaves[k:], idx - k)
    path.append({"position": "left", "hash": _mth_bytes(sorted_leaves[:k]).hex()})
    return path


def build_merkle_proof(leaf_hashes_hex: list[str], target_hash_hex: str) -> list[dict[str, str]]:
    """Build RFC 6962 O(log N) inclusion proof for `target_hash_hex` inside sorted `leaf_hashes_hex`."""
    target = target_hash_hex.lower()
    sorted_leaves = sorted(h.lower() for h in leaf_hashes_hex)
    if target not in sorted_leaves:
        raise ValueError(f"Leaf {target} not present in batch")
    return _audit_path(sorted_leaves, sorted_leaves.index(target))


def verify_merkle_proof(leaf_hash_hex: str, proof: list[dict[str, str]], expected_root_hex: str) -> bool:
    """Independently verify an RFC 6962 Merkle inclusion proof against `expected_root_hex`."""
    cur = _rfc6962_leaf(leaf_hash_hex)
    for step in proof:
        pos = step["position"]
        sib = bytes.fromhex(step["hash"].lower())
        if pos == "right":
            cur = _rfc6962_node(cur, sib)
        elif pos == "left":
            cur = _rfc6962_node(sib, cur)
        else:
            return False
    return cur.hex() == expected_root_hex.lower()


def compute_chain_root_v1(prev_chain_root: str, merkle_root: str) -> str:
    """Legacy v1 batch hash chain (retained only to verify historical `amont-batch-manifest-v1` batches)."""
    return hashlib.sha256(f"{prev_chain_root}:{merkle_root}".encode("utf-8")).hexdigest()


def compute_manifest_core_sha256(manifest: dict[str, Any]) -> str:
    """Canonical SHA-256 of the batch manifest metadata (excluding `chain_root` to avoid circularity)."""
    core = {k: v for k, v in manifest.items() if k != "chain_root"}
    raw = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_chain_root(
    prev_chain_root: str,
    merkle_root: str,
    *,
    n_seals: int | None = None,
    seals_jsonl_sha256: str = "",
    manifest_core_sha256: str = "",
) -> str:
    """Link hourly batches into an append-only hash chain binding Merkle root, count, JSONL & manifest."""
    if n_seals is None and not seals_jsonl_sha256 and not manifest_core_sha256:
        return compute_chain_root_v1(prev_chain_root, merkle_root)
    msg = (
        f"amont-chain-v2:{prev_chain_root}:{merkle_root}:"
        f"{int(n_seals or 0)}:{seals_jsonl_sha256}:{manifest_core_sha256}"
    )
    return hashlib.sha256(msg.encode("utf-8")).hexdigest()


def verify_wrapper_matches_payload(rec: dict[str, Any], payload: dict[str, Any]) -> list[str]:
    """Return list of wrapper-vs-payload mismatches (empty iff wrapper matches hashed payload exactly)."""
    mismatches: list[str] = []
    for field in WRAPPER_PAYLOAD_FIELDS:
        if field not in payload:
            continue
        rec_val = rec.get(field)
        pay_val = payload.get(field)
        if field == "horizon_h":
            try:
                ok = int(rec_val) == int(pay_val)  # type: ignore[arg-type]
            except Exception:  # noqa: BLE001
                ok = False
        else:
            ok = rec_val == pay_val
        if not ok:
            mismatches.append(f"{field}: wrapper={rec_val!r} != payload={pay_val!r}")
    return mismatches


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rehydrate_seals_from_ledger(store: Any, export_dir: Path, max_batches: int = 336) -> int:
    """Re-load verified prospective seals from append-only `seals/*.jsonl` into a fresh SQLite store.

    Verifies every seal cryptographically (`verify_seal`) AND checks wrapper fields match the hashed
    `payload_json`, then populates SQLite rows exclusively from the verified `payload_json`.
    Raises `ValueError` immediately on any tampered seal or wrapper mismatch.
    """
    from amont.sealing import verify_seal

    export_dir = Path(export_dir)
    index_path = export_dir / "index.json"
    if not index_path.is_file():
        return 0
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    batches = (index_data.get("batches") or [])[-max_batches:]
    items: list[dict[str, Any]] = []
    for entry in batches:
        jsonl_path = export_dir / entry.get("jsonl_path", "")
        if not jsonl_path.is_file():
            continue
        for lineno, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = str(rec.get("seal_id") or "")
            payload_json = str(rec.get("payload_json") or "")
            ver = verify_seal(sid, payload_json)
            if not ver.get("valid") or not ver.get("prospective"):
                raise ValueError(
                    f"LEDGER_TAMPERED_SEAL ({entry.get('batch_id')}:{lineno}): invalid or non-prospective seal {sid[:12]}"
                )
            payload = json.loads(payload_json)
            mismatches = verify_wrapper_matches_payload(rec, payload)
            if mismatches:
                raise ValueError(
                    f"LEDGER_WRAPPER_TAMPERED ({entry.get('batch_id')}:{lineno}): {'; '.join(mismatches)}"
                )
            items.append({
                "seal_id": sid,
                "dam_id": str(payload["dam_id"]),
                "code_station": str(payload["code_station"]),
                "arm": str(payload["arm"]),
                "model_id": str(payload["model_id"]),
                "issued_at": str(payload["issued_at"]),
                "target_time": str(payload["target_time"]),
                "horizon_h": int(payload["horizon_h"]),
                "lead_from_sealed_h": int(payload.get("lead_from_sealed_h", rec.get("lead_from_sealed_h", payload["horizon_h"]))),
                "sensor_status": payload.get("sensor_status"),
                "q10": float(payload["q10"]),
                "q50": float(payload["q50"]),
                "q90": float(payload["q90"]),
                "q10_conformal": float(payload["q10_conformal"]),
                "q90_conformal": float(payload["q90_conformal"]),
                "meteo_is_live": bool(payload.get("meteo_is_live", True)),
                "compute_ms": float(rec.get("compute_ms", 0.0)),
                "payload_json": payload_json,
                "sealed_at": str(payload["sealed_at"]),
                "provenance": str(payload["provenance"]),
            })
    if not items:
        return 0
    return int(store.insert_sealed_forecasts(items, trusted_replay=True))


def export_live_bundle(
    *,
    export_dir: Path,
    batch_id: str,
    sealed_at_utc: str,
    new_seals: list[dict[str, Any]],
    drand_beacon: dict[str, Any],
    dams_ok: list[str],
    dams_failed: list[dict[str, str]],
    store: Any,
    run_meta: dict[str, Any] | None = None,
    vigicrues_snapshot: dict[str, Any] | None = None,
    mistral_briefs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write immutable hourly JSONL seals + chained Merkle manifest + static web snapshot."""
    export_dir = Path(export_dir)
    seals_dir = export_dir / "seals"
    seals_dir.mkdir(parents=True, exist_ok=True)

    index_path = export_dir / "index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index_data = {"schema": "amont-ledger-index-v1", "genesis_root": "0" * 64, "batches": []}

    batches: list[dict[str, Any]] = index_data.get("batches") or []
    prev_chain_root = batches[-1]["chain_root"] if batches else index_data.get("genesis_root", "0" * 64)

    # Idempotency & strict append-only immutability:
    # - If a retry in the same hour minted 0 new seals, preserve all existing batches and only refresh snapshot.
    # - If a retry recovered failed dams (new_seals > 0) for an existing batch_id, NEVER overwrite the prior
    #   Sigstore-signed JSONL/manifest: mint a new chained recovery batch `<batch_id>-r1`, `-r2`, ...
    existing_ids = {b.get("batch_id") for b in batches}
    existing_batch = next((b for b in batches if b.get("batch_id") == batch_id), None)
    if not new_seals and existing_batch is not None:
        dams = store.list_dams()
        dams_detail = {d["id"]: {"dam": d, **store.get_dam_series(d["id"], limit_hours=168)} for d in dams}
        latest_b = batches[-1]
        snapshot = {
            "schema": "amont-live-snapshot-v1",
            "generated_at_utc": sealed_at_utc,
            "latest_batch_id": latest_b["batch_id"],
            "latest_chain_root": latest_b["chain_root"],
            "latest_merkle_root": latest_b["merkle_root"],
            "drand": drand_beacon,
            "dams_count": len(dams),
            "dams_ok": dams_ok,
            "dams_failed": dams_failed,
            "scoreboard": store.get_proof_scoreboard(),
            "recent_batches": batches[-48:],
            "vigicrues": vigicrues_snapshot,
            "mistral_briefs": mistral_briefs or [],
            "dams": dams_detail,
        }
        snapshot_path = export_dir / "latest_snapshot.json"
        snapshot_path.write_text(json.dumps(snapshot, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        return {
            "batch_id": latest_b["batch_id"],
            "skipped_batch_write": True,
            "jsonl_path": str(export_dir / latest_b["jsonl_path"]),
            "manifest_path": str(export_dir / latest_b["manifest_path"]),
            "index_path": str(index_path),
            "snapshot_path": str(snapshot_path),
            "merkle_root": latest_b["merkle_root"],
            "chain_root": latest_b["chain_root"],
            "n_seals": 0,
        }

    if batch_id in existing_ids:
        rev = 1
        while f"{batch_id}-r{rev}" in existing_ids:
            rev += 1
        batch_id = f"{batch_id}-r{rev}"

    sorted_seals = sorted(new_seals, key=lambda s: s["seal_id"])
    jsonl_rel = f"seals/{batch_id}.jsonl"
    manifest_rel = f"seals/{batch_id}.manifest.json"
    sigstore_jsonl_rel = f"seals/{batch_id}.jsonl.sigstore.json"
    sigstore_manifest_rel = f"seals/{batch_id}.manifest.json.sigstore.json"

    jsonl_path = export_dir / jsonl_rel
    lines = []
    for s in sorted_seals:
        rec = {
            "seal_id": s["seal_id"],
            "dam_id": s["dam_id"],
            "code_station": s["code_station"],
            "arm": s["arm"],
            "model_id": s["model_id"],
            "issued_at": s["issued_at"],
            "target_time": s["target_time"],
            "horizon_h": int(s["horizon_h"]),
            "lead_from_sealed_h": int(s.get("lead_from_sealed_h", s["horizon_h"])),
            "sealed_at": s["sealed_at"],
            "provenance": s["provenance"],
            "compute_ms": round(float(s.get("compute_ms", 0.0)), 2),
            "payload_json": s["payload_json"],
        }
        lines.append(json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    jsonl_bytes = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    jsonl_path.write_bytes(jsonl_bytes)

    leaf_hashes = [s["seal_id"] for s in sorted_seals]
    merkle_root = compute_merkle_root(leaf_hashes)
    jsonl_sha256 = _sha256_file(jsonl_path)
    obs_digest = store.realized_observations_digest() if hasattr(store, "realized_observations_digest") else {"n_obs": 0, "sha256": hashlib.sha256(b"").hexdigest()}

    manifest: dict[str, Any] = {
        "schema": "amont-batch-manifest-v2",
        "batch_id": batch_id,
        "sealed_at_utc": sealed_at_utc,
        "n_seals": len(sorted_seals),
        "dams_ok": dams_ok,
        "dams_failed": dams_failed,
        "drand": drand_beacon,
        "prev_chain_root": prev_chain_root,
        "merkle_root": merkle_root,
        "seals_jsonl": jsonl_rel,
        "seals_jsonl_sha256": jsonl_sha256,
        "realized_observations_digest": obs_digest,
        "sigstore_bundle_jsonl": sigstore_jsonl_rel,
        "sigstore_bundle_manifest": sigstore_manifest_rel,
        "run_meta": run_meta or {},
        "vigicrues_updated_at": (vigicrues_snapshot or {}).get("fetched_at_utc", ""),
        "mistral_briefs": mistral_briefs or [],
    }
    manifest_core_sha = compute_manifest_core_sha256(manifest)
    chain_root = compute_chain_root(
        prev_chain_root,
        merkle_root,
        n_seals=len(sorted_seals),
        seals_jsonl_sha256=jsonl_sha256,
        manifest_core_sha256=manifest_core_sha,
    )
    manifest["chain_root"] = chain_root
    manifest_path = export_dir / manifest_rel
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Replace existing entry if re-exporting same batch_id cleanly, else append.
    entry = {
        "batch_id": batch_id,
        "sealed_at_utc": sealed_at_utc,
        "n_seals": len(sorted_seals),
        "dams_ok_count": len(dams_ok),
        "dams_failed_count": len(dams_failed),
        "drand_round": drand_beacon.get("round"),
        "drand_time_utc": drand_beacon.get("beacon_time_utc"),
        "merkle_root": merkle_root,
        "prev_chain_root": prev_chain_root,
        "chain_root": chain_root,
        "jsonl_path": jsonl_rel,
        "jsonl_sha256": jsonl_sha256,
        "manifest_path": manifest_rel,
        "sigstore_bundle_jsonl": sigstore_jsonl_rel,
        "sigstore_bundle_manifest": sigstore_manifest_rel,
    }
    batches = [b for b in batches if b.get("batch_id") != batch_id]
    batches.append(entry)
    index_data["batches"] = batches
    index_data["updated_at_utc"] = sealed_at_utc
    index_data["latest_chain_root"] = chain_root
    index_data["total_prospective_seals_in_index"] = sum(int(b.get("n_seals", 0)) for b in batches)
    index_path.write_text(json.dumps(index_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build static web-ready snapshot so Cloudflare Pages / GitHub Pages can serve live data with zero server & zero 401.
    dams = store.list_dams()
    dams_detail = {}
    for d in dams:
        series = store.get_dam_series(d["id"], limit_hours=168)
        dams_detail[d["id"]] = {"dam": d, **series}
    snapshot = {
        "schema": "amont-live-snapshot-v1",
        "generated_at_utc": sealed_at_utc,
        "latest_batch_id": batch_id,
        "latest_chain_root": chain_root,
        "latest_merkle_root": merkle_root,
        "drand": drand_beacon,
        "dams_count": len(dams),
        "dams_ok": dams_ok,
        "dams_failed": dams_failed,
        "scoreboard": store.get_proof_scoreboard(),
        "recent_batches": batches[-48:],
        "vigicrues": vigicrues_snapshot,
        "mistral_briefs": mistral_briefs or [],
        "dams": dams_detail,
    }
    snapshot_path = export_dir / "latest_snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    return {
        "batch_id": batch_id,
        "jsonl_path": str(jsonl_path),
        "manifest_path": str(manifest_path),
        "index_path": str(index_path),
        "snapshot_path": str(snapshot_path),
        "merkle_root": merkle_root,
        "chain_root": chain_root,
        "n_seals": len(sorted_seals),
    }
