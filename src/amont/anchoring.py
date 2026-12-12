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

# League of Entropy `quicknet` (unchained, 3-second period, BLS12-381)
DRAND_QUICKNET_CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
DRAND_QUICKNET_GENESIS = 1692803367  # 2023-08-23T15:09:27Z
DRAND_QUICKNET_PERIOD = 3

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


def _sha256_pair(left_hex: str, right_hex: str) -> str:
    return hashlib.sha256(bytes.fromhex(left_hex) + bytes.fromhex(right_hex)).hexdigest()


def compute_merkle_root(leaf_hashes_hex: list[str]) -> str:
    """Canonical binary SHA-256 Merkle root over sorted 32-byte hex leaf hashes."""
    if not leaf_hashes_hex:
        return hashlib.sha256(b"").hexdigest()
    level = sorted(h.lower() for h in leaf_hashes_hex)
    while len(level) > 1:
        nxt: list[str] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(_sha256_pair(left, right))
        level = nxt
    return level[0]


def build_merkle_proof(leaf_hashes_hex: list[str], target_hash_hex: str) -> list[dict[str, str]]:
    """Build O(log N) inclusion proof for `target_hash_hex` inside sorted `leaf_hashes_hex`."""
    target = target_hash_hex.lower()
    level = sorted(h.lower() for h in leaf_hashes_hex)
    if target not in level:
        raise ValueError(f"Leaf {target} not present in batch")
    idx = level.index(target)
    proof: list[dict[str, str]] = []
    while len(level) > 1:
        if idx % 2 == 0:
            sibling = level[idx + 1] if idx + 1 < len(level) else level[idx]
            proof.append({"position": "right", "hash": sibling})
        else:
            sibling = level[idx - 1]
            proof.append({"position": "left", "hash": sibling})
        nxt: list[str] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(_sha256_pair(left, right))
        level = nxt
        idx //= 2
    return proof


def verify_merkle_proof(leaf_hash_hex: str, proof: list[dict[str, str]], expected_root_hex: str) -> bool:
    """Independently verify a leaf's Merkle inclusion proof against `expected_root_hex`."""
    cur = leaf_hash_hex.lower()
    for step in proof:
        pos = step["position"]
        sib = step["hash"].lower()
        if pos == "right":
            cur = _sha256_pair(cur, sib)
        elif pos == "left":
            cur = _sha256_pair(sib, cur)
        else:
            return False
    return cur == expected_root_hex.lower()


def compute_chain_root(prev_chain_root: str, merkle_root: str) -> str:
    """Link hourly batches into an append-only hash chain."""
    return hashlib.sha256(f"{prev_chain_root}:{merkle_root}".encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rehydrate_seals_from_ledger(store: Any, export_dir: Path, max_batches: int = 336) -> int:
    """Re-load prior prospective seals from append-only `seals/*.jsonl` into a fresh SQLite store.

    Allows stateless CI runners (GitHub Actions) to score all realized prospective forecasts from the last
    14 days, run online conformal replay, and enforce hourly retry idempotency without committing binary DBs.
    """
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
        for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            payload = json.loads(rec["payload_json"])
            items.append({
                "seal_id": rec["seal_id"],
                "dam_id": rec["dam_id"],
                "code_station": rec["code_station"],
                "arm": rec["arm"],
                "model_id": rec["model_id"],
                "issued_at": rec["issued_at"],
                "target_time": rec["target_time"],
                "horizon_h": int(rec["horizon_h"]),
                "q10": float(payload["q10"]),
                "q50": float(payload["q50"]),
                "q90": float(payload["q90"]),
                "q10_conformal": float(payload["q10_conformal"]),
                "q90_conformal": float(payload["q90_conformal"]),
                "meteo_is_live": bool(payload.get("meteo_is_live", True)),
                "compute_ms": float(rec.get("compute_ms", 0.0)),
                "payload_json": rec["payload_json"],
                "sealed_at": rec.get("sealed_at") or payload.get("sealed_at"),
                "provenance": rec.get("provenance") or payload.get("provenance") or "prospective",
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
    chain_root = compute_chain_root(prev_chain_root, merkle_root)
    jsonl_sha256 = _sha256_file(jsonl_path)

    manifest = {
        "schema": "amont-batch-manifest-v1",
        "batch_id": batch_id,
        "sealed_at_utc": sealed_at_utc,
        "n_seals": len(sorted_seals),
        "dams_ok": dams_ok,
        "dams_failed": dams_failed,
        "drand": drand_beacon,
        "prev_chain_root": prev_chain_root,
        "merkle_root": merkle_root,
        "chain_root": chain_root,
        "seals_jsonl": jsonl_rel,
        "seals_jsonl_sha256": jsonl_sha256,
        "sigstore_bundle_jsonl": sigstore_jsonl_rel,
        "sigstore_bundle_manifest": sigstore_manifest_rel,
        "run_meta": run_meta or {},
        "vigicrues_updated_at": (vigicrues_snapshot or {}).get("fetched_at_utc", ""),
        "mistral_briefs": mistral_briefs or [],
    }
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
