"""Append-only candidate batch merger for Job 2 (`verify-and-sign`) of `hourly-seal.yml`.

Security invariant (kills untrusted Job-1 history-wipe / index-overwrite attacks):
- Job 2 holds the authoritative checkout of `live-seals` (`ledger_dir`).
- Job 1 is unprivileged and untrusted: its `candidate/index.json` is NEVER copied over
  `ledger_dir/index.json`.
- Only the single new `batch_id` (`seals/<batch_id>.jsonl` + `.manifest.json`) is accepted,
  provided:
  1. `batch_id` matches strict hourly format and does NOT already exist in `ledger_dir`.
  2. `manifest["prev_chain_root"]` equals Job 2's authoritative `latest_chain_root`
     (so a Job-1 clone failure or malicious candidate cannot drop or fork history).
  3. `manifest["drand"]` is available with a valid integer round and `n_seals > 0`.
  4. Job 2 itself constructs and appends the single new entry onto `ledger_dir/index.json`.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

_BATCH_ID_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}Z$")


def merge_candidate_batch(
    ledger_dir: Path,
    candidate_dir: Path,
    *,
    batch_id: str,
    n_seals: int,
) -> dict[str, Any]:
    ledger_dir = Path(ledger_dir)
    candidate_dir = Path(candidate_dir)
    index_path = ledger_dir / "index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(index_data, dict):
            raise ValueError("Authoritative index.json is not a JSON object")
        existing_batches: list[dict[str, Any]] = list(index_data.get("batches") or [])
        genesis_root = str(index_data.get("genesis_root") or ("0" * 64))
        existing_chain_root = (
            str(existing_batches[-1]["chain_root"]) if existing_batches else genesis_root
        )
    else:
        genesis_root = "0" * 64
        existing_batches = []
        existing_chain_root = genesis_root
        index_data = {
            "schema": "amont-live-index-v1",
            "genesis_root": genesis_root,
            "batches": [],
        }

    if n_seals == 0:
        # No new seals: preserve authoritative index.json untouched; only update latest_snapshot.json
        # if it matches our exact authoritative chain root.
        cand_snap = candidate_dir / "latest_snapshot.json"
        if cand_snap.is_file():
            snap = json.loads(cand_snap.read_text(encoding="utf-8"))
            if snap.get("latest_chain_root") == existing_chain_root:
                shutil.copy2(cand_snap, ledger_dir / "latest_snapshot.json")
        return {
            "merged": False,
            "reason": "zero_new_seals",
            "existing_batches": len(existing_batches),
            "expected_batches": len(existing_batches),
            "latest_chain_root": existing_chain_root,
        }

    if not _BATCH_ID_RE.match(batch_id):
        raise ValueError(f"Invalid batch_id format: {batch_id!r}")

    existing_ids = {str(b.get("batch_id") or "") for b in existing_batches}
    if batch_id in existing_ids:
        raise ValueError(f"Refusing to overwrite already sealed batch_id {batch_id!r}")
    if existing_batches and batch_id <= str(existing_batches[-1].get("batch_id") or ""):
        raise ValueError(
            f"Candidate batch_id {batch_id!r} is not strictly newer than {existing_batches[-1].get('batch_id')!r}"
        )

    cand_jsonl = candidate_dir / "seals" / f"{batch_id}.jsonl"
    cand_manifest = candidate_dir / "seals" / f"{batch_id}.manifest.json"
    if not cand_jsonl.is_file() or not cand_manifest.is_file():
        raise FileNotFoundError(f"Missing candidate files for {batch_id} in {candidate_dir}")

    dst_seals = ledger_dir / "seals"
    dst_seals.mkdir(parents=True, exist_ok=True)
    dst_jsonl = dst_seals / f"{batch_id}.jsonl"
    dst_manifest = dst_seals / f"{batch_id}.manifest.json"
    if dst_jsonl.exists() or dst_manifest.exists():
        raise ValueError(f"Refusing to overwrite existing seal files for {batch_id!r}")

    manifest = json.loads(cand_manifest.read_text(encoding="utf-8"))
    if manifest.get("batch_id") != batch_id:
        raise ValueError(f"Candidate manifest batch_id mismatch: {manifest.get('batch_id')!r} != {batch_id!r}")
    if manifest.get("prev_chain_root") != existing_chain_root:
        raise ValueError(
            "Candidate prev_chain_root does not chain from authoritative live-seals tip "
            f"(candidate={manifest.get('prev_chain_root')!r} authoritative={existing_chain_root!r})"
        )
    drand = manifest.get("drand") or {}
    if not drand.get("available") or drand.get("round") is None:
        raise ValueError(f"Candidate {batch_id} missing mandatory drand quicknet beacon")
    if int(manifest.get("n_seals") or 0) <= 0:
        raise ValueError(f"Candidate {batch_id} has non-positive n_seals={manifest.get('n_seals')!r}")

    # Copy ONLY the two new append-only batch artifacts; never touch prior batches or candidate/index.json
    shutil.copy2(cand_jsonl, dst_jsonl)
    shutil.copy2(cand_manifest, dst_manifest)

    new_entry = {
        "batch_id": batch_id,
        "sealed_at_utc": manifest["sealed_at_utc"],
        "n_seals": int(manifest["n_seals"]),
        "dams_ok_count": len(manifest.get("dams_ok") or []),
        "dams_failed_count": len(manifest.get("dams_failed") or []),
        "drand_round": drand["round"],
        "drand_time_utc": drand.get("beacon_time_utc"),
        "merkle_root": manifest["merkle_root"],
        "prev_chain_root": manifest["prev_chain_root"],
        "chain_root": manifest["chain_root"],
        "jsonl_path": f"seals/{batch_id}.jsonl",
        "jsonl_sha256": manifest["seals_jsonl_sha256"],
        "manifest_path": f"seals/{batch_id}.manifest.json",
        "sigstore_bundle_jsonl": f"seals/{batch_id}.jsonl.sigstore.json",
        "sigstore_bundle_manifest": f"seals/{batch_id}.manifest.json.sigstore.json",
    }
    updated_batches = [*existing_batches, new_entry]
    index_data["schema"] = "amont-live-index-v1"
    index_data["genesis_root"] = genesis_root
    index_data["updated_at_utc"] = manifest["sealed_at_utc"]
    index_data["batches_count"] = len(updated_batches)
    index_data["latest_batch_id"] = batch_id
    index_data["latest_chain_root"] = manifest["chain_root"]
    index_data["batches"] = updated_batches
    index_path.write_text(
        json.dumps(index_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    cand_snap = candidate_dir / "latest_snapshot.json"
    if cand_snap.is_file():
        snap = json.loads(cand_snap.read_text(encoding="utf-8"))
        if snap.get("latest_chain_root") == manifest["chain_root"]:
            shutil.copy2(cand_snap, ledger_dir / "latest_snapshot.json")

    return {
        "merged": True,
        "batch_id": batch_id,
        "existing_batches": len(existing_batches),
        "expected_batches": len(updated_batches),
        "latest_chain_root": manifest["chain_root"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Append-only Job 2 merger for Amont live-seals.")
    ap.add_argument("ledger_dir", type=Path)
    ap.add_argument("candidate_dir", type=Path)
    ap.add_argument("--batch-id", required=True)
    ap.add_argument("--n-seals", type=int, required=True)
    args = ap.parse_args(argv)
    out = merge_candidate_batch(
        args.ledger_dir,
        args.candidate_dir,
        batch_id=args.batch_id,
        n_seals=args.n_seals,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
