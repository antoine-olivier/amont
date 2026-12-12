"""Standalone offline verifier for an Amont live-seals ledger directory.

Checks without trusting the Amont server:
1. Every seal line in every `seals/*.jsonl` file: SHA-256 hash integrity, forward order
   (`issued_at < target_time`), prospective ordering (`sealed_at < target_time`),
   quantile monotonicity (`q10 <= q50 <= q90`), and League of Entropy `drand` not-before ordering.
2. Every hourly batch manifest: `seals_jsonl_sha256`, sorted binary Merkle root over all
   prospective `seal_id`s, and append-only chain continuity (`prev_chain_root -> chain_root`).
3. Prints the exact `cosign verify-blob` command for independent Sigstore OIDC/Rekor verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from amont.anchoring import compute_chain_root, compute_merkle_root
from amont.sealing import verify_seal


def verify_ledger_dir(ledger_dir: Path, repo: str = "antoine-olivier/amont") -> dict[str, Any]:
    ledger_dir = Path(ledger_dir)
    index_path = ledger_dir / "index.json"
    if not index_path.is_file():
        return {"ok": False, "error": f"Missing index.json in {ledger_dir}"}

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    batches = index_data.get("batches") or []
    prev_root = index_data.get("genesis_root", "0" * 64)

    errors: list[str] = []
    total_seals = 0
    total_prospective = 0
    total_with_drand = 0
    sigstore_present = 0

    for entry in batches:
        batch_id = entry["batch_id"]
        jsonl_path = ledger_dir / entry["jsonl_path"]
        manifest_path = ledger_dir / entry["manifest_path"]
        if not jsonl_path.is_file() or not manifest_path.is_file():
            errors.append(f"{batch_id}: missing jsonl or manifest file")
            continue

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_jsonl_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
        if actual_jsonl_sha != manifest.get("seals_jsonl_sha256"):
            errors.append(f"{batch_id}: jsonl sha256 mismatch")

        leaf_ids: list[str] = []
        raw_lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for lineno, line in enumerate(raw_lines, start=1):
            rec = json.loads(line)
            sid = rec["seal_id"]
            payload = rec["payload_json"]
            v = verify_seal(sid, payload)
            total_seals += 1
            if not v.get("valid"):
                errors.append(f"{batch_id}:{lineno}: invalid seal {sid[:12]} ({v})")
            if v.get("prospective"):
                total_prospective += 1
            else:
                errors.append(f"{batch_id}:{lineno}: non-prospective seal in live ledger ({sid[:12]})")
            if v.get("drand_round") is not None:
                total_with_drand += 1
                if not v.get("drand_not_before_ok"):
                    errors.append(f"{batch_id}:{lineno}: drand not-before check failed ({sid[:12]})")
            leaf_ids.append(sid)

        expected_merkle = compute_merkle_root(leaf_ids)
        if expected_merkle != manifest.get("merkle_root"):
            errors.append(f"{batch_id}: merkle_root mismatch")
        if manifest.get("prev_chain_root") != prev_root:
            errors.append(f"{batch_id}: broken chain prev_chain_root")
        expected_chain = compute_chain_root(prev_root, expected_merkle)
        if expected_chain != manifest.get("chain_root"):
            errors.append(f"{batch_id}: chain_root mismatch")
        prev_root = expected_chain

        sig_jsonl = ledger_dir / manifest.get("sigstore_bundle_jsonl", "")
        if sig_jsonl.is_file():
            sigstore_present += 1

    latest = batches[-1] if batches else None
    cosign_cmd = ""
    if latest:
        cosign_cmd = (
            f'cosign verify-blob {latest["jsonl_path"]} '
            f'--bundle {latest["sigstore_bundle_jsonl"]} '
            f'--certificate-identity-regexp "^https://github.com/{repo}/.*" '
            f'--certificate-oidc-issuer "https://token.actions.githubusercontent.com"'
        )

    return {
        "ok": len(errors) == 0,
        "batches_verified": len(batches),
        "total_seals": total_seals,
        "total_prospective": total_prospective,
        "total_with_drand_not_before": total_with_drand,
        "sigstore_bundles_present": sigstore_present,
        "latest_chain_root": prev_root,
        "cosign_verify_example": cosign_cmd,
        "errors": errors[:25],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify an Amont live-seals ledger offline.")
    ap.add_argument("ledger_dir", type=Path, help="Path to checked-out live-seals directory")
    ap.add_argument("--repo", default="antoine-olivier/amont", help="GitHub owner/repo for Sigstore identity hint")
    args = ap.parse_args(argv)
    res = verify_ledger_dir(args.ledger_dir, repo=args.repo)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
