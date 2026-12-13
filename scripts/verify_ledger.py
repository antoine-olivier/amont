"""Standalone offline cryptographic verifier for an Amont live-seals ledger directory.

Zero trust in the Amont server or local clock. By default (fail-closed) verifies:
1. Every seal line in every `seals/*.jsonl`:
   - SHA-256 integrity (`verify_seal`), forward order (`issued_at < target_time`),
     prospective order (`sealed_at < target_time`), finite monotonic quantiles,
     and strict wrapper-vs-`payload_json` equality (zero unhashed wrapper spoofing).
2. League of Entropy `drand` quicknet not-before beacon:
   - Offline BLS12-381 pairing check against quicknet public key + `sha256(sig) == randomness`,
     tight timestamp window `[sealed_at - 600s, sealed_at + 60s]`, and seal-to-batch consistency.
3. Merkle tree & append-only batch chain:
   - RFC 6962 `0x00`/`0x01` Merkle root (`amont-batch-manifest-v2`; legacy v1 supported for historical batches),
     `n_seals` exact match, `seals_jsonl_sha256`, and chained `prev_chain_root -> chain_root`.
4. Keyless Sigstore OIDC + Rekor transparency log (mandatory unless `--allow-unsigned-dev`):
   - Offline verification against Sigstore's TUF trust root (supports both Sigstore Bundle v0.2/v0.3
     and legacy cosign v1 bundles) for BOTH `.jsonl` and `.manifest.json`.
   - Exact GitHub workflow certificate SAN:
     `https://github.com/<repo>/.github/workflows/hourly-seal.yml@refs/heads/main`
     and exact OIDC issuer `https://token.actions.githubusercontent.com`.
   - Asserts Rekor `integratedTime < target_time` for EVERY prospective seal in the batch.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from amont.anchoring import (
    compute_chain_root,
    compute_chain_root_v1,
    compute_manifest_core_sha256,
    compute_merkle_root,
    compute_merkle_root_v1,
    verify_drand_quicknet_bls,
    verify_wrapper_matches_payload,
)
from amont.sealing import _parse_utc, verify_seal

GITHUB_OIDC_ISSUER = "https://token.actions.githubusercontent.com"


def _expected_workflow_identity(repo: str, workflow_ref: str = ".github/workflows/hourly-seal.yml@refs/heads/main") -> str:
    return f"https://github.com/{repo}/{workflow_ref}"


def _verify_sigstore_bundle_offline(
    artifact_bytes: bytes,
    bundle_path: Path,
    *,
    expected_identity: str,
    expected_issuer: str = GITHUB_OIDC_ISSUER,
) -> tuple[bool, int | None, str]:
    """Cryptographically verify a Sigstore bundle (v0.2/v0.3 or legacy cosign v1) offline via TUF trust root.

    Returns `(ok, rekor_integrated_time_unix, detail)`.
    """
    if not bundle_path.is_file():
        return False, None, f"missing_sigstore_bundle:{bundle_path.name}"
    try:
        raw_text = bundle_path.read_text(encoding="utf-8")
        b_dict = json.loads(raw_text)
    except Exception as exc:  # noqa: BLE001
        return False, None, f"invalid_bundle_json:{exc}"

    try:
        from sigstore.models import Bundle, ClientTrustConfig
        from sigstore.verify import Verifier, policy
    except ImportError:
        return False, None, "SIGSTORE_VERIFIER_UNAVAILABLE: install 'sigstore>=4.0.0'"

    pol = policy.Identity(identity=expected_identity, issuer=expected_issuer)

    # Path A: standard Sigstore Bundle v0.2 / v0.3 (`mediaType` + `verificationMaterial`)
    if "mediaType" in b_dict and "verificationMaterial" in b_dict:
        try:
            bundle = Bundle.from_json(raw_text)
            verifier = Verifier.production(offline=True)
            verifier.verify_artifact(artifact_bytes, bundle, pol)
            tlog_entries = (b_dict.get("verificationMaterial") or {}).get("tlogEntries") or []
            if not tlog_entries or "integratedTime" not in tlog_entries[0]:
                return False, None, "sigstore_bundle_missing_rekor_integrated_time"
            return True, int(tlog_entries[0]["integratedTime"]), "verified_sigstore_bundle"
        except Exception as exc:  # noqa: BLE001
            return False, None, f"sigstore_verify_failed:{type(exc).__name__}:{exc}"

    # Path B: legacy cosign v1 bundle (`base64Signature`, `cert`, `rekorBundle`)
    if all(k in b_dict for k in ("base64Signature", "cert", "rekorBundle")):
        try:
            import rfc8785
            from cryptography import x509
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.asymmetric import ec
            from cryptography.x509.oid import ExtendedKeyUsageOID
            from cryptography.x509.verification import Criticality, ExtensionPolicy, PolicyBuilder, Store

            trust_root = ClientTrustConfig.production(offline=True).trusted_root
            art_sha = hashlib.sha256(artifact_bytes).hexdigest()

            cert_pem = base64.b64decode(b_dict["cert"])
            leaf = x509.load_pem_x509_certificate(cert_pem)

            # Verify ECDSA artifact signature under leaf Fulcio certificate
            sig_bytes = base64.b64decode(b_dict["base64Signature"])
            leaf.public_key().verify(sig_bytes, artifact_bytes, ec.ECDSA(hashes.SHA256()))

            # Verify Rekor SignedEntryTimestamp (SET) using Sigstore TUF Rekor public key
            rekor = b_dict["rekorBundle"]
            pay = rekor["Payload"]
            set_bytes = base64.b64decode(rekor["SignedEntryTimestamp"])
            canonical_payload = rfc8785.dumps(pay)
            log_id_bytes = bytes.fromhex(pay["logID"])
            trust_root.rekor_keyring(purpose="verify").verify(
                key_id=log_id_bytes,
                signature=set_bytes,
                data=canonical_payload,
            )

            it = int(pay["integratedTime"])
            it_dt = dt.datetime.fromtimestamp(it, tz=dt.timezone.utc)
            if not (leaf.not_valid_before_utc <= it_dt <= leaf.not_valid_after_utc):
                return False, None, f"rekor_integrated_time_outside_cert_validity:{it_dt.isoformat()}"

            # Verify Fulcio certificate chain against TUF Fulcio roots at Rekor integratedTime
            ca_certs = list(trust_root.get_fulcio_certs())
            ca_policy = ExtensionPolicy.webpki_defaults_ca().may_be_present(
                x509.ExtendedKeyUsage, Criticality.NON_CRITICAL, None
            )
            ee_policy = ExtensionPolicy.webpki_defaults_ee().may_be_present(
                x509.ExtendedKeyUsage, Criticality.NON_CRITICAL, None
            )
            chain_verifier = (
                PolicyBuilder()
                .store(Store(ca_certs))
                .time(it_dt)
                .extension_policies(ca_policy=ca_policy, ee_policy=ee_policy)
                .build_client_verifier()
            )
            chain_verifier.verify(leaf, [])

            if not leaf.extensions.get_extension_for_class(x509.KeyUsage).value.digital_signature:
                return False, None, "leaf_missing_digital_signature_ku"
            if ExtendedKeyUsageOID.CODE_SIGNING not in leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value:
                return False, None, "leaf_missing_code_signing_eku"

            # Verify exact GitHub workflow identity SAN and OIDC issuer
            pol.verify(leaf)

            # Verify Rekor hashedrekord body binds exact artifact hash & signature (CVE-2022-36056 guard)
            body = json.loads(base64.b64decode(pay["body"]))
            if body.get("spec", {}).get("data", {}).get("hash", {}).get("value") != art_sha:
                return False, None, "rekor_body_artifact_hash_mismatch"
            if body.get("spec", {}).get("signature", {}).get("content") != b_dict["base64Signature"]:
                return False, None, "rekor_body_signature_mismatch"

            return True, it, "verified_legacy_cosign_tuf"
        except Exception as exc:  # noqa: BLE001
            return False, None, f"legacy_sigstore_verify_failed:{type(exc).__name__}:{exc}"

    return False, None, "unrecognized_sigstore_bundle_format"


def verify_ledger_dir(
    ledger_dir: Path,
    repo: str = "antoine-olivier/amont",
    *,
    require_sigstore: bool = True,
    verify_drand_bls: bool = True,
    workflow_ref: str = ".github/workflows/hourly-seal.yml@refs/heads/main",
    allow_unsigned_batch_id: str | None = None,
    min_batches: int = 1,
) -> dict[str, Any]:
    ledger_dir = Path(ledger_dir)
    index_path = ledger_dir / "index.json"
    if not index_path.is_file():
        return {"ok": False, "error": f"Missing index.json in {ledger_dir}", "errors": ["missing index.json"]}

    try:
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"Invalid index.json: {exc}", "errors": [f"invalid_index_json:{exc}"]}

    if not isinstance(index_data, dict):
        return {"ok": False, "error": "index.json must be a JSON object", "errors": ["index_json_not_object"]}

    batches = index_data.get("batches")
    if not isinstance(batches, list) or len(batches) == 0:
        return {
            "ok": False,
            "strict_sigstore_enforced": require_sigstore,
            "drand_bls_enforced": verify_drand_bls,
            "batches_verified": 0,
            "total_seals": 0,
            "total_prospective": 0,
            "total_with_drand_not_before": 0,
            "drand_bls_verified_batches": 0,
            "sigstore_bundles_present": 0,
            "sigstore_bundles_verified": 0,
            "rekor_not_after_verified_seals": 0,
            "latest_chain_root": "0" * 64,
            "cosign_verify_example": "",
            "errors": ["empty_ledger_no_batches"],
        }

    errors: list[str] = []
    if len(batches) < int(min_batches):
        errors.append(f"batch_count_below_minimum: actual={len(batches)} min={min_batches}")

    prev_root = str(index_data.get("genesis_root") or "")
    if prev_root != "0" * 64:
        errors.append(f"invalid_genesis_root:{prev_root!r} (must be 64 zeros)")
    expected_identity = _expected_workflow_identity(repo, workflow_ref=workflow_ref)

    seen_batch_ids: set[str] = set()
    prev_batch_id: str | None = None
    last_batch_id = (
        str(batches[-1].get("batch_id") or "")
        if isinstance(batches[-1], dict)
        else ""
    )
    if allow_unsigned_batch_id is not None and allow_unsigned_batch_id != last_batch_id:
        errors.append(
            f"allow_unsigned_batch_id_must_be_latest: got={allow_unsigned_batch_id!r} latest={last_batch_id!r}"
        )

    total_seals = 0
    total_prospective = 0
    total_with_drand = 0
    drand_bls_verified_batches = 0
    sigstore_present = 0
    sigstore_verified = 0
    rekor_not_after_verified_seals = 0

    for idx, entry in enumerate(batches):
        if not isinstance(entry, dict):
            errors.append(f"batch[{idx}]: index entry is not a JSON object")
            continue
        batch_id = str(entry.get("batch_id") or "")
        jsonl_rel = entry.get("jsonl_path")
        manifest_rel = entry.get("manifest_path")
        if not batch_id or not isinstance(jsonl_rel, str) or not isinstance(manifest_rel, str):
            errors.append(
                f"batch[{idx}]: malformed index entry missing required keys (batch_id/jsonl_path/manifest_path)"
            )
            continue
        if batch_id in seen_batch_ids:
            errors.append(f"{batch_id}: duplicate_batch_id_in_index")
        seen_batch_ids.add(batch_id)
        if prev_batch_id is not None and batch_id <= prev_batch_id:
            errors.append(f"{batch_id}: non_monotonic_batch_order (prev={prev_batch_id})")
        prev_batch_id = batch_id

        jsonl_path = ledger_dir / jsonl_rel
        manifest_path = ledger_dir / manifest_rel
        if not jsonl_path.is_file() or not manifest_path.is_file():
            errors.append(f"{batch_id}: missing jsonl or manifest file")
            continue

        jsonl_bytes = jsonl_path.read_bytes()
        manifest_bytes = manifest_path.read_bytes()
        try:
            manifest = json.loads(manifest_bytes.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{batch_id}: invalid manifest json ({exc})")
            continue
        schema = str(manifest.get("schema") or "amont-batch-manifest-v1")

        # Cross-check index.json metadata against the signed manifest (blocks silent index tampering)
        if manifest.get("batch_id") != batch_id:
            errors.append(f"{batch_id}: index batch_id != manifest.batch_id ({manifest.get('batch_id')!r})")
        if "n_seals" in entry and entry["n_seals"] != manifest.get("n_seals"):
            errors.append(f"{batch_id}: index n_seals ({entry['n_seals']}) != manifest ({manifest.get('n_seals')})")
        if "merkle_root" in entry and entry["merkle_root"] != manifest.get("merkle_root"):
            errors.append(f"{batch_id}: index merkle_root != manifest.merkle_root")
        if "jsonl_sha256" in entry and entry["jsonl_sha256"] != manifest.get("seals_jsonl_sha256"):
            errors.append(f"{batch_id}: index jsonl_sha256 != manifest.seals_jsonl_sha256")
        if "prev_chain_root" in entry and entry["prev_chain_root"] != manifest.get("prev_chain_root"):
            errors.append(f"{batch_id}: index prev_chain_root != manifest.prev_chain_root")
        if "drand_round" in entry and entry["drand_round"] != (manifest.get("drand") or {}).get("round"):
            errors.append(f"{batch_id}: index drand_round != manifest.drand.round")
        if manifest.get("seals_jsonl") and jsonl_rel != manifest.get("seals_jsonl"):
            errors.append(f"{batch_id}: index jsonl_path != manifest.seals_jsonl")

        actual_jsonl_sha = hashlib.sha256(jsonl_bytes).hexdigest()
        if actual_jsonl_sha != manifest.get("seals_jsonl_sha256"):
            errors.append(f"{batch_id}: jsonl sha256 mismatch")

        # 1. Verify Sigstore bundles (JSONL + Manifest) & extract Rekor integratedTime
        sig_jsonl_rel = manifest.get("sigstore_bundle_jsonl") or ""
        sig_man_rel = manifest.get("sigstore_bundle_manifest") or ""
        sig_jsonl_path = ledger_dir / sig_jsonl_rel if sig_jsonl_rel else Path("")
        sig_man_path = ledger_dir / sig_man_rel if sig_man_rel else Path("")
        jsonl_bundle_exists = bool(sig_jsonl_rel) and sig_jsonl_path.is_file()
        man_bundle_exists = bool(sig_man_rel) and sig_man_path.is_file()
        if jsonl_bundle_exists:
            sigstore_present += 1

        rekor_integrated_dt: dt.datetime | None = None
        need_sig_this_batch = require_sigstore and (batch_id != allow_unsigned_batch_id)
        if need_sig_this_batch:
            ok_j, it_j, msg_j = _verify_sigstore_bundle_offline(
                jsonl_bytes, sig_jsonl_path, expected_identity=expected_identity
            )
            if not ok_j:
                errors.append(f"{batch_id}: sigstore_jsonl_failed ({msg_j})")
            if man_bundle_exists:
                ok_m, _it_m, msg_m = _verify_sigstore_bundle_offline(
                    manifest_bytes, sig_man_path, expected_identity=expected_identity
                )
                if not ok_m:
                    errors.append(f"{batch_id}: sigstore_manifest_failed ({msg_m})")
            else:
                ok_m = False
                errors.append(f"{batch_id}: missing_sigstore_manifest_bundle")
            if ok_j and ok_m and it_j is not None:
                sigstore_verified += 1
                rekor_integrated_dt = dt.datetime.fromtimestamp(it_j, tz=dt.timezone.utc)
        elif jsonl_bundle_exists:
            ok_j, it_j, msg_j = _verify_sigstore_bundle_offline(
                jsonl_bytes, sig_jsonl_path, expected_identity=expected_identity
            )
            if ok_j and it_j is not None:
                sigstore_verified += 1
                rekor_integrated_dt = dt.datetime.fromtimestamp(it_j, tz=dt.timezone.utc)
            else:
                errors.append(f"{batch_id}: sigstore_jsonl_failed ({msg_j})")

        # 2. Verify League of Entropy drand quicknet BLS12-381 beacon (mandatory when verify_drand_bls=True)
        drand_meta = manifest.get("drand") or {}
        batch_drand_round = drand_meta.get("round")
        batch_drand_rand = str(drand_meta.get("randomness") or "").lower()
        batch_drand_sig = str(drand_meta.get("signature") or "").lower()
        if verify_drand_bls:
            if batch_drand_round is None:
                errors.append(f"{batch_id}: missing_mandatory_drand_beacon")
            else:
                ok_bls, msg_bls = verify_drand_quicknet_bls(int(batch_drand_round), batch_drand_sig, batch_drand_rand)
                if ok_bls:
                    drand_bls_verified_batches += 1
                else:
                    errors.append(f"{batch_id}: drand_bls_failed ({msg_bls})")

        # 3. Verify every seal line + wrapper-vs-payload identity + Rekor integratedTime < target_time
        leaf_ids: list[str] = []
        raw_lines = [ln for ln in jsonl_bytes.decode("utf-8").splitlines() if ln.strip()]
        if not raw_lines:
            errors.append(f"{batch_id}: empty_seals_jsonl")
        if "n_seals" in manifest and int(manifest["n_seals"]) != len(raw_lines):
            errors.append(f"{batch_id}: n_seals mismatch manifest={manifest['n_seals']} actual={len(raw_lines)}")

        for lineno, line in enumerate(raw_lines, start=1):
            rec = json.loads(line)
            sid = str(rec.get("seal_id") or "")
            payload_str = str(rec.get("payload_json") or "")
            v = verify_seal(sid, payload_str)
            total_seals += 1
            if not v.get("valid"):
                errors.append(f"{batch_id}:{lineno}: invalid seal {sid[:12]} ({v})")
            if v.get("prospective"):
                total_prospective += 1
            else:
                errors.append(f"{batch_id}:{lineno}: non-prospective seal in live ledger ({sid[:12]})")

            # Strict wrapper-vs-payload check (blocks R6 unhashed wrapper tampering!)
            try:
                parsed_payload = json.loads(payload_str)
                mismatches = verify_wrapper_matches_payload(rec, parsed_payload)
                if mismatches:
                    errors.append(f"{batch_id}:{lineno}: wrapper_tampered ({'; '.join(mismatches)})")
                target_dt = _parse_utc(str(parsed_payload["target_time"]))
                if rekor_integrated_dt is not None:
                    if rekor_integrated_dt < target_dt:
                        rekor_not_after_verified_seals += 1
                    else:
                        errors.append(
                            f"{batch_id}:{lineno}: rekor_not_after_failed "
                            f"(integratedTime={rekor_integrated_dt.isoformat()} >= target={target_dt.isoformat()})"
                        )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{batch_id}:{lineno}: payload_parse_failed ({exc})")

            if v.get("drand_round") is not None:
                total_with_drand += 1
                if not v.get("drand_not_before_ok"):
                    errors.append(f"{batch_id}:{lineno}: drand not-before check failed ({sid[:12]})")
                if verify_drand_bls:
                    if batch_drand_round is None or int(v["drand_round"]) != int(batch_drand_round):
                        errors.append(f"{batch_id}:{lineno}: seal drand_round does not match verified batch drand")
                    elif str(v.get("drand_randomness") or "").lower() != batch_drand_rand:
                        errors.append(f"{batch_id}:{lineno}: seal drand_randomness does not match verified batch drand")
            elif verify_drand_bls:
                errors.append(f"{batch_id}:{lineno}: seal missing mandatory drand not-before anchor")
            leaf_ids.append(sid)

        # 4. Verify Merkle root & append-only chain root (v2 RFC 6962 vs legacy v1)
        if schema == "amont-batch-manifest-v1":
            expected_merkle = compute_merkle_root_v1(leaf_ids)
            expected_chain = compute_chain_root_v1(prev_root, expected_merkle)
        else:
            expected_merkle = compute_merkle_root(leaf_ids)
            expected_chain = compute_chain_root(
                prev_root,
                expected_merkle,
                n_seals=len(leaf_ids),
                seals_jsonl_sha256=actual_jsonl_sha,
                manifest_core_sha256=compute_manifest_core_sha256(manifest),
            )

        if expected_merkle != manifest.get("merkle_root"):
            errors.append(f"{batch_id}: merkle_root mismatch")
        if manifest.get("prev_chain_root") != prev_root:
            errors.append(f"{batch_id}: broken chain prev_chain_root")
        if expected_chain != manifest.get("chain_root"):
            errors.append(f"{batch_id}: chain_root mismatch")
        if entry.get("chain_root") != manifest.get("chain_root"):
            errors.append(f"{batch_id}: index chain_root mismatch")
        prev_root = expected_chain

    # Detect orphaned/rolled-back seal files present under seals/ that were omitted from index.json
    seals_dir = ledger_dir / "seals"
    if seals_dir.is_dir():
        indexed_jsonl = {
            str(e.get("jsonl_path") or "").replace("\\", "/")
            for e in batches
            if isinstance(e, dict)
        }
        for disk_jsonl in sorted(seals_dir.glob("*.jsonl")):
            rel = f"seals/{disk_jsonl.name}"
            if rel not in indexed_jsonl:
                errors.append(f"unindexed_seal_file_on_disk:{rel}")

    latest = batches[-1] if batches and isinstance(batches[-1], dict) else None
    cosign_cmd = ""
    if latest and latest.get("jsonl_path") and latest.get("sigstore_bundle_jsonl"):
        cosign_cmd = (
            f'cosign verify-blob {latest["jsonl_path"]} '
            f'--bundle {latest["sigstore_bundle_jsonl"]} '
            f'--certificate-identity "{expected_identity}" '
            f'--certificate-oidc-issuer "{GITHUB_OIDC_ISSUER}"'
        )

    return {
        "ok": len(errors) == 0,
        "strict_sigstore_enforced": require_sigstore,
        "drand_bls_enforced": verify_drand_bls,
        "batches_verified": len(batches),
        "total_seals": total_seals,
        "total_prospective": total_prospective,
        "total_with_drand_not_before": total_with_drand,
        "drand_bls_verified_batches": drand_bls_verified_batches,
        "sigstore_bundles_present": sigstore_present,
        "sigstore_bundles_verified": sigstore_verified,
        "rekor_not_after_verified_seals": rekor_not_after_verified_seals,
        "latest_chain_root": prev_root,
        "cosign_verify_example": cosign_cmd,
        "errors": errors[:25],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cryptographically verify an Amont live-seals ledger offline.")
    ap.add_argument("ledger_dir", type=Path, help="Path to checked-out live-seals directory")
    ap.add_argument("--repo", default="antoine-olivier/amont", help="GitHub owner/repo for Sigstore identity check")
    ap.add_argument(
        "--allow-unsigned-dev",
        action="store_true",
        help="DEV/TEST ONLY: skip mandatory Sigstore & drand BLS checks on local synthetic ledgers",
    )
    ap.add_argument(
        "--pre-sign-batch",
        default=None,
        help="CI pre-sign gate: verify all prior batches + new batch hashes/Merkle/drand BLS before signing this batch_id",
    )
    ap.add_argument(
        "--min-batches",
        type=int,
        default=1,
        help="Minimum number of batches required in index.json (blocks silent history truncation).",
    )
    args = ap.parse_args(argv)
    res = verify_ledger_dir(
        args.ledger_dir,
        repo=args.repo,
        require_sigstore=not args.allow_unsigned_dev,
        verify_drand_bls=not args.allow_unsigned_dev,
        allow_unsigned_batch_id=args.pre_sign_batch,
        min_batches=args.min_batches,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
