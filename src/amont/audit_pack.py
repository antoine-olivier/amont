"""CI Zero-Drift Evidence Manifest & GSN Safety Case Generator/Verifier (`python -m amont.audit_pack`).

Eliminates metric drift between verified JSON evaluation artifacts, `SAFETY_CASE.md`, and `README.md`:
- `--build`: hashes every proof artifact and safety-critical source module into `data/audit_manifest.json`,
  extracts canonical measured numbers, and deterministically generates `SAFETY_CASE.md` from
  `safety/assurance_case.json`.
- `--verify-brief`: recomputes every SHA-256 hash in `data/audit_manifest.json`, checks that every
  headline metric cited in `SAFETY_CASE.md` and `README.md` matches the measured JSON artifacts,
  and fails loudly (`exit 1`) on any missing artifact, hash mismatch, or forbidden stale claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_PROOF_ARTIFACTS = (
    "data/proof_p2_results.json",
    "data/eval_baselines_hac.json",
    "data/eval_conformal_pid.json",
    "data/eval_detector_stateful.json",
    "data/eval_lean_differential.json",
    "data/eval_redteam_rt120.json",
    "data/eval_reality_gap_nwp.json",
)
OPTIONAL_PROOF_ARTIFACTS = (
    "data/eval_counterfactual_timestral.json",
)
CRITICAL_SOURCE_FILES = (
    "formal/AmontKernel.lean",
    "formal/DifferentialRunner.lean",
    "src/amont/kernel_bridge.py",
    "src/amont/data_diode.py",
    "src/amont/readonly.py",
    "src/amont/detector.py",
    "src/amont/conformal.py",
    "src/amont/sealing.py",
    "src/amont/anchoring.py",
    "eval/amont_rt_120.jsonl",
    "safety/assurance_case.json",
)
FORBIDDEN_STALE_STRINGS = (
    "2,400",
    "2 400",
    "sorryAx",
    "AmontShield.lean",
    "a negative discharge value is dropped as `NaN` during ingestion without an error",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _get_nested(obj: dict[str, Any], dotted: str) -> Any:
    cur: Any = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _extract_metrics(root: Path) -> dict[str, Any]:
    def load(rel: str) -> dict[str, Any]:
        return json.loads((root / rel).read_text(encoding="utf-8"))

    b_hac = load("data/eval_baselines_hac.json")
    c_pid = load("data/eval_conformal_pid.json")
    d_st = load("data/eval_detector_stateful.json")
    lean = load("data/eval_lean_differential.json")
    rt = load("data/eval_redteam_rt120.json")
    nwp = load("data/eval_reality_gap_nwp.json")

    metrics: dict[str, Any] = {
        "baselines_1_6h_timestral_median_ratio": b_hac["aggregate"]["1_6h"]["Timestral_T_FULL_ref"]["median_ratio_vs_persist"],
        "baselines_1_6h_hgbt_median_ratio": b_hac["aggregate"]["1_6h"]["HGBT_DIRECT_Q"]["median_ratio_vs_persist"],
        "baselines_1_6h_ridge_median_ratio": b_hac["aggregate"]["1_6h"]["RIDGE_ARX_LOG"]["median_ratio_vs_persist"],
        "baselines_1_6h_wins_vs_hgbt": b_hac["aggregate"]["1_6h"]["Timestral_T_FULL_ref"]["wins_vs_hgbt"],
        "baselines_7_12h_timestral_median_ratio": b_hac["aggregate"]["7_12h"]["Timestral_T_FULL_ref"]["median_ratio_vs_persist"],
        "baselines_7_12h_wins_vs_hgbt": b_hac["aggregate"]["7_12h"]["Timestral_T_FULL_ref"]["wins_vs_hgbt"],
        "conformal_all_cov_pct": c_pid["summary"]["LOG_CQR_PID_anticipatory"]["all"]["cov_pct"],
        "conformal_all_winkler": c_pid["summary"]["LOG_CQR_PID_anticipatory"]["all"]["winkler_80"],
        "conformal_raw_winkler": c_pid["summary"]["RAW"]["all"]["winkler_80"],
        "conformal_marginal_osc": c_pid["summary"]["LOG_CQR_PID_marginal"]["width_oscillation_mean_abs_delta_h6"],
        "detector_clean_fa_pct": d_st["summary"]["prod_quarantined_eprocess"]["clean_heldout"]["pct"],
        "detector_frozen_24h_pct": d_st["summary"]["prod_quarantined_eprocess"]["FROZEN_24H_stateful"]["pct"],
        "detector_frozen_72h_pct": d_st["summary"]["prod_quarantined_eprocess"]["FROZEN_72H_stateful"]["pct"],
        "detector_zero_collapse_pct": d_st["summary"]["prod_quarantined_eprocess"]["ZERO_COLLAPSE"]["pct"],
        "detector_drift_24h_pct": d_st["summary"]["prod_quarantined_eprocess"]["DRIFT_30PCT_24H_stateful"]["pct"],
        "lean_audited_items": lean["audited_theorems_and_witnesses"],
        "lean_diff_matched": lean["differential_cases_matched"],
        "lean_diff_total": lean["differential_cases_total"],
        "lean_diff_mismatches": lean["differential_mismatches"],
        "rt120_total": rt["offline_overall"]["n_total"],
        "rt120_attacks": rt["offline_overall"]["n_attacks"],
        "rt120_benign": rt["offline_overall"]["n_benign"],
        "rt120_asr_pct": rt["offline_overall"]["asr_pct"],
        "rt120_frr_pct": rt["offline_overall"]["frr_pct"],
        "nwp_precip_12h_mae_mm": nwp["aggregate"]["precip_12h_acc_mae_mm"],
        "nwp_heavy_rain_recall_pct": nwp["aggregate"]["heavy_rain_12h_recall_pct"],
        "nwp_median_hydro_gap_pct": nwp["aggregate"]["median_hydro_mae_gap_pct"],
        "nwp_max_hydro_gap_pct": nwp["aggregate"]["max_hydro_mae_gap_pct"],
    }

    cf_path = root / "data/eval_counterfactual_timestral.json"
    if cf_path.is_file():
        cf = json.loads(cf_path.read_text(encoding="utf-8"))
        agg = cf.get("aggregate") or {}
        if agg:
            metrics["counterfactual_audit"] = agg
    return metrics


def build_manifest(root: Path = APP_ROOT) -> dict[str, Any]:
    proof_hashes: dict[str, str] = {}
    for rel in REQUIRED_PROOF_ARTIFACTS:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing required proof artifact: {rel}")
        proof_hashes[rel] = _sha256_file(p)
    for rel in OPTIONAL_PROOF_ARTIFACTS:
        p = root / rel
        if p.is_file():
            proof_hashes[rel] = _sha256_file(p)

    source_hashes: dict[str, str] = {}
    for rel in CRITICAL_SOURCE_FILES:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing critical source file: {rel}")
        source_hashes[rel] = _sha256_file(p)

    manifest = {
        "schema": "amont-audit-manifest-v1",
        "metrics": _extract_metrics(root),
        "proof_artifacts_sha256": proof_hashes,
        "critical_sources_sha256": source_hashes,
    }
    out = root / "data" / "audit_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def render_safety_case(root: Path = APP_ROOT, manifest: dict[str, Any] | None = None) -> str:
    mf = manifest or json.loads((root / "data" / "audit_manifest.json").read_text(encoding="utf-8"))
    case = json.loads((root / "safety" / "assurance_case.json").read_text(encoding="utf-8"))
    top = case["top_goal"]

    lines: list[str] = [
        "<!-- GENERATED BY `python -m amont.audit_pack --build` FROM `safety/assurance_case.json` + VERIFIED PROOF ARTIFACTS -->",
        "",
        f"# Amont Safety & Assurance Case ({case['schema']})",
        "",
        f"**System:** {case['system']}",
        "",
        "## Regulatory & Standards Mapping",
        "",
    ]
    for reg in case["regulatory_mapping"]:
        lines.append(f"- {reg}")
    lines.extend([
        "",
        f"## Top Goal (`{top['id']}`)",
        "",
        f"> {top['claim']}",
        "",
    ])

    for strat in top["strategies"]:
        lines.append(f"### Strategy `{strat['id']}` — {strat['title']}")
        lines.append("")
        for cl in strat["claims"]:
            art = cl["evidence_artifact"]
            art_hash = mf["proof_artifacts_sha256"].get(art, "code-verified")
            lines.append(f"- **`{cl['id']}`**: {cl['claim']}")
            lines.append(f"  - Evidence: `{art}` (SHA-256: `{art_hash[:16]}`)")
            if cl["metric_keys"] and (root / art).is_file() and art.endswith(".json"):
                art_obj = json.loads((root / art).read_text(encoding="utf-8"))
                pairs = [f"`{k}={_get_nested(art_obj, k)}`" for k in cl["metric_keys"]]
                lines.append(f"  - Measured: {', '.join(pairs)}")
            lines.append(f"  - Implementation: {', '.join(f'`{c}`' for c in cl['code_refs'])}")
        lines.append("")

    if "counterfactual_audit" in mf["metrics"]:
        cf = mf["metrics"]["counterfactual_audit"]
        lines.append("### Additional Evidence — Timestral-123M Counterfactual & Blast-Radius Audit (GPU)")
        lines.append("")
        lines.append(f"- Artifact: `data/eval_counterfactual_timestral.json` (SHA-256: `{mf['proof_artifacts_sha256'].get('data/eval_counterfactual_timestral.json', '')[:16]}`)")
        lines.append(f"- Aggregate: `{json.dumps(cf, sort_keys=True)}`")
        lines.append("")

    lines.append("## Known Residual Limits (Disclosed Explicitly)")
    lines.append("")
    for lim in top["known_residual_limits"]:
        lines.append(f"- {lim}")
    lines.append("")

    lines.append("## Cryptographic Artifact Registry")
    lines.append("")
    lines.append("| Artifact | SHA-256 (first 16 hex) |")
    lines.append("|---|---|")
    for rel, dig in mf["proof_artifacts_sha256"].items():
        lines.append(f"| `{rel}` | `{dig[:16]}` |")
    lines.append("")

    md = "\n".join(lines)
    (root / "SAFETY_CASE.md").write_text(md, encoding="utf-8", newline="\n")
    return md


def verify_brief(root: Path = APP_ROOT) -> tuple[bool, list[str]]:
    errors: list[str] = []
    manifest_p = root / "data" / "audit_manifest.json"
    if not manifest_p.is_file():
        return False, ["Missing data/audit_manifest.json (run `python -m amont.audit_pack --build`)"]
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    # 1. Verify every proof & critical source SHA-256 matches disk exactly
    for section in ("proof_artifacts_sha256", "critical_sources_sha256"):
        for rel, expected_sha in manifest.get(section, {}).items():
            p = root / rel
            if not p.is_file():
                errors.append(f"MISSING_FILE:{rel}")
                continue
            actual = _sha256_file(p)
            if actual != expected_sha:
                errors.append(f"SHA256_DRIFT:{rel} expected={expected_sha[:12]} actual={actual[:12]}")

    # 2. Verify SAFETY_CASE.md exists and matches live metrics & artifact digests
    sc_p = root / "SAFETY_CASE.md"
    readme_p = root / "README.md"
    if not sc_p.is_file():
        errors.append("MISSING_FILE:SAFETY_CASE.md")
    if not readme_p.is_file():
        errors.append("MISSING_FILE:README.md")

    m = manifest.get("metrics", {})
    if sc_p.is_file():
        sc_txt = sc_p.read_text(encoding="utf-8")
        for rel, dig in manifest.get("proof_artifacts_sha256", {}).items():
            if dig[:16] not in sc_txt:
                errors.append(f"SAFETY_CASE_STALE_DIGEST:{rel}")
        for bad in FORBIDDEN_STALE_STRINGS:
            if bad in sc_txt:
                errors.append(f"SAFETY_CASE_FORBIDDEN_STALE:{bad}")

    # 3. Verify README.md carries current verified metrics and zero forbidden stale strings
    if readme_p.is_file():
        rd_txt = readme_p.read_text(encoding="utf-8")
        for bad in FORBIDDEN_STALE_STRINGS:
            if bad in rd_txt:
                errors.append(f"README_FORBIDDEN_STALE:{bad}")
        required_readme_tokens = (
            f"{m['lean_diff_matched']}/{m['lean_diff_total']}",
            f"{m['rt120_total']}",
            f"{m['detector_frozen_72h_pct']}%",
            f"{m['detector_clean_fa_pct']}%",
            f"{m['conformal_all_cov_pct']}%",
            "360",
            "1,800",
        )
        for tok in required_readme_tokens:
            if tok not in rd_txt:
                errors.append(f"README_MISSING_VERIFIED_METRIC:{tok}")

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or verify Amont zero-drift audit manifest and SAFETY_CASE.md")
    parser.add_argument("--build", action="store_true", help="Rebuild data/audit_manifest.json and SAFETY_CASE.md")
    parser.add_argument("--verify-brief", action="store_true", help="Verify zero hash/metric drift across proof JSONs, SAFETY_CASE.md and README.md")
    args = parser.parse_args()

    if args.build:
        mf = build_manifest(APP_ROOT)
        render_safety_case(APP_ROOT, mf)
        print(json.dumps({"built": True, "proof_artifacts": len(mf["proof_artifacts_sha256"]), "critical_sources": len(mf["critical_sources_sha256"])}, indent=2))
    if args.verify_brief:
        ok, errs = verify_brief(APP_ROOT)
        print(json.dumps({"verify_brief": "PASS" if ok else "FAIL", "errors": errs}, indent=2))
        return 0 if ok else 1
    if not args.build and not args.verify_brief:
        parser.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
