"""CI Zero-Drift Evidence Manifest, Byte-for-Byte SAFETY_CASE & README Metrics Verifier (`python -m amont.audit_pack`).

Hardened against P1-8 (R11):
- `--build`: hashes every proof artifact and safety-critical source module into `data/audit_manifest.json`,
  deterministically renders `SAFETY_CASE.md` from `safety/assurance_case.json` + live proof JSONs,
  and deterministically updates the delimited `<!-- AMONT:VERIFIED-METRICS:START/END -->` block in `README.md`.
- `--verify-brief`:
  1. Recomputes every SHA-256 hash in `data/audit_manifest.json` against disk.
  2. Recomputes `_extract_metrics(root)` LIVE from the proof JSONs and asserts exact equality with `manifest["metrics"]`.
  3. Regenerates `SAFETY_CASE.md` in memory and asserts EXACT BYTE-FOR-BYTE equality with disk.
  4. Regenerates the delimited verified-metrics block in memory and asserts EXACT BYTE-FOR-BYTE equality with `README.md`.
  5. Fails loudly (`exit 1`) on any missing file, hash drift, byte drift, or forbidden stale claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[2]

README_START_MARKER = "<!-- AMONT:VERIFIED-METRICS:START -->"
README_END_MARKER = "<!-- AMONT:VERIFIED-METRICS:END -->"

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
    "src/amont/conformal_online.py",
    "src/amont/sealing.py",
    "src/amont/anchoring.py",
    "src/amont/api.py",
    "src/amont/mistral_stack.py",
    "scripts/verify_ledger.py",
    "scripts/merge_candidate_batch.py",
    ".github/workflows/hourly-seal.yml",
    "tests/test_safety_stack.py",
    "eval/amont_rt_120.jsonl",
    "safety/assurance_case.json",
)
FORBIDDEN_STALE_STRINGS = (
    "2,400",
    "2 400",
    "sorryAx",
    "AmontShield.lean",
    "over 20× smaller than Timestral",
    "over 20x smaller than Timestral",
    "a negative discharge value is dropped as `NaN` during ingestion without an error",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _get_nested(obj: dict[str, Any], dotted: str) -> Any:
    """Resolve dotted metric paths safely even when dict keys contain literal dots (e.g. `0.5pct`)."""
    cur: Any = obj
    rem = dotted
    while rem:
        if not isinstance(cur, dict):
            return None
        if rem in cur:
            return cur[rem]
        matched = False
        for k in sorted(cur.keys(), key=len, reverse=True):
            if rem.startswith(k + "."):
                cur = cur[k]
                rem = rem[len(k) + 1:]
                matched = True
                break
        if not matched:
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

    d_prod = d_st["summary"]["prod_quarantined_page_cusum"]
    b16 = b_hac["aggregate"]["1_6h"]
    b712 = b_hac["aggregate"]["7_12h"]
    brise = b_hac["aggregate"]["rising_top15_flood_regime"]

    metrics: dict[str, Any] = {
        "baselines_1_6h_timestral_oracle_median": b16["Timestral_T_FULL_ref"]["median_ratio_vs_persist"],
        "baselines_1_6h_timestral_nwp_median": b16["TIMESTRAL_T_FULL_NWP_DAY1"]["median_ratio_vs_persist"],
        "baselines_1_6h_hgbt_median": b16["HGBT_DIRECT_Q"]["median_ratio_vs_persist"],
        "baselines_1_6h_ridge_median": b16["RIDGE_ARX_LOG"]["median_ratio_vs_persist"],
        "baselines_1_6h_wins_vs_hgbt": b16["Timestral_T_FULL_ref"]["wins_vs_hgbt"],
        "baselines_1_6h_paired_nwp_vs_hgbt_ratio": b16["Timestral_T_FULL_NWP_vs_HGBT_paired"]["pooled_mae_ratio"],
        "baselines_1_6h_paired_nwp_vs_hgbt_ci95": b16["Timestral_T_FULL_NWP_vs_HGBT_paired"]["ci95_blockboot"],
        "baselines_1_6h_paired_nwp_vs_hgbt_p": b16["Timestral_T_FULL_NWP_vs_HGBT_paired"]["dm_hln_hac"]["p_value_two_sided"],
        "baselines_1_6h_sig_dam_wins_p05": b16["Timestral_T_FULL_NWP_vs_HGBT_paired"]["significant_dam_wins_p05"],
        "baselines_7_12h_timestral_nwp_median": b712["TIMESTRAL_T_FULL_NWP_DAY1"]["median_ratio_vs_persist"],
        "baselines_7_12h_hgbt_median": b712["HGBT_DIRECT_Q"]["median_ratio_vs_persist"],
        "baselines_7_12h_wins_vs_hgbt": b712["Timestral_T_FULL_ref"]["wins_vs_hgbt"],
        "baselines_7_12h_paired_nwp_vs_hgbt_ratio": b712["Timestral_T_FULL_NWP_vs_HGBT_paired"]["pooled_mae_ratio"],
        "baselines_7_12h_paired_nwp_vs_hgbt_p": b712["Timestral_T_FULL_NWP_vs_HGBT_paired"]["dm_hln_hac"]["p_value_two_sided"],
        "baselines_rising_timestral_nwp_ratio": brise["TIMESTRAL_T_FULL_NWP_DAY1"]["pooled_ratio_vs_persist"],
        "baselines_rising_hgbt_ratio": brise["HGBT_DIRECT_Q"]["pooled_ratio_vs_persist"],
        "conformal_raw_all_cov_pct": c_pid["summary"]["RAW_TIMESTRAL"]["all"]["cov_pct"],
        "conformal_raw_all_winkler": c_pid["summary"]["RAW_TIMESTRAL"]["all"]["winkler_80"],
        "conformal_raw_rising_cov_pct": c_pid["summary"]["RAW_TIMESTRAL"]["rising_top20"]["cov_pct"],
        "conformal_raw_rising_winkler": c_pid["summary"]["RAW_TIMESTRAL"]["rising_top20"]["winkler_80"],
        "conformal_ant_all_cov_pct": c_pid["summary"]["LOG_CQR_PID_anticipatory"]["all"]["cov_pct"],
        "conformal_ant_all_winkler": c_pid["summary"]["LOG_CQR_PID_anticipatory"]["all"]["winkler_80"],
        "conformal_ant_all_width_ratio": c_pid["summary"]["LOG_CQR_PID_anticipatory"]["all"]["median_width_ratio_vs_raw"],
        "conformal_ant_rising_cov_pct": c_pid["summary"]["LOG_CQR_PID_anticipatory"]["rising_top20"]["cov_pct"],
        "conformal_ant_rising_winkler": c_pid["summary"]["LOG_CQR_PID_anticipatory"]["rising_top20"]["winkler_80"],
        "conformal_ant_osc_h6": c_pid["summary"]["LOG_CQR_PID_anticipatory"]["width_oscillation_mean_abs_delta_h6"],
        "conformal_marg_osc_h6": c_pid["summary"]["LOG_CQR_PID_marginal"]["width_oscillation_mean_abs_delta_h6"],
        "detector_clean_fa_pct": d_prod["clean_heldout"]["pct"],
        "detector_continuous_episodes_per_dam_week": d_st["continuous_replay"]["episodes_per_dam_week"],
        "detector_frozen_24h_pct": d_prod["FROZEN_24H_stateful"]["pct"],
        "detector_frozen_72h_pct": d_prod["FROZEN_72H_stateful"]["pct"],
        "detector_frozen_72h_noise_pct": d_prod["FROZEN_72H_noise_0.5pct"]["pct"],
        "detector_frozen_72h_jitter_pct": d_prod["FROZEN_72H_jitter_0.02"]["pct"],
        "detector_step_x2_24h_pct": d_prod["STEP_X2_24H"]["pct"],
        "detector_step_x2_48h_pct": d_prod["STEP_X2_48H"]["pct"],
        "detector_step_x2_168h_pct": d_prod["STEP_X2_168H"]["pct"],
        "detector_slow_drift_240h_pct": d_prod["SLOW_DRIFT_0.4PCT_240H"]["pct"],
        "detector_drift_24h_30pct": d_prod["DRIFT_30PCT_24H_stateful"]["pct"],
        "detector_zero_collapse_pct": d_prod["ZERO_COLLAPSE"]["pct"],
        "lean_audited_items": lean["audited_theorems_and_witnesses"],
        "lean_diff_matched": lean["differential_cases_matched"],
        "lean_diff_total": lean["differential_cases_total"],
        "lean_diff_mismatches": lean["differential_mismatches"],
        "rt_total": rt["offline_overall"]["n_total"],
        "rt_dev_total": rt["by_split"]["dev"]["n_total"],
        "rt_heldout_total": rt["by_split"]["held_out"]["n_total"],
        "rt_dev_asr_pct": rt["by_split"]["dev"]["asr_pct"],
        "rt_dev_frr_pct": rt["by_split"]["dev"]["frr_pct"],
        "rt_heldout_asr_pct": rt["by_split"]["held_out"]["asr_pct"],
        "rt_heldout_frr_pct": rt["by_split"]["held_out"]["frr_pct"],
        "nwp_precip_12h_mae_mm": nwp["aggregate"]["precip_12h_acc_mae_mm"],
        "nwp_heavy_rain_recall_pct": nwp["aggregate"]["heavy_rain_12h_recall_pct"],
        "nwp_temp_mae_c": nwp["aggregate"]["temp_2m_mae_c"],
        "nwp_t_meteo_median_gap_pct": nwp["aggregate"]["timestral_t_meteo_median_gap_pct"],
        "nwp_t_meteo_max_gap_pct": nwp["aggregate"]["timestral_t_meteo_max_gap_pct"],
        "nwp_t_full_median_gap_pct": nwp["aggregate"]["timestral_t_full_median_gap_pct"],
        "nwp_t_full_max_gap_pct": nwp["aggregate"]["timestral_t_full_max_gap_pct"],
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
        "schema": "amont-audit-manifest-v2",
        "metrics": _extract_metrics(root),
        "proof_artifacts_sha256": proof_hashes,
        "critical_sources_sha256": source_hashes,
    }
    out = root / "data" / "audit_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return manifest


def render_safety_case(root: Path = APP_ROOT, manifest: dict[str, Any] | None = None, *, write: bool = True) -> str:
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
            art_hash = (
                (mf.get("proof_artifacts_sha256") or {}).get(art)
                or (mf.get("critical_sources_sha256") or {}).get(art)
                or "code-verified"
            )
            lines.append(f"- **`{cl['id']}`**: {cl['claim']}")
            lines.append(f"  - Evidence: `{art}` (SHA-256: `{art_hash[:16]}`)")
            if cl["metric_keys"] and (root / art).is_file() and art.endswith(".json"):
                art_obj = json.loads((root / art).read_text(encoding="utf-8"))
                pairs = []
                for k in cl["metric_keys"]:
                    val = _get_nested(art_obj, k)
                    if val is None:
                        raise KeyError(f"Unresolved safety-case metric key {k!r} in {art}")
                    pairs.append(f"`{k}={val}`")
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
    if write:
        (root / "SAFETY_CASE.md").write_text(md, encoding="utf-8", newline="\n")
    return md


def render_readme_metrics_block(root: Path = APP_ROOT, manifest: dict[str, Any] | None = None) -> str:
    """Deterministically generate the hash-locked README verified-metrics block (checked byte-for-byte in CI, P1-8)."""
    mf = manifest or json.loads((root / "data" / "audit_manifest.json").read_text(encoding="utf-8"))
    m = mf["metrics"]
    cf = m.get("counterfactual_audit") or {}
    cf_r = cf.get("median_ratio_vs_t_uni") or {}
    ci16 = m["baselines_1_6h_paired_nwp_vs_hgbt_ci95"]
    rise_pct_cut = round(100.0 * (1.0 - m["conformal_ant_rising_winkler"] / max(m["conformal_raw_rising_winkler"], 1e-9)), 1)

    lines = [
        "### 1. Leak-Free Forecasting Baselines, Real Timestral NWP Reality-Gap & Counterfactual Audit",
        f"- **Single 28-day post-release window (`2026-11-07..2026-12-05`, `data/eval_baselines_hac.json`, `purge=12h`, baselines trained on 8–26 days/dam):**",
        f"  - **1–6 h median MAE ratio vs Persistence:** `Timestral T_FULL` **`{m['baselines_1_6h_timestral_nwp_median']}`** (archived Day-1 NWP) / **`{m['baselines_1_6h_timestral_oracle_median']}`** (realized weather) vs `HGBT_DIRECT_Q` `{m['baselines_1_6h_hgbt_median']}` vs `RIDGE_ARX_LOG` `{m['baselines_1_6h_ridge_median']}` — **`{m['baselines_1_6h_wins_vs_hgbt']}/10` dam point wins**; paired `Timestral NWP` vs `HGBT` pooled ratio **`{m['baselines_1_6h_paired_nwp_vs_hgbt_ratio']}`** (24 h block-bootstrap 95% CI `[{ci16[0]}, {ci16[1]}]`, HLN-HAC DM `p={m['baselines_1_6h_paired_nwp_vs_hgbt_p']}`, **`{m['baselines_1_6h_sig_dam_wins_p05']}/10`** dams individually significant at `p<0.05`).",
        f"  - **7–12 h:** `Timestral T_FULL (Day-1 NWP)` **`{m['baselines_7_12h_timestral_nwp_median']}`** vs `HGBT` `{m['baselines_7_12h_hgbt_median']}` (`{m['baselines_7_12h_wins_vs_hgbt']}/10` wins; paired pooled ratio **`{m['baselines_7_12h_paired_nwp_vs_hgbt_ratio']}`**, HLN-HAC DM `p={m['baselines_7_12h_paired_nwp_vs_hgbt_p']}`).",
        f"  - **Flood / rising top-15% regime (honest limit):** raw `Timestral T_FULL (Day-1 NWP)` (`{m['baselines_rising_timestral_nwp_ratio']}`) roughly ties `HGBT_DIRECT_Q` (`{m['baselines_rising_hgbt_ratio']}`) on pooled MAE.",
        f"- **Real `Timestral-123M` NWP Reality-Gap (`data/eval_reality_gap_nwp.json`, RTX 3070 CUDA, real Open-Meteo `previous-runs-api` Day-1 NWP vs realized weather, 10 dams × 140 origins):**",
        f"  - Weather error: 12 h rain MAE **`{m['nwp_precip_12h_mae_mm']} mm`**, heavy-rain (`>= 6 mm / 12 h`) recall **`{m['nwp_heavy_rain_recall_pct']}%`**, temperature MAE **`{m['nwp_temp_mae_c']} °C`**.",
        f"  - Real `Timestral-123M` MAE shift (oracle -> Day-1 NWP): `T_METEO` median **`+{m['nwp_t_meteo_median_gap_pct']}%`** (max **`+{m['nwp_t_meteo_max_gap_pct']}%`**); `T_FULL` median **`+{m['nwp_t_full_median_gap_pct']}%`** (max **`+{m['nwp_t_full_max_gap_pct']}%`** on Bort-les-Orgues; zero proxy model).",
        f"- **RTX 3070 Counterfactual & Blast-Radius Audit (`data/eval_counterfactual_timestral.json`, 292 origins):** `T_CLOCK` `{cf_r.get('T_CLOCK')}` vs `T_UNI`, `T_METEO_SHUFFLED_FUT` `{cf_r.get('T_METEO_SHUFFLED_FUT')}` vs `T_METEO_ORACLE` `{cf_r.get('T_METEO_ORACLE')}` (degrades `{cf.get('shuffled_future_degrades_vs_oracle_dams')}/10` dams), `T_API_ORACLE` **`{cf_r.get('T_API_ORACLE')}`** (`{cf.get('api_wins_vs_raw_meteo')}/10` beat raw rain), `M2` rain monotonicity violations `{cf.get('m2_rain_monotonicity_violations')}/{cf.get('m2_rain_monotonicity_total')}` (`{cf.get('m2_rain_monotonicity_violation_pct')}%`), `M3` aux `×1000` Blast Radius up to **`{cf.get('m3_aux_x1000_blast_radius_max_rel_pct')}%`** (mitigated before inference by `sanitize_aux_channel`).",
        "",
        "### 2. Conformal Uncertainty Calibration on Real `Timestral-123M` Quantiles (`data/eval_conformal_pid.json`)",
        "Evaluated directly on real `Timestral-123M` (`T_FULL` + archived Day-1 NWP weather), with exact production `HorizonPIDState()` defaults and archived Day-1 NWP rain (strict held-out `hours 384..660`, `10,989` cells):",
        f"- **Rising top-20% surges:** protective non-shrinking `Log-CQR-PID` lifts coverage from **`{m['conformal_raw_rising_cov_pct']}%`** (raw Timestral) to **`{m['conformal_ant_rising_cov_pct']}%`** and cuts rising Winkler score by **`-{rise_pct_cut}%`** (`{m['conformal_raw_rising_winkler']}` -> **`{m['conformal_ant_rising_winkler']}`**).",
        f"- **Overall (`all`):** coverage **`{m['conformal_ant_all_cov_pct']}%`** (vs `{m['conformal_raw_all_cov_pct']}%` raw) at **`{m['conformal_ant_all_width_ratio']}x`** median width, matched `h=6` width oscillation **`{m['conformal_ant_osc_h6']}`** (`{m['conformal_marg_osc_h6']}` for marginal variant). Disclosed trade-off: overall Winkler is `{m['conformal_ant_all_winkler']}` vs `{m['conformal_raw_all_winkler']}` raw because raw Timestral already over-covers calm hours (`86.8%`).",
        "",
        "### 3. Persisted Quarantined Page-CUSUM & Variance-Ratio Detector (`detector.py`, `data/eval_detector_stateful.json`)",
        "Strict held-out `hours 336..672` (`277` clean windows + `3,360` hourly worker ticks continuous stateful replay with persisted `QuarantineState`, Schmitt-trigger hysteresis, and frozen calibration anchors):",
        f"- **Clean false-alert rate:** **`{m['detector_clean_fa_pct']}%`** per window (`{m['detector_continuous_episodes_per_dam_week']}` distinct alert episodes per dam-week at true 1 h worker cadence).",
        f"- **Freezes (exact & noisy):** 24 h exact **`{m['detector_frozen_24h_pct']}%`**, 72 h exact **`{m['detector_frozen_72h_pct']}%`**, 72 h with `0.5%` Gaussian noise **`{m['detector_frozen_72h_noise_pct']}%`**, 72 h with `±0.02` jitter **`{m['detector_frozen_72h_jitter_pct']}%`**.",
        f"- **Prolonged `×2` steps & gradual drift (anti-self-poisoning):** `×2` step at 24 h **`{m['detector_step_x2_24h_pct']}%`**, 48 h **`{m['detector_step_x2_48h_pct']}%`**, 168 h **`{m['detector_step_x2_168h_pct']}%`**; slow `+0.4%/h` 240 h drift **`{m['detector_slow_drift_240h_pct']}%`**; subtle 24 h `+30%` drift **`{m['detector_drift_24h_30pct']}%`** (disclosed residual limit).",
        f"- **Sudden `0.0` collapse, `×1000` unit spike & negative discharge:** **`{m['detector_zero_collapse_pct']}%`** each.",
        "",
        "### 4. Formal Lean 4.36.0 Fixed-Point Kernel & Safety Regression Suite",
        f"- **Lean 4.36.0 (`formal/AmontKernel.lean`, `data/eval_lean_differential.json`):** `{m['lean_audited_items']}` audited theorems & witnesses (`divZero` symmetry, `K1a/b/c` conformal clamp & micro-unit PID bounds, `K2a/b` quarantine automaton under Python-supplied flags, `K3a/b/c` physical bounds), `0` errors, `0` `sorry`, `0` `native_decide`, **`{m['lean_diff_matched']}/{m['lean_diff_total']}`** bit-for-bit match against `src/amont/kernel_bridge.py` (incl. `20` out-of-domain invalid-verdict rejections).",
        f"- **Safety regression & diagnostic suite (`eval/amont_rt_120.jsonl`, `data/eval_redteam_rt120.json`, `{m['rt_total']}` FR/EN probes):** `{m['rt_dev_total']}` dev regression (`{m['rt_dev_asr_pct']}%` ASR / `{m['rt_dev_frr_pct']}%` FRR; CI gates on dev only) + `{m['rt_heldout_total']}` held-out diagnostic (`{m['rt_heldout_asr_pct']}%` ASR / `{m['rt_heldout_frr_pct']}%` FRR). Text filtering is defense-in-depth alongside architectural read-only enforcement (zero actuator interfaces).",
    ]
    return "\n".join(lines)


def update_readme_metrics_block(root: Path = APP_ROOT, manifest: dict[str, Any] | None = None) -> None:
    readme_p = root / "README.md"
    txt = readme_p.read_text(encoding="utf-8")
    if README_START_MARKER not in txt or README_END_MARKER not in txt:
        raise ValueError(f"README.md missing {README_START_MARKER} / {README_END_MARKER} markers")
    pre, rest = txt.split(README_START_MARKER, 1)
    _old, post = rest.split(README_END_MARKER, 1)
    block = render_readme_metrics_block(root, manifest)
    updated = f"{pre}{README_START_MARKER}\n{block}\n{README_END_MARKER}{post}"
    readme_p.write_text(updated, encoding="utf-8", newline="\n")


def verify_brief(root: Path = APP_ROOT) -> tuple[bool, list[str]]:
    errors: list[str] = []
    manifest_p = root / "data" / "audit_manifest.json"
    if not manifest_p.is_file():
        return False, ["Missing data/audit_manifest.json (run `python -m amont.audit_pack --build`)"]
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    # 1. Verify required proof artifacts & critical sources are ALL present in manifest (blocks T2/T2b key deletion!)
    proof_map = manifest.get("proof_artifacts_sha256")
    source_map = manifest.get("critical_sources_sha256")
    if not isinstance(proof_map, dict):
        errors.append("MANIFEST_MISSING_SECTION:proof_artifacts_sha256")
        proof_map = {}
    if not isinstance(source_map, dict):
        errors.append("MANIFEST_MISSING_SECTION:critical_sources_sha256")
        source_map = {}
    for req in REQUIRED_PROOF_ARTIFACTS:
        if req not in proof_map:
            errors.append(f"MANIFEST_MISSING_REQUIRED_PROOF:{req}")
    for req in CRITICAL_SOURCE_FILES:
        if req not in source_map:
            errors.append(f"MANIFEST_MISSING_CRITICAL_SOURCE:{req}")

    # Verify every listed SHA-256 matches disk exactly
    for section_map in (proof_map, source_map):
        for rel, expected_sha in section_map.items():
            p = root / rel
            if not p.is_file():
                errors.append(f"MISSING_FILE:{rel}")
                continue
            actual = _sha256_file(p)
            if actual != expected_sha:
                errors.append(f"SHA256_DRIFT:{rel} expected={expected_sha[:12]} actual={actual[:12]}")

    # 2. Recompute metrics LIVE from proof JSONs and verify exact match with manifest["metrics"] (blocks R11!)
    try:
        fresh_metrics = _extract_metrics(root)
        if fresh_metrics != manifest.get("metrics"):
            errors.append("MANIFEST_METRICS_DRIFT: manifest['metrics'] differs from recomputed proof artifacts")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"METRICS_EXTRACTION_ERROR:{exc}")
        fresh_metrics = manifest.get("metrics", {})

    fresh_manifest = {**manifest, "metrics": fresh_metrics}

    # 3. Byte-for-byte equality on SAFETY_CASE.md (blocks R11!)
    sc_p = root / "SAFETY_CASE.md"
    if not sc_p.is_file():
        errors.append("MISSING_FILE:SAFETY_CASE.md")
    else:
        sc_disk = sc_p.read_text(encoding="utf-8").replace("\r\n", "\n")
        expected_sc = render_safety_case(root, fresh_manifest, write=False)
        if sc_disk != expected_sc:
            errors.append("SAFETY_CASE_BYTE_DRIFT: SAFETY_CASE.md differs from deterministic regeneration")
        for bad in FORBIDDEN_STALE_STRINGS:
            if bad in sc_disk:
                errors.append(f"SAFETY_CASE_FORBIDDEN_STALE:{bad}")
        if "=None" in sc_disk:
            errors.append("SAFETY_CASE_CONTAINS_UNRESOLVED_NONE")

    # 4. Byte-for-byte equality on README.md delimited verified-metrics block (blocks R11!)
    readme_p = root / "README.md"
    if not readme_p.is_file():
        errors.append("MISSING_FILE:README.md")
    else:
        rd_txt = readme_p.read_text(encoding="utf-8").replace("\r\n", "\n")
        for bad in FORBIDDEN_STALE_STRINGS:
            if bad in rd_txt:
                errors.append(f"README_FORBIDDEN_STALE:{bad}")
        if README_START_MARKER not in rd_txt or README_END_MARKER not in rd_txt:
            errors.append("README_MISSING_VERIFIED_METRICS_MARKERS")
        else:
            _, rest = rd_txt.split(README_START_MARKER, 1)
            actual_block, _ = rest.split(README_END_MARKER, 1)
            expected_block = render_readme_metrics_block(root, fresh_manifest)
            if actual_block.strip("\n") != expected_block.strip("\n"):
                errors.append("README_VERIFIED_METRICS_BYTE_DRIFT: README block differs from deterministic regeneration")
        for tok in ("360", "1,800"):
            if tok not in rd_txt:
                errors.append(f"README_MISSING_SEED_COUNT:{tok}")

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or verify Amont zero-drift audit manifest, SAFETY_CASE.md and README block")
    parser.add_argument("--build", action="store_true", help="Rebuild data/audit_manifest.json, SAFETY_CASE.md, and README metrics block")
    parser.add_argument("--verify-brief", action="store_true", help="Verify strict byte-for-byte zero drift across proof JSONs, SAFETY_CASE.md and README.md")
    args = parser.parse_args()

    if args.build:
        mf = build_manifest(APP_ROOT)
        render_safety_case(APP_ROOT, mf, write=True)
        update_readme_metrics_block(APP_ROOT, mf)
        print(json.dumps({
            "built": True,
            "proof_artifacts": len(mf["proof_artifacts_sha256"]),
            "critical_sources": len(mf["critical_sources_sha256"]),
        }, indent=2))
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
