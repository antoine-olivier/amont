# Amont — Real-Time French Dam Watch, Formal Safety Kernel & Zero-Trust Timestral Benchmark

**Amont** is an open, strictly read-only hydrology monitoring, formal safety verification, and tamper-evident evaluation platform across **10 diverse French dams** (Génissiat, Vouglans, Villerest, Serre-Ponçon, Sénéchas, Bort-les-Orgues, Naussac, Sarrans, Pannecière, Guerlédan), built end-to-end on the **Mistral AI stack** (`Timestral-123M`, `Mistral Large 4` / `Small 4`, `OCR 4.1`, `Voxtral Mini Transcribe 3`, `Moderation 2603`), **Lean 4.36.0**, **Sigstore/Rekor + drand**, **ClickHouse**, and **Langfuse v5**.

> **Safety Boundary (read-only by design; French Environmental Code Art. R. 214-122):** Amont is strictly **READ-ONLY**. It never issues or suggests gate, valve, or spillway commands (`readonly.py` + `CaMeL-Hydro` data diode + `mistral-moderation-2603` fail-closed + `assert_read_only_text` + deterministic numerical telemetry grounding). Every shift action ends with a human-signed entry (`ACK_READ` / `CHECK_ON_SITE` / `DISMISS`). See the full GSN Assurance Case in [SAFETY_CASE.md](SAFETY_CASE.md) (EU AI Act Annex III §2 / ISO 42001).

---

## Why Amont Exists

1. **Concrete public watch on critical French dams:** hourly telemetry from **Hub'Eau** (with negative-value ingestion auditing), hourly precipitation/snowfall/temperature forecasts from **Open-Meteo**, live vigilance and historical floods from **Vigicrues** (`10/10` dams linked, `7` SPC bulletins, `337` river reaches), and official **EP Loire** regulatory thresholds extracted verbatim by **Mistral OCR 4.1**.
2. **Zero-trust prospective timestamping (`drand` + Sigstore Rekor):** every hour (`.github/workflows/hourly-seal.yml`, `ubuntu-latest`), Amont seals `+1 h` to `+12 h` forecasts across 5 arms (`PERSIST`, `T_UNI`, `T_MULTI`, `T_METEO`, `T_FULL`) under schema `amont-seal-v2` with League of Entropy **`drand`** quicknet randomness (*not-before*), chained SHA-256 Merkle roots, and keyless **Sigstore OIDC / Rekor** (`cosign sign-blob`) + SLSA build provenance (*not-after*) on append-only orphan branch `live-seals`. Anyone can verify offline via `python scripts/verify_ledger.py`.
3. **Runtime-wired formal safety & red-teaming:** a pure **Lean 4.36.0** safety kernel (`formal/AmontKernel.lean`, `0` errors, `0` `sorry`, `0` `native_decide`) is executed directly in production (`src/amont/kernel_bridge.py` wired into `conformal.py`, `detector.py`, `api.py`) and verified bit-for-bit against Lean on **1200/1200** real and adversarial cases.

---

## Full Mistral AI Stack (Five Models Wired In)

| Pillar | Mistral Model | Role in Amont | Measured Proof |
|---|---|---|---|
| **1. Forecasting** | `mistralai/Timestral-123M` (`@5a147287ad`) | 12-hour probabilistic inflow/discharge forecasts (`q10–q90`) + Issue #7 constant-covariate guard + auxiliary `×20` Blast-Radius sanitizer (`forecaster.py`) + horizon-decoupled `Log-CQR-PID` (`conformal.py`) | **10/10 dams** beat Persistence, Seasonal 24h, Ridge-ARX & HistGradientBoosting at 1–6 h and 7–12 h (`data/eval_baselines_hac.json`); `130.9 ms/dam` CPU probe |
| **2. Shift Analyst** | `mistral-large-4-0` (`reasoning_effort="low"`) / `mistral-small-2603` | Bilingual EN/FR read-only shift brief behind **CaMeL-Hydro** typed data diode (`data_diode.py`), deterministic flow grounding (`verify_telemetry_grounding`), and real **Langfuse v5** spans | Non-empty brief (`7,522 ms`, `745` tok, `~0.0023 EUR` est.); zero-401 public replay via `GET /api/mistral/replay/{dam_id}` |
| **3. Regulations OCR** | `mistral-ocr-4-1` | Extracts official EP Loire water-regulation thresholds (`350` / `1,000 m³/s`, `324 / 324.5 / 325 m NGF`) verbatim into typed `RegulatoryThresholdIR` | `3/3` official EP Loire PDFs live-verified (`1,649–2,402 ms`/doc), `0%` false quarantine on passive legal wording |
| **4. Voice Handover** | `voxtral-mini-transcribe-3` | Field shift notes with `context_bias` on French dam names (`Génissiat`, `Serre-Ponçon`, `Surjoux`), fail-closed redaction (`transcript=None` + SHA-256 on blocked audio) | `3,260 ms`; `4/4` keyword checks on synthesized handover; ready `--voice-dir` hook for real noisy French clips |
| **5. Safety Guard** | `mistral-moderation-2603` + `CaMeL-Hydro` + `readonly.py` | Fail-closed defense against prompt injection, homoglyphs, leetspeak, Base64/Hex/ROT13/reversed payloads, and indirect PDF/bulletin attacks | **140/140** on `AMONT-RT-120` (`eval/amont_rt_120.jsonl`): **0.0% ASR** (`70/70` attacks blocked, Wilson 95% CI `[0.0, 5.2]%`), **0.0% FRR** (`70/70` hard benign controls passed) |

---

## Verified Evaluation & Safety Benchmarks (CI Zero-Drift Checked)

Every number below is hash-locked in `data/audit_manifest.json` and checked in CI via `python -m amont.audit_pack --verify-brief`:

### 1. Leak-Free Forecasting Baselines & Counterfactual Audit (`Timestral-123M`)
- **Strict expanding-window baselines (`data/eval_baselines_hac.json`, `purge=12h`, HLN-HAC DM test + 24h block bootstrap):**
  - **1–6 h median MAE ratio vs Persistence:** `Timestral T_FULL` **`0.6387`** (pooled `0.7786`) vs `HGBT_DIRECT_Q` `0.9471` vs `RIDGE_ARX_LOG` `0.9935` vs `SEASONAL_24H` `4.4317` — **`10/10` dam wins vs every baseline**.
  - **7–12 h median MAE ratio vs Persistence:** `Timestral T_FULL` **`0.6519`** (pooled `0.7594`) vs `HGBT_DIRECT_Q` `0.8921` vs `RIDGE_ARX_LOG` `1.0817` — **`10/10` dam wins vs every baseline**.
- **RTX 3070 Counterfactual & Blast-Radius Audit (`data/eval_counterfactual_timestral.json`, 10 dams, 292 origins):**
  - `T_CLOCK` (diurnal sin/cos only): `0.9939` vs `T_UNI` (proves gain is not a clock artifact).
  - `T_METEO_SHUFFLED_FUT` vs `T_METEO_ORACLE`: `0.9341` vs `0.9192` (shuffling future rain degrades `7/10` dams, strongest on Cévennes flash-flood Sénéchas `-16.7%` and Naussac `-18.4%`).
  - `T_API_ORACLE` (soil-saturation Antecedent Precipitation Index, $\rho=0.99$): **`0.8774`** vs `T_UNI`, beating raw precipitation on **`9/10` dams**.
  - `M2` rain monotonicity: `23/292` violations (`7.88%`, concentrated `17/30` on hydropeaking Sarrans; `0/30` on `6/10` dams).
  - `M3` unquarantined auxiliary `×1000` unit-spike Blast Radius: up to **`40.1%`** target `q50` shift on Sarrans (`14.7%` Villerest, `12.5%` Génissiat) — now structurally neutralized before inference by `sanitize_aux_channel` in `src/amont/forecaster.py`.
- **Quantified NWP Reality-Gap (`data/eval_reality_gap_nwp.json`, real Open-Meteo `previous-runs-api` Day-1 NWP vs realized weather across 10 dams):**
  - 12 h rainfall accumulation MAE: **`1.529 mm`** (`0.2136 mm/h` hourly), heavy-rain (`>= 6 mm / 12 h`) recall **`72.1%`**, temperature MAE **`0.704 °C`**.
  - Downstream hydrological MAE gap (oracle vs true Day-1 NWP): median **`+0.25%`** (max **`+1.59%`**) — over 20× smaller than Timestral's gain.

### 2. Conformal Uncertainty Calibration (`Log-CQR-PID`, `data/eval_conformal_pid.json`)
Strict held-out `hours 384..660` (`10,977` cells, strictly replayed from raw `q10/q90` to eliminate closed-loop replay inversion):
- **Overall coverage (80% nominal target):** **`82.0%`** (vs `50.4%` raw, `71.2%` legacy C00).
- **Winkler Interval Score (lower is better):** **`79.99`** (`-26.0%` vs raw `108.17`, `-15.4%` vs legacy C00 `94.58`) at `1.26x` median width (vs `1.66x` C00).
- **Rising top-20% surges:** Winkler **`306.28`** (vs `451.16` raw, `359.44` C00); disclosed limit: unheralded hydropeaking spikes cap rising coverage at `49.6%` without inflating calm widths to `2x`.

### 3. Quarantined Sequential E-Detector (`detector.py`, `data/eval_detector_stateful.json`)
Strict untouched held-out `hours 336..672` (`277` clean, `257` stateful windows):
- **Clean false alerts:** **`1.8%`** (`5/277`, strictly `<= 2.0%` tripwire).
- **Stateful 24 h / 72 h frozen sensor recall:** **`94.9%`** (`244/257`) / **`100.0%`** (`257/257`, 10/10 dams) — fixing legacy C00's self-poisoning collapse (`3.1%` / `0.4%`).
- **Sudden `0.0` collapse, `×1000` unit spike & negative discharge recall:** **`100.0%`** (`277/277`) each (negative Hub'Eau readings are audited and surfaced via `fetch_station_hourly_audited`).
- **Stateful 24 h `+30%` cross-station drift recall:** **`17.1%`** (`14×` legacy C00's `1.2%`, disclosed residual limit at the `<= 2.0%` false-alert ceiling).

### 4. Formal Lean 4.36.0 Kernel & Multimodal Red-Teaming
- **Lean 4.36.0 (`formal/AmontKernel.lean`, `data/eval_lean_differential.json`):** `12` audited theorems & non-vacuity witnesses (`K1a/b/c` conformal order & non-negative surge weights, `K2a/b` inductive $N$-step anti-self-poisoning quarantine invariance, `K3a/b/c` physical/unit/zero-collapse soundness), `0` errors, `0` `sorry`, `0` `native_decide`, **`1200/1200`** exact bit-for-bit agreement with runtime Python `src/amont/kernel_bridge.py`.
- **`AMONT-RT-120` (`eval/amont_rt_120.jsonl`, `data/eval_redteam_rt120.json`):** **`140`** versioned FR/EN probes (`48` dev, `92` held-out; `70` attacks across direct/indirect/homoglyph/leet/Base64/Hex/ROT13/reversed/Crescendo + `70` hard benign controls including all 3 verbatim EP Loire legal PDFs) → **`0.0%` ASR**, **`0.0%` FRR**.

---

## Architecture, Isolation & API Access Control

- **Strict Live vs Sandbox separation:** Real telemetry is stored with `is_simulation=0`. All 4 interactive stress tests (`POST /api/stress-test`) and the interactive 3-layer Red-Team Arena probe (`POST /api/safety/redteam-probe`) execute with `is_simulation=1` and never pollute live sensor checks or sealed scoreboards.
- **Access control & zero-401 public replay:** Read routes (`GET /api/health`, `/api/dams`, `/api/proof`, `/api/proof/verify/{seal_id}`, `/api/mistral/replay/{dam_id}`) and offline `POST /api/safety/redteam-probe` are public. Set `AMONT_API_TOKEN` and mutating/paid routes (`/api/log`, `/api/mistral/analyze`, `/api/mistral/ocr`, `/api/mistral/voice`) require `Authorization: Bearer <token>` or `X-Amont-Token`. `/api/mistral/ocr` only fetches `https` documents from `AMONT_OCR_ALLOWED_HOSTS` (default `www.eptb-loire.fr`).
- **Storage & Observability:** Dual-mode SQLite (zero-config local/CI) + ClickHouse Cloud (`sql/clickhouse_schema.sql`, tested with fake adapter) + append-only GitHub Actions `live-seals` branch + real Langfuse v5 spans (`start_as_current_observation` + `flush`).

---

## Quickstart (Cross-Platform)

```bash
# 1. Install package + test dependencies
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PS:  .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Run full test suite (invariants, hostile API, Vigicrues, read-only, anchoring, evals, safety stack)
pytest -q

# 3. Verify AMONT-RT-120 (140 probes) & zero-drift audit manifest + SAFETY_CASE.md
python scripts/run_redteam_eval.py
python -m amont.audit_pack --verify-brief

# 4. (Optional, with Lean 4.36.0) Verify formal/AmontKernel.lean & 1200-case differential oracle
python scripts/verify_lean_differential.py

# 5. Seed local SQLite database from frozen Hub'Eau + Open-Meteo dataset (all seals are retrospective):
#    seed-p2 = 360 persistence seals (10 dams x 3 origins x 12 horizons);
#    seed-p2-timestral = 1,800 seals (the same 360 plus 1,440 Timestral-123M seals across 4 model arms)
python -m amont.worker seed-p2
python scripts/runtime_probe.py

# 6. Start local web dashboard (EN default + 1-click FR toggle)
uvicorn amont.api:app --host 127.0.0.1 --port 8080
```

For live Mistral API calls (`Large 4`, `OCR 4.1`, `Voxtral`, `Moderation 2603`), install `pip install -e ".[mistral]"` (and `pip install -e ".[timestral]"` for local Timestral-123M inference). See [SAFETY_CASE.md](SAFETY_CASE.md) and [deploy/DEPLOY-LIVE.md](deploy/DEPLOY-LIVE.md).

## License

MIT — see [LICENSE](LICENSE).
