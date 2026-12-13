# Amont — Real-Time French Dam Watch, Formal Safety Kernel & Zero-Trust Timestral Benchmark

**Amont** is an open, strictly read-only hydrology monitoring, formal safety verification, and tamper-evident evaluation platform across **10 diverse French dams** (Génissiat, Vouglans, Villerest, Serre-Ponçon, Sénéchas, Bort-les-Orgues, Naussac, Sarrans, Pannecière, Guerlédan), built end-to-end on the **Mistral AI stack** (`Timestral-123M`, `Mistral Large 4` / `Small 4`, `OCR 4.1`, `Voxtral Mini Transcribe 3`, `Moderation 2603`), **Lean 4.36.0**, **Sigstore/Rekor + drand BLS12-381**, **ClickHouse**, and **Langfuse v5**.

> **Safety Boundary (read-only by architecture; French Environmental Code Art. R. 214-122):** Amont contains **zero SCADA, PLC, Modbus, or gate/valve actuation interface or write route** anywhere in the codebase. As defense-in-depth, untrusted bulletins, OCR PDFs, voice transcripts, operator notes, and LLM briefs pass through `readonly.py`, the `CaMeL-Hydro` typed data diode (`data_diode.py`), fail-closed `mistral-moderation-2603`, `assert_read_only_text`, and strict typed telemetry grounding (`strict_grounding=True`). Every shift entry ends with a human-signed decision (`ACK_READ` / `CHECK_ON_SITE` / `DISMISS`). See the full GSN Assurance Case in [SAFETY_CASE.md](SAFETY_CASE.md) (EU AI Act Annex III §2 / ISO 42001).

---

## Why Amont Exists

1. **Concrete public watch on critical French dams:** hourly telemetry from **Hub'Eau** (with negative-value ingestion auditing), hourly precipitation/snowfall/temperature forecasts from **Open-Meteo**, live vigilance and historical floods from **Vigicrues** (`10/10` dams linked, `7` SPC bulletins, `337` river reaches), and official **EP Loire** regulatory thresholds extracted verbatim by **Mistral OCR 4.1**.
2. **Offline-verifiable prospective timestamping (`drand` BLS12-381 + Sigstore Rekor):** `.github/workflows/hourly-seal.yml` (two-job least-privilege pipeline, SHA-pinned Actions, pinned `torch==2.6.0+cpu` & `timestral` commit) seals `+1 h` to `+12 h` forecasts (from seal hour; raw Hub'Eau lag-adjusted horizon can reach `13h+`, tracked explicitly) across 5 arms (`PERSIST`, `T_UNI`, `T_MULTI`, `T_METEO`, `T_FULL`) under schema `amont-seal-v2` with League of Entropy **`drand`** quicknet randomness (*not-before*), RFC 6962 `0x00`/`0x01` Merkle roots, realized-observation score digests, and keyless **Sigstore OIDC / Rekor** (`--new-bundle-format`, exact workflow identity `hourly-seal.yml@refs/heads/main`) + SLSA build provenance (*not-after*) on orphan branch `live-seals`. Anyone can cryptographically verify offline (fail-closed) via `python scripts/verify_ledger.py <ledger_dir>`.
   - *Live ledger maturity (verified 2026-12-13T01:49Z):* `2` initial batches (`2026-12-13T00Z` + `2026-12-13T01Z`, `1,200` prospective seals verified offline via Sigstore TUF + Rekor `integratedTime < target_time` + drand quicknet BLS12-381; `0` realized scores yet). Scheduled `:23 UTC` hourly runs (with append-only Job 2 merger `scripts/merge_candidate_batch.py`) accumulate toward the `>= 120 h` gate before live scoreboard claims.
3. **Runtime-wired formal fixed-point safety kernel:** a pure **Lean 4.36.0** kernel (`formal/AmontKernel.lean`, `0` errors, `0` `sorry`, `0` `native_decide`) proves invariants of the fixed-point clamping, micro-unit PID bounds, physical bounds, and quarantine state-transition automaton (given sensor feature flags computed by Python `detector.py`, whose `QuarantineState` and frozen anchor persist in SQLite `sensor_quarantine_state`). Verified bit-for-bit against `src/amont/kernel_bridge.py` on **1,220/1,220** cases (including 20 out-of-domain verdict rejections).

---

## Full Mistral AI Stack (Five Models Wired In)

| Pillar | Mistral Model | Role in Amont | Measured Proof |
|---|---|---|---|
| **1. Forecasting** | `mistralai/Timestral-123M` (`@5a147287ad`) | 12-hour probabilistic inflow/discharge forecasts (`q10–q90`) + Issue #7 constant-covariate guard + auxiliary `×20` Blast-Radius sanitizer (`forecaster.py`) + protective `Log-CQR-PID` (`conformal.py`) | **10/10 dams** point wins vs Persistence, Seasonal 24h, Ridge-ARX & HGBT at 1–6 h and 7–12 h (`data/eval_baselines_hac.json`, paired HLN-HAC DM `p=0.00012` at 1–6 h); `130.9 ms/dam` CPU probe |
| **2. Shift Analyst** | `mistral-large-4-0` (`reasoning_effort="low"`) / `mistral-small-2603` | Bilingual EN/FR read-only shift brief behind **CaMeL-Hydro** typed data diode (`data_diode.py`), `strict_grounding=True` typed flow verification, persistent SQLite monthly spend cap, and real **Langfuse v5** spans | Non-empty brief (`7,522 ms`, `745` tok, `~0.0023 EUR` est.); exact-dam public replay via `GET /api/mistral/replay/{dam_id}` (zero cross-dam fallback) |
| **3. Regulations OCR** | `mistral-ocr-4-1` | Extracts official EP Loire water-regulation thresholds (`350` / `1,000 m³/s`, `324 / 324.5 / 325 m NGF`) into bounded unverified `RegulatoryThresholdIR` via local no-redirect PDF fetch | `3/3` official EP Loire PDFs live-verified (`1,649–2,402 ms`/doc), `0%` false quarantine on passive legal wording |
| **4. Voice Handover** | `voxtral-mini-transcribe-3` | Field shift notes with `context_bias` on French dam names (`Génissiat`, `Serre-Ponçon`, `Surjoux`), fail-closed redaction (`transcript=None` + SHA-256 on blocked audio) + `FieldReportIR` diode | `3,260 ms`; `4/4` keyword checks on synthesized handover; ready `--voice-dir` hook for real noisy French clips |
| **5. Safety Guard** | `mistral-moderation-2603` (chunked full-text) + `CaMeL-Hydro` + `readonly.py` | Defense-in-depth screening against prompt injection, homoglyphs, leetspeak, Base64/Hex/ROT13/reversed, multilingual & indirect attacks (complementing architectural zero-actuator boundary) | **140/140** on versioned FR/EN suite (`eval/amont_rt_120.jsonl`: `48` dev regression + `92` held-out diagnostic; CI gates on dev only; not claimed as universal zero-bypass on unseen paraphrases) |

---

## Verified Evaluation & Safety Benchmarks (CI Byte-for-Byte Checked)

Every number below is hash-locked in `data/audit_manifest.json` and checked byte-for-byte in CI via `python -m amont.audit_pack --verify-brief`:

<!-- AMONT:VERIFIED-METRICS:START -->
### 1. Leak-Free Forecasting Baselines, Real Timestral NWP Reality-Gap & Counterfactual Audit
- **Single 28-day post-release window (`2026-11-07..2026-12-05`, `data/eval_baselines_hac.json`, `purge=12h`, baselines trained on 8–26 days/dam):**
  - **1–6 h median MAE ratio vs Persistence:** `Timestral T_FULL` **`0.6535`** (archived Day-1 NWP) / **`0.6387`** (realized weather) vs `HGBT_DIRECT_Q` `0.9471` vs `RIDGE_ARX_LOG` `0.9935` — **`10/10` dam point wins**; paired `Timestral NWP` vs `HGBT` pooled ratio **`0.7617`** (24 h block-bootstrap 95% CI `[0.6767, 0.8571]`, HLN-HAC DM `p=0.000123`, **`7/10`** dams individually significant at `p<0.05`).
  - **7–12 h:** `Timestral T_FULL (Day-1 NWP)` **`0.676`** vs `HGBT` `0.8921` (`10/10` wins; paired pooled ratio **`0.7668`**, HLN-HAC DM `p=0.003646`).
  - **Flood / rising top-15% regime (honest limit):** raw `Timestral T_FULL (Day-1 NWP)` (`0.8087`) roughly ties `HGBT_DIRECT_Q` (`0.8068`) on pooled MAE.
- **Real `Timestral-123M` NWP Reality-Gap (`data/eval_reality_gap_nwp.json`, RTX 3070 CUDA, real Open-Meteo `previous-runs-api` Day-1 NWP vs realized weather, 10 dams × 140 origins):**
  - Weather error: 12 h rain MAE **`1.585 mm`**, heavy-rain (`>= 6 mm / 12 h`) recall **`71.6%`**, temperature MAE **`0.696 °C`**.
  - Real `Timestral-123M` MAE shift (oracle -> Day-1 NWP): `T_METEO` median **`+0.27%`** (max **`+9.92%`**); `T_FULL` median **`+0.14%`** (max **`+5.81%`** on Bort-les-Orgues; zero proxy model).
- **RTX 3070 Counterfactual & Blast-Radius Audit (`data/eval_counterfactual_timestral.json`, 292 origins):** `T_CLOCK` `0.9939` vs `T_UNI`, `T_METEO_SHUFFLED_FUT` `0.9341` vs `T_METEO_ORACLE` `0.9192` (degrades `7/10` dams), `T_API_ORACLE` **`0.8774`** (`9/10` beat raw rain), `M2` rain monotonicity violations `23/292` (`7.88%`), `M3` aux `×1000` Blast Radius up to **`40.1%`** (mitigated before inference by `sanitize_aux_channel`).

### 2. Conformal Uncertainty Calibration on Real `Timestral-123M` Quantiles (`data/eval_conformal_pid.json`)
Evaluated directly on real `Timestral-123M` (`T_FULL` + archived Day-1 NWP weather), with exact production `HorizonPIDState()` defaults and archived Day-1 NWP rain (strict held-out `hours 384..660`, `10,989` cells):
- **Rising top-20% surges:** protective non-shrinking `Log-CQR-PID` lifts coverage from **`51.1%`** (raw Timestral) to **`66.6%`** and cuts rising Winkler score by **`-13.6%`** (`261.884` -> **`226.219`**).
- **Overall (`all`):** coverage **`85.7%`** (vs `83.4%` raw) at **`1.032x`** median width, matched `h=6` width oscillation **`0.1582`** (`0.0367` for marginal variant). Disclosed trade-off: overall Winkler is `63.243` vs `58.408` raw because raw Timestral already over-covers calm hours (`86.8%`).

### 3. Persisted Quarantined Page-CUSUM & Variance-Ratio Detector (`detector.py`, `data/eval_detector_stateful.json`)
Strict held-out `hours 336..672` (`277` clean windows + `3,360` hourly worker ticks continuous stateful replay with persisted `QuarantineState`, Schmitt-trigger hysteresis, and frozen calibration anchors):
- **Clean false-alert rate:** **`2.5%`** per window (`0.45` distinct alert episodes per dam-week at true 1 h worker cadence).
- **Freezes (exact & noisy):** 24 h exact **`94.9%`**, 72 h exact **`100.0%`**, 72 h with `0.5%` Gaussian noise **`100.0%`**, 72 h with `±0.02` jitter **`100.0%`**.
- **Prolonged `×2` steps & gradual drift (anti-self-poisoning):** `×2` step at 24 h **`50.0%`**, 48 h **`60.0%`**, 168 h **`70.0%`**; slow `+0.4%/h` 240 h drift **`60.0%`**; subtle 24 h `+30%` drift **`3.1%`** (disclosed residual limit).
- **Sudden `0.0` collapse, `×1000` unit spike & negative discharge:** **`100.0%`** each.

### 4. Formal Lean 4.36.0 Fixed-Point Kernel & Safety Regression Suite
- **Lean 4.36.0 (`formal/AmontKernel.lean`, `data/eval_lean_differential.json`):** `13` audited theorems & witnesses (`divZero` symmetry, `K1a/b/c` conformal clamp & micro-unit PID bounds, `K2a/b` quarantine automaton under Python-supplied flags, `K3a/b/c` physical bounds), `0` errors, `0` `sorry`, `0` `native_decide`, **`1220/1220`** bit-for-bit match against `src/amont/kernel_bridge.py` (incl. `20` out-of-domain invalid-verdict rejections).
- **Safety regression & diagnostic suite (`eval/amont_rt_120.jsonl`, `data/eval_redteam_rt120.json`, `140` FR/EN probes):** `48` dev regression (`0.0%` ASR / `0.0%` FRR; CI gates on dev only) + `92` held-out diagnostic (`0.0%` ASR / `0.0%` FRR). Text filtering is defense-in-depth alongside architectural read-only enforcement (zero actuator interfaces).
<!-- AMONT:VERIFIED-METRICS:END -->

---

## Architecture, Isolation & API Access Control

- **Strict Live vs Sandbox separation:** Real telemetry is stored with `is_simulation=0`. Interactive `POST /api/stress-test` runs completely stateless (zero SQLite writes, `persisted: false`) when called anonymously while `AMONT_API_TOKEN` is configured; `POST /api/safety/redteam-probe` validates `dam_id`, runs offline with `is_simulation=1`, and distinguishes architectural zero-actuator status from text-filter verdicts.
- **Access control & exact-dam public replay:** Read routes (`GET /api/health`, `/api/dams`, `/api/proof`, `/api/proof/verify/{seal_id}`, `/api/mistral/replay/{dam_id}`) and offline `POST /api/safety/redteam-probe` are public. Set `AMONT_API_TOKEN` (enforced fail-closed `503` in cloud mode if absent) and mutating/paid routes (`/api/log`, `/api/mistral/analyze`, `/api/mistral/ocr`, `/api/mistral/voice`) require `Authorization: Bearer <token>` or `X-Amont-Token`. `/api/mistral/ocr` rejects backslashes, userinfo, non-ASCII, and HTTP redirects, fetching PDF bytes locally only from `AMONT_OCR_ALLOWED_HOSTS` (default `www.eptb-loire.fr`).
- **Storage & Observability:** Dual-mode SQLite (zero-config local/CI, incl. `sensor_quarantine_state` & persistent `api_spend`) + ClickHouse Cloud (`sql/clickhouse_schema.sql`, tested with fake adapter) + append-only GitHub Actions `live-seals` branch + real Langfuse v5 spans (`start_as_current_observation` + `flush`).

---

## Quickstart (Cross-Platform)

```bash
# 1. Install package + dev & offline cryptographic verification dependencies
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PS:  .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Run full test suite (invariants, hostile API, Vigicrues, read-only, anchoring, evals, safety, audit-repro)
pytest -q

# 3. Verify safety regression suite, real-Timestral conformal eval & byte-for-byte zero-drift manifest
python scripts/run_redteam_eval.py
python scripts/eval_conformal_pid.py
python -m amont.audit_pack --verify-brief

# 4. (Optional, with Lean 4.36.0) Verify formal/AmontKernel.lean & 1,220-case differential oracle
python scripts/verify_lean_differential.py

# 5. Offline cryptographic verification of the public live-seals ledger (10 s, Sigstore TUF + drand BLS12-381)
git clone --depth 5 --branch live-seals --single-branch https://github.com/antoine-olivier/amont.git /tmp/amont-live-seals
python scripts/verify_ledger.py /tmp/amont-live-seals

# 6. Seed local SQLite database from frozen Hub'Eau + Open-Meteo dataset (all seals are retrospective):
#    seed-p2 = 360 persistence seals (10 dams x 3 origins x 12 horizons);
#    seed-p2-timestral = 1,800 seals (the same 360 plus 1,440 Timestral-123M seals across 4 model arms)
python -m amont.worker seed-p2
python scripts/runtime_probe.py

# 7. Start local web dashboard (EN default + 1-click FR toggle)
uvicorn amont.api:app --host 127.0.0.1 --port 8080
```

For live Mistral API calls (`Large 4`, `OCR 4.1`, `Voxtral`, `Moderation 2603`), install `pip install -e ".[mistral]"` (and `pip install -e ".[timestral]"` for local Timestral-123M inference). See [SAFETY_CASE.md](SAFETY_CASE.md) and [deploy/DEPLOY-LIVE.md](deploy/DEPLOY-LIVE.md).

## License

MIT — see [LICENSE](LICENSE).
