# Amont — Real-Time French Dam Watch & Forward-Sealed Timestral Benchmark

**Amont** is an open, strictly read-only hydrology monitoring and live evaluation system across **10 diverse French dams** (Génissiat, Vouglans, Villerest, Serre-Ponçon, Sénéchas, Bort-les-Orgues, Naussac, Sarrans, Pannecière, Guerlédan), built end-to-end on the **Mistral AI stack** (`Timestral-123M`, `Mistral Large 4` / `Small 4`, `OCR 4.1`, `Voxtral Mini Transcribe 3`, `Moderation 2603`), **ClickHouse**, and **Langfuse**.

> **Hard Safety Boundary (Art. R. 214-122, French Environmental Code):** Amont is strictly **READ-ONLY**. It never issues or suggests gate, valve, or spillway commands (`assert_read_only_text` enforced on all LLM outputs and operator logs). Every shift action ends with a human-signed entry (`ACK_READ` / `CHECK_ON_SITE` / `DISMISS`).

---

## Why Amont Exists

Most time-series and LLM demos benchmark on static, pre-training datasets with cherry-picked examples. Amont solves two concrete engineering problems at once:

1. **Concrete public watch on critical French dams:** hourly telemetry from **Hub'Eau** (French national hydrometry), hourly precipitation/snowfall/temperature forecasts from **Open-Meteo**, live vigilance and historical floods from **Vigicrues** (`10/10` dams, `7` SPC bulletins, `337` river reaches), and official **EP Loire** regulatory thresholds extracted verbatim by **Mistral OCR 4.1**.
2. **Honest, tamper-evident forward evaluation:** every hour, Amont forecasts `+1 h` to `+12 h` across 5 arms (`PERSIST`, `T_UNI`, `T_MULTI`, `T_METEO`, `T_FULL`), computes a canonical **SHA-256 seal** *before* `target_time` occurs (`target_time > issued_at` enforced), and scores realizations only once the future arrives — exposing real `q10–q90` calibration on calm hours vs surges.

---

## Full Mistral AI Stack (All 5 Models Live-Verified)

| Pillar | Mistral Model | Role in Amont | Measured Proof |
|---|---|---|---|
| **1. Forecasting** | `mistralai/Timestral-123M` (open-weight, CPU) | 12-hour probabilistic inflow/discharge forecasts (`q10–q90`) with Issue #7 constant-covariate guard + online conformal widening | `130.9 ms/dam` on 4 CPU threads (~1.3 s/h for 10 dams); 10/10 dams beat persistence |
| **2. Shift Analyst** | `mistral-large-4-0` (`reasoning_effort="low"`) / `mistral-small-2603` | On-demand bilingual EN/FR read-only shift brief with Langfuse trace ID & hard monthly EUR cap | `4,176 ms`, `0.0023 EUR`/brief, read-only guard verified |
| **3. Regulations OCR** | `mistral-ocr-4-1` | Extracts official EP Loire water-regulation thresholds (`350` / `1,000 m³/s`, `324 / 324.5 / 325 m NGF`) verbatim from public PDFs | `3/3` official PDFs live-verified (`1,649–2,402 ms`/doc) |
| **4. Voice Handover** | `voxtral-mini-transcribe-3` | Hands-free field shift notes with `context_bias` on French dam/station proper nouns (`Génissiat`, `Serre-Ponçon`, `Surjoux`) | `3,260 ms`, 100% verbatim match on test handover WAV |
| **5. Safety Guard** | `mistral-moderation-2603` + deterministic layer | Screens untrusted Vigicrues bulletins & voice notes against prompt injection and SCADA override attempts | `jailbreaking` caught on poisoned bulletin, `0` false positives on benign bulletin |

---

## Measured Benchmark & Physical Sensor-Fault Results

### 1. Post-Release Timestral-123M Benchmark (2026-11-07 → 2026-12-05)

100% of evaluation timestamps occur *after* Timestral-123M's 2026-10-15 release (`revision=5a147287ad`).

| Slice | Persistence MAE Ratio | Timestral Alone (`T_UNI`) | Timestral Multi + Weather (`T_FULL`) | Raw `q10–q90` Coverage |
|---|---:|---:|---:|---:|
| **1–6 h** | `1.000` | `0.698` (10/10 wins) | **`0.639`** (10/10 wins) | `82.7%` (target `80%`) |
| **7–12 h** | `1.000` | `0.711` (10/10 wins) | **`0.652`** (10/10 wins) | `82.3%` |
| **Top 15% surges** | `1.000` | `0.702` (10/10 wins) | **`0.607`** (`T_METEO`) / **`0.635`** (`T_FULL`) | `61–67%` → addressed by online conformal widening (`conformal.py`) |

- **Scientific caveat (disclosed in UI & API):** The offline benchmark uses realized Open-Meteo `past_days` weather (upper bound of weather gain). Live forward-sealed runs (`meteo_is_live=True`) measure true NWP forecast error.

### 2. Cross-Station Physical Sensor-Fault Detector (`detector.py`)

Causal 192-hour rolling `log1p`-Ridge pairwise station consistency + 48-hour median bias recentering + per-station flat-run calibration:

- **Clean false alerts:** `1.4%` (`5/356` windows)
- **Clean real-flood surge false alerts:** `2.6%` (`1/39` surge windows)
- **Hub'Eau unit ×1000 fault recall:** `100.0%` (`356/356`)
- **Frozen 6h sensor recall:** `100.0%` on all 7 non-regulated dynamic dams (`71.9%` overall, honestly reflecting flat outflow on regulated reservoirs)

---

## Architecture & Isolation Guarantees

- **Strict Live vs Sandbox separation:** Real telemetry is stored with `is_simulation=0`. All 4 interactive stress tests (`frozen_sensor`, `unit_clock_fault`, `prompt_injection_bulletin`, `real_flood_blackout`) execute with `is_simulation=1` and never pollute live sensor checks or sealed scoreboards.
- **Zero-silent-failure boundaries:** Missing API keys, timeouts, monthly budget caps, invalid base64 audio, negative discharge values, and backward forecast timestamps all fail loudly with explicit machine-readable error codes.
- **Storage & Observability:** Dual-mode SQLite (zero-config local/CI) + ClickHouse Cloud (`sql/clickhouse_schema.sql`) and Langfuse v5 trace IDs.

---

## Quickstart (Cross-Platform)

```bash
# 1. Install package + test dependencies
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PS:  .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Run full invariant, hostile API, and Vigicrues test suite (14 tests)
pytest -q

# 3. Seed local SQLite database from verified Hub'Eau + Open-Meteo dataset (360 baseline seals; use seed-p2-timestral for 1,800 Timestral-123M seals)
python -m amont.worker seed-p2

# 4. Run cold-start runtime probe (starts server, checks 10 dams, SHA-256 seal, stress tests, OCR & Vigicrues)
python scripts/runtime_probe.py

# 5. Start local web dashboard (EN default + 1-click FR toggle)
uvicorn amont.api:app --host 127.0.0.1 --port 8080
```

For live Mistral API calls (`Large 4`, `OCR 4.1`, `Voxtral`, `Moderation 2603`), ClickHouse Cloud, and Langfuse EU, copy `.env.example` to `.env`, install `pip install -e ".[mistral]"`, and see [deploy/DEPLOY-LIVE.md](deploy/DEPLOY-LIVE.md).

## License

MIT — see [LICENSE](LICENSE).
