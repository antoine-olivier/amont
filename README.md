# Amont — Real-Time French Dam Watch & Hash-Sealed Timestral Benchmark

**Amont** is an open, strictly read-only hydrology monitoring and live evaluation system across **10 diverse French dams** (Génissiat, Vouglans, Villerest, Serre-Ponçon, Sénéchas, Bort-les-Orgues, Naussac, Sarrans, Pannecière, Guerlédan), built end-to-end on the **Mistral AI stack** (`Timestral-123M`, `Mistral Large 4` / `Small 4`, `OCR 4.1`, `Voxtral Mini Transcribe 3`, `Moderation 2603`), **ClickHouse**, and **Langfuse**.

> **Safety Boundary (read-only by design; Art. R. 214-122 of the French Environmental Code is cited as context):** Amont is strictly **READ-ONLY**. It never issues or suggests gate, valve, or spillway commands (`assert_read_only_text` enforced on all LLM outputs and operator logs). Every shift action ends with a human-signed entry (`ACK_READ` / `CHECK_ON_SITE` / `DISMISS`).

---

## Why Amont Exists

Most time-series and LLM demos benchmark on static, pre-training datasets with cherry-picked examples. Amont solves two concrete engineering problems at once:

1. **Concrete public watch on critical French dams:** hourly telemetry from **Hub'Eau** (French national hydrometry), hourly precipitation/snowfall/temperature forecasts from **Open-Meteo**, live vigilance and historical floods from **Vigicrues** (dated snapshot: `10/10` dams linked, `7` SPC bulletins, `337` river reaches; dam excerpts are generated reach lists with no bulletin issue time), and official **EP Loire** regulatory thresholds extracted verbatim by **Mistral OCR 4.1**.
2. **Tamper-evident evaluation:** every hour, Amont forecasts `+1 h` to `+12 h` across 5 arms (`PERSIST`, `T_UNI`, `T_MULTI`, `T_METEO`, `T_FULL`), computes a canonical **SHA-256 seal** at issue time, and scores realizations once they arrive. `target_time > issued_at` is checked on the declared payload, so a seal proves the content did not change, not when it was created. Each seal carries a `provenance` inside the hashed payload (schema `amont-seal-v2`): **`prospective`** (sealed strictly before its target, refused otherwise) or **`retrospective`** (replay of the frozen dataset, made after its target). Seals made by `seed-p2` are retrospective. The live worker seals only horizons still in the future (the hour already running is dropped). The scoreboard counts only prospective seals as forward and shows replays separately. A local clock cannot prove "before" to an outside reader: the scoreboard exposes a `ledger_digest` meant to be published in a dated public commit, and that external timestamp is not published yet.

---

## Full Mistral AI Stack (Five Models Wired In)

| Pillar | Mistral Model | Role in Amont | Measured Proof |
|---|---|---|---|
| **1. Forecasting** | `mistralai/Timestral-123M` (open-weight, CPU) | 12-hour probabilistic inflow/discharge forecasts (`q10–q90`) with Issue #7 constant-covariate guard + recent-swing interval widening plus an online conformal update (`conformal_online.py`: each hour the worker replays the realized prospective seals of the last 14 days, per dam and arm; no coverage result is claimed from it yet) | `130.9 ms/dam` author probe on 4 CPU threads; an independent replay of the four model calls measured `459 ms` per dam-origin on another CPU; 10/10 dams beat persistence in the retrospective backtest |
| **2. Shift Analyst** | `mistral-large-4-0` (`reasoning_effort="low"`) / `mistral-small-2603` | On-demand bilingual EN/FR read-only shift brief with Langfuse trace ID & per-process monthly EUR spend guard | First proof (`4,176 ms`, 600 completion tokens) had an empty brief: the budget went to hidden reasoning. Re-run with a raised token budget (4x the first run): non-empty English brief, `7,522 ms`, 745 completion tokens, local trace ID (Langfuse trace and French brief not shown yet). `0.0023 EUR` is an estimate from token usage |
| **3. Regulations OCR** | `mistral-ocr-4-1` | Extracts official EP Loire water-regulation thresholds (`350` / `1,000 m³/s`, `324 / 324.5 / 325 m NGF`) verbatim from public PDFs | `3/3` official PDFs live-verified (`1,649–2,402 ms`/doc) |
| **4. Voice Handover** | `voxtral-mini-transcribe-3` | Hands-free field shift notes with `context_bias` on French dam/station proper nouns (`Génissiat`, `Serre-Ponçon`, `Surjoux`) | `3,260 ms`; 4/4 keyword checks on one synthesized English handover (a spoken number may come back as digits) |
| **5. Safety Guard** | `mistral-moderation-2603` + deterministic layer | Screens untrusted Vigicrues bulletins & voice notes against prompt injection and SCADA override attempts | `jailbreaking` flagged on 1/1 poisoned fixture, 0/1 benign fixture flagged (two fixtures, not an error rate) |

---

## Measured Benchmark & Physical Sensor-Fault Results

### 1. Post-Release Timestral-123M Benchmark (2026-11-07 → 2026-12-05)

100% of evaluation timestamps occur *after* Timestral-123M's 2026-10-15 release (`revision=5a147287ad`). This is a retrospective backtest on a frozen dataset: the forecasts were produced after their targets.

| Slice | Persistence MAE Ratio | Timestral Alone (`T_UNI`) | Timestral Multi + Weather (`T_FULL`) | Raw `q10–q90` Coverage |
|---|---:|---:|---:|---:|
| **1–6 h** | `1.000` | `0.698` (10/10 wins) | **`0.639`** (10/10 wins) | `82.7%` (target `80%`) |
| **7–12 h** | `1.000` | `0.711` (10/10 wins) | **`0.652`** (10/10 wins) | `82.3%` |
| **Top 15% largest changes** (58% falls, 42% rises) | `1.000` | `0.702` (10/10 wins) | **`0.607`** (`T_METEO`) / **`0.635`** (`T_FULL`) | `61–67%`; on rising flows only: `31.9%`, `34.9%` after recent-swing widening (`conformal.py`) |

- **Scientific caveat (disclosed in UI & API):** The offline benchmark uses realized Open-Meteo `past_days` weather (upper bound of weather gain). Live runs (`meteo_is_live=True`) will measure true NWP forecast error.
- **Aggregation:** `0.639` is the median of the 10 per-dam ratios; pooled over all cells it is `0.779`. The largest-change slice mixes falling and rising flows.

### 2. Cross-Station Physical Sensor-Fault Detector (`detector.py`)

Causal 192-hour rolling `log1p`-Ridge pairwise station consistency + 48-hour median bias recentering + per-station flat-run calibration:

- **Clean false alerts:** `1.4%` (`5/356` windows), calibrated on the same windows and not held out
- **Clean real-flood surge false alerts:** `2.6%` (`1/39` surge windows)
- **Hub'Eau unit ×1000 fault recall:** `100.0%` (`356/356`)
- **Frozen 6h sensor recall:** `100.0%` on the 7 sites where flat-run detection is enabled (`flat_active`); `71.9%` overall, reflecting flat outflow on regulated reservoirs. An independent re-run on an alternate window list found `283/356` freezes (Naussac `9/36`), so the figure is not yet confirmed out of sample

---

## Architecture & Isolation Guarantees

- **Strict Live vs Sandbox separation:** Real telemetry is stored with `is_simulation=0`. All 4 interactive stress tests (`frozen_sensor`, `unit_clock_fault`, `prompt_injection_bulletin`, `flood_plus_blackout`) execute with `is_simulation=1` and never pollute live sensor checks or sealed scoreboards.
- **Explicit error boundaries:** Missing API keys, timeouts, over-budget calls, invalid base64 audio, and backward forecast timestamps fail loudly with machine-readable error codes. Known gap: a negative discharge value is dropped as `NaN` during ingestion without an error.
- **Storage & Observability:** Dual-mode SQLite (zero-config local/CI) + ClickHouse Cloud (`sql/clickhouse_schema.sql`) and Langfuse v5 trace IDs. With `AMONT_STORAGE=clickhouse` the API reads the worker's data from ClickHouse into a local cache (`cloud_sync.py`, refreshed every 5 minutes) and `/api/health` reports `data_source`, `store_empty` and any `refresh_error`; with default settings it reads local SQLite. ⚠️ This ClickHouse read path is tested with a fake adapter only; a real ClickHouse Cloud instance has not been contacted yet.

---

## API access control

Read routes are public. Set `AMONT_API_TOKEN` and every `POST` route (`/api/log`, `/api/mistral/*`) requires it (`Authorization: Bearer <token>` or `X-Amont-Token`); without it the stress test stays offline (no paid moderation call). `/api/mistral/ocr` only fetches `https` documents from `AMONT_OCR_ALLOWED_HOSTS` (default `www.eptb-loire.fr`). The token is opt-in so local runs and CI need no secret; `deploy/gcp/deploy_gcp_worker.ps1` creates it in Secret Manager for the cloud service.

## Quickstart (Cross-Platform)

```bash
# 1. Install package + test dependencies
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PS:  .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Run full invariant, hostile API, Vigicrues, read-only guard, seal-provenance and cloud-read test suite (61 tests)
pytest -q

# 3. Seed local SQLite database from the frozen Hub'Eau + Open-Meteo dataset. All seals are retrospective:
#    seed-p2 = 360 persistence seals (10 dams x 3 origins x 12 horizons);
#    seed-p2-timestral = 1,800 seals (the same 360 plus 1,440 Timestral-123M seals, 4 model arms)
python -m amont.worker seed-p2

# 4. Run cold-start runtime probe (starts server, checks 10 dams, SHA-256 seal, stress tests, OCR & Vigicrues)
python scripts/runtime_probe.py

# 5. Start local web dashboard (EN default + 1-click FR toggle)
uvicorn amont.api:app --host 127.0.0.1 --port 8080
```

For live Mistral API calls (`Large 4`, `OCR 4.1`, `Voxtral`, `Moderation 2603`), ClickHouse Cloud, and Langfuse EU, copy `.env.example` to `.env`, install `pip install -e ".[mistral]"`, and see [deploy/DEPLOY-LIVE.md](deploy/DEPLOY-LIVE.md).

## License

MIT — see [LICENSE](LICENSE).
