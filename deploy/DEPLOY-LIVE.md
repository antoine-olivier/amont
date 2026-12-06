# Live 24/7 Deployment Guide — Amont (ClickHouse Cloud + Langfuse EU + GCP Cloud Run)

Estimated monthly operating cost:
- **GCP Cloud Run Job (`Timestral-123M` on 4 vCPU, no GPU)**: ~1.3 s/hour x 720 h = 0.26 vCPU-h/month -> **< 0.25 EUR/month**.
- **ClickHouse Cloud (EU region)**: free tier / starter credits.
- **Langfuse Cloud EU (`https://cloud.langfuse.com`)**: free Hobby tier.
- **Mistral API** (`Large 4`, `Small 4`, `OCR 4.1`, `Voxtral`, `Moderation 2603`): event-driven and user-click only, hard-capped via `AMONT_MISTRAL_MONTHLY_CAP_EUR=10.0`.

## Step 1 — Create Cloud Services (EU Region)

1. **ClickHouse Cloud** (`https://clickhouse.cloud`):
   - Create one service (`amont-watch`) in an EU region (`eu-west-3` Paris or `eu-central-1` Frankfurt).
   - Copy `CLICKHOUSE_HOST` (`*.clickhouse.cloud`) and the `default` password.
   - Optionally create a read-only SQL user (`readonly = 1`) for public audit queries.
2. **Langfuse Cloud EU** (`https://cloud.langfuse.com`):
   - Create project `amont-watch`.
   - Under **Project Settings -> API Keys**, copy `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`.

## Step 2 — Configure Local `.env` (gitignored)

Copy `.env.example` to `.env` in the repository root and set:
- `MISTRAL_API_KEY`
- `CLICKHOUSE_HOST`, `CLICKHOUSE_PASSWORD`
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL=https://cloud.langfuse.com`

## Step 3 — Verify All Live Connections Locally

```bash
python scripts/verify_live_connections.py
```

Expected output: `OK_CREDITS_ACTIVE` (Mistral), `OK_SCHEMA_READY` (ClickHouse), and `OK` (Langfuse).

## Step 4 — Deploy Hourly Worker + Read-Only API to GCP Cloud Run

```powershell
./deploy/gcp/deploy_gcp_worker.ps1 -ProjectId "<YOUR_GCP_PROJECT_ID>" -Region "europe-west9"
```

Create the hourly Cloud Scheduler trigger at minute `:07` UTC (right after Hub'Eau publishes hourly hydrometry):

```bash
gcloud scheduler jobs create http amont-hourly-trigger \
  --location=europe-west9 \
  --schedule="7 * * * *" \
  --time-zone="Etc/UTC" \
  --uri="https://europe-west9-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/<YOUR_GCP_PROJECT_ID>/jobs/amont-hourly-worker:run" \
  --http-method=POST \
  --oauth-service-account-email="<SERVICE_ACCOUNT>@<YOUR_GCP_PROJECT_ID>.iam.gserviceaccount.com"
```
