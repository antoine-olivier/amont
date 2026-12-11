<#
.SYNOPSIS
  Deploys Amont hourly forward-sealing worker on GCP Cloud Run Jobs + Cloud Scheduler (europe-west9 Paris).
  Runs strictly inside GCP free/Ultra $100/mo credits (~$0.20/mo estimated for 10 dams x 720 runs/mo on 4 vCPU).

.PREREQUISITES
  1. Google Cloud SDK (`gcloud`) installed & logged in (`gcloud auth login`).
  2. Valid `.env` file in the repository root (`./.env`) with:
     MISTRAL_API_KEY, CLICKHOUSE_HOST, CLICKHOUSE_USER, CLICKHOUSE_PASSWORD,
     LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL.
  3. Run explicitly by the operator (NEVER auto-executed without consent).
#>
param(
    [Parameter(Mandatory = $true)][string]$ProjectId,
    [string]$Region = "europe-west9",
    [string]$RepoName = "amont-repo",
    [string]$JobName = "amont-hourly-worker",
    [string]$ApiName = "amont-api"
)

$ErrorActionPreference = "Stop"
$AppDir = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$EnvFile = Join-Path $AppDir ".env"
if (-not (Test-Path $EnvFile)) {
    throw "Missing $EnvFile — copy .env.example to .env and fill credentials first."
}

# Verify 10-dam catalog exists in Docker build context
$CfgFile = Join-Path $AppDir "config\dams_selected.json"
if (-not (Test-Path $CfgFile)) {
    throw "Missing $CfgFile — dam catalog is required for Docker build."
}

# Parse .env without printing secrets
$Secrets = @{}
foreach ($line in Get-Content $EnvFile) {
    $t = $line.Trim()
    if ($t -and -not $t.StartsWith("#") -and $t.Contains("=")) {
        $parts = $t.Split("=", 2)
        $Secrets[$parts[0].Trim()] = $parts[1].Trim().Trim('"').Trim("'")
    }
}

gcloud config set project $ProjectId
if (-not $?) { exit 1 }

Write-Host "1/5 Enabling GCP APIs (Cloud Run, Cloud Build, Artifact Registry, Secret Manager, Cloud Scheduler)..."
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com cloudscheduler.googleapis.com
if (-not $?) { exit 1 }

Write-Host "2/5 Ensuring Artifact Registry repo $RepoName in $Region..."
gcloud artifacts repositories describe $RepoName --location=$Region 2>$null
if (-not $?) {
    gcloud artifacts repositories create $RepoName --repository-format=docker --location=$Region --description="Amont dam watch images"
    if (-not $?) { exit 1 }
}

Write-Host "3/5 Pushing secrets to GCP Secret Manager..."
$SecretNames = @("MISTRAL_API_KEY", "CLICKHOUSE_HOST", "CLICKHOUSE_USER", "CLICKHOUSE_PASSWORD", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
foreach ($k in $SecretNames) {
    if (-not $Secrets.ContainsKey($k) -or -not $Secrets[$k]) {
        Write-Warning "Secret $k is empty in .env — skipping."
        continue
    }
    $secId = "amont-" + $k.ToLower().Replace("_", "-")
    gcloud secrets describe $secId 2>$null | Out-Null
    if (-not $?) {
        gcloud secrets create $secId --replication-policy="automatic"
        if (-not $?) { exit 1 }
    }
    $Secrets[$k] | gcloud secrets versions add $secId --data-file=- | Out-Null
    if (-not $?) { exit 1 }
}

# API token: POST routes (/api/log, /api/mistral/*) refuse calls without it. Created once, never printed.
gcloud secrets describe amont-api-token 2>$null | Out-Null
if (-not $?) {
    gcloud secrets create amont-api-token --replication-policy="automatic"
    if (-not $?) { exit 1 }
    $TokenBytes = New-Object byte[] 32
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($TokenBytes)
    [Convert]::ToBase64String($TokenBytes) | gcloud secrets versions add amont-api-token --data-file=- | Out-Null
    if (-not $?) { exit 1 }
}

$ImageUri = "$Region-docker.pkg.dev/$ProjectId/$RepoName/amont:latest"
Write-Host "4/5 Building image remotely via Cloud Build -> $ImageUri..."
gcloud builds submit $AppDir --tag $ImageUri
if (-not $?) { exit 1 }

$SetSecrets = "MISTRAL_API_KEY=amont-mistral-api-key:latest,CLICKHOUSE_HOST=amont-clickhouse-host:latest,CLICKHOUSE_USER=amont-clickhouse-user:latest,CLICKHOUSE_PASSWORD=amont-clickhouse-password:latest,LANGFUSE_PUBLIC_KEY=amont-langfuse-public-key:latest,LANGFUSE_SECRET_KEY=amont-langfuse-secret-key:latest"
$SetEnv = "AMONT_STORAGE=clickhouse,CLICKHOUSE_DATABASE=amont_watch,CLICKHOUSE_PORT=8443,CLICKHOUSE_SECURE=true,LANGFUSE_BASE_URL=https://cloud.langfuse.com"

Write-Host "5/5 Deploying Cloud Run Job ($JobName) + hourly Cloud Scheduler (minute 07 UTC)..."
gcloud run jobs deploy $JobName `
    --image $ImageUri `
    --region $Region `
    --cpu 4 --memory 4Gi --task-timeout 180s --max-retries 1 `
    --set-env-vars $SetEnv `
    --set-secrets $SetSecrets
if (-not $?) { exit 1 }

Write-Host "Deploying read-only Cloud Run API ($ApiName)..."
gcloud run deploy $ApiName `
    --image $ImageUri `
    --region $Region `
    --allow-unauthenticated `
    --cpu 1 --memory 1Gi --min-instances 0 --max-instances 2 `
    --command "uvicorn" --args "amont.api:app,--host,0.0.0.0,--port,8080" `
    --set-env-vars $SetEnv `
    --set-secrets "$SetSecrets,AMONT_API_TOKEN=amont-api-token:latest"
# --allow-unauthenticated only exposes the read-only dashboard and GET routes: every POST needs AMONT_API_TOKEN.
if (-not $?) { exit 1 }

Write-Host "DONE. Run one immediate test execution with:"
Write-Host "  gcloud run jobs execute $JobName --region $Region --wait"
