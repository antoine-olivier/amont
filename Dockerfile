# Amont Hourly Live Worker + Read-Only API (CPU-only, ~131 ms/dam, ~1.3 s/hour for 10 dams)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    HF_HOME=/opt/hf_cache \
    AMONT_TIMESTRAL_MODEL=mistralai/Timestral-123M \
    AMONT_TIMESTRAL_REVISION=5a147287addda85f6acd8da3fb8858fe9af7e8f7

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Install CPU-only PyTorch + Timestral from GitHub + Mistral/ClickHouse/Langfuse stack
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.4" \
    && pip install --no-cache-dir \
       "git+https://github.com/mistralai/timestral.git" \
       "fastapi>=0.115.0" "uvicorn>=0.32.0" "pydantic>=2.9.0" "numpy>=1.26.0" \
       "mistralai>=2.6.0" "langfuse>=5.0.0" "clickhouse-connect>=0.8.0"

# 2. Pre-bake Timestral-123M weights (~490 MB) into image so hourly Cloud Run jobs never hit HF Hub
RUN python -c "from timestral import TimestralForecaster; TimestralForecaster.from_pretrained('mistralai/Timestral-123M', revision='5a147287addda85f6acd8da3fb8858fe9af7e8f7', device='cpu')" \
    && echo "Timestral-123M baked into /opt/hf_cache"

ENV HF_HUB_OFFLINE=1

COPY pyproject.toml README.md ./
COPY sql ./sql
COPY src ./src
COPY config/dams_selected.json ./config/dams_selected.json
COPY data ./data

ENV PYTHONPATH=/app/src \
    AMONT_DAMS_CONFIG=/app/config/dams_selected.json \
    AMONT_P2_DATA_DIR=/app/data

# Default entrypoint = hourly forward-sealed live worker (Cloud Run Job)
# Override CMD with ["uvicorn", "amont.api:app", "--host", "0.0.0.0", "--port", "8080"] for Cloud Run Service
CMD ["python", "-m", "amont.worker", "run-live"]
