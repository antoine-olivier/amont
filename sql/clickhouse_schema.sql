-- Amont — ClickHouse Cloud / Local DDL (UTC strict, read-only MCP compatible)
CREATE DATABASE IF NOT EXISTS amont_watch;

CREATE TABLE IF NOT EXISTS amont_watch.dams (
    dam_id          LowCardinality(String),
    name            String,
    river           String,
    operator        LowCardinality(String),
    regime          LowCardinality(String),
    dam_type        LowCardinality(String),
    capacity_hm3    Float64,
    lat             Float64,
    lon             Float64,
    target_station  LowCardinality(String),
    updated_at      DateTime('UTC') DEFAULT now('UTC')
) ENGINE = ReplacingMergeTree(updated_at)
ORDER BY dam_id;

CREATE TABLE IF NOT EXISTS amont_watch.observations_hourly (
    dam_id          LowCardinality(String),
    code_station    LowCardinality(String),
    role            LowCardinality(String),
    grandeur        LowCardinality(String), -- 'Q' (m3/s, converted from Hub'Eau L/s) or 'H' (m, from mm)
    ts              DateTime('UTC'),
    value           Nullable(Float64),
    ingested_at     DateTime('UTC') DEFAULT now('UTC')
) ENGINE = ReplacingMergeTree(ingested_at)
PARTITION BY toYYYYMM(ts)
ORDER BY (dam_id, code_station, grandeur, ts);

CREATE TABLE IF NOT EXISTS amont_watch.meteo_hourly (
    dam_id          LowCardinality(String),
    ts              DateTime('UTC'),
    is_forecast     UInt8 DEFAULT 0,        -- 0 = observed/reanalysis past, 1 = NWP known-future forecast
    precipitation   Nullable(Float64),      -- mm/h
    snowfall        Nullable(Float64),      -- cm/h
    temperature_2m  Nullable(Float64),      -- deg C
    ingested_at     DateTime('UTC') DEFAULT now('UTC')
) ENGINE = ReplacingMergeTree(ingested_at)
PARTITION BY toYYYYMM(ts)
ORDER BY (dam_id, ts, is_forecast);

-- SHA-256 sealed forecasts. Only rows with provenance = 'prospective' were sealed before target_time;
-- a local clock cannot prove that to an outside reader, publish the ledger digest in a dated public commit.
CREATE TABLE IF NOT EXISTS amont_watch.forecasts_sealed (
    seal_id         String,                 -- SHA-256 of canonical forecast payload
    dam_id          LowCardinality(String),
    code_station    LowCardinality(String),
    arm             LowCardinality(String), -- 'PERSIST' | 'T_UNI' | 'T_METEO' | 'T_MULTI' | 'T_FULL'
    model_id        LowCardinality(String), -- e.g. 'mistralai/Timestral-123M@5a147287ad'
    issued_at       DateTime('UTC'),
    target_time     DateTime('UTC'),
    horizon_h       UInt16,
    q10             Float64,
    q50             Float64,
    q90             Float64,
    q10_conformal   Float64,                -- online surge-aware calibrated lower bound
    q90_conformal   Float64,                -- online surge-aware calibrated upper bound
    meteo_is_live   UInt8 DEFAULT 1,        -- 1 = true NWP forecast, 0 = historical replay
    compute_ms      Float64,
    payload_json    String,                 -- exact canonical JSON hashed into seal_id
    sealed_at       DateTime('UTC') DEFAULT toDateTime(0, 'UTC'),   -- writer UTC clock at sealing (in the hashed payload since v2)
    provenance      LowCardinality(String) DEFAULT '',              -- 'prospective' | 'retrospective' | '' (legacy)
    created_at      DateTime('UTC') DEFAULT now('UTC')
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(issued_at)
ORDER BY (dam_id, arm, issued_at, horizon_h);

-- Seal provenance (schema amont-seal-v2): 'prospective' = sealed before its target, 'retrospective' = replay,
-- '' = legacy row without provenance (never counted as forward). Tables created before v2 get the columns here.
ALTER TABLE amont_watch.forecasts_sealed ADD COLUMN IF NOT EXISTS sealed_at DateTime('UTC') DEFAULT toDateTime(0, 'UTC');
ALTER TABLE amont_watch.forecasts_sealed ADD COLUMN IF NOT EXISTS provenance LowCardinality(String) DEFAULT '';

CREATE TABLE IF NOT EXISTS amont_watch.sensor_checks (
    check_id        String,
    dam_id          LowCardinality(String),
    code_station    LowCardinality(String),
    checked_at      DateTime('UTC'),
    is_simulation   UInt8 DEFAULT 0,        -- STRICT SEPARATION: 0 = live real data, 1 = stress-test sandbox
    status          LowCardinality(String), -- 'HEALTHY' | 'WATCH' | 'SUSPECT_SENSOR' | 'UNIT_ERROR' | 'PROMPT_BLOCKED'
    reason_code     LowCardinality(String),
    evidence_json   String,
    trace_id        String DEFAULT ''       -- Langfuse trace ID when Mistral agent/moderation called
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(checked_at)
ORDER BY (is_simulation, dam_id, checked_at);

CREATE TABLE IF NOT EXISTS amont_watch.operator_log (
    entry_id        String,
    dam_id          LowCardinality(String),
    created_at      DateTime('UTC'),
    operator_name   LowCardinality(String),
    decision        LowCardinality(String), -- 'ACK_READ' | 'CHECK_ON_SITE' | 'DISMISS' (NEVER a valve order)
    note            String,
    is_simulation   UInt8 DEFAULT 0,
    trace_id        String DEFAULT '',
    seal_ref        String DEFAULT ''
) ENGINE = MergeTree()
ORDER BY (created_at, entry_id);
