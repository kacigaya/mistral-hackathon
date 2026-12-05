-- Shared ClickHouse schema: source data, Timestral outputs, and agent outputs.

CREATE TABLE IF NOT EXISTS stations
(
    station_id   String,           -- Hub'Eau / CAMELS-FR 10-character code
    name         String,
    river        String,
    lat          Float64,
    lon          Float64,
    area_km2     Nullable(Float64),
    source       LowCardinality(String)
)
ENGINE = ReplacingMergeTree
ORDER BY station_id;

CREATE TABLE IF NOT EXISTS observations
(
    station_id   String,
    date         Date,
    flow_m3s     Nullable(Float64),
    precip_mm    Nullable(Float64),
    temp_c       Nullable(Float64),
    source       LowCardinality(String),  -- camels-fr | hubeau | open-meteo
    loaded_at    DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(loaded_at)
ORDER BY (station_id, date);

CREATE TABLE IF NOT EXISTS forecasts
(
    run_id       UUID,
    station_id   String,
    issued_at    Date,
    target_date  Date,
    p10          Float64,
    p50          Float64,
    p90          Float64,
    model        LowCardinality(String),
    created_at   DateTime DEFAULT now()
)
ENGINE = MergeTree
ORDER BY (station_id, issued_at, target_date);

CREATE TABLE IF NOT EXISTS anomaly_scores
(
    run_id       UUID,
    station_id   String,
    date         Date,
    observed     Float64,
    p10          Float64,
    p50          Float64,
    p90          Float64,
    score        Float64,                 -- 0 inside [p10, p90]; <0 drier, >0 wetter
    created_at   DateTime DEFAULT now()
)
ENGINE = MergeTree
ORDER BY (station_id, date);

CREATE TABLE IF NOT EXISTS agent_outputs
(
    run_id             UUID,
    created_at         DateTime DEFAULT now(),
    station_id         String,
    kind               LowCardinality(String),   -- plan | decision | tool_result
    content            String,
    status             Enum8('draft' = 1, 'approved' = 2, 'rejected' = 3),
    reviewer           String DEFAULT '',
    langfuse_trace_id  String DEFAULT ''
)
ENGINE = MergeTree
ORDER BY (created_at, run_id);
