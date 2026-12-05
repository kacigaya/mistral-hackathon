-- Shared ClickHouse schema: source data, Timestral outputs, and agent outputs.

CREATE TABLE IF NOT EXISTS stations
(
    station_id   String,           -- Hub'Eau / CAMELS-FR 10-character code
    name         String,
    river        String,
    lat          Float64,
    lon          Float64,
    area_km2     Nullable(Float64),
    source       LowCardinality(String),
    hypso        Array(Float64) DEFAULT []   -- 101 elevation quantiles (m), for CemaNeige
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
    model_size_m UInt16 DEFAULT 0,
    created_at   DateTime DEFAULT now()
)
ENGINE = MergeTree
ORDER BY (station_id, issued_at, target_date);

CREATE TABLE IF NOT EXISTS anomaly_scores
(
    run_id       UUID,
    station_id   String,
    date         Date,
    issued_at    Date,
    model        LowCardinality(String),
    model_size_m UInt16 DEFAULT 0,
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

-- Open-Meteo daily weather at each station: observed (archive) and forecast.
CREATE TABLE IF NOT EXISTS weather
(
    station_id   String,
    date         Date,
    kind         Enum8('observed' = 1, 'forecast' = 2),
    precip_mm    Nullable(Float64),
    temp_c       Nullable(Float64),
    et0_mm       Nullable(Float64),            -- FAO reference evapotranspiration
    issued_at    Date,                         -- day the values were fetched
    loaded_at    DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(loaded_at)
ORDER BY (station_id, kind, date, issued_at);

-- VigiEau drought restrictions in force at each station, one row per zone and check day.
CREATE TABLE IF NOT EXISTS restrictions
(
    station_id      String,
    checked_at      Date,
    zone_id         UInt64,
    zone_code       String,
    zone_name       String,
    zone_type       LowCardinality(String),    -- SUP surface water | SOU groundwater | AEP drinking water
    severity        LowCardinality(String),    -- vigilance | alerte | alerte_renforcee | crise
    departement     LowCardinality(String),
    arrete_id       UInt64,
    valid_from      Nullable(Date),
    valid_to        Nullable(Date),
    arrete_url      String,
    farm_usages     String,                    -- JSON list of {name, theme, rule} for farms
    loaded_at       DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(loaded_at)
ORDER BY (station_id, checked_at, zone_id);

-- GR6J-CemaNeige benchmark runs, driven by observed weather (see benchmark/).
CREATE TABLE IF NOT EXISTS benchmarks
(
    run_id        UUID,
    station_id    String,
    issued_at     Date,                   -- calibration uses flows up to this date only
    target_date   Date,
    q_sim         Float64,                -- simulated flow (m3/s)
    model         LowCardinality(String), -- gr6j-cemaneige
    calib_start   Date,
    calib_kge     Float64,
    params        Array(Float64),         -- X1..X6, CTG, Kf
    created_at    DateTime DEFAULT now()
)
ENGINE = MergeTree
ORDER BY (station_id, issued_at, target_date);

ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS model_size_m UInt16 DEFAULT 0;
ALTER TABLE anomaly_scores
    ADD COLUMN IF NOT EXISTS issued_at Date,
    ADD COLUMN IF NOT EXISTS model LowCardinality(String) DEFAULT 'unknown',
    ADD COLUMN IF NOT EXISTS model_size_m UInt16 DEFAULT 0;
