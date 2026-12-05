-- Live outlooks: raw NWP weather per model, and the 14d / 90d flow outlooks built from it.
-- Applied by `python -m ingest.load_nwp` (CREATE TABLE IF NOT EXISTS, safe to re-run).

-- Open-Meteo daily weather forecast at each station, one row per NWP model and target day.
-- Models: arome (meteofrance_arome_france), arpege (meteofrance_arpege_europe),
-- ecmwf (ecmwf_ifs025), gfs (gfs_seamless).
CREATE TABLE IF NOT EXISTS nwp_forecasts
(
    station_id   String,
    issued_at    Date,                         -- day the forecast was fetched (lead 1 = this day)
    date         Date,                         -- target day
    model        LowCardinality(String),
    precip_mm    Nullable(Float64),
    temp_c       Nullable(Float64),
    loaded_at    DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(loaded_at)
ORDER BY (station_id, issued_at, model, date);

-- Flow outlooks: 14d from blended NWP, 90d from 12-member ESP. One row per target day per run.
CREATE TABLE IF NOT EXISTS outlooks
(
    run_id        UUID,
    station_id    String,
    issued_at     Date,                        -- last observed flow day (forecast origin)
    target_date   Date,
    horizon_kind  Enum8('14d' = 1, '90d' = 2),
    p10           Float64,                     -- m3/s
    p50           Float64,
    p90           Float64,
    members       UInt8,                       -- 1 for NWP, 12 for ESP
    model         LowCardinality(String),      -- e.g. timestral-28m-chateau-ab-nwp (+ layer suffixes)
    created_at    DateTime DEFAULT now()
)
ENGINE = MergeTree
ORDER BY (station_id, issued_at, horizon_kind, target_date);
