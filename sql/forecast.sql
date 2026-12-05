-- Run Timestral from ClickHouse SQL. Replace {tunnel} and {token}, or use query parameters:
--   clickhouse client --param_tunnel=... --param_token=... --param_station=... --param_issued=... --param_horizon=14 --param_window=14 --param_model=timestral

-- 14-day forecast with p10 / p50 / p90 per step.
INSERT INTO forecasts (run_id, station_id, issued_at, target_date, p10, p50, p90, model, model_size_m)
SELECT run_id, station_id, issued_at, target_date, p10, p50, p90, model, model_size_m
FROM url(
    concat('https://', {tunnel:String}, '/forecast?station_id=', {station:String},
           '&issued_at=', {issued:String}, '&horizon=', toString({horizon:UInt16}), '&model=', {model:String}),
    JSONEachRow,
    'run_id UUID, station_id String, issued_at Date, target_date Date, p10 Float64, p50 Float64, p90 Float64, model String, model_size_m UInt16',
    headers('X-Token' = {token:String})
);

-- Anomaly scores for the 14 days ending at {issued}.
INSERT INTO anomaly_scores (run_id, station_id, date, observed, p10, p50, p90, score, issued_at, model, model_size_m)
SELECT run_id, station_id, date, observed, p10, p50, p90, score, issued_at, model, model_size_m
FROM url(
    concat('https://', {tunnel:String}, '/anomaly?station_id=', {station:String},
           '&end_date=', {issued:String}, '&window=', toString({window:UInt16})),
    JSONEachRow,
    'run_id UUID, station_id String, date Date, observed Float64, p10 Float64, p50 Float64, p90 Float64, score Float64, issued_at Date, model String, model_size_m UInt16',
    headers('X-Token' = {token:String})
);
