-- Run Timestral from ClickHouse SQL. Replace {tunnel} and {token}, or use query parameters:
--   clickhouse client --param_tunnel=... --param_token=... --param_station=... --param_issued=...

-- 14-day forecast with p10 / p50 / p90 per step.
INSERT INTO forecasts (run_id, station_id, issued_at, target_date, p10, p50, p90, model)
SELECT run_id, station_id, issued_at, target_date, p10, p50, p90, model
FROM url(
    concat('https://', {tunnel:String}, '/forecast?station_id=', {station:String},
           '&issued_at=', {issued:String}, '&horizon=14'),
    JSONEachRow,
    'run_id UUID, station_id String, issued_at Date, target_date Date, p10 Float64, p50 Float64, p90 Float64, model String',
    headers('X-Token' = {token:String})
);

-- Anomaly scores for the 14 days ending at {issued}.
INSERT INTO anomaly_scores (run_id, station_id, date, observed, p10, p50, p90, score)
SELECT run_id, station_id, date, observed, p10, p50, p90, score
FROM url(
    concat('https://', {tunnel:String}, '/anomaly?station_id=', {station:String},
           '&end_date=', {issued:String}, '&window=14'),
    JSONEachRow,
    'run_id UUID, station_id String, date Date, observed Float64, p10 Float64, p50 Float64, p90 Float64, score Float64',
    headers('X-Token' = {token:String})
);
