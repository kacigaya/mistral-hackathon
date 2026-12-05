# Hackathon plan

## Demo

Use one river to show a 14-day flow forecast with daily p10 and p90 bounds, an anomaly score, and a water-saving plan for a farmer. Save the 90-day forecast, the map of all 654 rivers, and the full benchmark for later.

## Four roles

1. **P1 · Data.** Set up ClickHouse Cloud. Agree on a shared schema for observations, forecasts, anomaly scores, and agent outputs. Load the pilot river's data and share a local sample so everyone can start in parallel.
2. **P2 · Forecasting.** Download the 837 MB Timestral-209M weights at setup. First, verify zero-shot CPU inference from ClickHouse SQL. Use Timestral for every forecast and anomaly score. Backtest one past period using only data available at the forecast date. Report mean absolute error and the share of observations within p10–p90.
3. **P3 · Copilot.** Use Mistral Large 4 to orchestrate a plain-language plan that avoids extra water withdrawals. Trace every prompt, tool call, and SQL query in Langfuse. Record evaluation scores there. For Rule 5, have a designated teammate approve or reject the draft before showing it as approved. Store the decision in ClickHouse.
4. **P4 · Demo.** Build the Streamlit forecast, copilot, and backtest views against the shared sample. Connect them to ClickHouse. Cache one completed run for an offline replay and rehearse a three-minute pitch.

## Data and references

- [CAMELS-FR dataset](https://doi.org/10.57745/WH7FJR) and [paper](https://essd.copernicus.org/articles/17/1461/2025/)
- Hub'Eau daily river flow ([docs](https://hubeau.eaufrance.fr/page/api-hydrometrie), [API](https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab))
- Open-Meteo weather ([historical](https://archive-api.open-meteo.com/v1/archive), [forecast](https://api.open-meteo.com/v1/forecast))
- VigiEau drought restrictions ([site](https://vigieau.gouv.fr), [API](https://api.vigieau.gouv.fr/api/zones))
- Full benchmark references for later ([NOAA GEFS Reforecast](https://registry.opendata.aws/noaa-gefs-reforecast/), [INRAE airGR](https://cloud.r-project.org/src/contrib/airGR_1.7.9.tar.gz))
