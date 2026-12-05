"""Load live 16-day NWP forecasts (AROME, ARPEGE, ECMWF, GFS) from Open-Meteo per station.

Each model is stored separately in `nwp_forecasts`; model/outlook.py blends them by lead time.
Also creates the tables in sql/schema_outlook.sql if they do not exist.

Usage: python -m ingest.load_nwp [--stations U122401001,...]
"""

import re
from datetime import date
from pathlib import Path

import pandas as pd

from ingest.ch import client
from ingest.common import get_json, station_args

FORECAST = "https://api.open-meteo.com/v1/forecast"
# Open-Meteo model id -> short name stored in nwp_forecasts.model
MODELS = {
    "meteofrance_arome_france": "arome",     # ~2 days at daily resolution (1.3 km)
    "meteofrance_arpege_europe": "arpege",   # 4 days
    "ecmwf_ifs025": "ecmwf",                 # ~15 days
    "gfs_seamless": "gfs",                   # 16 days
}
BATCH = 20  # locations per request
SCHEMA = Path(__file__).resolve().parents[1] / "sql" / "schema_outlook.sql"


def ensure_schema(ch) -> None:
    sql = re.sub(r"--[^\n]*", "", SCHEMA.read_text())
    for stmt in (s.strip() for s in sql.split(";")):
        if stmt:
            ch.command(stmt)


def fetch(stations: list[dict]) -> pd.DataFrame:
    today = date.today()
    out = []
    for i in range(0, len(stations), BATCH):
        batch = stations[i:i + BATCH]
        res = get_json(FORECAST, timeout=120, params={
            "latitude": ",".join(f"{s['lat']:.5f}" for s in batch),
            "longitude": ",".join(f"{s['lon']:.5f}" for s in batch),
            "daily": "precipitation_sum,temperature_2m_mean",
            "forecast_days": 16, "timezone": "Europe/Paris",
            "models": ",".join(MODELS),
        })
        res = res if isinstance(res, list) else [res]  # one location -> object
        for s, loc in zip(batch, res):
            d = loc["daily"]
            for om, short in MODELS.items():
                df = pd.DataFrame({
                    "station_id": s["station_id"],
                    "issued_at": today,
                    "date": pd.to_datetime(d["time"]).date,
                    "model": short,
                    "precip_mm": d.get(f"precipitation_sum_{om}"),
                    "temp_c": d.get(f"temperature_2m_mean_{om}"),
                })
                out.append(df.dropna(subset=["precip_mm", "temp_c"], how="all"))
    rows = pd.concat(out, ignore_index=True)
    return rows.astype({"precip_mm": float, "temp_c": float})


def main() -> None:
    stations = station_args(__doc__)
    ch = client()
    ensure_schema(ch)
    total, chunk = 0, 200
    for i in range(0, len(stations), chunk):
        rows = fetch(stations[i:i + chunk])
        ch.insert_df("nwp_forecasts", rows)
        total += len(rows)
        print(f"  {min(i + chunk, len(stations))}/{len(stations)} stations, {total:,} rows")
    if stations:
        print(rows.groupby("model")["date"].agg(["min", "max", "count"]).to_string())


if __name__ == "__main__":
    main()
