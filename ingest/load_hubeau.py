"""Load Hub'Eau daily mean flow (QmnJ) after the end of CAMELS-FR, up to yesterday.

Usage: python -m ingest.load_hubeau [--stations U122401001,...]
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from ingest.ch import client
from ingest.common import get_json, station_args

URL = "https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab"
START = "2022-01-01"  # CAMELS-FR ends on 2021-12-31


def fetch(station_id: str) -> pd.DataFrame:
    rows, params = [], {"code_entite": station_id, "grandeur_hydro_elab": "QmnJ",
                        "date_debut_obs_elab": START, "size": 20000}
    url = URL
    while url:
        page = get_json(url, params)
        rows += page.get("data", [])
        url, params = page.get("next"), {}
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return pd.DataFrame({
        "station_id": station_id,
        "date": pd.to_datetime(df["date_obs_elab"]).dt.date,
        "flow_m3s": df["resultat_obs_elab"].astype(float) / 1000.0,  # L/s -> m3/s
        "precip_mm": None,
        "temp_c": None,
        "source": "hubeau",
    })


def main() -> None:
    stations = station_args(__doc__)
    ch = client()
    total, empty = 0, []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (st, df) in enumerate(zip(stations, pool.map(lambda s: fetch(s["station_id"]), stations)), 1):
            if df.empty:
                empty.append(st["station_id"])
            else:
                ch.insert_df("observations", df)
                total += len(df)
            if i % 50 == 0 or i == len(stations):
                print(f"  {i}/{len(stations)} stations, {total:,} rows")
    print(f"stations without recent data: {len(empty)}")


if __name__ == "__main__":
    main()
