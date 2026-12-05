"""Load CAMELS-FR stations and daily observations into ClickHouse.

Usage: python ingest/load_camels.py [--stations A105003001,...]
Reads the zips in datasets/camels-fr/ directly; nothing needs extracting.
"""

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

from ingest.ch import client

ROOT = Path(__file__).resolve().parents[1] / "datasets" / "camels-fr"
ATTR = ROOT / "CAMELS_FR_attributes.zip"
TS = ROOT / "CAMELS_FR_time_series.zip"


def read_attr(z: zipfile.ZipFile, name: str) -> pd.DataFrame:
    path = f"CAMELS_FR_attributes/static_attributes/{name}"
    return pd.read_csv(z.open(path), sep=";", na_values=["NA"], low_memory=False)


def stations() -> pd.DataFrame:
    with zipfile.ZipFile(ATTR) as z:
        df = read_attr(z, "CAMELS_FR_station_general_attributes.csv")
        topo = read_attr(z, "CAMELS_FR_topography_quantiles_attributes.csv")
    hypso = (topo.sort_values(["sta_code_h3", "top_qnt_quant"])
             .groupby("sta_code_h3")["top_qnt_altitude"].apply(lambda a: [float(v) for v in a]))
    label = df["sta_label"].fillna("")
    return pd.DataFrame({
        "station_id": df["sta_code_h3"],
        "name": label,
        # Labels look like "L'Ill à Altkirch": the river is before " à ".
        "river": label.str.split(" à ", n=1).str[0],
        "lat": df["sta_y_w84"].astype(float),
        "lon": df["sta_x_w84"].astype(float),
        "area_km2": df["sta_area_snap"].astype(float),
        "source": "camels-fr",
        "hypso": df["sta_code_h3"].map(hypso).apply(lambda h: h if isinstance(h, list) else []),
    })


def observations(z: zipfile.ZipFile, member: str) -> pd.DataFrame:
    raw = pd.read_csv(io.TextIOWrapper(z.open(member), encoding="utf-8"), sep=";",
                      comment="#", na_values=["NA"],
                      usecols=["tsd_date", "tsd_q_l", "tsd_prec", "tsd_temp"])
    station_id = member.rsplit("_", 1)[-1].removesuffix(".csv")
    return pd.DataFrame({
        "station_id": station_id,
        "date": pd.to_datetime(raw["tsd_date"].astype(str), format="%Y%m%d").dt.date,
        "flow_m3s": raw["tsd_q_l"] / 1000.0,  # L/s -> m3/s
        "precip_mm": raw["tsd_prec"],
        "temp_c": raw["tsd_temp"],
        "source": "camels-fr",
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", help="comma-separated station codes (default: all)")
    args = ap.parse_args()
    wanted = set(args.stations.split(",")) if args.stations else None

    ch = client()
    st = stations()
    if wanted:
        st = st[st["station_id"].isin(wanted)]
    ch.insert_df("stations", st)
    print(f"stations: {len(st)}")

    with zipfile.ZipFile(TS) as z:
        members = [m for m in z.namelist()
                   if m.startswith("CAMELS_FR_time_series/daily/") and m.endswith(".csv")]
        if wanted:
            members = [m for m in members if m.rsplit("_", 1)[-1][:-4] in wanted]
        total = 0
        for i, m in enumerate(members, 1):
            df = observations(z, m)
            ch.insert_df("observations", df)
            total += len(df)
            if i % 50 == 0 or i == len(members):
                print(f"  {i}/{len(members)} files, {total:,} rows")


if __name__ == "__main__":
    main()
