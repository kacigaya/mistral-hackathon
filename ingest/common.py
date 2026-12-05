"""Helpers shared by the API loaders."""

import argparse
import time

import requests

from ingest.ch import client

session = requests.Session()
session.headers["User-Agent"] = "mistral-hackathon-ingest"


def get_json(url: str, params: dict, tries: int = 5, timeout: int = 60):
    """GET with retries on network errors and 5xx; waits out 429 quotas (up to 15 minutes)."""
    attempt = waits = 0
    while True:
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 429 and waits < 15:  # per-minute quota (Open-Meteo)
                waits += 1
                time.sleep(65)
                continue
            if r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code} {r.text[:200]}")
            r.raise_for_status()
            return r.json()
        except requests.HTTPError as e:
            if e.response is not None and 400 <= e.response.status_code < 500:
                raise  # client errors will not succeed on retry
            attempt += 1
            if attempt >= tries:
                raise
            time.sleep(2 ** attempt * 3)
        except (requests.RequestException, ValueError):
            attempt += 1
            if attempt >= tries:
                raise
            time.sleep(2 ** attempt * 3)


def station_args(description: str) -> list[dict]:
    """Parse --stations and return [{station_id, lat, lon}] from the stations table."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--stations", help="comma-separated station codes (default: all)")
    args = ap.parse_args()
    sql = "SELECT station_id, lat, lon FROM stations FINAL"
    params = {}
    if args.stations:
        sql += " WHERE station_id IN {ids:Array(String)}"
        params["ids"] = args.stations.split(",")
    rows = client().query(sql + " ORDER BY station_id", parameters=params).result_rows
    return [{"station_id": s, "lat": lat, "lon": lon} for s, lat, lon in rows]
