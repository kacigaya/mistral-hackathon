"""Load the VigiEau drought restrictions in force today at each station.

Usage: python -m ingest.load_vigieau [--stations U122401001,...]
A station with no row for today has no restriction in force.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from ingest.ch import client
from ingest.common import get_json, station_args
from requests import HTTPError

URL = "https://api.vigieau.gouv.fr/api/zones"


def day(value: str | None):
    return date.fromisoformat(value[:10]) if value else None


CONFLICTS: list[str] = []


def fetch(s: dict) -> list[dict]:
    try:
        zones = get_json(URL, {"lon": s["lon"], "lat": s["lat"], "profil": "exploitation"}) or []
    except HTTPError as e:
        # 409 ZONE_RESTRICTIONS_CONFLICT: overlapping zones, VigiEau cannot pick one.
        if e.response is not None and e.response.status_code == 409:
            CONFLICTS.append(s["station_id"])
            return []
        raise
    rows = []
    for z in zones:
        a = z.get("arrete") or {}
        farm = [{"name": u["nom"], "theme": u.get("thematique"), "rule": u.get("description")}
                for u in z.get("usages", []) if u.get("concerneExploitation")]
        rows.append({
            "station_id": s["station_id"],
            "checked_at": date.today(),
            "zone_id": z["id"],
            "zone_code": str(z.get("code", "")),
            "zone_name": z.get("nom", ""),
            "zone_type": z.get("type", ""),
            "severity": z.get("niveauGravite", ""),
            "departement": str(z.get("departement", "")),
            "arrete_id": a.get("id", 0),
            "valid_from": day(a.get("dateDebutValidite")),
            "valid_to": day(a.get("dateFinValidite")),
            "arrete_url": a.get("cheminFichier", ""),
            "farm_usages": json.dumps(farm, ensure_ascii=False),
        })
    return rows


def main() -> None:
    stations = station_args(__doc__)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = [r for rs in pool.map(fetch, stations) for r in rs]
    if rows:
        client().insert_df("restrictions", pd.DataFrame(rows))
    print(f"{len(stations)} stations checked, {len(rows)} zones in force, "
          f"{len({r['station_id'] for r in rows})} stations under restriction, "
          f"{len(CONFLICTS)} skipped (overlapping zones): {','.join(sorted(CONFLICTS))}")


if __name__ == "__main__":
    main()
