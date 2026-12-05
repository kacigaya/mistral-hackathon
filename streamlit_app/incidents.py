from datetime import date
from math import isfinite


def low_flow(forecast: list[dict], q20_m3_s: float, as_of: date) -> dict | None:
    if not isfinite(q20_m3_s) or q20_m3_s <= 0:
        return None
    issue = as_of.isoformat()
    for step in sorted(forecast, key=lambda row: row["date"]):
        if step["date"] >= issue and step["p10"] < q20_m3_s:
            return {"date": step["date"], "p10": step["p10"], "q20": q20_m3_s}
    return None
