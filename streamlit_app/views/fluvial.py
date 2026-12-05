"""Fluvial transport (barge draft, load factor & bridge clearance) planner and view."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import streamlit as st
from clickhouse_connect.driver.exceptions import ClickHouseError

import copilot.fluvial as fluvial
from copilot import agent, services
from copilot.tools import ToolError
from views.copilot import RenderFlowSummary, RenderIncidentTrigger, RenderRunExtras
from views.review import LoadLatestDraft, RenderHumanReview


@dataclass(frozen=True)
class VesselClass:
    key: str
    label: str
    max_tonnes: int
    nominal_draft_cm: int
    hull_empty_cm: int
    min_safe_draft_cm: int


VESSEL_CLASSES: dict[str, VesselClass] = {
    "freycinet": VesselClass(
        key="freycinet",
        label="Freycinet (300 t)",
        max_tonnes=300,
        nominal_draft_cm=180,
        hull_empty_cm=55,
        min_safe_draft_cm=115,
    ),
    "rhine_herne": VesselClass(
        key="rhine_herne",
        label="Rhine-Herne (1,350 t)",
        max_tonnes=1350,
        nominal_draft_cm=250,
        hull_empty_cm=65,
        min_safe_draft_cm=145,
    ),
    "grand_gabarit": VesselClass(
        key="grand_gabarit",
        label="Grand Gabarit (2,500 t)",
        max_tonnes=2500,
        nominal_draft_cm=280,
        hull_empty_cm=75,
        min_safe_draft_cm=160,
    ),
}


def default_vessel_for_river(q20_m3_s: float) -> str:
    """Pick a realistic inland vessel class based on the river's low-flow scale."""
    if q20_m3_s >= 25.0:
        return "grand_gabarit"
    if q20_m3_s >= 4.0:
        return "rhine_herne"
    return "freycinet"


def day_label(iso_date: str) -> str:
    day = date.fromisoformat(iso_date[:10])
    return f"{day:%A} {day.day} {day:%b}"


def build_fluvial_plan(
    station_name: str,
    forecast_rows: list[dict],
    q20_m3_s: float,
    vessel_key: str | None = None,
) -> dict:
    """Compute day-by-day barge draft/load schedule and plain-language dispatch plan.

    Uses the conservative low-water bound to protect against grounding and the
    upper high-water bound to flag bridge-clearance (tirant d'air) risk.
    """
    vkey = vessel_key if vessel_key in VESSEL_CLASSES else default_vessel_for_river(q20_m3_s)
    vessel = VESSEL_CLASSES[vkey]

    rows = sorted(forecast_rows, key=lambda r: str(r["date"]))[:14]
    q_ref = max(float(q20_m3_s) * 1.35, 0.15)
    q_high_nav = max(float(q20_m3_s) * 6.5, 5.0)

    schedule = []
    min_load_pct = 100
    min_draft_cm = vessel.nominal_draft_cm
    grounding_days = 0
    bridge_risk_days = 0

    for row in rows:
        q50 = max(float(row.get("estimate", row.get("q50", 0.0))), 0.0)
        q10 = max(float(row.get("p10", row.get("q10", q50))), 0.0)
        q90 = max(float(row.get("p90", row.get("q90", q50))), q50)

        ratio = max(q10 / q_ref, 0.05)
        raw_draft = vessel.nominal_draft_cm * (ratio ** 0.38)
        safe_draft_cm = int(
            round(min(vessel.nominal_draft_cm, max(vessel.hull_empty_cm + 10, raw_draft)))
        )

        usable_span = max(vessel.nominal_draft_cm - vessel.hull_empty_cm, 1)
        load_frac = max(0.0, min(1.0, (safe_draft_cm - vessel.hull_empty_cm) / usable_span))
        if safe_draft_cm < vessel.min_safe_draft_cm:
            load_frac = min(load_frac, 0.55)
        max_load_pct = int(round(load_frac * 100 / 5) * 5)
        max_tonnes = int(round(vessel.max_tonnes * (max_load_pct / 100.0)))

        bridge_risk = q90 > q_high_nav
        if bridge_risk:
            bridge_risk_days += 1
        if max_load_pct < 70:
            grounding_days += 1

        min_load_pct = min(min_load_pct, max_load_pct)
        min_draft_cm = min(min_draft_cm, safe_draft_cm)

        if bridge_risk:
            action = "Verify bridge headroom"
            why = "High flow flags a possible loss of headroom. Check bridge gauges and navigation notices."
            clearance = "Check headroom"
        elif max_load_pct < 95:
            action = "Verify channel depth and load"
            why = "The low-flow range flags a possible depth restriction. Check channel depths before setting the load."
            clearance = "No high-flow flag"
        else:
            action = "Check route notices"
            why = "The flow range triggers no alert. Verify depths, bridge gauges and route notices."
            clearance = "No high-flow flag"

        iso_day = str(row["date"])[:10]
        schedule.append({
            "date": iso_day,
            "day_label": day_label(iso_day),
            "p10_m3_s": round(q10, 2),
            "estimate_m3_s": round(q50, 2),
            "p90_m3_s": round(q90, 2),
            "flow_range": f"{q10:.2f} to {q90:.2f}",
            "safe_draft_cm": safe_draft_cm,
            "max_load_pct": max_load_pct,
            "max_tonnes": max_tonnes,
            "bridge_clearance": clearance,
            "bridge_risk": bridge_risk,
            "action": action,
            "why": why,
        })

    horizon = len(schedule)
    if bridge_risk_days > 0:
        nav_status = "High-flow flag"
        severity = "warning"
        summary = (
            f"The flow range flags possible high water on {station_name} for {bridge_risk_days} of {horizon} days. "
            "Check bridge gauges and current navigation notices."
        )
    elif min_load_pct < 95:
        nav_status = "Low-flow flag"
        severity = "warning"
        summary = (
            f"Low flow on {station_name} may limit channel depth. "
            "Check measured depths before planning cargo loads."
        )
    else:
        nav_status = "No flow alert"
        severity = "info"
        summary = (
            f"The flow range on {station_name} triggers no alert across {horizon} days. "
            "Check route notices, depths and bridge gauges before dispatch."
        )

    return {
        "vessel": vessel,
        "nav_status": nav_status,
        "severity": severity,
        "summary": summary,
        "min_draft_cm": min_draft_cm,
        "min_load_pct": min_load_pct,
        "grounding_days": grounding_days,
        "bridge_risk_days": bridge_risk_days,
        "schedule": schedule,
    }


def RenderFluvialCopilot(
    station_id: str | None,
    station_name: str,
    forecast_rows: list[dict],
    q20_m3_s: float,
    *,
    live_source: bool,
    incident: dict | None = None,
) -> None:
    """Render the plain-language day-by-day Fluvial Transport plan card (PR #7 style)."""
    with st.container(border=True):
        head_col, vessel_col = st.columns([3, 1], vertical_alignment="center")
        head_col.header("Fluvial transport plan", anchor=False)
        head_col.write("Daily dispatch checks and flow-based estimates for the selected vessel.")
        default_vkey = default_vessel_for_river(q20_m3_s)
        vessel_keys = list(VESSEL_CLASSES.keys())
        sid_key = station_id or "sample"
        chosen_vessel = vessel_col.selectbox(
            "Vessel class",
            vessel_keys,
            index=vessel_keys.index(default_vkey),
            format_func=lambda k: VESSEL_CLASSES[k].label,
            key=f"fluvial_vessel_{sid_key}",
        )

        draft = None
        if live_source:
            if station_id is None:
                st.info("Pick a station on the France map to draft a transport plan.")
                return
            can_draft = services.live()
            if not can_draft:
                st.info("Set MISTRAL_API_KEY to generate new drafts. You can still load a saved draft.")
            requested = st.button("Draft a transport plan", type="primary", key="draft_fluvial_plan", disabled=not can_draft)
            trigger = RenderIncidentTrigger(incident, can_draft, "fluvial")
            if requested or trigger:
                with st.spinner("Mistral Large 4 is drafting the transport plan…"):
                    try:
                        st.session_state["fluvial_draft"] = fluvial.run(
                            station_id, chosen_vessel, VESSEL_CLASSES[chosen_vessel].label, q20_m3_s,
                            **({"incident": trigger} if trigger else {}),
                        )
                    except (ToolError, agent.CopilotError) as error:
                        st.error(str(error))
                    except ClickHouseError:
                        st.error("ClickHouse could not read the forecast or save the draft. Try again.")
                    except agent.MODEL_ERRORS:
                        st.error("Mistral could not generate the transport draft. Try again.")
            LoadLatestDraft("fluvial_draft", station_id, chosen_vessel)
            draft = st.session_state.get("fluvial_draft")
            if (
                not draft
                or draft["station_id"] != station_id
                or draft["vessel_key"] != chosen_vessel
            ):
                return
            forecast = draft["forecast"]
            forecast_rows = forecast["steps"]
            historical = date.fromisoformat(forecast_rows[-1]["date"]) < date.today()
            source = "Historical Timestral forecast" if historical else "Timestral forecast"
            st.caption(
                f"Mistral Large 4 draft · {station_id} · "
                f"{source} issued {forecast['issued_at']}"
            )
        else:
            st.caption("Offline sample · Fictional forecast")

        st.caption("Flow-based estimates only. Confirm measured depth, bridge headroom and route notices before dispatch.")
        fplan = build_fluvial_plan(
            station_name=station_name,
            forecast_rows=forecast_rows,
            q20_m3_s=q20_m3_s,
            vessel_key=chosen_vessel,
        )
        if draft:
            advice = {day["date"]: day for day in draft["days"]}
            fplan["summary"] = draft["summary"]
            for row in fplan["schedule"]:
                day = advice[row["date"]]
                row["action"] = fluvial.ACTIONS[day["action"]]
                row["why"] = day["advice"]
        vessel_obj = fplan["vessel"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Flow screen", fplan["nav_status"], border=True)
        m2.metric(
            "Lowest draft estimate",
            f"{fplan['min_draft_cm']} cm",
            delta=f"of {vessel_obj.nominal_draft_cm} cm nominal",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
        m3.metric(
            "Lowest load estimate",
            f"{fplan['min_load_pct']}%",
            delta=f"{int(round(vessel_obj.max_tonnes * fplan['min_load_pct'] / 100)):,} t / {vessel_obj.max_tonnes:,} t",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )

        st.markdown(fplan["summary"])
        RenderFlowSummary(forecast_rows)

        st.table(
            {
                "Day": [r["day_label"] for r in fplan["schedule"]],
                "What to do": [r["action"] for r in fplan["schedule"]],
                "Why": [r["why"] for r in fplan["schedule"]],
                "Draft estimate": [f"{r['safe_draft_cm']} cm" for r in fplan["schedule"]],
                "Load estimate": [f"{r['max_load_pct']}% ({r['max_tonnes']:,} t)" for r in fplan["schedule"]],
                "High-water screen": [r["bridge_clearance"] for r in fplan["schedule"]],
                "Likely flow (m³/s)": [f"{r['estimate_m3_s']:.2f}" for r in fplan["schedule"]],
                "River flow (m³/s)": [r["flow_range"] for r in fplan["schedule"]],
            },
            hide_index=True,
            alt="Daily dispatch checks, flow-based draft and load estimates, the middle forecast, and the likely river flow range.",
        )
        st.caption("Likely flow is the middle of the forecast. The range shows low to high.")

        dispatch = pd.DataFrame(fplan["schedule"]).rename(columns={
            "safe_draft_cm": "estimated_draft_cm",
            "max_load_pct": "estimated_load_pct",
            "max_tonnes": "estimated_load_tonnes",
            "bridge_clearance": "high_water_screen",
        })
        st.download_button(
            "Download draft CSV" if draft else "Download sample CSV",
            dispatch.to_csv(index=False),
            f"chateau-fluvial-{'draft' if draft else 'sample'}-{sid_key}-{chosen_vessel}.csv",
            "text/csv",
        )

        with st.expander("View forecast bounds"):
            st.table(
                {
                    "Date": [r["date"] for r in fplan["schedule"]],
                    "p10 (m³/s)": [r["p10_m3_s"] for r in fplan["schedule"]],
                    "p50 (m³/s)": [r["estimate_m3_s"] for r in fplan["schedule"]],
                    "p90 (m³/s)": [r["p90_m3_s"] for r in fplan["schedule"]],
                },
                hide_index=True,
                alt="Lower and upper river flow forecasts for each day in the plan.",
            )
        if draft:
            RenderRunExtras(draft)
            RenderHumanReview(draft)
        elif not live_source:
            RenderHumanReview(sample_key=f"sample_fluvial_review_{sid_key}_{chosen_vessel}")
