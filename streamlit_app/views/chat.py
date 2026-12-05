"""Top-right Chat'eau Copilot popover for interactive Q&A about river forecasts."""

from __future__ import annotations

import json
import os
from typing import Any

import streamlit as st


def build_forecast_context(
    station_name: str | None,
    station_id: str | None,
    basin: str | None,
    forecast_rows: list[dict[str, Any]],
    threshold: float | None,
    anomaly_score: float | None = None,
) -> dict[str, Any]:
    """Summarize the active river forecast into a compact dict for Q&A."""
    rows = sorted(forecast_rows or [], key=lambda r: str(r.get("date", "")))[:14]
    estimates = [float(r.get("estimate", r.get("q50", 0.0))) for r in rows]
    lows = [float(r.get("p10", r.get("q10", e))) for r, e in zip(rows, estimates)]
    highs = [float(r.get("p90", r.get("q90", e))) for r, e in zip(rows, estimates)]

    below_days = 0
    if threshold is not None:
        below_days = sum(1 for e in estimates if e < float(threshold))

    return {
        "station_name": station_name or "Selected French river",
        "station_id": station_id or "sample",
        "basin": basin or "France",
        "horizon_days": len(rows),
        "threshold_m3_s": round(float(threshold), 2) if threshold is not None else None,
        "anomaly_score": round(float(anomaly_score), 2) if anomaly_score is not None else None,
        "min_flow_m3_s": round(min(estimates), 2) if estimates else None,
        "max_flow_m3_s": round(max(estimates), 2) if estimates else None,
        "low_bound_min_m3_s": round(min(lows), 2) if lows else None,
        "high_bound_max_m3_s": round(max(highs), 2) if highs else None,
        "days_below_threshold": below_days,
        "first_date": str(rows[0]["date"])[:10] if rows else None,
        "last_date": str(rows[-1]["date"])[:10] if rows else None,
    }


def _offline_answer(question: str, ctx: dict[str, Any]) -> str:
    """Grounded deterministic fallback when Mistral API is unavailable or offline."""
    q = question.lower()
    name = ctx["station_name"]
    thresh = ctx["threshold_m3_s"]
    min_q = ctx["min_flow_m3_s"]
    max_q = ctx["max_flow_m3_s"]
    below = ctx["days_below_threshold"]
    horizon = ctx["horizon_days"]

    if not horizon or min_q is None:
        return f"Pick any river station on the map first so I can read its 14-day forecast for you."

    if any(k in q for k in ("barge", "fluvial", "boat", "cargo", "draft", "transport")):
        if below > 0:
            return (
                f"On **{name}**, flow dips to **{min_q:.2f} m³/s** ({below}/{horizon} days below the "
                f"{thresh:.2f} m³/s alert line). Plan for **lightened barge loads** and check the "
                "**Fluvial Transport (Barges)** tab for daily safe draft and tonnage."
            )
        return (
            f"On **{name}**, forecast flow stays between **{min_q:.2f} and {max_q:.2f} m³/s** over the next "
            f"{horizon} days — supporting normal barge draft. Switch to **Fluvial Transport (Barges)** for daily tonnage limits."
        )

    if any(k in q for k in ("water", "irrigat", "farm", "crop", "pump")):
        if below > 0:
            return (
                f"On **{name}**, flow is expected below the **{thresh:.2f} m³/s** alert threshold on "
                f"**{below} of the next {horizon} days** (low of **{min_q:.2f} m³/s**). "
                "Shift irrigation to cooler night hours, skip watering before rain, and avoid extra withdrawals."
            )
        return (
            f"On **{name}**, forecast flows stay above the **{thresh:.2f} m³/s** alert line "
            f"(range **{min_q:.2f}–{max_q:.2f} m³/s**). Normal watering is supported, while still skipping before rain."
        )

    if thresh is not None and below > 0:
        return (
            f"For **{name}** ({ctx['first_date']} to {ctx['last_date']}), river flow is forecast between "
            f"**{min_q:.2f} and {max_q:.2f} m³/s**, dropping below the **{thresh:.2f} m³/s** alert line on "
            f"**{below} of {horizon} days**."
        )
    return (
        f"For **{name}** ({ctx['first_date']} to {ctx['last_date']}), river flow stays between "
        f"**{min_q:.2f} and {max_q:.2f} m³/s** over the next {horizon} days"
        + (f" (above the {thresh:.2f} m³/s alert threshold)." if thresh is not None else ".")
    )


def answer_forecast_question(
    question: str,
    ctx: dict[str, Any],
    history: list[dict[str, str]] | None = None,
) -> str:
    """Answer a user question grounded in the active river forecast (Mistral API + offline fallback)."""
    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not api_key:
        return _offline_answer(question, ctx)

    try:
        from mistralai.client import Mistral

        client = Mistral(api_key=api_key)
        system_prompt = (
            "You are Chat'eau Copilot, a concise, friendly water-forecasting assistant for French rivers. "
            "Answer the user's question strictly using the JSON forecast context below. "
            "Use plain language (never say 'p10' or 'p90'; say 'likely low/high range'). "
            "Keep answers under 3 short sentences.\n\n"
            f"Forecast context:\n{json.dumps(ctx)}"
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in (history or [])[-4:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": question})

        resp = client.chat.complete(
            model=os.environ.get("CHATEAU_CHAT_MODEL", "mistral-small-latest"),
            messages=messages,
            max_tokens=180,
            temperature=0.2,
        )
        text = (resp.choices[0].message.content or "").strip()
        return text or _offline_answer(question, ctx)
    except Exception:
        return _offline_answer(question, ctx)


def RenderChatPopover(ctx: dict[str, Any]) -> None:
    """Render the top-right Chat'eau Copilot popover icon and interactive Q&A chat."""
    with st.popover("💬 Chat'eau Copilot", width="stretch"):
        st.markdown(f"**Ask about {ctx['station_name']}**")
        st.caption("Ask any question about the 14-day river forecast, watering, or barge load.")

        chat_key = f"chateau_chat_{ctx['station_id']}"
        messages: list[dict[str, str]] = st.session_state.setdefault(chat_key, [])

        # Quick starter question chips
        q_cols = st.columns(3)
        quick_prompts = [
            ("Below alert?", "Will the river drop below the alert threshold?"),
            ("Watering?", "What are the best days to water?"),
            ("Barge load?", "Is the river deep enough for barges?"),
        ]
        triggered_prompt: str | None = None
        for col, (label, prompt) in zip(q_cols, quick_prompts):
            if col.button(label, key=f"quick_{chat_key}_{label}", width="stretch"):
                triggered_prompt = prompt

        for msg in messages[-6:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input(
            "Ask about this forecast…",
            key=f"chat_input_{ctx['station_id']}",
        )
        prompt_to_run = triggered_prompt or user_prompt

        if prompt_to_run:
            messages.append({"role": "user", "content": prompt_to_run})
            reply = answer_forecast_question(prompt_to_run, ctx, history=messages[:-1])
            messages.append({"role": "assistant", "content": reply})
            st.rerun()

        if messages and st.button("Clear chat", key=f"clear_{chat_key}"):
            st.session_state[chat_key] = []
            st.rerun()
