"""Stage 2: Deep catalyst verifier — deterministic default + optional Gemini Flash (0 Claude API)."""
from __future__ import annotations

import json
import os
from typing import Any

import requests

DAILY_LLM_CAP = 15

_CONFIDENCE_BASE = {
    "sec_402_restatement": 0.78,
    "tariff_escalation": 0.76,
    "tariff_deescalation": 0.70,
    "fda_approval_fade": 0.68,
    "short_seller_report": 0.68,
    "sec_502_shock_exit": 0.62,
}


def evaluate_catalyst(
    item: dict[str, Any],
    candidate: dict[str, Any],
    market_stats: dict[str, float],
    llm_calls_today: int,
) -> dict[str, Any]:
    """Verify whether a filtered catalyst warrants opening a paper trade."""
    catalyst = str(candidate["catalyst"])
    ticker = str(candidate["primary_ticker"])
    base_conf = _CONFIDENCE_BASE.get(catalyst, 0.60)
    default_thesis = (
        f"{catalyst} on {ticker} passed Stage-1 filter & liquidity/anti-chase checks "
        f"(1d move {market_stats.get('move_1d_pct', 0.0):+.1f}%)."
    )

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or llm_calls_today >= DAILY_LLM_CAP:
        return {
            "decision": "trade",
            "reasoner": "deterministic",
            "confidence": base_conf,
            "thesis": default_thesis,
            "llm_used": False,
        }

    prompt = (
        "You are an institutional event-driven equity risk analyst. "
        "Decide whether this event represents a genuine, unscheduled, material catalyst that is NOT already "
        "fully priced in or a routine/planned announcement.\n"
        f"Catalyst type: {catalyst}\n"
        f"Primary ticker: {ticker}\n"
        f"1-day move (%): {market_stats.get('move_1d_pct', 0.0)}\n"
        f"Title: {item.get('title', '')}\n"
        f"Excerpt: {str(item.get('text', ''))[:1500]}\n"
        'Respond strictly in JSON: {"decision": "trade" | "skip", "confidence": 0.0..1.0, "thesis": "one concise sentence"}'
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    try:
        resp = requests.post(url, json=payload, timeout=12)
        resp.raise_for_status()
        body = resp.json()
        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        decision = "trade" if str(parsed.get("decision", "")).lower() == "trade" else "skip"
        conf = float(parsed.get("confidence", base_conf))
        thesis = str(parsed.get("thesis", default_thesis))[:240]
        return {
            "decision": decision,
            "reasoner": "gemini-2.5-flash",
            "confidence": max(0.0, min(1.0, conf)),
            "thesis": thesis,
            "llm_used": True,
        }
    except Exception:
        return {
            "decision": "trade",
            "reasoner": "deterministic_fallback",
            "confidence": base_conf,
            "thesis": default_thesis,
            "llm_used": False,
        }
