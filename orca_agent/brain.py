"""Adaptive meta-learning brain: regime detector, causal EWMA Sharpe allocator, vol targeting, optional Gemini."""
from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
import pandas as pd
import requests


def detect_regime(etf_df: pd.DataFrame) -> dict[str, Any]:
    """Classify current market regime from SPY, BTC-USD, and GLD trends + realized volatility."""
    spy = etf_df["SPY"].dropna()
    btc = etf_df["BTC-USD"].dropna()
    gld = etf_df["GLD"].dropna()

    spy_ret = spy.pct_change().dropna()
    spy_vol20 = float(spy_ret.iloc[-20:].std() * math.sqrt(252.0))
    spy_above_50 = bool(float(spy.iloc[-1]) > float(spy.rolling(50).mean().iloc[-1]))
    spy_above_200 = bool(float(spy.iloc[-1]) > float(spy.rolling(200).mean().iloc[-1]))
    btc_above_50 = bool(float(btc.iloc[-1]) > float(btc.rolling(50).mean().iloc[-1]))
    btc_above_200 = bool(float(btc.iloc[-1]) > float(btc.rolling(200).mean().iloc[-1]))
    gld_above_50 = bool(float(gld.iloc[-1]) > float(gld.rolling(50).mean().iloc[-1]))

    if spy_vol20 > 0.22:
        label = "HIGH_VOL_SHOCK"
    elif (not btc_above_50) and (not btc_above_200) and spy_above_200:
        label = "CRYPTO_BEAR"
    elif spy_above_50 and spy_above_200:
        label = "RISK_ON_TREND"
    else:
        label = "CHOP_ROTATION"

    return {
        "regime": label,
        "spy_vol20_pct": round(spy_vol20 * 100.0, 1),
        "spy_above_50": spy_above_50,
        "spy_above_200": spy_above_200,
        "btc_above_50": btc_above_50,
        "btc_above_200": btc_above_200,
        "gld_above_50": gld_above_50,
    }


def compute_adaptive_allocation(
    tool_returns_hist: pd.DataFrame,
    current_dd: float = 0.0,
    target_vol: float = 0.15,
    eta: float = 0.70,
    hl: int = 60,
    min_w: float = 0.05,
    max_w: float = 0.35,
    max_gross: float = 1.80,
) -> dict[str, Any]:
    """Strictly causal online allocation across strategy tools + covariance-aware vol targeting."""
    cols = list(tool_returns_hist.columns)
    mu_e = tool_returns_hist.ewm(halflife=hl).mean().iloc[-1] * 252.0
    sd_e = tool_returns_hist.ewm(halflife=hl).std().iloc[-1] * math.sqrt(252.0) + 0.03
    sh_e = (mu_e / sd_e).clip(-1.5, 2.5)

    mu_a = tool_returns_hist.mean() * 252.0
    sd_a = tool_returns_hist.std() * math.sqrt(252.0) + 0.03
    sh_a = (mu_a / sd_a).clip(-1.5, 2.5)

    score = (0.70 * sh_e + 0.30 * sh_a).fillna(0.0)
    raw = np.exp(eta * score)
    raw = raw / raw.sum()
    for _ in range(25):
        raw = raw.clip(lower=min_w, upper=max_w)
        diff = 1.0 - float(raw.sum())
        if abs(diff) < 1e-9:
            break
        free = (raw < max_w - 1e-9) if diff > 0 else (raw > min_w + 1e-9)
        if not free.any():
            break
        raw[free] += diff * (raw[free] / float(raw[free].sum()))
    raw = raw.clip(lower=min_w, upper=max_w)

    tail = tool_returns_hist.iloc[-90:]
    cov = tail.cov() * 252.0
    pvol = float(np.sqrt(max(float(raw.values @ cov.values @ raw.values), 1e-8)))
    scale = min(max_gross, target_vol / pvol)

    if current_dd < -0.10:
        scale *= 0.60
    elif current_dd < -0.06:
        scale *= 0.80

    norm_w = {c: round(float(raw[c]), 6) for c in cols}
    scaled_w = {c: round(float(raw[c] * scale), 6) for c in cols}
    scores_dict = {c: round(float(score[c]), 3) for c in cols}

    top_tools = sorted(norm_w.items(), key=lambda kv: -kv[1])[:3]
    top_str = ", ".join(f"{k} ({v*100:.0f}%)" for k, v in top_tools)
    return {
        "norm_weights": norm_w,
        "scaled_weights": scaled_w,
        "gross_scale": round(float(scale), 4),
        "est_vol_pct": round(pvol * float(scale) * 100.0, 2),
        "tool_scores": scores_dict,
        "reviewer": "deterministic",
        "note": f"Top allocations: {top_str} at {scale:.2f}x vol-targeted scale.",
    }


def optional_gemini_review(
    allocation: dict[str, Any],
    regime: dict[str, Any],
    prev_weights: dict[str, float] | None = None,
    min_w: float = 0.05,
    max_w: float = 0.35,
) -> dict[str, Any]:
    """Optional Gemini Flash supervisory review when GEMINI_API_KEY is set (0 Claude API)."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return allocation

    prompt = (
        "You are a quantitative portfolio risk supervisor reviewing weekly strategy weights.\n"
        f"Market regime: {json.dumps(regime)}\n"
        f"Proposed normalized weights: {json.dumps(allocation['norm_weights'])}\n"
        f"Trailing online Sharpe scores: {json.dumps(allocation['tool_scores'])}\n"
        f"Previous weights: {json.dumps(prev_weights or {})}\n"
        "You may propose tiny bounded adjustments in [-0.03, +0.03] per tool and a 1-sentence rationale.\n"
        'Respond strictly in JSON: {"nudges": {"tool_id": float}, "note": "one concise sentence"}'
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    try:
        resp = requests.post(url, json=payload, timeout=12)
        resp.raise_for_status()
        parsed = json.loads(resp.json()["candidates"][0]["content"]["parts"][0]["text"])
        nudges = parsed.get("nudges") or {}
        w = pd.Series(allocation["norm_weights"], dtype=float)
        for k, delta in nudges.items():
            if k in w.index:
                w[k] += float(np.clip(float(delta), -0.03, 0.03))
        w = w.clip(lower=min_w, upper=max_w)
        w = w / w.sum()
        for _ in range(5):
            w = w.clip(lower=min_w, upper=max_w)
            w = w / w.sum()
        scale = float(allocation["gross_scale"])
        out = dict(allocation)
        out["norm_weights"] = {k: round(float(v), 6) for k, v in w.items()}
        out["scaled_weights"] = {k: round(float(v * scale), 6) for k, v in w.items()}
        out["reviewer"] = "gemini-2.5-flash"
        if parsed.get("note"):
            out["note"] = str(parsed["note"])[:240]
        return out
    except Exception:
        return allocation
