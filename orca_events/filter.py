"""Stage 1: Deterministic zero-cost pre-filter, catalyst classifier, and anti-chase/liquidity guard."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

SPAM_RE = re.compile(
    r"\b("
    r"rosen law|pomerantz|levi & korsinsky|levi \& korsinsky|glancy|bragar eagel|"
    r"kessler topaz|faruqi|bronstein|hagens berman|schall law|portnoy law|"
    r"class action|lead plaintiff|shareholder alert|investor alert|investors with (?:substantial )?losses|"
    r"market wrap|stocks making the biggest moves|why .+ stock (?:moved|is moving)|"
    r"5 things to know|premarket movers|stock market today"
    r")\b",
    re.I,
)

PLANNED_EXIT_RE = re.compile(
    r"\b("
    r"planned retirement|previously announced|retiring after|succession plan|"
    r"transition plan|effective at the end of the year|will remain (?:as )?chairman|"
    r"board of directors appointed|re-elected|annual meeting"
    r")\b",
    re.I,
)

SHOCK_EXIT_RE = re.compile(
    r"\b(?:ceo|cfo|chief executive officer|chief financial officer)\b.{0,80}"
    r"\b(?:resign(?:s|ed|ing)?|steps? down|stepped down|terminated|fired|dismissed|removed|affair|misconduct|immediately)\b"
    r"|"
    r"\b(?:resign(?:s|ed|ing)?|terminated|fired|dismissed)\b.{0,60}"
    r"\b(?:ceo|cfo|chief executive officer|chief financial officer)\b",
    re.I | re.S,
)

RESTATEMENT_RE = re.compile(r"\b(?:non-reliance|restate(?:s|d|ment)? of (?:previously )?issued financial)\b", re.I)

FDA_APPROVAL_RE = re.compile(r"\bfda\b.{0,60}\bapprov(?:es|ed|al)\b", re.I | re.S)

SHORT_SELLER_RE = re.compile(
    r"\b(?:hindenburg research|muddy waters|fuzzy panda|spruce point|citron research|culper research)\b",
    re.I,
)

TARIFF_ESC_RE = re.compile(
    r"\b(?:imposes?|announc(?:e|es|ed)|signs?|threatens?|slaps?|raises?|hikes?|reciprocal|\d{2,3}%)\b.{0,60}\btariffs?\b"
    r"|"
    r"\btariffs?\b.{0,60}\b(?:imposes?|announc(?:e|es|ed)|signs?|threatens?|slaps?|raises?|hikes?|take effect)\b",
    re.I | re.S,
)

TARIFF_DEESC_RE = re.compile(
    r"\b(?:90-day pause|pause[sd]? tariffs?|lifts? tariffs?|tariff truce|reduces? tariffs?|delays? tariffs?|exempts? .{0,30} tariffs?|rolls? back tariffs?|trade deal reached)\b",
    re.I | re.S,
)


def classify_raw_item(item: dict[str, Any]) -> dict[str, Any]:
    """Deterministically classify a raw feed item into a structured catalyst candidate or drop it."""
    title = str(item.get("title") or "")
    text = str(item.get("text") or title)
    source = str(item.get("source") or "")
    sec_items = set(item.get("sec_items") or [])
    ticker = item.get("ticker")

    def _skip(reason: str) -> dict[str, Any]:
        return {
            "keep": False,
            "skip_reason": reason,
            "catalyst": None,
            "primary_ticker": ticker,
            "legs_spec": [],
            "side": None,
            "hold_days": 0,
            "stop_pct": 0.0,
            "hedged": False,
        }

    if SPAM_RE.search(text):
        return _skip("spam_or_recap")

    # 1. SEC 8-K Item 4.02 Accounting Non-Reliance / Restatement
    if source == "sec_8k" and ("4.02" in sec_items or RESTATEMENT_RE.search(text)):
        if not ticker:
            return _skip("missing_ticker")
        return {
            "keep": True,
            "skip_reason": None,
            "catalyst": "sec_402_restatement",
            "primary_ticker": ticker,
            "legs_spec": [{"symbol": ticker, "side": "short", "weight": 1.0}, {"symbol": "SPY", "side": "long", "weight": 1.0}],
            "side": "short",
            "hold_days": 5,
            "stop_pct": 0.10,
            "hedged": True,
        }

    # 2. SEC 8-K Item 5.02 or News: Unplanned Executive Exit / Scandal
    if (source == "sec_8k" and "5.02" in sec_items) or source == "exec_scandal_news":
        if PLANNED_EXIT_RE.search(text):
            return _skip("planned_transition")
        if SHOCK_EXIT_RE.search(text):
            if not ticker:
                return _skip("missing_ticker")
            return {
                "keep": True,
                "skip_reason": None,
                "catalyst": "sec_502_shock_exit",
                "primary_ticker": ticker,
                "legs_spec": [{"symbol": ticker, "side": "short", "weight": 1.0}, {"symbol": "SPY", "side": "long", "weight": 1.0}],
                "side": "short",
                "hold_days": 20,
                "stop_pct": 0.10,
                "hedged": True,
            }

    # 3. Activist Short Seller Report
    if SHORT_SELLER_RE.search(text):
        if not ticker:
            return _skip("missing_ticker")
        return {
            "keep": True,
            "skip_reason": None,
            "catalyst": "short_seller_report",
            "primary_ticker": ticker,
            "legs_spec": [{"symbol": ticker, "side": "short", "weight": 1.0}, {"symbol": "SPY", "side": "long", "weight": 1.0}],
            "side": "short",
            "hold_days": 10,
            "stop_pct": 0.10,
            "hedged": True,
        }

    # 4. FDA Approval Fade (sell-the-news)
    if (source == "fda_rss" or (source == "sec_8k" and "8.01" in sec_items)) and FDA_APPROVAL_RE.search(text):
        if not ticker:
            return _skip("missing_ticker")
        return {
            "keep": True,
            "skip_reason": None,
            "catalyst": "fda_approval_fade",
            "primary_ticker": ticker,
            "legs_spec": [{"symbol": ticker, "side": "short", "weight": 1.0}, {"symbol": "SPY", "side": "long", "weight": 1.0}],
            "side": "short",
            "hold_days": 20,
            "stop_pct": 0.10,
            "hedged": True,
        }

    # 5. Macro / Tariff 2nd-Order Basket (GLD vs EWG + EWW)
    if source == "tariff_news" or ("tariff" in title.lower()):
        if TARIFF_DEESC_RE.search(title):
            return {
                "keep": True,
                "skip_reason": None,
                "catalyst": "tariff_deescalation",
                "primary_ticker": "TARIFF_PAIR",
                "legs_spec": [
                    {"symbol": "EWG", "side": "long", "weight": 0.25},
                    {"symbol": "EWW", "side": "long", "weight": 0.25},
                    {"symbol": "GLD", "side": "short", "weight": 0.50},
                ],
                "side": "pair",
                "hold_days": 5,
                "stop_pct": 0.06,
                "hedged": True,
            }
        if TARIFF_ESC_RE.search(title):
            return {
                "keep": True,
                "skip_reason": None,
                "catalyst": "tariff_escalation",
                "primary_ticker": "TARIFF_PAIR",
                "legs_spec": [
                    {"symbol": "GLD", "side": "long", "weight": 0.50},
                    {"symbol": "EWG", "side": "short", "weight": 0.25},
                    {"symbol": "EWW", "side": "short", "weight": 0.25},
                ],
                "side": "pair",
                "hold_days": 5,
                "stop_pct": 0.06,
                "hedged": True,
            }
        return _skip("tariff_commentary_non_actionable")

    return _skip("no_matching_catalyst")


def check_price_and_liquidity(
    ticker: str,
    catalyst: str,
    df: pd.DataFrame | None,
) -> tuple[bool, str | None, dict[str, float]]:
    """Verify minimum price ($5), 20d ADV ($5M), and anti-chase move limits."""
    if ticker == "TARIFF_PAIR":
        return True, None, {"price": 0.0, "adv_usd": 1e9, "move_1d_pct": 0.0}
    if df is None or len(df) < 21:
        return False, "missing_price_history", {}

    last_close = float(df["close"].iloc[-1])
    prev_close = float(df["close"].iloc[-2])
    adv_usd = float((df["close"].iloc[-20:] * df["volume"].iloc[-20:]).mean())
    move_1d = (last_close / prev_close - 1.0) if prev_close > 0 else 0.0
    stats = {
        "price": round(last_close, 4),
        "adv_usd": round(adv_usd, 0),
        "move_1d_pct": round(move_1d * 100.0, 2),
    }

    if last_close < 5.0:
        return False, "price_below_5", stats
    if adv_usd < 5_000_000.0:
        return False, "adv_below_5m", stats

    if catalyst in ("sec_402_restatement", "sec_502_shock_exit", "short_seller_report") and move_1d < -0.15:
        return False, "already_priced_in_drop>15%", stats
    if catalyst == "fda_approval_fade" and move_1d < 0.0:
        return False, "fda_no_pop_to_fade", stats

    return True, None, stats
