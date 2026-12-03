"""Paper-only execution, online learning, funding accrual, and state persistence for Orca Adaptive Agent."""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from orca_v3.data import (
    MAJORS,
    fetch_kraken_daily_closes,
    fetch_kraken_funding_hourly,
    fetch_kraken_tickers,
    kraken_funding_daily,
)
from orca_v3.engine import _book_mark_equity, accrue_perp_funding, rebalance_book
from orca_v3.strategies import validate_weights

from . import START_CAPITAL_EUR, TOOL_IDS, require_paper
from .brain import compute_adaptive_allocation, detect_regime, optional_gemini_review
from .data import SAFE, fetch_etf_universe
from .tools import TOOL_META, build_historical_tool_returns, compute_live_tool_targets

ROOT = Path(__file__).resolve().parents[1]
STATE_PATHS = [
    ROOT / "state" / "v3" / "agent_state.json",
    ROOT / "demo" / "state" / "v3" / "agent_state.json",
]
HIST_TOOLS_PATH = ROOT / "state" / "v3" / "tool_returns_hist.csv.gz"
EVENTS_STATE_PATH = ROOT / "state" / "v3" / "events_state.json"


def _save_state(state: dict[str, Any]) -> None:
    payload = json.dumps(state, indent=2)
    for p in STATE_PATHS:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(payload)


def load_state() -> dict[str, Any] | None:
    for p in STATE_PATHS:
        if p.exists():
            return json.loads(p.read_text())
    return None


def _load_events_state() -> dict[str, Any] | None:
    if EVENTS_STATE_PATH.exists():
        return json.loads(EVENTS_STATE_PATH.read_text())
    return None


def _updated_tool_history(
    etf_df: pd.DataFrame,
    perp_closes: pd.DataFrame,
    funding_daily: pd.DataFrame,
    events_state: dict[str, Any] | None,
) -> pd.DataFrame:
    """Stitch historical 2023+ tool returns with newly realized daily returns."""
    hist = pd.read_csv(HIST_TOOLS_PATH, index_col=0, parse_dates=True)
    # Build recent live-window tool returns (for dates beyond hist.index[-1])
    recent_events_r = pd.Series(0.0, index=etf_df.index)
    if events_state and events_state.get("equity_history"):
        ev_s = pd.Series({pd.Timestamp(r["day"]): float(r["equity_eur"]) for r in events_state["equity_history"]})
        ev_s = ev_s.reindex(etf_df.index).ffill().bfill()
        recent_events_r = ev_s.pct_change(fill_method=None).fillna(0.0)

    # Pad any missing perp columns with BTC or neutral 0 if one coin had an API hiccup
    recent_tools = build_historical_tool_returns(etf_df, perp_closes, funding_daily, recent_events_r)
    tail = recent_tools.loc[recent_tools.index > hist.index[-1]]
    if not tail.empty:
        hist = pd.concat([hist, tail])[TOOL_IDS]
    return hist.fillna(0.0)


def _aggregate_targets(
    scaled_tool_weights: dict[str, float],
    live_tool_targets: dict[str, dict[str, dict[str, float]]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Combine per-tool ETF & Perp weights weighted by the agent's learned tool allocation."""
    etf_w: dict[str, float] = {}
    perp_w: dict[str, float] = {}
    for tid in TOOL_IDS:
        tw = float(scaled_tool_weights.get(tid, 0.0))
        if tw <= 0.0:
            continue
        tgt = live_tool_targets.get(tid, {})
        for sym, w in (tgt.get("etf") or {}).items():
            etf_w[sym] = etf_w.get(sym, 0.0) + tw * float(w)
        for coin, w in (tgt.get("perp") or {}).items():
            perp_w[coin] = perp_w.get(coin, 0.0) + tw * float(w)

    etf_w = {k: round(v, 8) for k, v in etf_w.items() if abs(v) > 1e-5}
    perp_w = {k: round(v, 8) for k, v in perp_w.items() if abs(v) > 1e-5}
    # Cap net SHY / ETF gross safely while preserving risk weights
    etf_long_non_safe = sum(max(0.0, v) for k, v in etf_w.items() if k != SAFE)
    if SAFE in etf_w:
        etf_w[SAFE] = round(max(0.0, min(etf_w[SAFE], 1.0 - etf_long_non_safe)), 8)
    validate_weights(etf_w, perp_w, max_etf_gross=2.0, max_perp_gross=2.0)
    return etf_w, perp_w


def _is_weekly_due(now_utc: datetime, last_rebal: str | None) -> bool:
    if not last_rebal:
        return True
    days = (now_utc.date() - date.fromisoformat(last_rebal)).days
    return days >= 7 or (now_utc.weekday() == 4 and days >= 5)


def run_tick(force_init: bool = False, force_rebalance: bool = False) -> dict[str, Any]:
    """Mark to market, accrue funding, adapt tool & asset weights weekly, and save state."""
    require_paper()
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_str = now_utc.strftime("%Y-%m-%d")

    etf_df, eur_usd = fetch_etf_universe(rng="2y")
    etf_px = {c: float(etf_df[c].iloc[-1]) for c in etf_df.columns}

    kraken_tickers = fetch_kraken_tickers()
    perp_closes = fetch_kraken_daily_closes(days=140)
    hourly_funding = fetch_kraken_funding_hourly()
    funding_daily = kraken_funding_daily(hourly_funding)

    perp_px = {coin: info["mark_price"] for coin, info in kraken_tickers.items()}
    today_ts = pd.Timestamp(today_str)
    for coin, px in perp_px.items():
        if coin in perp_closes.columns:
            perp_closes.loc[today_ts, coin] = px
    perp_closes = perp_closes.sort_index().ffill()

    events_state = _load_events_state()
    regime = detect_regime(etf_df)

    state = None if force_init else load_state()
    if state is None:
        state = {
            "mode": "paper",
            "version": "v3-agent",
            "id": "adaptive_agent_15v",
            "title": "Adaptive Learning Agent (2023–24 Train · 2025+ Online)",
            "started_at": now_iso,
            "start_date": today_str,
            "starting_capital_eur": START_CAPITAL_EUR,
            "cash_eur": START_CAPITAL_EUR,
            "equity_eur": START_CAPITAL_EUR,
            "hwm_eur": START_CAPITAL_EUR,
            "return_pct": 0.0,
            "vs_spy_pct": 0.0,
            "fees_paid_eur": 0.0,
            "funding_total_eur": 0.0,
            "realized_pnl_eur": 0.0,
            "spy_start_eur": round(etf_px["SPY"] / eur_usd, 6),
            "btc_start_eur": round(etf_px["BTC-USD"] / eur_usd, 6),
            "last_rebalance": None,
            "last_funding_ts": None,
            "regime": regime,
            "tool_meta": TOOL_META,
            "tool_weights": {},
            "scaled_weights": {},
            "tool_scores": {},
            "gross_scale": 1.0,
            "est_vol_pct": 15.0,
            "positions": {},
            "trades": [],
            "decision_journal": [],
            "equity_history": [],
        }

    state["updated_at"] = now_iso
    state["eur_usd"] = round(eur_usd, 6)
    state["regime"] = regime

    accrue_perp_funding(state, hourly_funding, perp_px, eur_usd, now_utc)
    eq_pre = _book_mark_equity(state, etf_px, perp_px, eur_usd)
    state["hwm_eur"] = round(max(float(state.get("hwm_eur", START_CAPITAL_EUR)), eq_pre), 2)
    cur_dd = eq_pre / max(float(state["hwm_eur"]), 1.0) - 1.0

    if force_rebalance or _is_weekly_due(now_utc, state.get("last_rebalance")):
        tool_hist = _updated_tool_history(etf_df, perp_closes, funding_daily, events_state)
        alloc = compute_adaptive_allocation(tool_hist, current_dd=cur_dd, target_vol=0.15, eta=0.70, hl=60, max_gross=1.80)
        alloc = optional_gemini_review(alloc, regime, state.get("tool_weights"))

        live_targets = compute_live_tool_targets(etf_df, perp_closes, funding_daily, events_state)
        etf_w, perp_w = _aggregate_targets(alloc["scaled_weights"], live_targets)
        fills = rebalance_book(state, etf_w, perp_w, etf_px, perp_px, eur_usd, now_iso)

        state["tool_weights"] = alloc["norm_weights"]
        state["scaled_weights"] = alloc["scaled_weights"]
        state["tool_scores"] = alloc["tool_scores"]
        state["gross_scale"] = alloc["gross_scale"]
        state["est_vol_pct"] = alloc["est_vol_pct"]
        state["last_rebalance"] = today_str

        state["decision_journal"].insert(
            0,
            {
                "ts": now_iso,
                "regime": regime["regime"],
                "gross_scale": alloc["gross_scale"],
                "reviewer": alloc["reviewer"],
                "fills": fills,
                "weights_pct": {k: round(v * 100.0, 1) for k, v in alloc["norm_weights"].items()},
                "note": alloc["note"],
            },
        )
        state["decision_journal"] = state["decision_journal"][:30]

    eq = _book_mark_equity(state, etf_px, perp_px, eur_usd)
    state["hwm_eur"] = round(max(float(state.get("hwm_eur", START_CAPITAL_EUR)), eq), 2)
    spy_eq = round(START_CAPITAL_EUR * (etf_px["SPY"] / eur_usd) / float(state["spy_start_eur"]), 2)
    btc_eq = round(START_CAPITAL_EUR * (etf_px["BTC-USD"] / eur_usd) / float(state["btc_start_eur"]), 2)
    state["spy_equity_eur"] = spy_eq
    state["btc_equity_eur"] = btc_eq
    state["vs_spy_pct"] = round(state["return_pct"] - (spy_eq / START_CAPITAL_EUR - 1.0) * 100.0, 2)

    pt = {"day": today_str, "equity_eur": eq, "spy_eur": spy_eq, "btc_eur": btc_eq}
    hist = state["equity_history"]
    if hist and hist[-1]["day"] == today_str:
        hist[-1] = pt
    else:
        hist.append(pt)

    _save_state(state)
    return state
