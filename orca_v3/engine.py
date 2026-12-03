"""Paper-only multi-book execution, funding accrual, and state persistence for Orca v3."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from . import BOOK_IDS, START_CAPITAL_EUR, require_paper
from .data import (
    MAJORS,
    fetch_etf_history,
    fetch_kraken_daily_closes,
    fetch_kraken_funding_hourly,
    fetch_kraken_tickers,
    kraken_funding_daily,
)
from .strategies import (
    BOOK_META,
    is_rebalance_due,
    target_dual_momentum,
    target_funding_carry_ls,
    target_multi_asset_tsmom,
    validate_weights,
)

ROOT = Path(__file__).resolve().parents[1]
STATE_PATHS = [
    ROOT / "state" / "v3" / "state.json",
    ROOT / "demo" / "state" / "v3" / "state.json",
]

ETF_FEE_SIDE = 0.0005  # 5 bps/side (10 bps RT)
MIN_TRADE_EUR = 5.0


def _perp_fee_side(coin: str) -> float:
    return 0.0005 + (0.0005 if coin in MAJORS else 0.0015)


def _clean_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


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


def _empty_book(book_id: str) -> dict[str, Any]:
    meta = BOOK_META[book_id]
    return {
        "id": book_id,
        "title": meta["title"],
        "tagline": meta["tagline"],
        "cadence": meta["cadence"],
        "asset_class": meta["asset_class"],
        "cost_model": meta["cost_model"],
        "rules": meta["rules"],
        "starting_capital_eur": START_CAPITAL_EUR,
        "cash_eur": START_CAPITAL_EUR,
        "equity_eur": START_CAPITAL_EUR,
        "return_pct": 0.0,
        "fees_paid_eur": 0.0,
        "funding_total_eur": 0.0,
        "realized_pnl_eur": 0.0,
        "last_monthly_rebalance": None,
        "last_weekly_rebalance": None,
        "last_funding_ts": None,
        "positions": {},
        "trades": [],
        "equity_history": [],
    }


def compute_targets_for_book(
    book_id: str,
    etf_df: pd.DataFrame,
    perp_closes: pd.DataFrame,
    funding_daily: pd.DataFrame,
    current_etf_w: dict[str, float],
    current_perp_w: dict[str, float],
    monthly_due: bool,
    weekly_due: bool,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute target ETF and Perp weights respecting each sleeve's cadence."""
    if book_id == "dual_momentum_btc":
        etf_w = target_dual_momentum(etf_df, include_btc=True) if monthly_due else dict(current_etf_w)
        perp_w: dict[str, float] = {}
    elif book_id == "dual_momentum_etf":
        etf_w = target_dual_momentum(etf_df, include_btc=False) if monthly_due else dict(current_etf_w)
        perp_w = {}
    elif book_id == "multi_asset_tsmom":
        etf_w = target_multi_asset_tsmom(etf_df) if weekly_due else dict(current_etf_w)
        perp_w = {}
    elif book_id == "funding_carry_ls":
        etf_w = {}
        perp_w = target_funding_carry_ls(perp_closes, funding_daily) if weekly_due else dict(current_perp_w)
    elif book_id == "all_weather_combo":
        # Recompute sleeves when due; preserve current weights for non-due sleeves via scaled decomposition
        if monthly_due or weekly_due:
            w_dm = target_dual_momentum(etf_df, include_btc=True)
            w_ts = target_multi_asset_tsmom(etf_df)
            if monthly_due and not weekly_due:
                # Re-use latest TSMOM & Funding weights? Recomputing ETF sleeves together is exact if we store sleeve weights,
                # or simply refresh weekly sleeves only when weekly_due and monthly sleeve when monthly_due.
                pass
            # Store sleeve weights on book in caller; here fallback computes full target if needed
            etf_w = {}
            for sym, w in w_dm.items():
                etf_w[sym] = etf_w.get(sym, 0.0) + 0.40 * w
            for sym, w in w_ts.items():
                etf_w[sym] = etf_w.get(sym, 0.0) + 0.30 * w
            etf_w = {k: round(v, 8) for k, v in etf_w.items() if v > 1e-6}
            w_fc = target_funding_carry_ls(perp_closes, funding_daily) if weekly_due else {
                k: v / 0.30 for k, v in current_perp_w.items()
            }
            perp_w = {k: round(0.30 * v, 8) for k, v in w_fc.items() if abs(0.30 * v) > 1e-6}
        else:
            etf_w = dict(current_etf_w)
            perp_w = dict(current_perp_w)
    else:
        raise ValueError(f"Unknown book_id: {book_id}")

    validate_weights(etf_w, perp_w)
    return etf_w, perp_w


def _book_mark_equity(
    book: dict[str, Any],
    etf_px: dict[str, float],
    perp_px: dict[str, float],
    eur_usd: float,
) -> float:
    """Update mark prices & unrealized PnL for all positions and return total equity in EUR."""
    etf_val = 0.0
    perp_upnl = 0.0
    for key, pos in book["positions"].items():
        sym = pos["symbol"]
        qty = float(pos["qty"])
        if pos["market"] == "etf":
            px = etf_px.get(sym, float(pos["mark_px_usd"]))
            pos["mark_px_usd"] = round(px, 6)
            val_eur = qty * px / eur_usd
            pos["notional_eur"] = round(val_eur, 4)
            pos["unrealized_pnl_eur"] = round(qty * (px - float(pos["entry_px_usd"])) / eur_usd, 4)
            etf_val += val_eur
        else:
            px = perp_px.get(sym, float(pos["mark_px_usd"]))
            pos["mark_px_usd"] = round(px, 6)
            pos["notional_eur"] = round(qty * px / eur_usd, 4)
            upnl = qty * (px - float(pos["entry_px_usd"])) / eur_usd
            pos["unrealized_pnl_eur"] = round(upnl, 4)
            perp_upnl += upnl
    eq = float(book["cash_eur"]) + etf_val + perp_upnl
    book["equity_eur"] = round(eq, 2)
    book["return_pct"] = round((eq / float(book["starting_capital_eur"]) - 1.0) * 100.0, 2)
    return eq


def accrue_perp_funding(
    book: dict[str, Any],
    hourly_funding: dict[str, pd.Series],
    perp_px: dict[str, float],
    eur_usd: float,
    now_utc: datetime,
) -> float:
    """Accrue realized hourly Kraken funding on open perp positions since last_funding_ts.

    Positive funding rate: longs (qty > 0) pay, shorts (qty < 0) receive.
    """
    last_ts_str = book.get("last_funding_ts")
    now_ts = pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    if not last_ts_str:
        book["last_funding_ts"] = now_utc.isoformat()
        return 0.0

    last_ts = pd.Timestamp(last_ts_str)
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")

    total_cf = 0.0
    for key, pos in book["positions"].items():
        if pos["market"] != "perp":
            continue
        sym = pos["symbol"]
        s = hourly_funding.get(sym)
        if s is None or s.empty:
            continue
        rates = s[(s.index > last_ts) & (s.index <= now_ts)]
        if rates.empty:
            continue
        sum_rate = float(rates.sum())
        px = perp_px.get(sym, float(pos["mark_px_usd"]))
        notional_eur = float(pos["qty"]) * px / eur_usd
        # Longs pay positive funding (-), shorts receive positive funding (+)
        cf_eur = -notional_eur * sum_rate
        pos["funding_accrued_eur"] = round(float(pos.get("funding_accrued_eur", 0.0)) + cf_eur, 6)
        total_cf += cf_eur

    book["cash_eur"] = round(float(book["cash_eur"]) + total_cf, 6)
    book["funding_total_eur"] = round(float(book.get("funding_total_eur", 0.0)) + total_cf, 6)
    book["last_funding_ts"] = now_utc.isoformat()
    return total_cf


def rebalance_book(
    book: dict[str, Any],
    etf_w: dict[str, float],
    perp_w: dict[str, float],
    etf_px: dict[str, float],
    perp_px: dict[str, float],
    eur_usd: float,
    now_iso: str,
) -> int:
    """Rebalance a book's ETF and Perp positions toward target weights. Returns fill count."""
    eq_eur = _book_mark_equity(book, etf_px, perp_px, eur_usd)
    fills = 0

    targets: list[tuple[str, str, str, float]] = []
    seen_keys: set[str] = set()
    for sym, w in etf_w.items():
        k = f"ETF:{sym}"
        seen_keys.add(k)
        targets.append((k, "etf", sym, float(w)))
    for sym, w in perp_w.items():
        k = f"PERP:{sym}"
        seen_keys.add(k)
        targets.append((k, "perp", sym, float(w)))
    for k, pos in list(book["positions"].items()):
        if k not in seen_keys:
            targets.append((k, pos["market"], pos["symbol"], 0.0))

    for key, market, sym, tgt_w in targets:
        px = etf_px.get(sym) if market == "etf" else perp_px.get(sym)
        if px is None or px <= 0:
            continue
        pos = book["positions"].get(key)
        cur_qty = float(pos["qty"]) if pos else 0.0
        tgt_notional_eur = eq_eur * tgt_w
        tgt_qty = tgt_notional_eur * eur_usd / px
        cur_notional_eur = cur_qty * px / eur_usd
        delta_eur = tgt_notional_eur - cur_notional_eur

        if tgt_w != 0.0 and abs(delta_eur) < MIN_TRADE_EUR:
            if pos:
                pos["target_weight"] = round(tgt_w, 6)
            continue

        dq = tgt_qty - cur_qty
        if abs(dq * px / eur_usd) < 1e-4:
            if tgt_w == 0.0 and key in book["positions"]:
                del book["positions"][key]
            continue

        fee_rate = ETF_FEE_SIDE if market == "etf" else _perp_fee_side(sym)
        trade_notional_eur = abs(dq) * px / eur_usd
        fee_eur = trade_notional_eur * fee_rate
        realized = 0.0

        if market == "etf":
            # Spot-like: cash changes by -(dq * px / eur_usd) - fee
            if cur_qty > 0 and dq < 0:
                closed_qty = min(cur_qty, -dq)
                realized = closed_qty * (px - float(pos["entry_px_usd"])) / eur_usd
            book["cash_eur"] = float(book["cash_eur"]) - (dq * px / eur_usd) - fee_eur
        else:
            # Perp: margin-settled; cash only reflects realized PnL - fee
            if pos is not None and cur_qty != 0.0 and (cur_qty * dq < 0):
                closed_qty = min(abs(cur_qty), abs(dq))
                sign = 1.0 if cur_qty > 0 else -1.0
                realized = sign * closed_qty * (px - float(pos["entry_px_usd"])) / eur_usd
            book["cash_eur"] = float(book["cash_eur"]) + realized - fee_eur

        book["fees_paid_eur"] = round(float(book["fees_paid_eur"]) + fee_eur, 6)
        book["realized_pnl_eur"] = round(float(book["realized_pnl_eur"]) + realized, 6)

        if abs(tgt_qty) < 1e-10 or tgt_w == 0.0:
            book["positions"].pop(key, None)
            action = "close"
        else:
            if pos is None or (cur_qty == 0.0) or (cur_qty * tgt_qty < 0):
                new_entry = px
                action = "open" if pos is None else "flip"
                accrued = 0.0
            elif abs(tgt_qty) > abs(cur_qty):
                # Weighted average entry price on add
                old_abs = abs(cur_qty)
                add_abs = abs(dq)
                new_entry = (old_abs * float(pos["entry_px_usd"]) + add_abs * px) / (old_abs + add_abs)
                action = "add"
                accrued = float(pos.get("funding_accrued_eur", 0.0))
            else:
                new_entry = float(pos["entry_px_usd"])
                action = "trim"
                accrued = float(pos.get("funding_accrued_eur", 0.0))

            book["positions"][key] = {
                "symbol": sym,
                "market": market,
                "side": "long" if tgt_qty > 0 else "short",
                "qty": round(tgt_qty, 8),
                "entry_px_usd": round(new_entry, 6),
                "mark_px_usd": round(px, 6),
                "target_weight": round(tgt_w, 6),
                "notional_eur": round(tgt_notional_eur, 4),
                "unrealized_pnl_eur": 0.0,
                "funding_accrued_eur": round(accrued, 6),
            }

        book["trades"].insert(
            0,
            {
                "ts": now_iso,
                "market": market,
                "symbol": sym,
                "action": action,
                "side": "long" if dq > 0 else "short",
                "notional_eur": round(trade_notional_eur, 2),
                "px_usd": round(px, 4),
                "fee_eur": round(fee_eur, 4),
                "realized_pnl_eur": round(realized, 4),
            },
        )
        book["trades"] = book["trades"][:200]
        fills += 1

    book["cash_eur"] = round(float(book["cash_eur"]), 6)
    _book_mark_equity(book, etf_px, perp_px, eur_usd)
    return fills


def _next_rebalance_label(book: dict[str, Any]) -> str:
    bid = book["id"]
    if bid in ("dual_momentum_btc", "dual_momentum_etf"):
        return "1st trading day of next month"
    if bid in ("multi_asset_tsmom", "funding_carry_ls"):
        return "Weekly (Fri / >=7d)"
    return "Monthly (40%) + Weekly (60%)"


def run_tick(force_init: bool = False, force_rebalance: bool = False) -> dict[str, Any]:
    """Fetch live Yahoo + Kraken Futures data, accrue funding, rebalance due books, and save state."""
    require_paper()
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_str = now_utc.strftime("%Y-%m-%d")

    etf_df, eur_usd = fetch_etf_history(rng="2y")
    etf_px = {col: float(etf_df[col].iloc[-1]) for col in etf_df.columns}

    kraken_tickers = fetch_kraken_tickers()
    perp_closes = fetch_kraken_daily_closes(days=100)
    hourly_funding = fetch_kraken_funding_hourly()
    funding_daily = kraken_funding_daily(hourly_funding)

    perp_px = {coin: info["mark_price"] for coin, info in kraken_tickers.items()}
    # Append/refresh today's live mark prices onto perp_closes for signal computation
    today_ts = pd.Timestamp(today_str)
    for coin, px in perp_px.items():
        if coin in perp_closes.columns:
            perp_closes.loc[today_ts, coin] = px
    perp_closes = perp_closes.sort_index().ffill()

    state = None if force_init else load_state()
    if state is None:
        state = {
            "mode": "paper",
            "version": "v3",
            "started_at": now_iso,
            "start_date": today_str,
            "spy_start_eur": round(etf_px["SPY"] / eur_usd, 6),
            "btc_start_eur": round(etf_px["BTC-USD"] / eur_usd, 6),
            "books": {bid: _empty_book(bid) for bid in BOOK_IDS},
            "run_log": [],
        }

    state["updated_at"] = now_iso
    state["eur_usd"] = round(eur_usd, 6)

    spy_eur_idx = round(START_CAPITAL_EUR * (etf_px["SPY"] / eur_usd) / state["spy_start_eur"], 2)
    btc_eur_idx = round(START_CAPITAL_EUR * (etf_px["BTC-USD"] / eur_usd) / state["btc_start_eur"], 2)
    state["spy_equity_eur"] = spy_eur_idx
    state["btc_equity_eur"] = btc_eur_idx

    last_etf_day = etf_df.index[-1].strftime("%Y-%m-%d")
    total_fills = 0
    total_funding = 0.0

    for bid in BOOK_IDS:
        book = state["books"][bid]
        cf = accrue_perp_funding(book, hourly_funding, perp_px, eur_usd, now_utc)
        total_funding += cf

        monthly_due, weekly_due = is_rebalance_due(
            bid,
            now_utc,
            book.get("last_monthly_rebalance"),
            book.get("last_weekly_rebalance"),
        )
        if force_rebalance:
            monthly_due = bid in ("dual_momentum_btc", "dual_momentum_etf", "all_weather_combo")
            weekly_due = bid in ("multi_asset_tsmom", "funding_carry_ls", "all_weather_combo")

        # Keep existing sleeve breakdown for all_weather_combo so monthly vs weekly cadences stay isolated
        if bid == "all_weather_combo":
            sleeves = book.setdefault("sleeve_weights", {"dm": {}, "ts": {}, "fc": {}})
            if monthly_due or not sleeves["dm"]:
                sleeves["dm"] = target_dual_momentum(etf_df, include_btc=True)
            if weekly_due or not sleeves["ts"]:
                sleeves["ts"] = target_multi_asset_tsmom(etf_df)
            if weekly_due or not sleeves["fc"]:
                sleeves["fc"] = target_funding_carry_ls(perp_closes, funding_daily)
            etf_w: dict[str, float] = {}
            for sym, w in sleeves["dm"].items():
                etf_w[sym] = etf_w.get(sym, 0.0) + 0.40 * w
            for sym, w in sleeves["ts"].items():
                etf_w[sym] = etf_w.get(sym, 0.0) + 0.30 * w
            etf_w = {k: round(v, 8) for k, v in etf_w.items() if v > 1e-6}
            perp_w = {k: round(0.30 * v, 8) for k, v in sleeves["fc"].items() if abs(0.30 * v) > 1e-6}
            validate_weights(etf_w, perp_w)
            if monthly_due or weekly_due:
                total_fills += rebalance_book(book, etf_w, perp_w, etf_px, perp_px, eur_usd, now_iso)
                if monthly_due:
                    book["last_monthly_rebalance"] = today_str
                if weekly_due:
                    book["last_weekly_rebalance"] = today_str
        else:
            cur_etf_w = {p["symbol"]: p["target_weight"] for p in book["positions"].values() if p["market"] == "etf"}
            cur_perp_w = {p["symbol"]: p["target_weight"] for p in book["positions"].values() if p["market"] == "perp"}
            if monthly_due or weekly_due:
                etf_w, perp_w = compute_targets_for_book(
                    bid, etf_df, perp_closes, funding_daily, cur_etf_w, cur_perp_w, monthly_due, weekly_due
                )
                total_fills += rebalance_book(book, etf_w, perp_w, etf_px, perp_px, eur_usd, now_iso)
                if monthly_due:
                    book["last_monthly_rebalance"] = today_str
                if weekly_due:
                    book["last_weekly_rebalance"] = today_str

        eq = _book_mark_equity(book, etf_px, perp_px, eur_usd)
        book["vs_spy_pct"] = round(book["return_pct"] - (spy_eur_idx / START_CAPITAL_EUR - 1.0) * 100.0, 2)
        book["next_rebalance"] = _next_rebalance_label(book)

        hist_point = {
            "day": today_str,
            "equity_eur": eq,
            "spy_eur": spy_eur_idx,
            "btc_eur": btc_eur_idx,
        }
        hist = book["equity_history"]
        if hist and hist[-1]["day"] == today_str:
            hist[-1] = hist_point
        else:
            hist.append(hist_point)

    state["run_log"].insert(
        0,
        {
            "ts": now_iso,
            "etf_bar": last_etf_day,
            "eur_usd": round(eur_usd, 6),
            "fills": total_fills,
            "funding_eur": round(total_funding, 4),
        },
    )
    state["run_log"] = state["run_log"][:30]

    _save_state(state)
    return state
