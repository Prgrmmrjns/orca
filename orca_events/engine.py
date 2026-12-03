"""Paper-only live scan, trade execution, and mark-to-market engine for Orca Events."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from . import START_CAPITAL_EUR, require_paper
from .filter import check_price_and_liquidity, classify_raw_item
from .reasoner import evaluate_catalyst
from .sources import fetch_all_live_items, fetch_eur_usd, fetch_yahoo_ohlcv

ROOT = Path(__file__).resolve().parents[1]
STATE_PATHS = [
    ROOT / "state" / "v3" / "events_state.json",
    ROOT / "demo" / "state" / "v3" / "events_state.json",
]

MAX_OPEN_POSITIONS = 8
POSITION_SIZE_FRAC = 0.10
FEE_SIDE = 0.0010  # 10 bps/side (20 bps RT)
BORROW_APY = 0.03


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


def _empty_state(now_iso: str, today_str: str, spy_px: float, eur_usd: float) -> dict[str, Any]:
    return {
        "mode": "paper",
        "version": "v3-events",
        "book_id": "event_catalyst_hedged",
        "title": "Event Catalysts (SEC 8-K · FDA · Tariffs)",
        "started_at": now_iso,
        "start_date": today_str,
        "updated_at": now_iso,
        "eur_usd": round(eur_usd, 6),
        "spy_start_eur": round(spy_px / eur_usd, 6),
        "spy_equity_eur": START_CAPITAL_EUR,
        "starting_capital_eur": START_CAPITAL_EUR,
        "cash_eur": START_CAPITAL_EUR,
        "equity_eur": START_CAPITAL_EUR,
        "return_pct": 0.0,
        "vs_spy_pct": 0.0,
        "fees_paid_eur": 0.0,
        "realized_pnl_eur": 0.0,
        "n_open": 0,
        "n_closed": 0,
        "win_rate_pct": None,
        "funnel": {
            "total_scanned": 0,
            "dropped_stage1_filter": 0,
            "passed_stage1": 0,
            "skipped_price_or_liquidity": 0,
            "skipped_llm": 0,
            "traded_count": 0,
            "llm_day": today_str,
            "llm_calls_today": 0,
            "reasoner_mode": "deterministic (0 LLM cost; set GEMINI_API_KEY for Flash verifier)",
        },
        "source_status": {},
        "seen_ids": [],
        "positions": [],
        "closed_trades": [],
        "recent_events": [],
        "equity_history": [],
    }


def compute_position_pnl_eur(pos: dict[str, Any], px_map: dict[str, float], eur_usd: float) -> float:
    """Compute mark-to-market unrealized PnL (EUR) across all legs of an event position."""
    total_upnl = 0.0
    for leg in pos["legs"]:
        sym = leg["symbol"]
        mark = px_map.get(sym, float(leg["mark_px_usd"]))
        leg["mark_px_usd"] = round(mark, 6)
        qty = float(leg["qty"])  # signed: >0 long, <0 short
        upnl = qty * (mark - float(leg["entry_px_usd"])) / eur_usd
        leg["unrealized_pnl_eur"] = round(upnl, 4)
        total_upnl += upnl
    pos["unrealized_pnl_eur"] = round(total_upnl, 4)
    pos["pnl_pct_on_allocated"] = round((total_upnl / max(float(pos["allocated_eur"]), 1e-6)) * 100.0, 2)
    return total_upnl


def mark_and_exit_positions(
    state: dict[str, Any],
    px_map: dict[str, float],
    eur_usd: float,
    now_utc: datetime,
) -> int:
    """Mark open event positions and close any hitting hard stop or max hold_days."""
    still_open: list[dict[str, Any]] = []
    closed_now = 0

    for pos in state["positions"]:
        upnl = compute_position_pnl_eur(pos, px_map, eur_usd)
        alloc = float(pos["allocated_eur"])
        ret_on_alloc = upnl / max(alloc, 1e-6)

        opened_dt = datetime.fromisoformat(pos["opened_at"].replace("Z", "+00:00"))
        days_held = max(0.0, (now_utc - opened_dt).total_seconds() / 86400.0)
        stop_pct = float(pos["stop_pct"])
        hold_days = float(pos["hold_days"])

        exit_reason = None
        if ret_on_alloc <= -stop_pct:
            exit_reason = "stop_loss"
        elif days_held >= hold_days:
            exit_reason = "time_exit"

        if exit_reason is None:
            still_open.append(pos)
            continue

        # Close position: charge exit fee + pro-rated short borrow on short legs
        exit_fee_eur = 0.0
        borrow_eur = 0.0
        for leg in pos["legs"]:
            notional_eur = abs(float(leg["qty"])) * float(leg["mark_px_usd"]) / eur_usd
            exit_fee_eur += notional_eur * FEE_SIDE
            if leg["side"] == "short":
                borrow_eur += notional_eur * BORROW_APY * (max(days_held, 1.0) / 365.0)

        net_pnl_eur = upnl - exit_fee_eur - borrow_eur
        state["cash_eur"] = round(float(state["cash_eur"]) + net_pnl_eur, 4)
        state["fees_paid_eur"] = round(float(state["fees_paid_eur"]) + exit_fee_eur + borrow_eur, 4)
        state["realized_pnl_eur"] = round(float(state["realized_pnl_eur"]) + net_pnl_eur, 4)

        state["closed_trades"].insert(
            0,
            {
                "id": pos["id"],
                "catalyst": pos["catalyst"],
                "primary_ticker": pos["primary_ticker"],
                "opened_at": pos["opened_at"],
                "closed_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exit_reason": exit_reason,
                "allocated_eur": alloc,
                "net_pnl_eur": round(net_pnl_eur, 2),
                "net_ret_pct": round((net_pnl_eur / max(alloc, 1e-6)) * 100.0, 2),
                "thesis": pos["thesis"],
            },
        )
        state["closed_trades"] = state["closed_trades"][:100]
        closed_now += 1

    state["positions"] = still_open
    return closed_now


def _open_event_position(
    state: dict[str, Any],
    item: dict[str, Any],
    cand: dict[str, Any],
    verdict: dict[str, Any],
    px_map: dict[str, float],
    eur_usd: float,
    now_iso: str,
) -> bool:
    eq = float(state["equity_eur"])
    alloc_eur = round(eq * POSITION_SIZE_FRAC, 2)
    if alloc_eur < 10.0:
        return False

    legs: list[dict[str, Any]] = []
    entry_fee = 0.0
    for spec in cand["legs_spec"]:
        sym = spec["symbol"]
        px = px_map.get(sym)
        if px is None or px <= 0:
            return False
        leg_notional_eur = alloc_eur * float(spec["weight"])
        sgn = 1.0 if spec["side"] == "long" else -1.0
        qty = sgn * (leg_notional_eur * eur_usd / px)
        entry_fee += leg_notional_eur * FEE_SIDE
        legs.append(
            {
                "symbol": sym,
                "side": spec["side"],
                "weight": float(spec["weight"]),
                "qty": round(qty, 8),
                "entry_px_usd": round(px, 6),
                "mark_px_usd": round(px, 6),
                "unrealized_pnl_eur": 0.0,
            }
        )

    state["cash_eur"] = round(float(state["cash_eur"]) - entry_fee, 4)
    state["fees_paid_eur"] = round(float(state["fees_paid_eur"]) + entry_fee, 4)
    state["positions"].append(
        {
            "id": item["event_id"],
            "catalyst": cand["catalyst"],
            "primary_ticker": cand["primary_ticker"],
            "title": item["title"][:160],
            "source": item["source"],
            "opened_at": now_iso,
            "hold_days": cand["hold_days"],
            "stop_pct": cand["stop_pct"],
            "allocated_eur": alloc_eur,
            "unrealized_pnl_eur": 0.0,
            "pnl_pct_on_allocated": 0.0,
            "confidence": verdict["confidence"],
            "reasoner": verdict["reasoner"],
            "thesis": verdict["thesis"],
            "legs": legs,
        }
    )
    return True


def _recompute_book_totals(state: dict[str, Any], px_map: dict[str, float], eur_usd: float, today_str: str) -> None:
    upnl_sum = sum(compute_position_pnl_eur(p, px_map, eur_usd) for p in state["positions"])
    eq = float(state["cash_eur"]) + upnl_sum
    state["equity_eur"] = round(eq, 2)
    state["return_pct"] = round((eq / float(state["starting_capital_eur"]) - 1.0) * 100.0, 2)

    spy_px = px_map.get("SPY")
    if spy_px and spy_px > 0:
        spy_eq = round(START_CAPITAL_EUR * (spy_px / eur_usd) / float(state["spy_start_eur"]), 2)
        state["spy_equity_eur"] = spy_eq
    spy_ret_pct = (float(state["spy_equity_eur"]) / START_CAPITAL_EUR - 1.0) * 100.0
    state["vs_spy_pct"] = round(state["return_pct"] - spy_ret_pct, 2)

    state["n_open"] = len(state["positions"])
    closed = state["closed_trades"]
    state["n_closed"] = len(closed)
    state["win_rate_pct"] = round(sum(1 for t in closed if t["net_pnl_eur"] > 0) / len(closed) * 100.0, 1) if closed else None

    pt = {"day": today_str, "equity_eur": state["equity_eur"], "spy_eur": state["spy_equity_eur"]}
    hist = state["equity_history"]
    if hist and hist[-1]["day"] == today_str:
        hist[-1] = pt
    else:
        hist.append(pt)


def run_scan(force_init: bool = False) -> dict[str, Any]:
    """Scan live primary feeds, filter noise, verify catalysts, mark & update paper event book."""
    require_paper()
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_str = now_utc.strftime("%Y-%m-%d")

    eur_usd = fetch_eur_usd()
    df_cache: dict[str, Any] = {}
    for base in ("SPY", "GLD", "EWG", "EWW"):
        df_cache[base] = fetch_yahoo_ohlcv(base, rng="3mo")
    px_map: dict[str, float] = {
        k: float(v["close"].iloc[-1]) for k, v in df_cache.items() if v is not None and not v.empty
    }

    state = None if force_init else load_state()
    if state is None:
        state = _empty_state(now_iso, today_str, px_map["SPY"], eur_usd)

    state["updated_at"] = now_iso
    state["eur_usd"] = round(eur_usd, 6)

    # Reset daily LLM counter if UTC day rolled
    funnel = state["funnel"]
    if funnel.get("llm_day") != today_str:
        funnel["llm_day"] = today_str
        funnel["llm_calls_today"] = 0

    # Mark existing open positions first (fetching prices for open symbols)
    for pos in state["positions"]:
        for leg in pos["legs"]:
            sym = leg["symbol"]
            if sym not in df_cache:
                df_cache[sym] = fetch_yahoo_ohlcv(sym, rng="1mo")
                if df_cache[sym] is not None and not df_cache[sym].empty:
                    px_map[sym] = float(df_cache[sym]["close"].iloc[-1])

    mark_and_exit_positions(state, px_map, eur_usd, now_utc)
    _recompute_book_totals(state, px_map, eur_usd, today_str)

    raw_items, source_status = fetch_all_live_items()
    state["source_status"] = source_status
    seen_ids = set(state.get("seen_ids") or [])

    # Active cooldowns: (catalyst, ticker) currently open or closed within 14 days
    cooldown_keys = {(p["catalyst"], p["primary_ticker"]) for p in state["positions"]}
    for ct in state["closed_trades"]:
        c_dt = datetime.fromisoformat(ct["closed_at"].replace("Z", "+00:00"))
        if (now_utc - c_dt).total_seconds() <= 14 * 86400:
            cooldown_keys.add((ct["catalyst"], ct["primary_ticker"]))

    for item in raw_items:
        eid = item["event_id"]
        if eid in seen_ids:
            continue
        seen_ids.add(eid)
        funnel["total_scanned"] += 1

        cand = classify_raw_item(item)
        if not cand["keep"]:
            funnel["dropped_stage1_filter"] += 1
            # Log notable high-impact 8-K or tariff headlines skipped as non-actionable for transparency
            if item["source"] != "sec_8k" or any(i in {"4.02", "5.02", "1.05", "4.01"} for i in item.get("sec_items", [])):
                state["recent_events"].insert(
                    0,
                    {
                        "ts": now_iso,
                        "source": item["source"],
                        "ticker": item.get("ticker") or "—",
                        "catalyst": cand["skip_reason"],
                        "title": item["title"][:130],
                        "verdict": f"DROPPED ({cand['skip_reason']})",
                    },
                )
            continue

        funnel["passed_stage1"] += 1
        tk = str(cand["primary_ticker"])
        if tk != "TARIFF_PAIR" and tk not in df_cache:
            df_cache[tk] = fetch_yahoo_ohlcv(tk, rng="3mo")
            if df_cache[tk] is not None and not df_cache[tk].empty:
                px_map[tk] = float(df_cache[tk]["close"].iloc[-1])

        ok_liq, liq_reason, stats = check_price_and_liquidity(tk, cand["catalyst"], df_cache.get(tk))
        if not ok_liq:
            funnel["skipped_price_or_liquidity"] += 1
            state["recent_events"].insert(
                0,
                {
                    "ts": now_iso,
                    "source": item["source"],
                    "ticker": tk,
                    "catalyst": cand["catalyst"],
                    "title": item["title"][:130],
                    "verdict": f"SKIPPED ({liq_reason})",
                },
            )
            continue

        if (cand["catalyst"], tk) in cooldown_keys or len(state["positions"]) >= MAX_OPEN_POSITIONS:
            why = "cooldown_14d" if (cand["catalyst"], tk) in cooldown_keys else "max_open_positions"
            state["recent_events"].insert(
                0,
                {
                    "ts": now_iso,
                    "source": item["source"],
                    "ticker": tk,
                    "catalyst": cand["catalyst"],
                    "title": item["title"][:130],
                    "verdict": f"SKIPPED ({why})",
                },
            )
            continue

        verdict = evaluate_catalyst(item, cand, stats, int(funnel["llm_calls_today"]))
        if verdict["llm_used"]:
            funnel["llm_calls_today"] += 1
            funnel["reasoner_mode"] = f"gemini-2.5-flash ({funnel['llm_calls_today']}/15 today)"

        if verdict["decision"] != "trade":
            funnel["skipped_llm"] += 1
            state["recent_events"].insert(
                0,
                {
                    "ts": now_iso,
                    "source": item["source"],
                    "ticker": tk,
                    "catalyst": cand["catalyst"],
                    "title": item["title"][:130],
                    "verdict": f"SKIPPED ({verdict['reasoner']}: {verdict['thesis'][:80]})",
                },
            )
            continue

        if _open_event_position(state, item, cand, verdict, px_map, eur_usd, now_iso):
            funnel["traded_count"] += 1
            cooldown_keys.add((cand["catalyst"], tk))
            state["recent_events"].insert(
                0,
                {
                    "ts": now_iso,
                    "source": item["source"],
                    "ticker": tk,
                    "catalyst": cand["catalyst"],
                    "title": item["title"][:130],
                    "verdict": f"TRADED ({verdict['reasoner']}, conf={verdict['confidence']:.2f})",
                },
            )

    state["seen_ids"] = list(seen_ids)[-1000:]
    state["recent_events"] = state["recent_events"][:60]
    _recompute_book_totals(state, px_map, eur_usd, today_str)
    _save_state(state)
    return state
