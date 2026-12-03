"""CLI entrypoint for Orca v3 (`python -m orca_v3 {backtest|init|tick}`)."""
from __future__ import annotations

import argparse
import sys

from . import BOOK_IDS, require_paper
from .backtest import run_backtest
from .engine import run_tick


def main(argv: list[str] | None = None) -> int:
    require_paper()
    parser = argparse.ArgumentParser(prog="orca_v3", description="Orca v3 paper engine (no LLM)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backtest", help="Run 2020-2026 & 2024-2026 backtests and write summary JSON/MD")
    sub.add_parser("init", help="Initialize fresh €1,000 paper books from live market data")
    tick_p = sub.add_parser("tick", help="Mark to market, accrue funding, and rebalance due books")
    tick_p.add_argument("--force-rebalance", action="store_true", help="Force rebalance all 5 books")

    args = parser.parse_args(argv)
    if args.cmd == "backtest":
        s = run_backtest(write_outputs=True)
        for bid in BOOK_IDS + ["SPY", "BTC"]:
            f, h = s["full"][bid], s["holdout"][bid]
            print(
                f"{bid:20s} FULL: {f['cagr_pct']:+5.1f}% Sh={f['sharpe']:+.2f} DD={f['max_dd_pct']:5.1f}% | "
                f"HOLD: {h['cagr_pct']:+5.1f}% Sh={h['sharpe']:+.2f} DD={h['max_dd_pct']:5.1f}%",
                flush=True,
            )
        return 0

    state = run_tick(force_init=(args.cmd == "init"), force_rebalance=getattr(args, "force_rebalance", False))
    print(f"Orca v3 {args.cmd} @ {state['updated_at']} | EUR/USD={state['eur_usd']} | SPY={state['spy_equity_eur']} | BTC={state['btc_equity_eur']}")
    for bid in BOOK_IDS:
        b = state["books"][bid]
        print(
            f"  {bid:20s} eq={b['equity_eur']:7.2f}€ ({b['return_pct']:+5.2f}%) "
            f"pos={len(b['positions'])} fees={b['fees_paid_eur']:.2f}€ fund={b['funding_total_eur']:+.2f}€"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
