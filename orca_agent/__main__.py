"""CLI entrypoint for Orca Adaptive Learning Agent (`python -m orca_agent {backtest|init|tick}`)."""
from __future__ import annotations

import argparse
import sys

from . import TOOL_IDS, require_paper
from .backtest import run_backtest
from .engine import run_tick


def main(argv: list[str] | None = None) -> int:
    require_paper()
    parser = argparse.ArgumentParser(prog="orca_agent", description="Orca Adaptive Learning Agent (paper-only)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backtest", help="Run 2023-2024 train -> 2025-2026 OOS online adaptation backtest")
    sub.add_parser("init", help="Initialize fresh €1,000 adaptive agent book from live market data")
    tick_p = sub.add_parser("tick", help="Mark to market, accrue funding, and rebalance weekly")
    tick_p.add_argument("--force-rebalance", action="store_true", help="Force weekly rebalance now")

    args = parser.parse_args(argv)
    if args.cmd == "backtest":
        s = run_backtest(write_outputs=True)
        for k in ["adaptive_agent_15v", "adaptive_agent_12v", "static_equal_weight", "SPY", "BTC"] + TOOL_IDS:
            tr, oo = s["train"][k], s["oos"][k]
            print(
                f"{k:22s} | TR23-24 Sh={tr['sharpe']:+.2f} | "
                f"OOS25-26 CAGR={oo['cagr_pct']:+5.1f}% Sh={oo['sharpe']:+.2f} DD={oo['max_dd_pct']:5.1f}% Cal={oo['calmar']:.2f}"
            )
        return 0

    state = run_tick(force_init=(args.cmd == "init"), force_rebalance=getattr(args, "force_rebalance", False))
    print(
        f"Orca Agent {args.cmd} @ {state['updated_at']} | regime={state['regime']['regime']} | "
        f"scale={state['gross_scale']:.2f}x | eq={state['equity_eur']:.2f}€ ({state['return_pct']:+.2f}%) | pos={len(state['positions'])}"
    )
    print("  Tool weights (%):", {k: round(v * 100, 1) for k, v in state["tool_weights"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
