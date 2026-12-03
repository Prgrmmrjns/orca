"""CLI entrypoint for Orca Events (`python -m orca_events {backtest|init|scan}`)."""
from __future__ import annotations

import argparse
import sys

from . import require_paper
from .backtest import run_backtest
from .engine import run_scan


def main(argv: list[str] | None = None) -> int:
    require_paper()
    parser = argparse.ArgumentParser(prog="orca_events", description="Orca Events paper catalyst engine")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backtest", help="Run 2022-2026 SEC 8-K + 2025 Tariff backtest")
    sub.add_parser("init", help="Initialize fresh €1,000 event paper book and run first scan")
    sub.add_parser("scan", help="Scan live primary feeds, mark open positions, and trade qualified catalysts")

    args = parser.parse_args(argv)
    if args.cmd == "backtest":
        s = run_backtest(write_outputs=True)
        for r in s["rules"]:
            a, i, o = r["all"], r["is_22_23"], r["oos_24_26"]
            print(
                f"{r['id']:22s} ALL: n={a['n']:3d} avg={a['avg_pct']:+5.2f}% win={a['win_pct']:4.1f}% | "
                f"IS: {i['avg_pct']:+5.2f}% | OOS: n={o['n']:3d} avg={o['avg_pct']:+5.2f}%",
                flush=True,
            )
        c = s["combined"]["all"]
        o = s["combined"]["oos_24_26"]
        print(
            f"COMBINED: ALL n={c['n']} cum={c['cum_ret_pct']:+.1f}% DD={c['max_dd_pct']:.1f}% | "
            f"OOS n={o['n']} cum={o['cum_ret_pct']:+.1f}% DD={o['max_dd_pct']:.1f}%"
        )
        return 0

    state = run_scan(force_init=(args.cmd == "init"))
    f = state["funnel"]
    print(
        f"Orca Events {args.cmd} @ {state['updated_at']} | eq={state['equity_eur']:.2f}€ ({state['return_pct']:+.2f}%) | "
        f"open={state['n_open']} closed={state['n_closed']} | scanned={f['total_scanned']} dropped={f['dropped_stage1_filter']} "
        f"passed={f['passed_stage1']} traded={f['traded_count']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
