"""2023-2024 Train -> 2025-2026 Strict Out-of-Sample Adaptive Agent Backtest."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from . import START_CAPITAL_EUR, TOOL_IDS
from .brain import compute_adaptive_allocation
from .data import SAFE, fetch_etf_universe, load_historical_crypto, load_historical_events_returns
from .tools import TOOL_META, build_historical_tool_returns

ROOT = Path(__file__).resolve().parents[1]


def _metrics(r: pd.Series) -> dict[str, float]:
    r = r.dropna()
    if len(r) < 10:
        return {"cagr_pct": 0.0, "sharpe": 0.0, "vol_pct": 0.0, "max_dd_pct": 0.0, "calmar": 0.0}
    eq = (1.0 + r).cumprod()
    cagr = float(eq.iloc[-1] ** (252.0 / len(r)) - 1.0)
    vol = float(r.std() * math.sqrt(252.0))
    sharpe = float((r.mean() * 252.0) / (vol + 1e-12))
    dd = float((eq / eq.cummax() - 1.0).min())
    calmar = float(cagr / abs(dd)) if dd < -1e-9 else 0.0
    return {
        "cagr_pct": round(cagr * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "vol_pct": round(vol * 100.0, 2),
        "max_dd_pct": round(dd * 100.0, 2),
        "calmar": round(calmar, 2),
    }


def _sim_agent(
    tools_df: pd.DataFrame,
    shy_r: pd.Series,
    w_ends: set[pd.Timestamp],
    target_vol: float,
    eta: float,
    hl: int,
    max_gross: float,
) -> tuple[pd.Series, pd.DataFrame]:
    cols = list(tools_df.columns)
    W = pd.DataFrame(0.0, index=tools_df.index, columns=cols)
    w = pd.Series(0.0, index=cols)
    eq, peak = 1.0, 1.0
    r_out = pd.Series(0.0, index=tools_df.index)

    for i, d in enumerate(tools_df.index):
        if i > 0:
            rd = float((w * tools_df.iloc[i]).sum()) + max(0.0, 1.0 - float(w.sum())) * float(shy_r.iloc[i])
            r_out.iloc[i] = rd
            eq *= 1.0 + rd
            peak = max(peak, eq)
        if d >= pd.Timestamp("2025-01-01") and (d in w_ends or float(w.sum()) == 0.0):
            alloc = compute_adaptive_allocation(
                tools_df.iloc[: i + 1],
                current_dd=(eq / peak - 1.0),
                target_vol=target_vol,
                eta=eta,
                hl=hl,
                max_gross=max_gross,
            )
            w = pd.Series(alloc["scaled_weights"])
        W.iloc[i] = w
    tc = W.shift(1).fillna(0.0).diff().abs().sum(axis=1) * 0.0005
    return r_out - tc, W


def run_backtest(write_outputs: bool = True) -> dict[str, Any]:
    """Run 2023-2024 Train -> 2025-2026 Strict OOS online adaptive agent backtest."""
    etf_df, _ = fetch_etf_universe(rng="5y")
    perp_c, fund_d = load_historical_crypto()
    events_r = load_historical_events_returns(etf_df.index)

    tools = build_historical_tool_returns(etf_df, perp_c, fund_d, events_r).loc["2023-01-01":"2026-11-25"]
    R = etf_df.pct_change(fill_method=None).fillna(0.0)
    shy_r = R[SAFE].reindex(tools.index).fillna(0.0)
    w_ends = set(
        tools.groupby([tools.index.isocalendar().year, tools.index.isocalendar().week]).apply(lambda g: g.index[-1])
    )

    r_ag15, W15 = _sim_agent(tools, shy_r, w_ends, target_vol=0.15, eta=0.70, hl=60, max_gross=1.80)
    r_ag12, _ = _sim_agent(tools, shy_r, w_ends, target_vol=0.12, eta=0.60, hl=60, max_gross=1.50)
    r_static = tools.mean(axis=1)

    train_sl = slice("2023-01-01", "2024-12-31")
    oos_sl = slice("2025-01-01", "2026-11-25")

    series_map: dict[str, pd.Series] = {
        "adaptive_agent_15v": r_ag15,
        "adaptive_agent_12v": r_ag12,
        "static_equal_weight": r_static,
        **{tid: tools[tid] for tid in TOOL_IDS},
        "SPY": R["SPY"].reindex(tools.index).fillna(0.0),
        "BTC": R["BTC-USD"].reindex(tools.index).fillna(0.0),
    }

    train_metrics = {k: _metrics(v.loc[train_sl]) for k, v in series_map.items()}
    oos_metrics = {k: _metrics(v.loc[oos_sl]) for k, v in series_map.items()}

    # Weekly OOS curves (EUR 1,000 normalized from 2025-01-01)
    oos_curves_df = pd.DataFrame(
        {
            k: START_CAPITAL_EUR * (1.0 + series_map[k].loc[oos_sl]).cumprod()
            for k in ["adaptive_agent_15v", "adaptive_agent_12v", "static_equal_weight", "SPY", "BTC"]
        }
    )
    weekly_eq = oos_curves_df.resample("W-FRI").last().dropna(how="all")
    curves_oos = [
        {"day": idx.strftime("%Y-%m-%d"), **{c: round(float(row[c]), 2) for c in weekly_eq.columns}}
        for idx, row in weekly_eq.iterrows()
    ]

    # Weekly normalized tool allocation trajectory (2025-01-01..2026-11-25)
    w_oos = W15.loc[oos_sl]
    w_weekly = w_oos.resample("W-FRI").last().dropna(how="all")
    weight_history = []
    for idx, row in w_weekly.iterrows():
        tot = float(row.sum())
        if tot <= 0:
            continue
        weight_history.append(
            {
                "day": idx.strftime("%Y-%m-%d"),
                "scale": round(tot, 2),
                **{tid: round(float(row[tid] / tot * 100.0), 1) for tid in TOOL_IDS},
            }
        )

    summary = {
        "version": "v3-agent",
        "train_window": "2023-01-01 -> 2024-12-31",
        "oos_window": "2025-01-01 -> 2026-11-25",
        "tool_meta": TOOL_META,
        "train": train_metrics,
        "oos": oos_metrics,
        "curves_oos": curves_oos,
        "weight_history": weight_history,
    }

    if write_outputs:
        for out_dir in (ROOT / "state" / "v3", ROOT / "demo" / "state" / "v3"):
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "agent_backtest.json").write_text(json.dumps(summary, indent=2))
        tools.to_csv(ROOT / "state" / "v3" / "tool_returns_hist.csv.gz", compression="gzip")
        _write_report(summary, ROOT / "research" / "adaptive_agent_report.md")
    return summary


def _write_report(s: dict[str, Any], path: Path) -> None:
    lines = [
        "# Orca Adaptive Learning Agent — Backtest Report",
        "",
        f"- **Initial Train Window:** `{s['train_window']}`",
        f"- **Strict OOS Online Adaptation Window:** `{s['oos_window']}`",
        "- **Rule:** Causal weekly updates using 70/30 blend of 60d-halflife EWMA Sharpe + expanding Sharpe, covariance-aware 15% portfolio vol targeting, and drawdown governor.",
        "",
        "## Strict OOS Performance (2025–2026)",
        "",
        "| Strategy / Benchmark | Train 23–24 Sharpe | OOS 25–26 CAGR | OOS Sharpe | OOS MaxDD | OOS Calmar |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = ["adaptive_agent_15v", "adaptive_agent_12v", "static_equal_weight", "SPY", "BTC"] + TOOL_IDS
    for k in order:
        tr, oo = s["train"][k], s["oos"][k]
        lines.append(
            f"| `{k}` | {tr['sharpe']:+.2f} | {oo['cagr_pct']:+.1f}% | {oo['sharpe']:+.2f} | {oo['max_dd_pct']:.1f}% | {oo['calmar']:.2f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
