"""Reproducible 2020-2026 & 2024-2026 holdout backtest for Orca v3."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import ETF_BTC, ETF_RISK, ETF_SAFE, KRAKEN_PERPS, MAJORS, fetch_yahoo_series
from .strategies import (
    BOOK_META,
    target_dual_momentum,
    target_funding_carry_ls,
    target_multi_asset_tsmom,
)

ROOT = Path(__file__).resolve().parents[1]
KDATA = ROOT / "research" / "kagent_data"
CRYPTOS = list(KRAKEN_PERPS.keys())


def _metrics(r: pd.Series, ann_days: float = 252.0) -> dict[str, float]:
    r = r.dropna()
    if len(r) < 10:
        return {"cagr_pct": 0.0, "sharpe": 0.0, "vol_pct": 0.0, "max_dd_pct": 0.0, "calmar": 0.0}
    eq = (1.0 + r).cumprod()
    cagr = float(eq.iloc[-1] ** (ann_days / len(r)) - 1.0)
    vol = float(r.std() * math.sqrt(ann_days))
    sharpe = float((r.mean() * ann_days) / (vol + 1e-12))
    dd = float((eq / eq.cummax() - 1.0).min())
    calmar = float(cagr / abs(dd)) if dd < -1e-9 else 0.0
    return {
        "cagr_pct": round(cagr * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "vol_pct": round(vol * 100.0, 2),
        "max_dd_pct": round(dd * 100.0, 2),
        "calmar": round(calmar, 2),
    }


def run_backtest(write_outputs: bool = True) -> dict[str, Any]:
    """Run full 2020-2026 and holdout 2024-2026 backtests for all 5 books."""
    etf_tickers = ETF_BTC + [ETF_SAFE]
    etf_series = {t: fetch_yahoo_series(t, rng="10y") for t in etf_tickers}
    etf_df = pd.DataFrame(etf_series).sort_index().reindex(etf_series["SPY"].index).ffill()
    etf_ret = etf_df.pct_change().fillna(0.0)

    c_all = pd.read_csv(KDATA / "close.csv.gz", index_col=0, parse_dates=True)
    perp_c = c_all[CRYPTOS].loc["2020-01-01":]
    perp_r = perp_c.pct_change().fillna(0.0)

    bf = pd.read_csv(KDATA / "binance_funding_daily.csv.gz", index_col=0, parse_dates=True)
    kf = pd.read_csv(KDATA / "kraken_funding_hourly.csv.gz", index_col=0, parse_dates=True)
    if kf.index.tz is not None:
        kf.index = kf.index.tz_localize(None)
    fund = bf.reindex(perp_c.index).reindex(columns=CRYPTOS)
    fund.update(kf.resample("1D").sum().reindex(perp_c.index).reindex(columns=CRYPTOS))
    fund = fund.fillna(0.0)

    # Monthly dates (last US trading day of each month) & weekly dates (last trading day of ISO week)
    m_ends = set(etf_df.groupby([etf_df.index.year, etf_df.index.month]).apply(lambda g: g.index[-1]))
    w_ends = set(
        etf_df.groupby([etf_df.index.isocalendar().year, etf_df.index.isocalendar().week]).apply(lambda g: g.index[-1])
    )

    def sim_etf(include_btc: bool, mode: str) -> pd.Series:
        cols = list(ETF_BTC if include_btc else ETF_RISK) + [ETF_SAFE]
        W = pd.DataFrame(0.0, index=etf_df.index, columns=cols)
        cur = pd.Series(0.0, index=cols)
        cur[ETF_SAFE] = 1.0
        min_i = 260 if mode == "dualmom" else 210
        rebals = m_ends if mode == "dualmom" else w_ends
        for i, d in enumerate(etf_df.index):
            if i >= min_i and (i == min_i or d in rebals):
                sub = etf_df.iloc[: i + 1]
                w = (
                    target_dual_momentum(sub, include_btc=include_btc)
                    if mode == "dualmom"
                    else target_multi_asset_tsmom(sub)
                )
                cur = pd.Series({c: w.get(c, 0.0) for c in cols})
            W.iloc[i] = cur
        H = W.shift(1).fillna(0.0)
        tc = H.diff().abs().sum(axis=1) * 0.0005  # 5 bps/side = 10 bps RT
        return (H * etf_ret[cols]).sum(axis=1) - tc

    r_dm_btc = sim_etf(include_btc=True, mode="dualmom")
    r_dm_etf = sim_etf(include_btc=False, mode="dualmom")
    r_tsmom = sim_etf(include_btc=True, mode="tsmom")

    # Funding carry L/S on daily crypto calendar (weekly every 7d, t+1 execution lag, conservative taker costs)
    W_fc = pd.DataFrame(0.0, index=perp_c.index, columns=CRYPTOS)
    cur_fc = pd.Series(0.0, index=CRYPTOS)
    for i in range(65, len(perp_c)):
        if i % 7 == 0:
            w = target_funding_carry_ls(perp_c.iloc[: i + 1], fund.iloc[: i + 1], lookback=21, k=4)
            if w:
                cur_fc = pd.Series({c: w.get(c, 0.0) for c in CRYPTOS})
        W_fc.iloc[i] = cur_fc
    H_fc = W_fc.shift(1).fillna(0.0)
    cost_vec = pd.Series({c: 0.0005 + (0.0005 if c in MAJORS else 0.0015) for c in CRYPTOS})
    r_fc_daily = (H_fc * perp_r).sum(axis=1) - (H_fc.diff().abs() * cost_vec).sum(axis=1) - (H_fc * fund).sum(axis=1)

    # Align daily crypto returns onto US trading calendar via equity curve compounding
    eq_fc = (1.0 + r_fc_daily).cumprod()
    r_fc = eq_fc.reindex(etf_df.index).ffill().pct_change().fillna(0.0)
    r_combo = 0.40 * r_dm_btc + 0.30 * r_tsmom + 0.30 * r_fc

    series_map = {
        "all_weather_combo": r_combo,
        "dual_momentum_btc": r_dm_btc,
        "dual_momentum_etf": r_dm_etf,
        "multi_asset_tsmom": r_tsmom,
        "funding_carry_ls": r_fc,
        "SPY": etf_ret["SPY"],
        "BTC": etf_ret["BTC-USD"],
    }

    full_slice = slice("2020-04-01", "2026-11-25")
    hold_slice = slice("2024-01-01", "2026-11-25")

    full_metrics = {k: _metrics(v.loc[full_slice]) for k, v in series_map.items()}
    holdout_metrics = {k: _metrics(v.loc[hold_slice]) for k, v in series_map.items()}

    yearly: dict[str, dict[str, float]] = {}
    for yr in range(2020, 2027):
        sl = slice(f"{yr}-01-01", f"{yr}-12-31")
        row: dict[str, float] = {}
        for k, v in series_map.items():
            sub = v.loc[sl]
            if len(sub) > 10:
                row[k] = round(float(((1.0 + sub).prod() - 1.0) * 100.0), 1)
        yearly[str(yr)] = row

    corr_df = pd.DataFrame({k: v.loc[full_slice] for k, v in series_map.items()}).corr().round(2)
    correlations = {k: {c: float(corr_df.loc[k, c]) for c in corr_df.columns} for k in corr_df.index}

    # Weekly normalized EUR 1,000 curves for dashboard chart
    curves_df = pd.DataFrame({k: 1000.0 * (1.0 + v.loc[full_slice]).cumprod() for k, v in series_map.items()})
    weekly_curves = curves_df.resample("W-FRI").last().dropna(how="all")
    curves_payload = [
        {"day": idx.strftime("%Y-%m-%d"), **{k: round(float(row[k]), 2) for k in series_map if pd.notna(row[k])}}
        for idx, row in weekly_curves.iterrows()
    ]

    rejected = [
        {
            "name": "LowRisk / Anti-Lottery L/S (standalone)",
            "result": "-32.1%/yr, -81.2% MaxDD in 2020-2023 (despite +4.1%/yr in 2024-2026)",
            "why": "Failed in-sample regime check; shorting high-beta alts in bull runs crushed equity.",
        },
        {
            "name": "Liquid Stock Shock-Down Short (miss_short proxy)",
            "result": "-8.2% to -34.0%/yr across 2019-2026 on 60 liquid US large caps",
            "why": "Nov 2026 17-trade win was small-sample/microcap noise; negative EV after 20 bps + borrow.",
        },
        {
            "name": "Binance Delisting Event Trades",
            "result": "Only 2 matches in 250 announcements across 20 liquid Kraken perps",
            "why": "Sample size far too small for an automated strategy book.",
        },
        {
            "name": "Antonacci GEM (SPY / VGK / EEM / SHY)",
            "result": "+0.5%/yr, Sharpe 0.12, -39.5% MaxDD in 2018-2023",
            "why": "Single-winner switching whipsawed badly in 2018-2023; strictly dominated by Top-3 Multi-Asset DualMom.",
        },
        {
            "name": "LLM Headline Trading (Claude Haiku / Opus)",
            "result": "-0.5%/trade in Prompt Lab (n=59, holdout t=-1.7) + API fees",
            "why": "Public RSS/Telegram latency (30s-2.5m) cannot beat 20 bps perp round-trip costs.",
        },
    ]

    summary = {
        "version": "v3",
        "full_window": "2020-04-01 -> 2026-11-25",
        "holdout_window": "2024-01-01 -> 2026-11-25",
        "books_meta": BOOK_META,
        "full": full_metrics,
        "holdout": holdout_metrics,
        "yearly_pct": yearly,
        "correlations": correlations,
        "rejected": rejected,
        "curves_weekly": curves_payload,
    }

    if write_outputs:
        for out_dir in (ROOT / "state" / "v3", ROOT / "demo" / "state" / "v3"):
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=2))
        _write_markdown_report(summary, ROOT / "research" / "v3_backtest_report.md")
    return summary


def _write_markdown_report(s: dict[str, Any], path: Path) -> None:
    lines = [
        "# Orca v3 — Out-of-Sample Backtest Report",
        "",
        f"- **Full window:** `{s['full_window']}` · **Holdout window:** `{s['holdout_window']}`",
        "- **Execution:** strictly `t+1` close lag; ETFs `10 bps` RT; Kraken perps `5 bps` taker + `5–15 bps` slip/side + real hourly funding.",
        "- **LLM usage:** None (`$0`).",
        "",
        "## Deployed Books Performance",
        "",
        "| Book / Benchmark | Full CAGR | Full Sharpe | Full MaxDD | Holdout CAGR | Holdout Sharpe | Holdout MaxDD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ["all_weather_combo", "dual_momentum_btc", "dual_momentum_etf", "multi_asset_tsmom", "funding_carry_ls", "SPY", "BTC"]:
        f, h = s["full"][k], s["holdout"][k]
        lines.append(
            f"| `{k}` | {f['cagr_pct']:+.1f}% | {f['sharpe']:+.2f} | {f['max_dd_pct']:.1f}% "
            f"| {h['cagr_pct']:+.1f}% | {h['sharpe']:+.2f} | {h['max_dd_pct']:.1f}% |"
        )
    lines += [
        "",
        "## Rejected Strategies",
        "",
        "| Candidate | Observed OOS Result | Reason Rejected |",
        "| --- | --- | --- |",
    ]
    for r in s["rejected"]:
        lines.append(f"| {r['name']} | {r['result']} | {r['why']} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
