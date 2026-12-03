"""Reproducible 2022-2026 historical backtest for SEC 8-K catalysts and 2025 Tariff 2nd-order baskets."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from . import START_CAPITAL_EUR
from .sources import SEC_HEADERS, fetch_yahoo_ohlcv, load_cik_and_name_maps

ROOT = Path(__file__).resolve().parents[1]

TARIFF_ESCALATIONS = [
    ("2025-02-03", "25% CA/MX + 10% CN signed (Sat Feb 1)"),
    ("2025-02-11", "25% Steel/Aluminum (Feb 10)"),
    ("2025-03-04", "CA/MX/CN tariffs take effect"),
    ("2025-03-27", "25% Auto tariffs (Mar 26 AMC)"),
    ("2025-04-03", "Liberation Day reciprocal (Apr 2 AMC)"),
    ("2025-07-08", "Tariff letters JP/KR (Jul 7)"),
    ("2025-10-13", "100% China rare-earth threat (Oct 10)"),
]

SEC_RULES = [
    ("sec_402_restatement", "4.02 Accounting Restatement (Short vs SPY)", '"Item 4.02" "non-reliance"', 5),
    ("sec_502_ceo_exit", "5.02 CEO Resignation (Short vs SPY)", '"Item 5.02" "Chief Executive Officer" "resigned"', 20),
    ("sec_502_cfo_exit", "5.02 CFO Resignation (Short vs SPY)", '"Item 5.02" "Chief Financial Officer" "resigned"', 20),
    ("fda_approval_fade", "FDA Approval Fade (Short vs SPY)", '"FDA" "approved" "Item 8.01"', 20),
]


def _fetch_efts_8k(
    query: str,
    cik_to_ticker: dict[str, str],
    start: str = "2022-01-01",
    end: str = "2026-11-25",
    max_hits: int = 250,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for offset in range(0, max_hits, 50):
        resp = requests.get(
            "https://efts.sec.gov/LATEST/search-index",
            params={
                "forms": "8-K",
                "q": query,
                "dateRange": "custom",
                "startdt": start,
                "enddt": end,
                "from": offset,
                "size": 50,
            },
            headers=SEC_HEADERS,
            timeout=15,
        )
        if not resp.ok:
            break
        hits = resp.json().get("hits", {}).get("hits", [])
        if not hits:
            break
        for h in hits:
            src = h.get("_source", {})
            fdate = src.get("file_date")
            ciks = src.get("ciks") or []
            if not fdate or not ciks:
                continue
            ticker = cik_to_ticker.get(str(ciks[0]).zfill(10))
            if not ticker:
                continue
            key = (ticker, fdate[:7])
            if key in seen:
                continue
            seen.add(key)
            rows.append({"ticker": ticker, "file_date": fdate})
        if len(hits) < 50:
            break
        time.sleep(0.12)
    return rows


def _stat_block(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "avg_pct": 0.0, "win_pct": 0.0, "t_stat": 0.0}
    x = df["net_r"]
    t_val = float(x.mean() / (x.std() / np.sqrt(len(x)) + 1e-12)) if len(x) > 1 else 0.0
    return {
        "n": int(len(x)),
        "avg_pct": round(float(x.mean() * 100.0), 2),
        "win_pct": round(float((x > 0).mean() * 100.0), 1),
        "t_stat": round(t_val, 2),
    }


def run_backtest(write_outputs: bool = True) -> dict[str, Any]:
    """Run 2022-2026 SEC 8-K + 2025 Tariff 2nd-order backtest and save outputs."""
    cik_to_ticker, _ = load_cik_and_name_maps()

    events_by_rule: dict[str, list[dict[str, str]]] = {}
    all_tickers: set[str] = {"SPY", "GLD", "EWG", "EWW"}
    for rule_id, _, query, _ in SEC_RULES:
        evs = _fetch_efts_8k(query, cik_to_ticker, max_hits=250)
        events_by_rule[rule_id] = evs
        all_tickers.update(e["ticker"] for e in evs)

    px: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(fetch_yahoo_ohlcv, t, "5y"): t for t in all_tickers}
        for fut, t in futs.items():
            df = fut.result()
            if df is not None and len(df) > 60:
                px[t] = df

    spy = px["SPY"]
    spy_idx = spy.index

    all_trades: list[dict[str, Any]] = []
    rule_tables: list[dict[str, Any]] = []

    for rule_id, label, _, hold in SEC_RULES:
        r_trades: list[dict[str, Any]] = []
        for e in events_by_rule[rule_id]:
            df = px.get(e["ticker"])
            if df is None:
                continue
            idx = df.index.searchsorted(pd.Timestamp(e["file_date"]))
            ent = idx + 1  # t+1 OPEN after filing date -> zero look-ahead
            if idx < 22 or ent + hold >= len(df):
                continue
            p_prev = float(df["close"].iloc[idx - 1])
            p_ent = float(df["open"].iloc[ent])
            adv = float((df["close"].iloc[idx - 20 : idx] * df["volume"].iloc[idx - 20 : idx]).mean())
            if p_ent < 5.0 or adv < 5_000_000.0:
                continue
            gap = p_ent / p_prev - 1.0
            if rule_id != "fda_approval_fade" and gap < -0.15:
                continue

            s_ent = spy_idx.searchsorted(df.index[ent])
            if s_ent + hold >= len(spy_idx):
                continue
            s_ent_px = float(spy["open"].iloc[s_ent])

            ex_day = ent + hold
            stopped = False
            for k in range(1, hold + 1):
                cur_r = -(float(df["close"].iloc[ent + k]) / p_ent - 1.0)
                if cur_r <= -0.10:
                    ex_day = ent + k
                    stopped = True
                    break

            p_ex = float(df["close"].iloc[ex_day])
            s_ex = spy_idx.searchsorted(df.index[ex_day])
            s_ex_px = float(spy["close"].iloc[min(s_ex, len(spy) - 1)])

            short_r = -(p_ex / p_ent - 1.0)
            spy_r = s_ex_px / s_ent_px - 1.0
            cost = 0.0020 + 0.0010 + (0.03 * (ex_day - ent) / 252.0)
            net_r = short_r + spy_r - cost  # Short stock + Long SPY hedge
            t_rec = {
                "rule": rule_id,
                "ticker": e["ticker"],
                "entry_date": df.index[ent],
                "exit_date": df.index[ex_day],
                "net_r": net_r,
                "stopped": stopped,
                "year": int(df.index[ent].year),
            }
            r_trades.append(t_rec)
            all_trades.append(t_rec)

        tdf = pd.DataFrame(r_trades)
        is_df = tdf[tdf["year"] <= 2023] if not tdf.empty else tdf
        oos_df = tdf[tdf["year"] >= 2024] if not tdf.empty else tdf
        rule_tables.append(
            {
                "id": rule_id,
                "label": label,
                "hold_days": hold,
                "all": _stat_block(tdf),
                "is_22_23": _stat_block(is_df),
                "oos_24_26": _stat_block(oos_df),
            }
        )

    # 2025 Tariff Escalation 2nd-Order Basket: Long GLD (50%) + Short EWG (25%) + Short EWW (25%), 5d hold
    tariff_rows: list[dict[str, Any]] = []
    for dt_str, desc in TARIFF_ESCALATIONS:
        t0 = pd.Timestamp(dt_str)
        rets_5d = {}
        ok = True
        for tk in ("GLD", "EWG", "EWW", "SPY"):
            d = px[tk]
            j = d.index.searchsorted(t0)
            if j + 5 >= len(d):
                ok = False
                break
            rets_5d[tk] = float(d["close"].iloc[j + 5] / d["open"].iloc[j] - 1.0)
        if not ok:
            continue
        # Normalized pair PnL: +1.0 * (GLD - 0.5*EWG - 0.5*EWW) - costs (20bps RT + 5d borrow)
        pair_raw = rets_5d["GLD"] - 0.5 * rets_5d["EWG"] - 0.5 * rets_5d["EWW"]
        pair_net = pair_raw - 0.0020 - (0.03 * 5 / 252.0)
        ent_d = px["GLD"].index[px["GLD"].index.searchsorted(t0)]
        ex_d = px["GLD"].index[px["GLD"].index.searchsorted(t0) + 5]
        tariff_rows.append(
            {
                "date": dt_str,
                "event": desc,
                "gld_pct": round(rets_5d["GLD"] * 100.0, 2),
                "ewg_pct": round(rets_5d["EWG"] * 100.0, 2),
                "eww_pct": round(rets_5d["EWW"] * 100.0, 2),
                "spy_pct": round(rets_5d["SPY"] * 100.0, 2),
                "pair_net_pct": round(pair_net * 100.0, 2),
            }
        )
        all_trades.append(
            {
                "rule": "tariff_escalation",
                "ticker": "GLD/EWG+EWW",
                "entry_date": ent_d,
                "exit_date": ex_d,
                "net_r": pair_net,
                "stopped": False,
                "year": int(ent_d.year),
            }
        )

    tariff_df = pd.DataFrame([{"net_r": r["pair_net_pct"] / 100.0} for r in tariff_rows])
    rule_tables.append(
        {
            "id": "tariff_escalation",
            "label": "2025 Tariff Escalation (Long GLD vs Short EWG/EWW)",
            "hold_days": 5,
            "all": _stat_block(tariff_df),
            "is_22_23": {"n": 0, "avg_pct": 0.0, "win_pct": 0.0, "t_stat": 0.0},
            "oos_24_26": _stat_block(tariff_df),
        }
    )

    comb_df = pd.DataFrame(all_trades).sort_values("exit_date")
    # Build trade-by-trade realized equity curve (10% allocation per trade) + weekly snapshot
    eq = START_CAPITAL_EUR
    peak = eq
    max_dd = 0.0
    curve_rows = [{"day": "2022-01-03", "equity_eur": START_CAPITAL_EUR}]
    for _, row in comb_df.iterrows():
        eq = eq * (1.0 + 0.10 * float(row["net_r"]))
        peak = max(peak, eq)
        max_dd = min(max_dd, eq / peak - 1.0)
        curve_rows.append({"day": pd.Timestamp(row["exit_date"]).strftime("%Y-%m-%d"), "equity_eur": round(eq, 2)})

    def _comb_summary(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0, "avg_pct": 0.0, "win_pct": 0.0, "t_stat": 0.0, "cum_ret_pct": 0.0, "max_dd_pct": 0.0}
        sb = _stat_block(sub)
        e = (1.0 + 0.10 * sub["net_r"]).cumprod()
        dd = float((e / e.cummax() - 1.0).min())
        sb["cum_ret_pct"] = round(float((e.iloc[-1] - 1.0) * 100.0), 1)
        sb["max_dd_pct"] = round(dd * 100.0, 1)
        return sb

    summary = {
        "version": "v3-events",
        "window": "2022-01-01 -> 2026-11-25",
        "assumptions": "Entry strictly at t+1 OPEN after filing/headline; price >= $5; 20d ADV >= $5M; anti-chase >15% skip; 10% hard stop; 20bps RT + 10bps SPY hedge + 3%/yr borrow.",
        "rules": rule_tables,
        "tariff_events": tariff_rows,
        "combined": {
            "all": _comb_summary(comb_df),
            "is_22_23": _comb_summary(comb_df[comb_df["year"] <= 2023]),
            "oos_24_26": _comb_summary(comb_df[comb_df["year"] >= 2024]),
        },
        "curve": curve_rows,
    }

    if write_outputs:
        for out_dir in (ROOT / "state" / "v3", ROOT / "demo" / "state" / "v3"):
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "events_backtest.json").write_text(json.dumps(summary, indent=2))
        _write_report(summary, ROOT / "research" / "event_backtest_report.md")
    return summary


def _write_report(s: dict[str, Any], path: Path) -> None:
    lines = [
        "# Orca Events — Historical Backtest Report (2022–2026)",
        "",
        f"- **Assumptions:** {s['assumptions']}",
        "",
        "## Per-Catalyst Performance (Hedged vs SPY)",
        "",
        "| Catalyst | Hold | All N | All Avg | All Win% | IS (22–23) Avg | OOS (24–26) N | OOS Avg | OOS Win% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in s["rules"]:
        a, i, o = r["all"], r["is_22_23"], r["oos_24_26"]
        lines.append(
            f"| {r['label']} | {r['hold_days']}d | {a['n']} | {a['avg_pct']:+.2f}% | {a['win_pct']:.1f}% | "
            f"{i['avg_pct']:+.2f}% | {o['n']} | {o['avg_pct']:+.2f}% | {o['win_pct']:.1f}% |"
        )
    c = s["combined"]["all"]
    o = s["combined"]["oos_24_26"]
    lines += [
        "",
        f"**Combined Book (10% size/trade):** All N={c['n']}, Avg `{c['avg_pct']:+.2f}%`, Win `{c['win_pct']:.1f}%`, "
        f"Cum Return `{c['cum_ret_pct']:+.1f}%`, MaxDD `{c['max_dd_pct']:.1f}%` "
        f"(OOS 2024–26: N={o['n']}, Cum Return `{o['cum_ret_pct']:+.1f}%`, MaxDD `{o['max_dd_pct']:.1f}%`).",
        "",
        "## 2025 Tariff Escalation 2nd-Order Basket (`Long GLD` vs `Short EWG/EWW`, 5d Hold)",
        "",
        "| Date | Event | GLD 5d | EWG 5d | EWW 5d | Pair Net |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in s["tariff_events"]:
        lines.append(
            f"| {row['date']} | {row['event']} | {row['gld_pct']:+.2f}% | {row['ewg_pct']:+.2f}% | "
            f"{row['eww_pct']:+.2f}% | {row['pair_net_pct']:+.2f}% |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
