"""7 specialized strategy tools (historical simulator + live target-weight generators)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from orca_v3.strategies import target_funding_carry_ls

from .data import CRYPTO_MAJORS, CRYPTOS, MACRO, SAFE, SECTORS, TOP8

TOOL_META: dict[str, dict[str, str]] = {
    "sector_mom": {
        "title": "Sector & Country Momentum",
        "market": "20 Macro/Sector ETFs + SHY",
        "cadence": "Weekly",
        "description": "Rotates weekly into top 4 global sector/country/commodity ETFs by 1/3/6m momentum above SHY, inverse-vol weighted.",
    },
    "macro_trend_ls": {
        "title": "Macro Trend Long/Short",
        "market": "10 Macro ETFs & BTC/ETH",
        "cadence": "Weekly",
        "description": "Bidirectional SMA 20/60/120 trend across equities, Europe, China, gold, silver, oil, bonds, and capped BTC/ETH.",
    },
    "sector_mean_rev": {
        "title": "Uptrend Pullback Reversion",
        "market": "17 Sector/Metals ETFs",
        "cadence": "Daily",
        "description": "Buys 5-day oversold pullbacks (<-3.5%) in ETFs still above their 200d SMA; holds 5 trading days.",
    },
    "crypto_funding": {
        "title": "Crypto Funding Carry L/S",
        "market": "20 Kraken Futures Perps",
        "cadence": "Weekly",
        "description": "BTC-beta-neutral L/S: longs 4 lowest-funding perps, shorts 4 highest-funding perps (21d funding mean).",
    },
    "crypto_trend_ls": {
        "title": "Crypto Bidirectional Trend L/S",
        "market": "Top 8 Kraken Perps",
        "cadence": "Weekly",
        "description": "Longs coins above SMA 20/50/100 and shorts coins below SMA 20/50/100 (25% vol budget).",
    },
    "hard_assets": {
        "title": "Hard Assets & Commodities",
        "market": "GLD, SLV, DBC, USO, TLT + SHY",
        "cadence": "Weekly",
        "description": "Long-only SMA 30/90/180 trend across gold, silver, commodities, oil, and Treasuries; idle cash in SHY.",
    },
    "event_catalysts": {
        "title": "SEC 8-K & Tariff Events",
        "market": "US Stocks / SPY Hedge / GLD-EWG-EWW",
        "cadence": "Event-driven",
        "description": "Trades qualified SEC 8-K restatements, activist short reports, FDA fades, and 2nd-order tariff baskets.",
    },
}


def _bt_etf(R: pd.DataFrame, W: pd.DataFrame, cost_bps: float = 10.0, borrow_apy: float = 0.02) -> pd.Series:
    H = W.shift(1).fillna(0.0)
    tc = H.diff().abs().sum(axis=1) * (cost_bps / 20000.0)
    bor = H.clip(upper=0.0).abs().sum(axis=1) * (borrow_apy / 252.0)
    return (H * R[W.columns]).sum(axis=1) - tc - bor


def build_historical_tool_returns(
    etf_df: pd.DataFrame,
    perp_c: pd.DataFrame,
    fund_d: pd.DataFrame,
    events_r: pd.Series,
) -> pd.DataFrame:
    """Simulate all 7 tools strictly causally with t+1 execution lag from 2023-01-01 onward."""
    R = etf_df.pct_change(fill_method=None).fillna(0.0)
    RC = perp_c.pct_change(fill_method=None).fillna(0.0)
    w_ends = set(
        etf_df.groupby([etf_df.index.isocalendar().year, etf_df.index.isocalendar().week]).apply(lambda g: g.index[-1])
    )
    out: dict[str, pd.Series] = {}

    # 1. sector_mom
    risk = SECTORS + MACRO
    cols = risk + [SAFE]
    sc = (etf_df[cols].pct_change(21) + etf_df[cols].pct_change(63) + etf_df[cols].pct_change(126)) / 3.0
    v60 = R[cols].rolling(60).std() * math.sqrt(252.0)
    W = pd.DataFrame(0.0, index=etf_df.index, columns=cols)
    w = pd.Series(0.0, index=cols)
    w[SAFE] = 1.0
    for i, d in enumerate(etf_df.index):
        if i >= 135 and (i == 135 or d in w_ends):
            picks = sc.loc[d, risk].dropna().nlargest(4)
            pos = [a for a, val in picks.items() if float(val) > float(sc.loc[d, SAFE])]
            w = pd.Series(0.0, index=cols)
            if pos:
                iv = (1.0 / v60.loc[d, pos]).replace([np.inf, -np.inf], np.nan).dropna()
                for a, val in ((iv / iv.sum()) * (len(pos) / 4.0)).items():
                    w[a] = float(val)
                w[SAFE] = max(0.0, 1.0 - float(w[risk].sum()))
            else:
                w[SAFE] = 1.0
        W.iloc[i] = w
    out["sector_mom"] = _bt_etf(R, W, cost_bps=10.0)

    # 2. macro_trend_ls
    assets_m = ["SPY", "QQQ", "EWG", "FXI", "GLD", "SLV", "TLT", "USO", "BTC-USD", "ETH-USD"]
    cols_m = assets_m + [SAFE]
    sig_m = (
        np.sign(etf_df[assets_m] - etf_df[assets_m].rolling(20).mean())
        + np.sign(etf_df[assets_m] - etf_df[assets_m].rolling(60).mean())
        + np.sign(etf_df[assets_m] - etf_df[assets_m].rolling(120).mean())
    ) / 3.0
    v40 = R[assets_m].rolling(40).std() * math.sqrt(252.0)
    W = pd.DataFrame(0.0, index=etf_df.index, columns=cols_m)
    w = pd.Series(0.0, index=cols_m)
    w[SAFE] = 1.0
    for i, d in enumerate(etf_df.index):
        if i >= 130 and (i == 130 or d in w_ends):
            raw = (sig_m.loc[d] * (0.18 / len(assets_m)) / v40.loc[d].replace(0.0, np.nan)).fillna(0.0)
            for c in ("BTC-USD", "ETH-USD"):
                raw[c] = float(np.clip(raw[c], -0.12, 0.12))
            if raw.abs().sum() > 1.2:
                raw *= 1.2 / float(raw.abs().sum())
            w = pd.Series(0.0, index=cols_m)
            for a, val in raw.items():
                w[a] = float(val)
            w[SAFE] = max(0.0, 1.0 - float(raw.clip(lower=0.0).sum()))
        W.iloc[i] = w
    out["macro_trend_ls"] = _bt_etf(R, W, cost_bps=12.0)

    # 3. sector_mean_rev
    risk_mr = SECTORS + ["GLD", "SLV"]
    cols_mr = risk_mr + [SAFE]
    r5 = etf_df[risk_mr].pct_change(5)
    above200 = etf_df[risk_mr] > etf_df[risk_mr].rolling(200).mean()
    W = pd.DataFrame(0.0, index=etf_df.index, columns=cols_mr)
    active: list[tuple[str, int, float]] = []
    for i in range(205, len(etf_df)):
        active = [a for a in active if a[1] > i]
        cur = {a[0] for a in active}
        row = r5.iloc[i]
        cands = sorted(
            [a for a in risk_mr if a not in cur and bool(above200.iloc[i][a]) and float(row[a]) < -0.035],
            key=lambda a: float(row[a]),
        )
        for a in cands:
            if len(active) >= 4:
                break
            active.append((a, i + 5, 0.25))
        w = pd.Series(0.0, index=cols_mr)
        for a, _, wt in active:
            w[a] = wt
        w[SAFE] = max(0.0, 1.0 - float(w[risk_mr].sum()))
        W.iloc[i] = w
    out["sector_mean_rev"] = _bt_etf(R, W, cost_bps=10.0)

    # 4. crypto_funding
    W_fc = pd.DataFrame(0.0, index=perp_c.index, columns=CRYPTOS)
    cur_fc = pd.Series(0.0, index=CRYPTOS)
    for i in range(65, len(perp_c)):
        if i % 7 == 0:
            w_dict = target_funding_carry_ls(perp_c.iloc[: i + 1], fund_d.iloc[: i + 1], lookback=21, k=4)
            if w_dict:
                cur_fc = pd.Series({c: w_dict.get(c, 0.0) for c in CRYPTOS})
        W_fc.iloc[i] = cur_fc
    H_fc = W_fc.shift(1).fillna(0.0)
    cost_c = pd.Series({c: 0.0005 + (0.0005 if c in CRYPTO_MAJORS else 0.0015) for c in CRYPTOS})
    r_fc_d = (H_fc * RC).sum(axis=1) - (H_fc.diff().abs() * cost_c).sum(axis=1) - (H_fc * fund_d).sum(axis=1)
    out["crypto_funding"] = (1.0 + r_fc_d).cumprod().reindex(etf_df.index).ffill().pct_change().fillna(0.0)

    # 5. crypto_trend_ls
    C8, R8 = perp_c[TOP8], RC[TOP8]
    sig_c = (
        np.sign(C8 - C8.rolling(20).mean())
        + np.sign(C8 - C8.rolling(50).mean())
        + np.sign(C8 - C8.rolling(100).mean())
    ) / 3.0
    v30 = R8.rolling(30).std() * math.sqrt(365.0)
    W_ct = pd.DataFrame(0.0, index=C8.index, columns=TOP8)
    cur_ct = pd.Series(0.0, index=TOP8)
    for i in range(105, len(C8)):
        if i % 7 == 0:
            raw = (sig_c.iloc[i] * (0.25 / len(TOP8)) / v30.iloc[i].replace(0.0, np.nan)).fillna(0.0)
            if raw.abs().sum() > 1.0:
                raw /= float(raw.abs().sum())
            cur_ct = raw
        W_ct.iloc[i] = cur_ct
    H_ct = W_ct.shift(1).fillna(0.0)
    cost_8 = pd.Series({c: 0.0005 + (0.0005 if c in CRYPTO_MAJORS else 0.0015) for c in TOP8})
    r_ct_d = (H_ct * R8).sum(axis=1) - (H_ct.diff().abs() * cost_8).sum(axis=1) - (H_ct * fund_d[TOP8]).sum(axis=1)
    out["crypto_trend_ls"] = (1.0 + r_ct_d).cumprod().reindex(etf_df.index).ffill().pct_change().fillna(0.0)

    # 6. hard_assets
    assets_h = ["GLD", "SLV", "DBC", "USO", "TLT"]
    cols_h = assets_h + [SAFE]
    sig_h = (
        (etf_df[assets_h] > etf_df[assets_h].rolling(30).mean()).astype(float)
        + (etf_df[assets_h] > etf_df[assets_h].rolling(90).mean()).astype(float)
        + (etf_df[assets_h] > etf_df[assets_h].rolling(180).mean()).astype(float)
    ) / 3.0
    v60_h = R[assets_h].rolling(60).std() * math.sqrt(252.0)
    W = pd.DataFrame(0.0, index=etf_df.index, columns=cols_h)
    w = pd.Series(0.0, index=cols_h)
    w[SAFE] = 1.0
    for i, d in enumerate(etf_df.index):
        if i >= 185 and (i == 185 or d in w_ends):
            raw = (sig_h.loc[d] * (0.16 / len(assets_h)) / v60_h.loc[d].replace(0.0, np.nan)).fillna(0.0)
            if raw.sum() > 1.0:
                raw /= float(raw.sum())
            w = pd.Series(0.0, index=cols_h)
            for a, val in raw.items():
                w[a] = float(val)
            w[SAFE] = max(0.0, 1.0 - float(raw.sum()))
        W.iloc[i] = w
    out["hard_assets"] = _bt_etf(R, W, cost_bps=10.0)

    # 7. event_catalysts
    out["event_catalysts"] = events_r.reindex(etf_df.index).fillna(0.0)

    df_out = pd.DataFrame(out).loc["2023-01-01":]
    return df_out


def compute_live_tool_targets(
    etf_df: pd.DataFrame,
    perp_closes: pd.DataFrame,
    funding_daily: pd.DataFrame,
    events_state: dict[str, Any] | None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute live asset-level target weights for each of the 7 tools."""
    R = etf_df.pct_change(fill_method=None).fillna(0.0)
    targets: dict[str, dict[str, dict[str, float]]] = {}

    # 1. sector_mom
    risk = SECTORS + MACRO
    cols = risk + [SAFE]
    sc = (etf_df[cols].pct_change(21).iloc[-1] + etf_df[cols].pct_change(63).iloc[-1] + etf_df[cols].pct_change(126).iloc[-1]) / 3.0
    v60 = R[cols].iloc[-60:].std() * math.sqrt(252.0)
    picks = sc[risk].dropna().nlargest(4)
    pos = [a for a, val in picks.items() if float(val) > float(sc[SAFE])]
    w_sm = {SAFE: 1.0}
    if pos:
        iv = (1.0 / v60[pos]).replace([np.inf, -np.inf], np.nan).dropna()
        w_sm = {a: float(val) for a, val in ((iv / iv.sum()) * (len(pos) / 4.0)).items()}
        rem = max(0.0, 1.0 - sum(w_sm.values()))
        if rem > 1e-4:
            w_sm[SAFE] = rem
    targets["sector_mom"] = {"etf": w_sm, "perp": {}}

    # 2. macro_trend_ls
    assets_m = ["SPY", "QQQ", "EWG", "FXI", "GLD", "SLV", "TLT", "USO", "BTC-USD", "ETH-USD"]
    sig_m = (
        np.sign(etf_df[assets_m].iloc[-1] - etf_df[assets_m].rolling(20).mean().iloc[-1])
        + np.sign(etf_df[assets_m].iloc[-1] - etf_df[assets_m].rolling(60).mean().iloc[-1])
        + np.sign(etf_df[assets_m].iloc[-1] - etf_df[assets_m].rolling(120).mean().iloc[-1])
    ) / 3.0
    v40 = R[assets_m].iloc[-40:].std() * math.sqrt(252.0)
    raw_m = (sig_m * (0.18 / len(assets_m)) / v40.replace(0.0, np.nan)).fillna(0.0)
    for c in ("BTC-USD", "ETH-USD"):
        raw_m[c] = float(np.clip(raw_m[c], -0.12, 0.12))
    if raw_m.abs().sum() > 1.2:
        raw_m *= 1.2 / float(raw_m.abs().sum())
    w_ml = {a: float(v) for a, v in raw_m.items() if abs(float(v)) > 1e-4}
    rem_ml = max(0.0, 1.0 - sum(max(0.0, v) for v in w_ml.values()))
    if rem_ml > 1e-4:
        w_ml[SAFE] = rem_ml
    targets["macro_trend_ls"] = {"etf": w_ml, "perp": {}}

    # 3. sector_mean_rev (current oversold signals >200d SMA)
    risk_mr = SECTORS + ["GLD", "SLV"]
    r5 = etf_df[risk_mr].pct_change(5).iloc[-1]
    above200 = etf_df[risk_mr].iloc[-1] > etf_df[risk_mr].rolling(200).mean().iloc[-1]
    mr_cands = sorted(
        [a for a in risk_mr if bool(above200[a]) and float(r5[a]) < -0.035],
        key=lambda a: float(r5[a]),
    )[:4]
    w_mr = {a: 0.25 for a in mr_cands}
    rem_mr = max(0.0, 1.0 - sum(w_mr.values()))
    if rem_mr > 1e-4:
        w_mr[SAFE] = rem_mr
    targets["sector_mean_rev"] = {"etf": w_mr, "perp": {}}

    # 4. crypto_funding
    w_fc = target_funding_carry_ls(perp_closes, funding_daily, lookback=21, k=4)
    targets["crypto_funding"] = {"etf": {SAFE: 1.0}, "perp": w_fc}

    # 5. crypto_trend_ls
    avail_top8 = [c for c in TOP8 if c in perp_closes.columns]
    C8 = perp_closes[avail_top8]
    R8 = C8.pct_change(fill_method=None).iloc[-30:]
    sig_c = (
        np.sign(C8.iloc[-1] - C8.rolling(20).mean().iloc[-1])
        + np.sign(C8.iloc[-1] - C8.rolling(50).mean().iloc[-1])
        + np.sign(C8.iloc[-1] - C8.rolling(100).mean().iloc[-1])
    ) / 3.0
    v30 = R8.std() * math.sqrt(365.0)
    raw_c = (sig_c * (0.25 / max(len(avail_top8), 1)) / v30.replace(0.0, np.nan)).fillna(0.0)
    if raw_c.abs().sum() > 1.0:
        raw_c /= float(raw_c.abs().sum())
    w_ct = {c: float(v) for c, v in raw_c.items() if abs(float(v)) > 1e-4}
    targets["crypto_trend_ls"] = {"etf": {SAFE: 1.0}, "perp": w_ct}

    # 6. hard_assets
    assets_h = ["GLD", "SLV", "DBC", "USO", "TLT"]
    sig_h = (
        (etf_df[assets_h].iloc[-1] > etf_df[assets_h].rolling(30).mean().iloc[-1]).astype(float)
        + (etf_df[assets_h].iloc[-1] > etf_df[assets_h].rolling(90).mean().iloc[-1]).astype(float)
        + (etf_df[assets_h].iloc[-1] > etf_df[assets_h].rolling(180).mean().iloc[-1]).astype(float)
    ) / 3.0
    v60_h = R[assets_h].iloc[-60:].std() * math.sqrt(252.0)
    raw_h = (sig_h * (0.16 / len(assets_h)) / v60_h.replace(0.0, np.nan)).fillna(0.0)
    if raw_h.sum() > 1.0:
        raw_h /= float(raw_h.sum())
    w_ha = {a: float(v) for a, v in raw_h.items() if float(v) > 1e-4}
    rem_h = max(0.0, 1.0 - sum(w_ha.values()))
    if rem_h > 1e-4:
        w_ha[SAFE] = rem_h
    targets["hard_assets"] = {"etf": w_ha, "perp": {}}

    # 7. event_catalysts (mirror open positions from state/v3/events_state.json; remainder in SHY)
    w_ev: dict[str, float] = {}
    if events_state:
        eq_ev = max(float(events_state.get("equity_eur", 1000.0)), 1.0)
        for pos in events_state.get("positions", []):
            alloc_frac = float(pos.get("allocated_eur", 0.0)) / eq_ev
            for leg in pos.get("legs", []):
                sym = leg["symbol"]
                sgn = 1.0 if leg["side"] == "long" else -1.0
                w_ev[sym] = w_ev.get(sym, 0.0) + sgn * alloc_frac * float(leg.get("weight", 1.0))
    long_ev = sum(max(0.0, v) for v in w_ev.values())
    rem_ev = max(0.0, 1.0 - long_ev)
    if rem_ev > 1e-4:
        w_ev[SAFE] = w_ev.get(SAFE, 0.0) + rem_ev
    targets["event_catalysts"] = {"etf": w_ev, "perp": {}}

    return targets
