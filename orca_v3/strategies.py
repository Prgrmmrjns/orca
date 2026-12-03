"""Frozen Orca v3 strategy target generators and rebalance schedule rules."""
from __future__ import annotations

from datetime import date, datetime
import math
from typing import Any

import numpy as np
import pandas as pd

from .data import ETF_BTC, ETF_RISK, ETF_SAFE

BOOK_META: dict[str, dict[str, Any]] = {
    "all_weather_combo": {
        "title": "All-Weather Combo (Flagship)",
        "tagline": "40% DualMom+BTC (monthly) + 30% Multi-Asset TSMOM (weekly) + 30% Funding Carry L/S (weekly)",
        "cadence": "Monthly (40%) + Weekly (60%)",
        "asset_class": "ETFs + Kraken Perps",
        "cost_model": "10 bps RT on ETFs; 5 bps taker + 5-15 bps slip/side + real hourly funding on perps",
        "rules": [
            "40% sleeve: Cross-Asset Dual Momentum with BTC capped at 20% (rebalanced monthly)",
            "30% sleeve: Multi-Asset SMA 50/100/200 TSMOM with BTC capped at 15% (rebalanced weekly)",
            "30% sleeve: BTC-beta-neutral 20-coin Perp Funding Carry L/S (rebalanced weekly)",
            "Idle ETF sleeve capital parks in SHY (1-3Y US Treasuries) instead of 0% cash",
        ],
    },
    "dual_momentum_btc": {
        "title": "Dual Momentum + BTC",
        "tagline": "Monthly Keller/Faber composite momentum (1/3/6/12m) across global ETFs + 20% capped BTC",
        "cadence": "Monthly",
        "asset_class": "ETFs + Spot BTC",
        "cost_model": "10 bps round-trip (5 bps/side)",
        "rules": [
            "Universe: SPY, QQQ, VGK, EEM, GLD, TLT, DBC, BTC-USD + safe asset SHY",
            "Composite score = mean of 21d, 63d, 126d, and 252d total returns",
            "Select top 3 risk assets exceeding SHY score; inverse-60d-vol weighted; scaled by len(selected)/3",
            "BTC-USD capped at 20% total book weight; uninvested balance sits in SHY",
        ],
    },
    "dual_momentum_etf": {
        "title": "Dual Momentum (Pure ETFs)",
        "tagline": "A/B control for Dual Momentum without crypto (SPY, QQQ, VGK, EEM, GLD, TLT, DBC + SHY)",
        "cadence": "Monthly",
        "asset_class": "ETFs only",
        "cost_model": "10 bps round-trip (5 bps/side)",
        "rules": [
            "Identical monthly composite momentum and inverse-vol sizing to Dual Momentum + BTC",
            "Excludes BTC-USD completely as an A/B benchmark",
            "Uninvested balance parks in SHY",
        ],
    },
    "multi_asset_tsmom": {
        "title": "Multi-Asset TSMOM",
        "tagline": "Weekly SMA 50/100/200 trend ensemble across 7 macro ETFs + 15% capped BTC + SHY",
        "cadence": "Weekly (Friday)",
        "asset_class": "ETFs + Spot BTC",
        "cost_model": "10 bps round-trip (5 bps/side)",
        "rules": [
            "Trend signal per asset = fraction of {50d, 100d, 200d} SMAs below current price (0, 1/3, 2/3, 1)",
            "Weight = signal * (14% vol target / 8) / 60d annualized realized volatility",
            "BTC-USD capped at 15%; total risk weights normalized if > 100%; remainder in SHY",
        ],
    },
    "funding_carry_ls": {
        "title": "Funding Carry L/S (Perps)",
        "tagline": "Weekly BTC-beta-neutral L/S on 20 Kraken perps: long lowest funding, short highest funding",
        "cadence": "Weekly (Friday)",
        "asset_class": "Kraken Perps (20 coins)",
        "cost_model": "5 bps taker + 5 bps major / 15 bps alt slip per side + real hourly Kraken funding",
        "rules": [
            "Rank 20 liquid Kraken Futures perps by 21-day mean daily funding rate",
            "Long the 4 lowest-funding coins (+50% gross, inv-30d-vol); short the 4 highest-funding (-50% gross, inv-30d-vol)",
            "Scale short leg by clip(beta_long / beta_short, 0.5, 1.5) using 60d BTC covariance",
            "Accrues actual Kraken hourly funding rates on open positions",
        ],
    },
}


def target_dual_momentum(
    etf_df: pd.DataFrame,
    include_btc: bool = True,
    top_k: int = 3,
    btc_cap: float = 0.20,
    safe: str = ETF_SAFE,
) -> dict[str, float]:
    """Compute target ETF weights for Cross-Asset Composite Dual Momentum."""
    risk_assets = list(ETF_BTC if include_btc else ETF_RISK)
    cols = risk_assets + [safe]
    df = etf_df[cols].dropna(subset=[safe])
    if len(df) < 260:
        raise ValueError(f"Need >= 260 rows for Dual Momentum, got {len(df)}")

    score_series = (
        df.pct_change(21).iloc[-1]
        + df.pct_change(63).iloc[-1]
        + df.pct_change(126).iloc[-1]
        + df.pct_change(252).iloc[-1]
    ) / 4.0
    vol60 = df.pct_change().iloc[-60:].std() * math.sqrt(252.0)

    sc_safe = float(score_series[safe])
    picks = score_series[risk_assets].dropna().nlargest(top_k)
    pos = [a for a, val in picks.items() if float(val) > sc_safe]

    weights = {c: 0.0 for c in cols}
    if pos:
        inv_v = (1.0 / vol60[pos]).replace([np.inf, -np.inf], np.nan).dropna()
        if len(inv_v) > 0 and inv_v.sum() > 0:
            raw = (inv_v / inv_v.sum()) * (len(pos) / float(top_k))
            if "BTC-USD" in raw.index and float(raw["BTC-USD"]) > btc_cap:
                raw["BTC-USD"] = btc_cap
            for asset, w in raw.items():
                weights[asset] = float(w)
    weights[safe] = max(0.0, 1.0 - sum(weights[a] for a in risk_assets))
    return {k: round(v, 8) for k, v in weights.items() if v > 1e-6}


def target_multi_asset_tsmom(
    etf_df: pd.DataFrame,
    btc_cap: float = 0.15,
    vol_target: float = 0.14,
    safe: str = ETF_SAFE,
) -> dict[str, float]:
    """Compute target ETF weights for Multi-Asset SMA 50/100/200 TSMOM."""
    risk_assets = list(ETF_BTC)
    cols = risk_assets + [safe]
    df = etf_df[cols].dropna(subset=[safe])
    if len(df) < 210:
        raise ValueError(f"Need >= 210 rows for TSMOM, got {len(df)}")

    sub = df[risk_assets]
    sig = (
        (sub.iloc[-1] > sub.rolling(50).mean().iloc[-1]).astype(float)
        + (sub.iloc[-1] > sub.rolling(100).mean().iloc[-1]).astype(float)
        + (sub.iloc[-1] > sub.rolling(200).mean().iloc[-1]).astype(float)
    ) / 3.0
    vol60 = sub.pct_change().iloc[-60:].std() * math.sqrt(252.0)

    raw = (sig * (vol_target / len(risk_assets)) / vol60.replace(0.0, np.nan)).fillna(0.0)
    if "BTC-USD" in raw.index:
        raw["BTC-USD"] = min(float(raw["BTC-USD"]), btc_cap)
    total_risk = float(raw.sum())
    if total_risk > 1.0:
        raw = raw / total_risk

    weights = {a: float(raw[a]) for a in risk_assets}
    weights[safe] = max(0.0, 1.0 - sum(weights.values()))
    return {k: round(v, 8) for k, v in weights.items() if v > 1e-6}


def target_funding_carry_ls(
    perp_closes: pd.DataFrame,
    funding_daily: pd.DataFrame,
    lookback: int = 21,
    k: int = 4,
    bench: str = "BTC",
) -> dict[str, float]:
    """Compute BTC-beta-neutral long/short target weights across 20 Kraken perps."""
    if len(perp_closes) < 62 or bench not in perp_closes.columns:
        raise ValueError(f"Need >= 62 rows and {bench} column for Funding Carry L/S")

    rets = perp_closes.pct_change(fill_method=None).iloc[-60:]
    vol30 = rets.iloc[-30:].std().replace(0.0, np.nan)
    common_cols = [c for c in perp_closes.columns if c in funding_daily.columns and pd.notna(vol30.get(c))]

    # Align funding lookback up to latest available date
    f_tail = funding_daily[common_cols].iloc[-lookback:]
    f_mean = f_tail.mean().dropna()
    if len(f_mean) < max(10, 2 * k):
        return {}

    hi_f = f_mean.nlargest(k).index
    lo_f = f_mean.nsmallest(k).index

    w = pd.Series(0.0, index=perp_closes.columns)
    inv_l = (1.0 / vol30[lo_f]).replace([np.inf, -np.inf], np.nan).dropna()
    inv_s = (1.0 / vol30[hi_f]).replace([np.inf, -np.inf], np.nan).dropna()
    if inv_l.empty or inv_s.empty:
        return {}

    w[inv_l.index] = inv_l / inv_l.sum() * 0.5
    w[inv_s.index] = -inv_s / inv_s.sum() * 0.5

    btc_var = float(rets[bench].var())
    if btc_var > 1e-12:
        beta = rets.cov()[bench] / btc_var
        bl = float((w.clip(lower=0.0) * beta).sum())
        bs = float((-w.clip(upper=0.0) * beta).sum())
        if bl > 0.0 and bs > 0.0:
            scale = float(np.clip(bl / bs, 0.5, 1.5))
            w[w < 0.0] *= scale

    return {str(c): round(float(val), 8) for c, val in w.items() if abs(float(val)) > 1e-6}


def target_all_weather_combo(
    etf_df: pd.DataFrame,
    perp_closes: pd.DataFrame,
    funding_daily: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, float]]:
    """40% DualMom+BTC + 30% TSMOM (ETFs) + 30% Funding Carry L/S (Perps)."""
    w_dm = target_dual_momentum(etf_df, include_btc=True, top_k=3, btc_cap=0.20)
    w_ts = target_multi_asset_tsmom(etf_df, btc_cap=0.15, vol_target=0.14)
    w_fc = target_funding_carry_ls(perp_closes, funding_daily, lookback=21, k=4)

    etf_w: dict[str, float] = {}
    for sym, w in w_dm.items():
        etf_w[sym] = etf_w.get(sym, 0.0) + 0.40 * w
    for sym, w in w_ts.items():
        etf_w[sym] = etf_w.get(sym, 0.0) + 0.30 * w

    etf_w = {k: round(v, 8) for k, v in etf_w.items() if v > 1e-6}
    perp_w = {k: round(0.30 * v, 8) for k, v in w_fc.items() if abs(0.30 * v) > 1e-6}
    return etf_w, perp_w


def validate_weights(
    etf_w: dict[str, float],
    perp_w: dict[str, float],
    max_etf_gross: float = 1.01,
    max_perp_gross: float = 1.60,
) -> None:
    """Validate that weights are finite and within gross exposure limits."""
    for name, wdict in (("etf", etf_w), ("perp", perp_w)):
        for sym, val in wdict.items():
            if not math.isfinite(val):
                raise ValueError(f"Non-finite {name} weight for {sym}: {val}")
    etf_gross = sum(abs(v) for v in etf_w.values())
    perp_gross = sum(abs(v) for v in perp_w.values())
    if etf_gross > max_etf_gross:
        raise ValueError(f"ETF gross {etf_gross:.4f} exceeds {max_etf_gross}")
    if perp_gross > max_perp_gross:
        raise ValueError(f"Perp gross {perp_gross:.4f} exceeds {max_perp_gross}")


def is_rebalance_due(
    book_id: str,
    now_utc: datetime,
    last_monthly_day: str | None,
    last_weekly_day: str | None,
) -> tuple[bool, bool]:
    """Return (monthly_due, weekly_due) flags for a book on now_utc."""
    cur_month = now_utc.strftime("%Y-%m")
    cur_date = now_utc.date()

    monthly_due = last_monthly_day is None or last_monthly_day[:7] != cur_month
    if last_weekly_day is None:
        weekly_due = True
    else:
        days_since = (cur_date - date.fromisoformat(last_weekly_day)).days
        weekly_due = days_since >= 7 or (now_utc.weekday() == 4 and days_since >= 5)

    if book_id in ("dual_momentum_btc", "dual_momentum_etf"):
        return monthly_due, False
    if book_id in ("multi_asset_tsmom", "funding_carry_ls"):
        return False, weekly_due
    if book_id == "all_weather_combo":
        return monthly_due, weekly_due
    raise ValueError(f"Unknown book_id: {book_id}")
