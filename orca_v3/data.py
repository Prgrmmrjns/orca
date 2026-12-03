"""Public market data loaders (Yahoo Finance charts + Kraken Futures public API)."""
from __future__ import annotations

import time
from typing import Any

import pandas as pd
import requests

ETF_RISK = ["SPY", "QQQ", "VGK", "EEM", "GLD", "TLT", "DBC"]
ETF_BTC = ETF_RISK + ["BTC-USD"]
ETF_SAFE = "SHY"

KRAKEN_PERPS = {
    "BTC": "PF_XBTUSD",
    "ETH": "PF_ETHUSD",
    "SOL": "PF_SOLUSD",
    "XRP": "PF_XRPUSD",
    "ADA": "PF_ADAUSD",
    "DOGE": "PF_DOGEUSD",
    "LINK": "PF_LINKUSD",
    "AVAX": "PF_AVAXUSD",
    "LTC": "PF_LTCUSD",
    "DOT": "PF_DOTUSD",
    "BCH": "PF_BCHUSD",
    "XLM": "PF_XLMUSD",
    "UNI": "PF_UNIUSD",
    "ATOM": "PF_ATOMUSD",
    "NEAR": "PF_NEARUSD",
    "AAVE": "PF_AAVEUSD",
    "FIL": "PF_FILUSD",
    "ETC": "PF_ETCUSD",
    "TRX": "PF_TRXUSD",
    "INJ": "PF_INJUSD",
}
MAJORS = {"BTC", "ETH", "SOL", "XRP"}

_UA = {"User-Agent": "Mozilla/5.0 (compatible; OrcaV3Paper/1.0)"}


def _get_json(url: str, retries: int = 3, timeout: int = 20) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=_UA, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def fetch_yahoo_series(ticker: str, rng: str = "2y") -> pd.Series:
    """Fetch daily adjusted (or close) series from Yahoo Finance chart API."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={rng}&interval=1d"
    data = _get_json(url)
    result = data["chart"]["result"][0]
    timestamps = result["timestamp"]
    indicators = result["indicators"]
    adj_list = indicators.get("adjclose")
    values = adj_list[0]["adjclose"] if adj_list and "adjclose" in adj_list[0] else indicators["quote"][0]["close"]
    idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_localize(None).normalize()
    series = pd.Series(values, index=idx, name=ticker, dtype=float).dropna()
    return series[~series.index.duplicated(keep="last")].sort_index()


def fetch_etf_history(rng: str = "2y") -> tuple[pd.DataFrame, float]:
    """Fetch ETF + BTC-USD daily history aligned to SPY trading days, plus latest EUR/USD."""
    tickers = ETF_BTC + [ETF_SAFE, "EURUSD=X"]
    series = {t: fetch_yahoo_series(t, rng=rng) for t in tickers}
    eur_usd = float(series.pop("EURUSD=X").iloc[-1])
    spy_idx = series["SPY"].index
    df = pd.DataFrame(series).sort_index().reindex(spy_idx).ffill()
    return df, eur_usd


def fetch_kraken_tickers() -> dict[str, dict[str, float]]:
    """Fetch live Kraken Futures mark prices, latest hourly funding rates, and 24h change."""
    data = _get_json("https://futures.kraken.com/derivatives/api/v3/tickers")
    by_sym = {t.get("symbol"): t for t in data.get("tickers", [])}
    out: dict[str, dict[str, float]] = {}
    for coin, perp in KRAKEN_PERPS.items():
        row = by_sym.get(perp)
        if not row:
            continue
        mark = row.get("markPrice") or row.get("last")
        if mark is None:
            continue
        out[coin] = {
            "mark_price": float(mark),
            "funding_rate": float(row.get("fundingRate") or 0.0),
            "change24h": float(row.get("change24h") or 0.0),
        }
    return out


def fetch_kraken_daily_closes(days: int = 100) -> pd.DataFrame:
    """Fetch daily perp closes from Kraken Futures charts API."""
    now_s = int(time.time())
    start_s = now_s - days * 86400
    closes: dict[str, pd.Series] = {}
    for coin, perp in KRAKEN_PERPS.items():
        try:
            url = f"https://futures.kraken.com/api/charts/v1/trade/{perp}/1d?from={start_s}&to={now_s}"
            data = _get_json(url, retries=2, timeout=15)
            candles = data.get("candles") or []
            if not candles:
                continue
            df = pd.DataFrame(candles)
            idx = pd.DatetimeIndex(pd.to_datetime(df["time"], unit="ms", utc=True)).tz_localize(None).normalize()
            s = pd.Series(df["close"].astype(float).values, index=idx, name=coin)
            closes[coin] = s[~s.index.duplicated(keep="last")].sort_index()
        except Exception:
            continue
    if not closes:
        raise RuntimeError("No Kraken Futures daily candle series could be fetched")
    return pd.DataFrame(closes).sort_index().ffill()


def fetch_kraken_funding_hourly() -> dict[str, pd.Series]:
    """Fetch historical hourly funding rates (UTC tz-aware index) for each Kraken perp."""
    out: dict[str, pd.Series] = {}
    for coin, perp in KRAKEN_PERPS.items():
        try:
            url = f"https://futures.kraken.com/derivatives/api/v4/historicalfundingrates?symbol={perp}"
            data = _get_json(url, retries=2, timeout=15)
            rates = data.get("rates") or []
            if not rates:
                continue
            s = pd.Series(
                [float(r["relativeFundingRate"]) for r in rates],
                index=pd.to_datetime([r["timestamp"] for r in rates], utc=True),
                name=coin,
                dtype=float,
            )
            out[coin] = s[~s.index.duplicated(keep="last")].sort_index()
        except Exception:
            continue
    if not out:
        raise RuntimeError("No Kraken Futures hourly funding series could be fetched")
    return out


def kraken_funding_daily(hourly_map: dict[str, pd.Series]) -> pd.DataFrame:
    """Resample hourly funding rates into UTC daily summed rates (tz-naive date index)."""
    cols: dict[str, pd.Series] = {}
    for coin, s in hourly_map.items():
        s_naive = s.copy()
        if s_naive.index.tz is not None:
            s_naive.index = s_naive.index.tz_localize(None)
        cols[coin] = s_naive.resample("1D").sum()
    return pd.DataFrame(cols).sort_index().fillna(0.0)
