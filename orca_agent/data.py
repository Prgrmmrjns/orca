"""Data loaders for Orca Adaptive Agent (21 liquid ETFs + 20 Kraken perps + Event Catalysts)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd

from orca_v3.data import KRAKEN_PERPS, MAJORS, fetch_yahoo_series

ROOT = Path(__file__).resolve().parents[1]
KDATA = ROOT / "research" / "kagent_data"

SECTORS = [
    "SPY", "QQQ", "IWM", "SMH", "XLE", "XLF", "XLI", "XLV",
    "XLK", "XLU", "VGK", "EWG", "EWW", "EWJ", "FXI",
]
MACRO = ["GLD", "SLV", "USO", "DBC", "TLT"]
SAFE = "SHY"
ALL_ETFS = SECTORS + MACRO + [SAFE]

CRYPTOS = list(KRAKEN_PERPS.keys())
TOP8 = CRYPTOS[:8]
CRYPTO_MAJORS = MAJORS


def fetch_etf_universe(rng: str = "5y") -> tuple[pd.DataFrame, float]:
    """Fetch ALL_ETFS + BTC-USD + ETH-USD + EURUSD=X in parallel, aligned to SPY trading days."""
    tickers = ALL_ETFS + ["BTC-USD", "ETH-USD", "EURUSD=X"]
    series: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {pool.submit(fetch_yahoo_series, t, rng): t for t in tickers}
        for fut, t in futs.items():
            series[t] = fut.result()

    eur_usd = float(series.pop("EURUSD=X").iloc[-1])
    spy_idx = series["SPY"].index
    df = pd.DataFrame(series).sort_index().reindex(spy_idx).ffill()
    return df, eur_usd


def load_historical_crypto() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 2022+ historical daily crypto closes and stitched Binance+Kraken daily funding rates."""
    c_all = pd.read_csv(KDATA / "close.csv.gz", index_col=0, parse_dates=True)[CRYPTOS].loc["2022-01-01":]
    bf = pd.read_csv(KDATA / "binance_funding_daily.csv.gz", index_col=0, parse_dates=True)
    kf = pd.read_csv(KDATA / "kraken_funding_hourly.csv.gz", index_col=0, parse_dates=True)
    if kf.index.tz is not None:
        kf.index = kf.index.tz_localize(None)
    fund = bf.reindex(c_all.index).reindex(columns=CRYPTOS)
    fund.update(kf.resample("1D").sum().reindex(c_all.index).reindex(columns=CRYPTOS))
    return c_all, fund.fillna(0.0)


def load_historical_events_returns(index: pd.DatetimeIndex) -> pd.Series:
    """Load historical SEC 8-K + Tariff event backtest equity curve aligned to index."""
    path = ROOT / "state" / "v3" / "events_backtest.json"
    ev_bt = json.loads(path.read_text())
    ev_s = pd.Series({pd.Timestamp(r["day"]): float(r["equity_eur"]) for r in ev_bt["curve"]}).sort_index()
    ev_s = ev_s[~ev_s.index.duplicated(keep="last")].reindex(index).ffill().bfill()
    return ev_s.pct_change().fillna(0.0)
