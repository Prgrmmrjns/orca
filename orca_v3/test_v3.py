"""Unit tests for Orca v3 strategies, safety guard, funding sign, and ledger invariants."""
from __future__ import annotations

from datetime import datetime, timezone
import os
import unittest

import numpy as np
import pandas as pd

from orca_v3 import require_paper
from orca_v3.data import ETF_BTC, ETF_SAFE, KRAKEN_PERPS
from orca_v3.engine import _book_mark_equity, _empty_book, accrue_perp_funding, rebalance_book
from orca_v3.strategies import (
    is_rebalance_due,
    target_dual_momentum,
    target_funding_carry_ls,
    target_multi_asset_tsmom,
    validate_weights,
)


def _synth_etf_df(n: int = 300, trend: str = "up") -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    data = {}
    for i, col in enumerate(ETF_BTC):
        drift = 0.0012 * (i + 1) if trend == "up" else -0.0040
        vol = (0.03 if col == "BTC-USD" else 0.01) if trend == "up" else 0.001
        rets = drift + vol * rng.standard_normal(n)
        data[col] = 100.0 * np.exp(np.cumsum(rets))
    data[ETF_SAFE] = 100.0 * np.exp(np.cumsum(np.full(n, 0.00015)))
    return pd.DataFrame(data, index=idx)


class TestOrcaV3(unittest.TestCase):
    def test_require_paper_blocks_live(self):
        prev = os.environ.get("ORCA_MODE")
        try:
            os.environ["ORCA_MODE"] = "live"
            with self.assertRaises(RuntimeError):
                require_paper()
            os.environ["ORCA_MODE"] = "paper"
            require_paper()
        finally:
            if prev is None:
                os.environ.pop("ORCA_MODE", None)
            else:
                os.environ["ORCA_MODE"] = prev

    def test_dual_momentum_weights_and_defensive_fallback(self):
        up = _synth_etf_df(300, trend="up")
        w_up = target_dual_momentum(up, include_btc=True, top_k=3, btc_cap=0.20)
        self.assertAlmostEqual(sum(w_up.values()), 1.0, places=5)
        self.assertLessEqual(w_up.get("BTC-USD", 0.0), 0.20001)
        validate_weights(w_up, {})

        down = _synth_etf_df(300, trend="down")
        w_down = target_dual_momentum(down, include_btc=True, top_k=3, btc_cap=0.20)
        self.assertAlmostEqual(w_down.get(ETF_SAFE, 0.0), 1.0, places=5)

    def test_tsmom_weights_and_defensive_fallback(self):
        up = _synth_etf_df(260, trend="up")
        w_up = target_multi_asset_tsmom(up, btc_cap=0.15, vol_target=0.14)
        self.assertAlmostEqual(sum(w_up.values()), 1.0, places=5)
        self.assertLessEqual(w_up.get("BTC-USD", 0.0), 0.15001)

        down = _synth_etf_df(260, trend="down")
        w_down = target_multi_asset_tsmom(down, btc_cap=0.15, vol_target=0.14)
        self.assertAlmostEqual(w_down.get(ETF_SAFE, 0.0), 1.0, places=5)

    def test_funding_carry_ls_selection_and_beta_neutral(self):
        rng = np.random.default_rng(7)
        coins = list(KRAKEN_PERPS.keys())
        idx = pd.date_range("2026-01-01", periods=90, freq="D")
        btc_r = 0.02 * rng.standard_normal(90)
        closes = {}
        fund_cols = {}
        for j, c in enumerate(coins):
            beta = 1.0 + 0.05 * j
            r = beta * btc_r + 0.015 * rng.standard_normal(90)
            closes[c] = 50.0 * np.exp(np.cumsum(r))
            # Make first 4 coins negative funding (long) and last 4 high positive funding (short)
            fund_cols[c] = np.full(90, (j - 9.5) * 0.0002)
        c_df = pd.DataFrame(closes, index=idx)
        f_df = pd.DataFrame(fund_cols, index=idx)

        w = target_funding_carry_ls(c_df, f_df, lookback=21, k=4)
        self.assertEqual(len(w), 8)
        for c in coins[:4]:
            self.assertGreater(w[c], 0.0)
        for c in coins[-4:]:
            self.assertLess(w[c], 0.0)
        validate_weights({}, w)

    def test_funding_sign_and_ledger_conservation(self):
        book = _empty_book("funding_carry_ls")
        etf_px = {"SPY": 500.0}
        perp_px = {"BTC": 100000.0, "DOGE": 0.25}
        eur_usd = 1.10

        # Open 0.50 long BTC and -0.50 short DOGE
        fills = rebalance_book(
            book,
            etf_w={},
            perp_w={"BTC": 0.50, "DOGE": -0.50},
            etf_px=etf_px,
            perp_px=perp_px,
            eur_usd=eur_usd,
            now_iso="2026-12-03T12:00:00Z",
        )
        self.assertEqual(fills, 2)
        eq_after_open = _book_mark_equity(book, etf_px, perp_px, eur_usd)
        self.assertLess(eq_after_open, 1000.0)
        self.assertAlmostEqual(eq_after_open, 1000.0 - book["fees_paid_eur"], places=2)

        # Positive funding rate (+0.01): BTC long must PAY (-5 EUR), DOGE short must RECEIVE (+5 EUR)
        t0 = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 12, 3, 13, 0, tzinfo=timezone.utc)
        book["last_funding_ts"] = t0.isoformat()
        hourly = {
            "BTC": pd.Series([0.01], index=pd.DatetimeIndex([t1])),
            "DOGE": pd.Series([0.02], index=pd.DatetimeIndex([t1])),
        }
        cf = accrue_perp_funding(book, hourly, perp_px, eur_usd, t1)
        # Net: -0.01 * 500 + 0.02 * 500 ≈ +5 EUR
        self.assertGreater(cf, 4.5)
        self.assertLess(book["positions"]["PERP:BTC"]["funding_accrued_eur"], 0.0)
        self.assertGreater(book["positions"]["PERP:DOGE"]["funding_accrued_eur"], 0.0)

        # Idempotent close
        rebalance_book(book, {}, {}, etf_px, perp_px, eur_usd, "2026-12-03T14:00:00Z")
        self.assertEqual(len(book["positions"]), 0)

    def test_rebalance_schedule_cadence(self):
        t_init = datetime(2026, 12, 3, 21, 30, tzinfo=timezone.utc)
        self.assertEqual(is_rebalance_due("dual_momentum_btc", t_init, None, None), (True, False))
        self.assertEqual(is_rebalance_due("dual_momentum_btc", t_init, "2026-12-03", None), (False, False))
        t_jan = datetime(2027, 1, 2, 21, 30, tzinfo=timezone.utc)
        self.assertEqual(is_rebalance_due("dual_momentum_btc", t_jan, "2026-12-03", None), (True, False))
        t_next_day = datetime(2026, 12, 4, 21, 30, tzinfo=timezone.utc)
        self.assertEqual(is_rebalance_due("funding_carry_ls", t_next_day, None, "2026-12-03"), (False, False))
        t_next_wk = datetime(2026, 12, 10, 21, 30, tzinfo=timezone.utc)
        self.assertEqual(is_rebalance_due("funding_carry_ls", t_next_wk, None, "2026-12-03"), (False, True))


if __name__ == "__main__":
    unittest.main()
