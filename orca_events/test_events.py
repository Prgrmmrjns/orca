"""Unit tests for Orca Events 3-stage filter, anti-chase guard, hedged PnL math, and LLM cap."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
import unittest

import numpy as np
import pandas as pd

from orca_events import require_paper
from orca_events.engine import _empty_state, _open_event_position, _recompute_book_totals, mark_and_exit_positions
from orca_events.filter import check_price_and_liquidity, classify_raw_item
from orca_events.reasoner import DAILY_LLM_CAP, evaluate_catalyst


def _df(closes: list[float], vol: float = 1_000_000.0) -> pd.DataFrame:
    idx = pd.date_range("2026-10-01", periods=len(closes), freq="B")
    return pd.DataFrame({"open": closes, "close": closes, "volume": np.full(len(closes), vol)}, index=idx)


class TestOrcaEvents(unittest.TestCase):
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

    def test_stage1_filters_spam_and_planned_exits(self):
        spam = classify_raw_item(
            {"source": "exec_scandal_news", "title": "Rosen Law Firm reminds investors of class action deadline", "ticker": "NVDA"}
        )
        self.assertFalse(spam["keep"])
        self.assertEqual(spam["skip_reason"], "spam_or_recap")

        planned = classify_raw_item(
            {
                "source": "sec_8k",
                "sec_items": ["5.02"],
                "title": "8-K ACME Corp planned retirement of CEO effective at the end of the year",
                "ticker": "ACME",
            }
        )
        self.assertFalse(planned["keep"])
        self.assertEqual(planned["skip_reason"], "planned_transition")

    def test_stage1_detects_shock_exit_and_tariffs(self):
        shock = classify_raw_item(
            {
                "source": "exec_scandal_news",
                "title": "NVDA CEO Jensen Huang resigns immediately following affair scandal",
                "ticker": "NVDA",
            }
        )
        self.assertTrue(shock["keep"])
        self.assertEqual(shock["catalyst"], "sec_502_shock_exit")
        self.assertEqual(shock["primary_ticker"], "NVDA")

        esc = classify_raw_item(
            {"source": "tariff_news", "title": "Trump imposes 25% tariffs on European auto imports", "ticker": None}
        )
        self.assertTrue(esc["keep"])
        self.assertEqual(esc["catalyst"], "tariff_escalation")

        deesc = classify_raw_item(
            {"source": "tariff_news", "title": "Trump announces 90-day pause on reciprocal tariffs", "ticker": None}
        )
        self.assertTrue(deesc["keep"])
        self.assertEqual(deesc["catalyst"], "tariff_deescalation")

    def test_anti_chase_and_liquidity_guard(self):
        crashed = _df([100.0] * 24 + [80.0])  # -20% already!
        ok, reason, _ = check_price_and_liquidity("ACME", "sec_402_restatement", crashed)
        self.assertFalse(ok)
        self.assertEqual(reason, "already_priced_in_drop>15%")

        illiquid = _df([20.0] * 25, vol=50_000.0)  # $1M ADV < $5M
        ok2, reason2, _ = check_price_and_liquidity("TINY", "sec_402_restatement", illiquid)
        self.assertFalse(ok2)
        self.assertEqual(reason2, "adv_below_5m")

        valid = _df([50.0] * 24 + [48.0], vol=500_000.0)  # -4% drop, $24M ADV -> valid
        ok3, reason3, _ = check_price_and_liquidity("GOOD", "sec_402_restatement", valid)
        self.assertTrue(ok3)
        self.assertIsNone(reason3)

    def test_hedged_position_pnl_and_stop_loss(self):
        t0 = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
        state = _empty_state(t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "2026-12-01", 500.0, 1.0)
        cand = {
            "catalyst": "sec_402_restatement",
            "primary_ticker": "ACME",
            "legs_spec": [{"symbol": "ACME", "side": "short", "weight": 1.0}, {"symbol": "SPY", "side": "long", "weight": 1.0}],
            "hold_days": 5,
            "stop_pct": 0.10,
        }
        item = {"event_id": "e1", "source": "sec_8k", "title": "ACME 4.02 non-reliance"}
        verdict = {"confidence": 0.78, "reasoner": "deterministic", "thesis": "test"}
        opened = _open_event_position(state, item, cand, verdict, {"ACME": 100.0, "SPY": 500.0}, 1.0, t0.strftime("%Y-%m-%dT%H:%M:%SZ"))
        self.assertTrue(opened)
        self.assertEqual(len(state["positions"]), 1)

        # ACME surges +15% while SPY flat -> hedged position hits -15% (< -10% stop) -> triggers stop_loss!
        t1 = t0 + timedelta(days=1)
        closed = mark_and_exit_positions(state, {"ACME": 115.0, "SPY": 500.0}, 1.0, t1)
        _recompute_book_totals(state, {"ACME": 115.0, "SPY": 500.0}, 1.0, "2026-12-02")
        self.assertEqual(closed, 1)
        self.assertEqual(len(state["positions"]), 0)
        self.assertEqual(state["closed_trades"][0]["exit_reason"], "stop_loss")
        self.assertLess(state["equity_eur"], 1000.0)

    def test_llm_cap_enforces_deterministic_fallback(self):
        v = evaluate_catalyst(
            {"title": "Test", "text": "Test"},
            {"catalyst": "sec_402_restatement", "primary_ticker": "ACME"},
            {"move_1d_pct": -2.0},
            llm_calls_today=DAILY_LLM_CAP,
        )
        self.assertFalse(v["llm_used"])
        self.assertEqual(v["reasoner"], "deterministic")


if __name__ == "__main__":
    unittest.main()
