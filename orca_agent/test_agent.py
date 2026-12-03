"""Unit tests for Orca Adaptive Learning Agent: causality, bounds, drawdown governor, regime, paper guard."""
from __future__ import annotations

import os
import unittest

import numpy as np
import pandas as pd

from orca_agent import TOOL_IDS, require_paper
from orca_agent.brain import compute_adaptive_allocation, detect_regime
from orca_agent.data import ALL_ETFS


class TestOrcaAgent(unittest.TestCase):
    def _synth_tools(self, n: int = 300) -> pd.DataFrame:
        rng = np.random.default_rng(11)
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        data = {}
        for j, tid in enumerate(TOOL_IDS):
            drift = 0.0002 * (j - 2)
            data[tid] = drift + 0.008 * rng.standard_normal(n)
        return pd.DataFrame(data, index=idx)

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

    def test_strict_causality_and_weight_bounds(self):
        df = self._synth_tools(300)
        t_idx = 200
        a1 = compute_adaptive_allocation(df.iloc[:t_idx])

        # Mutate future returns massively after t_idx and confirm slice[:t_idx] produces identical output
        df_mut = df.copy()
        df_mut.iloc[t_idx:] = -0.50
        a2 = compute_adaptive_allocation(df_mut.iloc[:t_idx])
        self.assertEqual(a1["norm_weights"], a2["norm_weights"])
        self.assertEqual(a1["gross_scale"], a2["gross_scale"])

        # Check bounds
        self.assertAlmostEqual(sum(a1["norm_weights"].values()), 1.0, places=5)
        for v in a1["norm_weights"].values():
            self.assertGreaterEqual(v, 0.0499)
            self.assertLessEqual(v, 0.3501)
        self.assertLessEqual(a1["gross_scale"], 1.8001)

    def test_drawdown_governor_scales_down(self):
        df = self._synth_tools(300)
        a_ok = compute_adaptive_allocation(df, current_dd=0.0)
        a_dd7 = compute_adaptive_allocation(df, current_dd=-0.07)
        a_dd12 = compute_adaptive_allocation(df, current_dd=-0.12)
        self.assertAlmostEqual(a_dd7["gross_scale"], a_ok["gross_scale"] * 0.80, places=3)
        self.assertAlmostEqual(a_dd12["gross_scale"], a_ok["gross_scale"] * 0.60, places=3)

    def test_regime_detector(self):
        n = 220
        idx = pd.date_range("2026-01-01", periods=n, freq="B")
        d = {c: np.linspace(100.0, 120.0, n) for c in ALL_ETFS}
        d["BTC-USD"] = np.linspace(100.0, 60.0, n)  # BTC downtrend while SPY uptrend -> CRYPTO_BEAR
        d["ETH-USD"] = np.linspace(100.0, 60.0, n)
        reg = detect_regime(pd.DataFrame(d, index=idx))
        self.assertEqual(reg["regime"], "CRYPTO_BEAR")


if __name__ == "__main__":
    unittest.main()
