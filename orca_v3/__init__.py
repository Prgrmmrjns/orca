"""Orca v3 — zero-LLM, fee-aware multi-book paper engine."""
from __future__ import annotations

import os

START_CAPITAL_EUR = 1000.0
BOOK_IDS = [
    "all_weather_combo",
    "dual_momentum_btc",
    "dual_momentum_etf",
    "multi_asset_tsmom",
    "funding_carry_ls",
]


def require_paper() -> None:
    """Hard-fail if ORCA_MODE is anything other than 'paper'."""
    mode = os.environ.get("ORCA_MODE", "paper").strip().lower()
    if mode != "paper":
        raise RuntimeError(f"Orca v3 is paper-only (got ORCA_MODE={mode!r})")
