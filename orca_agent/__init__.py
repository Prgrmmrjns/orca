"""Orca Adaptive Learning Agent — 2023-2024 trained, 2025+ online-adapting meta-allocator."""
from __future__ import annotations

import os

START_CAPITAL_EUR = 1000.0
TOOL_IDS = [
    "sector_mom",
    "macro_trend_ls",
    "sector_mean_rev",
    "crypto_funding",
    "crypto_trend_ls",
    "hard_assets",
    "event_catalysts",
]


def require_paper() -> None:
    """Hard-fail if ORCA_MODE is anything other than 'paper'."""
    mode = os.environ.get("ORCA_MODE", "paper").strip().lower()
    if mode != "paper":
        raise RuntimeError(f"Orca Adaptive Agent is strictly paper-only (got ORCA_MODE={mode!r})")
