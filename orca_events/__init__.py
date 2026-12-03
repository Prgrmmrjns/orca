"""Orca Events — 3-stage corporate-shock & macro-tariff event engine (paper-only, zero Claude API)."""
from __future__ import annotations

import os

START_CAPITAL_EUR = 1000.0


def require_paper() -> None:
    """Hard-fail if ORCA_MODE is anything other than 'paper'."""
    mode = os.environ.get("ORCA_MODE", "paper").strip().lower()
    if mode != "paper":
        raise RuntimeError(f"Orca Events is strictly paper-only (got ORCA_MODE={mode!r})")
