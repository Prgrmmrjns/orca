"""Orca v3 paper dashboard — zero LLM, zero DB, paper-only static JSON API."""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "public"
STATE_DIR = ROOT / "state" / "v3"

app = FastAPI(title="Orca v3 — Paper Trading")


def _require_paper() -> None:
    if os.environ.get("ORCA_MODE", "paper").strip().lower() != "paper":
        raise RuntimeError("Orca v3 is strictly paper-only")


def _read_json(path: Path, fallback: dict) -> dict:
    if not path.exists():
        return fallback
    return json.loads(path.read_text())


@app.get("/")
def index() -> FileResponse:
    return FileResponse(PUBLIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health() -> JSONResponse:
    _require_paper()
    return JSONResponse(
        {"ok": True, "mode": "paper", "version": "v3", "llm": False, "api_cost_usd": 0},
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/v3/state")
def v3_state() -> JSONResponse:
    _require_paper()
    payload = _read_json(
        STATE_DIR / "state.json",
        {"mode": "paper", "version": "v3", "books": {}, "error": "state.json missing"},
    )
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/v3/backtest")
def v3_backtest() -> JSONResponse:
    _require_paper()
    payload = _read_json(
        STATE_DIR / "backtest_summary.json",
        {"version": "v3", "error": "backtest_summary.json missing"},
    )
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/v3/events")
def v3_events() -> JSONResponse:
    _require_paper()
    payload = _read_json(
        STATE_DIR / "events_state.json",
        {"mode": "paper", "version": "v3-events", "positions": [], "recent_events": [], "error": "events_state.json missing"},
    )
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/v3/events/backtest")
def v3_events_backtest() -> JSONResponse:
    _require_paper()
    payload = _read_json(
        STATE_DIR / "events_backtest.json",
        {"version": "v3-events", "rules": [], "tariff_events": [], "error": "events_backtest.json missing"},
    )
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/v3/agent")
def v3_agent() -> JSONResponse:
    _require_paper()
    payload = _read_json(
        STATE_DIR / "agent_state.json",
        {"mode": "paper", "version": "v3-agent", "positions": [], "error": "agent_state.json missing"},
    )
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/v3/agent/backtest")
def v3_agent_backtest() -> JSONResponse:
    _require_paper()
    payload = _read_json(
        STATE_DIR / "agent_backtest.json",
        {"version": "v3-agent", "curves_weekly": [], "weight_history": [], "error": "agent_backtest.json missing"},
    )
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})
