# Orca Adaptive Learning Agent — Backtest Report

- **Initial Train Window:** `2023-01-01 -> 2024-12-31`
- **Strict OOS Online Adaptation Window:** `2025-01-01 -> 2026-11-25`
- **Rule:** Causal weekly updates using 70/30 blend of 60d-halflife EWMA Sharpe + expanding Sharpe, covariance-aware 15% portfolio vol targeting, and drawdown governor.

## Strict OOS Performance (2025–2026)

| Strategy / Benchmark | Train 23–24 Sharpe | OOS 25–26 CAGR | OOS Sharpe | OOS MaxDD | OOS Calmar |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adaptive_agent_15v` | +1.72 | +17.4% | +1.29 | -7.4% | 2.34 |
| `adaptive_agent_12v` | +1.72 | +14.8% | +1.36 | -5.9% | 2.52 |
| `static_equal_weight` | +0.64 | +11.5% | +1.78 | -3.1% | 3.71 |
| `SPY` | +1.85 | +12.4% | +0.75 | -18.8% | 0.66 |
| `BTC` | +1.92 | -20.6% | -0.34 | -53.1% | -0.39 |
| `sector_mom` | +0.55 | +20.4% | +1.02 | -15.7% | 1.31 |
| `macro_trend_ls` | -0.16 | +6.6% | +0.88 | -7.7% | 0.86 |
| `sector_mean_rev` | +0.30 | +19.9% | +1.18 | -13.4% | 1.48 |
| `crypto_funding` | +0.30 | +0.3% | +0.10 | -13.3% | 0.03 |
| `crypto_trend_ls` | +0.42 | +2.8% | +0.24 | -20.4% | 0.14 |
| `hard_assets` | -0.06 | +13.8% | +1.51 | -6.6% | 2.10 |
| `event_catalysts` | +0.32 | +10.7% | +0.76 | -13.4% | 0.80 |
