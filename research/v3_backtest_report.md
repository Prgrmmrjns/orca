# Orca v3 — Out-of-Sample Backtest Report

- **Full window:** `2020-04-01 -> 2026-11-25` · **Holdout window:** `2024-01-01 -> 2026-11-25`
- **Execution:** strictly `t+1` close lag; ETFs `10 bps` RT; Kraken perps `5 bps` taker + `5–15 bps` slip/side + real hourly funding.
- **LLM usage:** None (`$0`).

## Deployed Books Performance

| Book / Benchmark | Full CAGR | Full Sharpe | Full MaxDD | Holdout CAGR | Holdout Sharpe | Holdout MaxDD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_weather_combo` | +18.2% | +1.66 | -13.1% | +15.2% | +1.51 | -8.6% |
| `dual_momentum_btc` | +23.5% | +1.43 | -16.0% | +22.4% | +1.35 | -14.3% |
| `dual_momentum_etf` | +15.0% | +1.08 | -14.8% | +17.6% | +1.18 | -14.3% |
| `multi_asset_tsmom` | +7.0% | +1.08 | -9.4% | +8.6% | +1.20 | -4.8% |
| `funding_carry_ls` | +20.2% | +0.91 | -28.2% | +10.4% | +0.61 | -14.0% |
| `SPY` | +18.2% | +1.04 | -24.5% | +16.5% | +1.03 | -18.8% |
| `BTC` | +40.1% | +0.88 | -76.6% | +13.3% | +0.50 | -53.1% |

## Rejected Strategies

| Candidate | Observed OOS Result | Reason Rejected |
| --- | --- | --- |
| LowRisk / Anti-Lottery L/S (standalone) | -32.1%/yr, -81.2% MaxDD in 2020-2023 (despite +4.1%/yr in 2024-2026) | Failed in-sample regime check; shorting high-beta alts in bull runs crushed equity. |
| Liquid Stock Shock-Down Short (miss_short proxy) | -8.2% to -34.0%/yr across 2019-2026 on 60 liquid US large caps | Nov 2026 17-trade win was small-sample/microcap noise; negative EV after 20 bps + borrow. |
| Binance Delisting Event Trades | Only 2 matches in 250 announcements across 20 liquid Kraken perps | Sample size far too small for an automated strategy book. |
| Antonacci GEM (SPY / VGK / EEM / SHY) | +0.5%/yr, Sharpe 0.12, -39.5% MaxDD in 2018-2023 | Single-winner switching whipsawed badly in 2018-2023; strictly dominated by Top-3 Multi-Asset DualMom. |
| LLM Headline Trading (Claude Haiku / Opus) | -0.5%/trade in Prompt Lab (n=59, holdout t=-1.7) + API fees | Public RSS/Telegram latency (30s-2.5m) cannot beat 20 bps perp round-trip costs. |
