# StockIntel Auto v4.4 Pro

Zero-cost, 24/7 cloud-automated Nifty 500 market intelligence & paper-trading engine powered by **GitHub Actions + Neon PostgreSQL + GitHub Pages + Gemini / Groq Multi-Agent AI**.

## Architecture
- **`engine_runner.py`**: Quant/technical screening + bull/bear AI review, paper trading, and risk circuit breakers. The setup heuristic is not a trained probability model.
- **`broker_feed.py`**: NSE Nifty 500 universe fetcher, FII/DII & Delivery % collector, and rate-limit-safe chunked `yfinance` downloader.
- **`db_manager.py`**: Neon PostgreSQL connection sanitizer, retry handler, and scan-run / daily paper-trading history persistence.
- **`docs/index.html`**: Live GitHub Pages dashboard with **Scan Now**, trade **Close**, daily P&L history, and a **Scan History** view showing GitHub Actions run status, failed steps, overdue scheduled slots, score sources, and run metrics.
- **`.github/workflows/stockintel_v4.yml`**: GitHub Actions cron schedule during NSE market hours, a 4:00 PM IST end-of-day scoring run, and `workflow_dispatch` support for an external scheduler.

Paper-trading available cash is starting capital plus realized P&L minus open-trade cost basis; unrealized P&L affects equity, not spendable cash. New trades are skipped if their actual order cost would breach the cash reserve or exceed the per-trade allocation.

The displayed rule-based setup score is a heuristic, not a trained or calibrated win probability. Paper trades created before v4.4 are tagged as legacy so their results are not confused with the v4.4 evaluation cohort. Stop and target exits use completed 15-minute OHLC bars; if both barriers occur in one bar, the simulator assumes the stop happened first.

## Quick Setup
1. Add Repository Secrets (`Settings → Secrets and variables → Actions`):
   - `DATABASE_URL` (Neon PostgreSQL connection string)
   - `GEMINI_API_KEY` (Google AI Studio free key)
   - `GROQ_API_KEY` *(Optional — engine auto-switches to Gemini Dual mode if omitted)*
   - Gemini uses `gemini-3.5-flash-lite` with `gemini-3.6-flash` as its backup; scan-level API failure counts are written to `docs/data.json`.
2. Enable GitHub Pages (`Settings → Pages → Branch: main / Folder: /docs`).
3. Go to **Actions → StockIntel Auto v4 Pro → Run workflow** to execute your first scan!

## Schedule Reliability

The GitHub Actions schedule is best-effort and can be delayed or missed; do not use it as a guaranteed real-time stop monitor. The dashboard warns when signal data is stale, and **Scan History** reports actual runs and inferred overdue weekday slots; an absent run has no GitHub error log. Keep the built-in schedule enabled unless an independent scheduler on infrastructure you control has been configured and tested. Do not store a GitHub token in an unrelated third-party scheduling service.
