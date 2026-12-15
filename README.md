# StockIntel Auto v4.1 Pro

Zero-cost, 24/7 cloud-automated Nifty 500 market intelligence & paper-trading engine powered by **GitHub Actions + Neon PostgreSQL + GitHub Pages + Gemini / Groq Multi-Agent AI**.

## Architecture
- **`engine_runner.py`**: 2-Stage Funnel (Quant/Technical Filter + Calibrated ML Probability + Bull vs. Bear Multi-Agent AI Debate) + Automated Paper-Trading & Risk Circuit Breakers.
- **`broker_feed.py`**: NSE Nifty 500 universe fetcher, FII/DII & Delivery % collector, and rate-limit-safe chunked `yfinance` downloader.
- **`db_manager.py`**: Neon PostgreSQL connection sanitizer, retry handler, and daily paper-trading history persistence.
- **`docs/index.html`**: Uncluttered live dashboard hosted free on GitHub Pages with **Scan Now** and trade **Close** controls.
- **`.github/workflows/stockintel_v4.yml`**: Automated 30-minute cron schedule during NSE market hours (Mon–Fri, 9:15 AM – 3:45 PM IST).

## Quick Setup
1. Add Repository Secrets (`Settings → Secrets and variables → Actions`):
   - `DATABASE_URL` (Neon PostgreSQL connection string)
   - `GEMINI_API_KEY` (Google AI Studio free key)
   - `GROQ_API_KEY` *(Optional — engine auto-switches to Gemini Dual mode if omitted)*
2. Enable GitHub Pages (`Settings → Pages → Branch: main / Folder: /docs`).
3. Go to **Actions → StockIntel Auto v4 Pro → Run workflow** to execute your first scan!
