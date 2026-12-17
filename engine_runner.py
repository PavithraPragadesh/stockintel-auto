import os
import re
import json
import math
import time
import uuid
import requests
import numpy as np
import pandas as pd
from datetime import datetime
import pytz

from db_manager import DatabaseManager
from broker_feed import MarketDataFeed, SIP_ETF_INSTRUMENTS, BOND_DEBT_INSTRUMENTS

IST = pytz.timezone("Asia/Kolkata")
INITIAL_CAPITAL = 100000.0
MAX_OPEN_TRADES = 6
MAX_NEW_TRADES_PER_DAY = 2
MAX_TRADES_PER_SECTOR = 2
MIN_CASH_RESERVE = 30000.0
DAILY_DRAWDOWN_LIMIT_PCT = -2.5
NIFTY_CRASH_THRESHOLD_PCT = -1.0


def safe_float(val, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def get_ist_now() -> datetime:
    return datetime.now(IST)


def check_market_status(now_ist: datetime) -> str:
    if now_ist.weekday() >= 5:
        return "WEEKEND_CLOSED"
    mins = now_ist.hour * 60 + now_ist.minute
    if 9 * 60 <= mins < 9 * 60 + 15:
        return "PRE_OPEN"
    if 9 * 60 + 15 <= mins <= 15 * 60 + 30:
        return "LIVE_MARKET"
    if 15 * 60 + 30 < mins <= 16 * 60 + 15:
        return "POST_MARKET_EOD"
    return "AFTER_HOURS"


def compute_indicators(df: pd.DataFrame) -> dict:
    close = df["Close"].astype(float).ffill().bfill()
    high = df["High"].astype(float).ffill().bfill()
    low = df["Low"].astype(float).ffill().bfill()
    vol = df["Volume"].astype(float).fillna(0.0)

    ltp = safe_float(close.iloc[-1], 0.0)
    prev_close = safe_float(close.iloc[-2], ltp) if len(close) >= 2 else ltp
    change_pct = ((ltp - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    rsi = safe_float(rsi_series.iloc[-1], 50.0)

    ema20 = safe_float(close.ewm(span=20, adjust=False).mean().iloc[-1], ltp)
    ema50 = safe_float(close.ewm(span=50, adjust=False).mean().iloc[-1], ltp)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = safe_float((macd - signal).iloc[-1], 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = safe_float(tr.rolling(14).mean().iloc[-1], 0.0)
    if atr <= 0:
        atr = ltp * 0.015

    avg_vol20 = safe_float(vol.tail(20).mean(), 0.0)
    curr_vol = safe_float(vol.iloc[-1], 0.0)
    vol_ratio = (curr_vol / avg_vol20) if avg_vol20 > 0 else 1.0

    high20 = safe_float(high.tail(20).max(), ltp)
    low20 = safe_float(low.tail(20).min(), ltp)
    range_pos = ((ltp - low20) / (high20 - low20)) if high20 > low20 else 0.5

    return {
        "ltp": round(ltp, 2),
        "prev_close": round(prev_close, 2),
        "change_pct": round(change_pct, 2),
        "rsi": round(rsi, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "macd_hist": round(macd_hist, 3),
        "atr": round(atr, 2),
        "vol_ratio": round(vol_ratio, 2),
        "range_pos": round(range_pos, 3),
    }


def ml_win_probability(ind: dict, delivery_pct: float) -> float:
    z = -0.35
    if ind["ltp"] > ind["ema20"]:
        z += 0.45
    if ind["ema20"] > ind["ema50"]:
        z += 0.35
    if 48 <= ind["rsi"] <= 66:
        z += 0.50
    elif ind["rsi"] > 75:
        z -= 0.50
    elif ind["rsi"] < 32:
        z += 0.25
    if ind["macd_hist"] > 0:
        z += 0.40
    if ind["vol_ratio"] >= 1.35:
        z += 0.40
    if delivery_pct >= 50.0:
        z += 0.35

    prob = 1.0 / (1.0 + math.exp(-z))
    return round(min(max(prob * 100.0, 35.0), 92.0), 1)


def extract_json_object(text: str) -> dict:
    if not text:
        return {}
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except Exception:
        return {}


class MultiAgentDebateEngine:
    def __init__(self):
        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if self.groq_key and self.gemini_key:
            self.mode = "Groq (Bull) + Gemini (Bear)"
        elif self.gemini_key:
            self.mode = "Gemini Dual (Bull + Bear)"
        elif self.groq_key:
            self.mode = "Groq Dual (Bull + Bear)"
        else:
            self.mode = "Quant + ML Fallback"

    def _call_groq(self, prompt: str) -> dict:
        if not self.groq_key:
            return {}
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.groq_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 300,
                },
                timeout=15,
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                return extract_json_object(content)
        except Exception as exc:
            print(f"[AI WARNING] Groq call failed, switching to Gemini fallback: {exc}")
        return {}

    def _call_gemini(self, prompt: str) -> dict:
        if not self.gemini_key:
            return {}
        for model in ("gemini-2.5-flash", "gemini-2.0-flash"):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.gemini_key}"
                resp = requests.post(
                    url,
                    headers={"Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 350},
                    },
                    timeout=18,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts)
                    parsed = extract_json_object(text)
                    if parsed:
                        return parsed
            except Exception as exc:
                print(f"[AI WARNING] Gemini ({model}) call failed: {exc}")
        return {}

    def evaluate_candidate(self, candidate: dict) -> dict:
        sym = candidate["symbol"]
        mod = candidate["module"]
        ltp = candidate["ltp"]
        rsi = candidate["rsi"]
        vol_r = candidate["volume_ratio"]
        chg = candidate["change_pct"]
        ml_p = candidate["ml_win_prob"]
        deliv = candidate["delivery_pct"]

        bull_prompt = (
            f"You are an Indian NSE equity Bull Analyst. Analyze {sym} ({mod}): "
            f"LTP=₹{ltp}, Change={chg}%, RSI={rsi}, VolumeRatio={vol_r}x, Delivery={deliv}%, ML_Prob={ml_p}%. "
            f'Return ONLY valid JSON: {{"bull_score": <int 40-95>, "bull_thesis": "<concise 15-word bullish catalyst>"}}'
        )
        bear_prompt = (
            f"You are an Indian NSE equity Risk/Bear Analyst. Critique {sym} ({mod}): "
            f"LTP=₹{ltp}, Change={chg}%, RSI={rsi}, VolumeRatio={vol_r}x, Delivery={deliv}%, ML_Prob={ml_p}%. "
            f'Return ONLY valid JSON: {{"bear_score": <int 20-85>, "bear_risk": "<concise 15-word downside risk>"}}'
        )

        bull_res = self._call_groq(bull_prompt) if self.groq_key else {}
        if not bull_res and self.gemini_key:
            bull_res = self._call_gemini(bull_prompt)

        bear_res = self._call_gemini(bear_prompt) if self.gemini_key else {}
        if not bear_res and self.groq_key:
            bear_res = self._call_groq(bear_prompt)

        bull_score = int(bull_res.get("bull_score", min(92, max(52, int(ml_p + (8 if vol_r > 1.3 else 0))))))
        bear_score = int(bear_res.get("bear_score", max(25, min(75, int(100 - ml_p + (10 if rsi > 72 else 0))))))
        bull_thesis = str(bull_res.get(
            "bull_thesis",
            f"Trading above key EMA with {vol_r}x volume surge and {ml_p}% ML momentum alignment."
        ))[:160]
        bear_risk = str(bear_res.get(
            "bear_risk",
            f"Watch intraday volatility near resistance if RSI ({rsi}) cools or broad Nifty weakens."
        ))[:160]

        final_score = int(round((bull_score * 0.45) + ((100 - bear_score) * 0.30) + (ml_p * 0.25)))
        final_score = max(1, min(99, final_score))

        if final_score >= 78:
            verdict = "STRONG BUY"
        elif final_score >= 66:
            verdict = "BUY"
        elif final_score >= 52:
            verdict = "HOLD"
        else:
            verdict = "AVOID"

        return {
            "bull_score": bull_score,
            "bear_score": bear_score,
            "final_score": final_score,
            "verdict": verdict,
            "bull_thesis": bull_thesis,
            "bear_risk": bear_risk,
        }


def atomic_write_json(filepath: str, payload: dict):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    tmp_path = f"{filepath}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, filepath)


def load_existing_trades_fallback(json_path: str) -> list:
    if not os.path.exists(json_path):
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("paper_trades", [])
    except Exception:
        return []


def run_engine():
    now_ist = get_ist_now()
    ist_str = now_ist.strftime("%d %b %Y, %I:%M %p IST")
    today_date_label = now_ist.strftime("%d %b %Y")
    today_str = now_ist.strftime("%Y-%m-%d")
    market_status = check_market_status(now_ist)

    dispatch_mode = os.getenv("DISPATCH_MODE", "auto").strip().lower()
    target_close_id = os.getenv("TARGET_TRADE_ID", "").strip()

    print(f"=== StockIntel Auto v4.1 Pro (Upgraded) | {ist_str} | Status: {market_status} | Mode: {dispatch_mode} ===")

    db = DatabaseManager()
    db_ok = db.init_schema()

    feed = MarketDataFeed()
    ai_engine = MultiAgentDebateEngine()

    trades = db.load_paper_trades() if db_ok else []
    if not trades:
        trades = load_existing_trades_fallback("docs/data.json")

    if dispatch_mode == "close_trade" and target_close_id:
        for t in trades:
            if t["trade_id"] == target_close_id and t["status"] == "OPEN":
                t["status"] = "CLOSED"
                t["close_reason"] = "MANUAL_DASHBOARD_CLOSE"
                t["closed_at"] = ist_str
                print(f"[TRADE] Manually closed trade {target_close_id} ({t['symbol']}).")

    universe = feed.fetch_nifty500_universe(max_symbols=250)
    fii_dii = feed.fetch_fii_dii_activity()
    delivery_map = feed.fetch_nse_delivery_map()
    meta_lookup = {u[0]: (u[1], u[2]) for u in universe}

    # Include BOTH open AND closed trade symbols so Sold Shares show live Today's Price
    all_symbols = [u[0] for u in universe]
    etf_symbols = [x[0] for x in SIP_ETF_INSTRUMENTS] + [x[0] for x in BOND_DEBT_INSTRUMENTS]
    all_trade_symbols = [t["symbol"] for t in trades[:60]]
    fetch_list = list(dict.fromkeys(all_symbols + etf_symbols + all_trade_symbols))

    ohlcv_map = feed.download_batch_ohlcv(fetch_list, period="3mo", interval="1d")
    print(f"[FEED] Downloaded valid OHLCV history for {len(ohlcv_map)} / {len(fetch_list)} symbols.")

    # Nifty 50 Trend Guard (via NIFTYBEES)
    nifty_change_pct = 0.0
    if "NIFTYBEES" in ohlcv_map and len(ohlcv_map["NIFTYBEES"]) >= 2:
        nifty_change_pct = compute_indicators(ohlcv_map["NIFTYBEES"])["change_pct"]
    nifty_trend_guard = nifty_change_pct <= NIFTY_CRASH_THRESHOLD_PCT
    if nifty_trend_guard:
        print(f"[RISK GUARD] Nifty Trend Guard ACTIVE (NIFTYBEES {nifty_change_pct:+.2f}%). Pausing new buys.")

    # Auto Trailing Stop-Loss + Sold Shares Today's Price Update
    is_eod_squareoff = (now_ist.hour == 15 and now_ist.minute >= 15) or now_ist.hour > 15
    for t in trades:
        sym = t["symbol"]
        if not t.get("sector"):
            t["sector"] = meta_lookup.get(sym, (sym, "Equity"))[1]

        entry_px = safe_float(t.get("entry_price"), 0.0)
        fallback_px = safe_float(t.get("current_price"), entry_px)
        if sym in ohlcv_map:
            valid_closes = ohlcv_map[sym]["Close"].dropna()
            latest_px = round(safe_float(valid_closes.iloc[-1], fallback_px), 2) if len(valid_closes) > 0 else fallback_px
        else:
            latest_px = fallback_px

        t["todays_price"] = latest_px

        if t["status"] != "OPEN":
            t["pnl"] = round(safe_float(t.get("pnl"), 0.0), 2)
            t["pnl_pct"] = round(safe_float(t.get("pnl_pct"), 0.0), 2)
            continue

        t["current_price"] = latest_px
        curr_sl = safe_float(t.get("stop_loss"), 0.0)
        qty = int(safe_float(t.get("qty"), 0))
        pnl = round((latest_px - entry_px) * qty, 2)
        pnl_pct = round(((latest_px - entry_px) / entry_px) * 100.0, 2) if entry_px > 0 else 0.0
        t["pnl"] = pnl
        t["pnl_pct"] = pnl_pct

        if pnl_pct >= 5.0:
            trailed_sl = round(latest_px * 0.975, 2)
            if trailed_sl > curr_sl:
                t["stop_loss"] = trailed_sl
                curr_sl = trailed_sl
                print(f"[TRAILING SL] {sym} (+{pnl_pct}%): SL trailed up to ₹{curr_sl}")
        elif pnl_pct >= 3.0:
            be_sl = round(entry_px * 1.002, 2)
            if be_sl > curr_sl:
                t["stop_loss"] = be_sl
                curr_sl = be_sl
                print(f"[TRAILING SL] {sym} (+{pnl_pct}%): SL locked at breakeven ₹{curr_sl}")

        if latest_px >= safe_float(t.get("target_price"), float("inf")):
            t["status"] = "CLOSED"
            t["close_reason"] = "TARGET_HIT"
            t["closed_at"] = ist_str
        elif latest_px <= curr_sl:
            t["status"] = "CLOSED"
            t["close_reason"] = "TRAILING_SL_HIT" if curr_sl >= entry_px else "STOP_LOSS_HIT"
            t["closed_at"] = ist_str
        elif t["module"] == "INTRADAY" and is_eod_squareoff:
            t["status"] = "CLOSED"
            t["close_reason"] = "EOD_315PM_SQUAREOFF"
            t["closed_at"] = ist_str

    # Stricter Stage-1 Quality Filter
    stage1_candidates = []
    for sym in all_symbols:
        df = ohlcv_map.get(sym)
        if df is None or len(df) < 20:
            continue
        ind = compute_indicators(df)
        ltp = ind["ltp"]
        if ltp < 40 or ltp > 15000:
            continue

        deliv_pct = delivery_map.get(sym, round(42.0 + min(25.0, ind["vol_ratio"] * 8.0), 1))
        name, sector = meta_lookup.get(sym, (sym, "Equity"))

        is_intraday = (
            ind["vol_ratio"] >= 1.5
            and 50 <= ind["rsi"] <= 68
            and ind["change_pct"] > 0.6
            and ind["ltp"] > ind["ema20"]
            and ind["macd_hist"] > 0
        )
        is_delivery = (
            ind["ltp"] > ind["ema20"]
            and ind["ema20"] > ind["ema50"]
            and 48 <= ind["rsi"] <= 64
            and ind["vol_ratio"] >= 1.15
            and ind["macd_hist"] > 0
            and deliv_pct >= 45.0
        )

        if not (is_intraday or is_delivery):
            continue

        module = "INTRADAY" if is_intraday else "DELIVERY"
        ml_prob = ml_win_probability(ind, deliv_pct)

        if module == "INTRADAY":
            target_px = round(ltp + max(ind["atr"] * 1.4, ltp * 0.015), 2)
            sl_px = round(ltp - max(ind["atr"] * 0.85, ltp * 0.009), 2)
        else:
            target_px = round(ltp + max(ind["atr"] * 2.8, ltp * 0.045), 2)
            sl_px = round(ltp - max(ind["atr"] * 1.5, ltp * 0.022), 2)

        stage1_candidates.append({
            "symbol": sym,
            "company_name": name,
            "sector": sector,
            "module": module,
            "ltp": ltp,
            "change_pct": ind["change_pct"],
            "delivery_pct": deliv_pct,
            "rsi": ind["rsi"],
            "volume_ratio": ind["vol_ratio"],
            "ml_win_prob": ml_prob,
            "entry_price": ltp,
            "target_price": target_px,
            "stop_loss": sl_px,
        })

    stage1_candidates.sort(key=lambda x: (x["ml_win_prob"], x["volume_ratio"], x["delivery_pct"]), reverse=True)
    top_shortlist = stage1_candidates[:8]

    final_signals = []
    for cand in top_shortlist:
        debate = ai_engine.evaluate_candidate(cand)
        cand.update(debate)
        final_signals.append(cand)

    for sym, name, sector in SIP_ETF_INSTRUMENTS[:2]:
        df = ohlcv_map.get(sym)
        if df is not None and len(df) >= 15:
            ind = compute_indicators(df)
            ltp = ind["ltp"]
            final_signals.append({
                "symbol": sym,
                "company_name": name,
                "sector": sector,
                "module": "SIP_MF",
                "ltp": ltp,
                "change_pct": ind["change_pct"],
                "delivery_pct": 85.0,
                "rsi": ind["rsi"],
                "volume_ratio": ind["vol_ratio"],
                "ml_win_prob": 78.5,
                "bull_score": 82,
                "bear_score": 24,
                "final_score": 81,
                "verdict": "STRONG BUY",
                "entry_price": ltp,
                "target_price": round(ltp * 1.12, 2),
                "stop_loss": round(ltp * 0.94, 2),
                "bull_thesis": "Low-cost index compounding vehicle ideal for systematic monthly SIP accumulation.",
                "bear_risk": "Tracks broad Nifty index drawdown during global macro sell-offs.",
            })

    for sym, name, sector in BOND_DEBT_INSTRUMENTS[:2]:
        df = ohlcv_map.get(sym)
        if df is not None and len(df) >= 2:
            valid_closes = df["Close"].dropna()
            ltp = round(safe_float(valid_closes.iloc[-1], 1000.05), 2) if len(valid_closes) > 0 else 1000.05
        else:
            ltp = 1000.05
        chg = compute_indicators(df)["change_pct"] if (df is not None and len(df) >= 15) else 0.02
        final_signals.append({
            "symbol": sym,
            "company_name": name,
            "sector": sector,
            "module": "BOND_DEBT",
            "ltp": ltp,
            "change_pct": chg,
            "delivery_pct": 99.0,
            "rsi": 52.0,
            "volume_ratio": 1.0,
            "ml_win_prob": 88.0,
            "bull_score": 85,
            "bear_score": 15,
            "final_score": 85,
            "verdict": "BUY",
            "entry_price": ltp,
            "target_price": round(ltp * 1.068, 2),
            "stop_loss": round(ltp * 0.985, 2),
            "bull_thesis": "Sovereign T-Bill/G-Sec backed capital preservation with ~6.8% annualized yield.",
            "bear_risk": "Minimal price upside; suited for parking idle cash between equity swings.",
        })

    realized_pnl = round(sum(safe_float(t.get("pnl")) for t in trades if t["status"] == "CLOSED"), 2)
    unrealized_pnl = round(sum(safe_float(t.get("pnl")) for t in trades if t["status"] == "OPEN"), 2)
    total_pnl = round(realized_pnl + unrealized_pnl, 2)
    daily_drawdown_pct = (total_pnl / INITIAL_CAPITAL) * 100.0

    open_trades = [t for t in trades if t["status"] == "OPEN"]
    open_symbols_set = {t["symbol"] for t in open_trades}
    sector_counts = {}
    for t in open_trades:
        sec_key = str(t.get("sector") or "Equity").strip().upper()
        sector_counts[sec_key] = sector_counts.get(sec_key, 0) + 1

    current_invested = sum(safe_float(t.get("entry_price")) * int(safe_float(t.get("qty"))) for t in open_trades)
    available_cash_now = (INITIAL_CAPITAL + total_pnl) - current_invested

    trades_opened_today = sum(1 for t in trades if str(t.get("opened_at", "")).startswith(today_date_label))
    circuit_breaker_active = (daily_drawdown_pct <= DAILY_DRAWDOWN_LIMIT_PCT) or nifty_trend_guard
    can_buy_now = (market_status == "LIVE_MARKET" or dispatch_mode == "force_scan")

    # Daily Buy Limit + 30% Cash Shield + Sector Limit Guard (Max 2/sector)
    if (
        not circuit_breaker_active
        and can_buy_now
        and len(open_trades) < MAX_OPEN_TRADES
        and dispatch_mode != "close_trade"
    ):
        for sig in final_signals:
            if len([t for t in trades if t["status"] == "OPEN"]) >= MAX_OPEN_TRADES:
                break
            if trades_opened_today >= MAX_NEW_TRADES_PER_DAY:
                print(f"[DAILY LIMIT] Reached max {MAX_NEW_TRADES_PER_DAY} new trades for today.")
                break
            if sig["verdict"] != "STRONG BUY" or sig["final_score"] < 78:
                continue
            if sig["symbol"] in open_symbols_set:
                continue
            if sig["module"] == "INTRADAY" and is_eod_squareoff:
                continue

            sec_key = str(sig.get("sector") or "Equity").strip().upper()
            if sector_counts.get(sec_key, 0) >= MAX_TRADES_PER_SECTOR:
                print(f"[SECTOR GUARD] Skipped {sig['symbol']} — already {MAX_TRADES_PER_SECTOR} open trades in {sec_key}.")
                continue

            alloc = 11000.0
            if (available_cash_now - alloc) < MIN_CASH_RESERVE:
                print(f"[CASH SHIELD] Preserving ₹{MIN_CASH_RESERVE:,.0f} cash reserve (Available: ₹{available_cash_now:,.0f}).")
                break

            entry_px_sig = safe_float(sig.get("entry_price"), 0.0)
            if entry_px_sig <= 0:
                continue

            qty = max(1, int(alloc // entry_px_sig))
            cost = round(qty * entry_px_sig, 2)
            new_trade = {
                "trade_id": f"PT-{uuid.uuid4().hex[:6].upper()}",
                "symbol": sig["symbol"],
                "company_name": sig["company_name"],
                "sector": sig.get("sector", "Equity"),
                "module": sig["module"],
                "side": "BUY",
                "qty": qty,
                "entry_price": entry_px_sig,
                "current_price": entry_px_sig,
                "todays_price": entry_px_sig,
                "target_price": sig["target_price"],
                "stop_loss": sig["stop_loss"],
                "pnl": 0.0,
                "pnl_pct": 0.0,
                "status": "OPEN",
                "close_reason": None,
                "opened_at": ist_str,
                "closed_at": None,
            }
            trades.insert(0, new_trade)
            open_symbols_set.add(sig["symbol"])
            sector_counts[sec_key] = sector_counts.get(sec_key, 0) + 1
            available_cash_now -= cost
            trades_opened_today += 1
            print(f"[PAPER TRADE] Opened {new_trade['trade_id']} | {sig['symbol']} ({sig['module']}) x {qty} @ ₹{entry_px_sig}")

    open_trades = [t for t in trades if t["status"] == "OPEN"]
    closed_trades = [t for t in trades if t["status"] == "CLOSED"]
    invested_amount = round(sum(safe_float(t.get("entry_price")) * int(safe_float(t.get("qty"))) for t in open_trades), 2)
    realized_pnl = round(sum(safe_float(t.get("pnl")) for t in closed_trades), 2)
    unrealized_pnl = round(sum(safe_float(t.get("pnl")) for t in open_trades), 2)
    total_pnl = round(realized_pnl + unrealized_pnl, 2)
    total_capital = round(INITIAL_CAPITAL + total_pnl, 2)

    wins = sum(1 for t in closed_trades if safe_float(t.get("pnl")) > 0)
    win_rate = round((wins / len(closed_trades)) * 100.0, 1) if closed_trades else (
        round(sum(1 for t in open_trades if safe_float(t.get("pnl")) >= 0) / len(open_trades) * 100.0, 1) if open_trades else 0.0
    )

    all_perf = [(t["symbol"], safe_float(t.get("pnl_pct")), safe_float(t.get("pnl"))) for t in trades]
    if all_perf:
        all_perf.sort(key=lambda x: x[1], reverse=True)
        top_gainer_sym, top_gainer_pct, top_gainer_pnl = all_perf[0]
    elif final_signals:
        best_sig = max(final_signals, key=lambda x: safe_float(x.get("change_pct")))
        top_gainer_sym, top_gainer_pct, top_gainer_pnl = best_sig["symbol"], safe_float(best_sig.get("change_pct")), 0.0
    else:
        top_gainer_sym, top_gainer_pct, top_gainer_pnl = "-", 0.0, 0.0

    avg_sig_score = int(np.mean([s["final_score"] for s in final_signals])) if final_signals else 60
    pnl_bonus = max(-15, min(20, int((safe_float(total_pnl) / INITIAL_CAPITAL) * 400)))
    daily_score = max(10, min(100, int(avg_sig_score * 0.75 + (win_rate * 0.25 if closed_trades else 15) + pnl_bonus)))

    summary = {
        "app_version": "StockIntel Auto v4.1 Pro",
        "ist_time_str": ist_str,
        "market_status": market_status,
        "ai_mode": ai_engine.mode,
        "db_connected": db_ok,
        "universe_count": len(all_symbols),
        "stage1_passed": len(stage1_candidates),
        "daily_score": daily_score,
        "circuit_breaker_active": circuit_breaker_active,
        "fii_net_cr": fii_dii["fii_net_cr"],
        "dii_net_cr": fii_dii["dii_net_cr"],
    }

    portfolio = {
        "initial_capital": INITIAL_CAPITAL,
        "total_capital": total_capital,
        "invested_amount": invested_amount,
        "available_cash": round(max(0.0, total_capital - invested_amount), 2),
        "realized_pnl": realized_pnl,
        "unrealized_pnl": unrealized_pnl,
        "total_pnl": total_pnl,
        "total_pnl_pct": round((total_pnl / INITIAL_CAPITAL) * 100.0, 2),
        "open_count": len(open_trades),
        "closed_count": len(closed_trades),
        "win_rate": win_rate,
        "top_gainer": top_gainer_sym,
        "top_gainer_pct": top_gainer_pct,
        "top_gainer_pnl": top_gainer_pnl,
    }

    history_row = {
        "trade_date": today_str,
        "total_capital": total_capital,
        "invested_amount": invested_amount,
        "realized_pnl": realized_pnl,
        "unrealized_pnl": unrealized_pnl,
        "total_pnl": total_pnl,
        "win_rate": win_rate,
        "daily_score": daily_score,
        "top_gainer": top_gainer_sym,
        "top_gainer_pct": top_gainer_pct,
    }

    if db_ok:
        db.upsert_paper_trades(trades)
        db.save_scan_and_history(summary, final_signals, history_row)
        history_list = db.load_daily_history(limit=30)
    else:
        history_list = [history_row]

    output_payload = {
        "summary": summary,
        "portfolio": portfolio,
        "signals": final_signals,
        "paper_trades": trades[:60],
        "daily_history": history_list,
    }

    atomic_write_json("docs/data.json", output_payload)
    print(f"[DONE] Exported docs/data.json | Signals: {len(final_signals)} | Open Trades: {len(open_trades)} | Total P&L: ₹{total_pnl}")


if __name__ == "__main__":
    run_engine()
