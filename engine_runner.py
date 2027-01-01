import os
import re
import json
import math
import time
import uuid
import html
import urllib.parse
import xml.etree.ElementTree as ET
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, date
import pytz

from db_manager import DatabaseManager, parse_ist_label_ts
from broker_feed import (
    MarketDataFeed,
    SIP_ETF_INSTRUMENTS,
    BOND_DEBT_INSTRUMENTS,
    _normalize_single_df,
    extract_ticker_ohlcv,
)

IST = pytz.timezone("Asia/Kolkata")
INITIAL_CAPITAL = 100000.0
MAX_OPEN_TRADES = 6
MAX_NEW_TRADES_PER_DAY = 2
MAX_TRADES_PER_SECTOR = 2
MIN_CASH_RESERVE = 30000.0
DAILY_DRAWDOWN_LIMIT_PCT = -2.5
NIFTY_CRASH_THRESHOLD_PCT = -1.0
MIN_TURNOVER_CR = 3.0
MIN_RR_RATIO = 1.5

NEWS_RED_FLAGS = (
    "sebi ban", "fraud", "scam", "ed raid", "cbi ", "insolvency", "nclt",
    "default", "auditor resign", "cfo resign", "ceo resign", "downgrade",
    "pledge", "show cause", "penalty", "probe ", "raid ", "whistleblower"
)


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


def get_india_vix_regime() -> tuple:
    try:
        vix_df = yf.download("^INDIAVIX", period="5d", progress=False)
        if vix_df is None or vix_df.empty:
            return None, "UNKNOWN", False, 0.0
        close_col = vix_df["Close"]
        if isinstance(close_col, pd.DataFrame):
            close_col = close_col.iloc[:, 0]
        valid = close_col.dropna()
        if valid.empty:
            return None, "UNKNOWN", False, 0.0
        vix_val = round(safe_float(valid.iloc[-1], 0.0), 2)
        if vix_val <= 0:
            return None, "UNKNOWN", False, 0.0
        if vix_val > 20.0:
            return vix_val, "HIGH_FEAR", False, 0.0
        if vix_val >= 16.0:
            return vix_val, "ELEVATED", True, 0.5
        return vix_val, "NORMAL", True, 1.0
    except Exception as exc:
        print(f"[VIX WARNING] Could not fetch India VIX: {exc}")
        return None, "UNKNOWN", False, 0.0


def compute_indicators(df: pd.DataFrame) -> dict:
    close = df["Close"].astype(float).ffill().bfill()
    high = df["High"].astype(float).ffill().bfill()
    low = df["Low"].astype(float).ffill().bfill()
    open_s = df["Open"].astype(float).ffill().bfill() if "Open" in df.columns else close
    vol = df["Volume"].astype(float).fillna(0.0)

    n = len(close)
    ltp = safe_float(close.iloc[-1], 0.0)
    prev_close = safe_float(close.iloc[-2], ltp) if n >= 2 else ltp
    change_pct = ((ltp - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    c_21 = safe_float(close.iloc[-22], prev_close) if n >= 22 else safe_float(close.iloc[0], ltp)
    c_63 = safe_float(close.iloc[-64], c_21) if n >= 64 else safe_float(close.iloc[0], ltp)
    ret_21d = ((ltp - c_21) / c_21 * 100.0) if c_21 > 0 else 0.0
    ret_63d = ((ltp - c_63) / c_63 * 100.0) if c_63 > 0 else 0.0

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    rsi_series = rsi_series.where(loss != 0, np.where(gain > 0, 100.0, 50.0))
    rsi = safe_float(rsi_series.iloc[-1], 50.0)

    ema20 = safe_float(close.ewm(span=20, adjust=False).mean().iloc[-1], ltp)
    ema50 = safe_float(close.ewm(span=50, adjust=False).mean().iloc[-1], ltp)
    ema200_series = close.ewm(span=200, adjust=False).mean()
    ema200 = safe_float(ema200_series.iloc[-1], ltp)
    ema200_valid = n >= 200
    above_ema200 = ltp >= ema200 if ema200_valid else None
    dist_ema20_pct = ((ltp - ema20) / ema20 * 100.0) if ema20 > 0 else 0.0

    high_52w = safe_float(high.tail(252).max(), ltp)
    low_52w = safe_float(low.tail(252).min(), ltp)
    pct_from_52w_high = ((ltp - high_52w) / high_52w * 100.0) if high_52w > 0 else 0.0
    pct_above_52w_low = ((ltp - low_52w) / low_52w * 100.0) if low_52w > 0 else 0.0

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
    atr_pct = (atr / ltp * 100.0) if ltp > 0 else 1.5

    avg_vol20 = safe_float(vol.tail(20).mean(), 0.0)
    curr_vol = safe_float(vol.iloc[-1], 0.0)
    vol_ratio = (curr_vol / avg_vol20) if avg_vol20 > 0 else 1.0

    recent_chg = close.diff().tail(15)
    recent_vol = vol.tail(15)
    up_vols = recent_vol[recent_chg > 0]
    dn_vols = recent_vol[recent_chg < 0]
    up_mean = safe_float(up_vols.mean(), 0.0) if len(up_vols) > 0 else 0.0
    dn_mean = safe_float(dn_vols.mean(), 0.0) if len(dn_vols) > 0 else 0.0
    if dn_mean > 0 and up_mean > 0:
        accum_ratio = round(min(3.5, up_mean / dn_mean), 2)
    elif up_mean > 0:
        accum_ratio = 1.5
    else:
        accum_ratio = 1.0

    avg_turnover_cr = safe_float((close.tail(20) * vol.tail(20)).mean() / 1e7, 0.0)

    tp = (high + low + close) / 3.0
    vol5 = vol.tail(5)
    vol5_sum = safe_float(vol5.sum(), 0.0)
    vwap5 = safe_float((tp.tail(5) * vol5).sum() / vol5_sum, ltp) if vol5_sum > 0 else ltp

    high20 = safe_float(high.tail(20).max(), ltp)
    low20 = safe_float(low.tail(20).min(), ltp)
    range_pos = ((ltp - low20) / (high20 - low20)) if high20 > low20 else 0.5

    day_h = safe_float(high.iloc[-1], ltp)
    day_l = safe_float(low.iloc[-1], ltp)
    close_strength = ((ltp - day_l) / (day_h - day_l)) if day_h > day_l else 0.5
    is_green_body = ltp >= safe_float(open_s.iloc[-1], ltp)

    return {
        "ltp": round(ltp, 2),
        "prev_close": round(prev_close, 2),
        "change_pct": round(change_pct, 2),
        "ret_21d": round(ret_21d, 2),
        "ret_63d": round(ret_63d, 2),
        "rsi": round(rsi, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "ema200": round(ema200, 2),
        "ema200_valid": ema200_valid,
        "above_ema200": above_ema200,
        "dist_ema20_pct": round(dist_ema20_pct, 2),
        "pct_from_52w_high": round(pct_from_52w_high, 2),
        "pct_above_52w_low": round(pct_above_52w_low, 2),
        "macd_hist": round(macd_hist, 3),
        "atr": round(atr, 2),
        "atr_pct": round(atr_pct, 2),
        "vol_ratio": round(vol_ratio, 2),
        "accum_ratio": accum_ratio,
        "avg_turnover_cr": round(avg_turnover_cr, 2),
        "vwap5": round(vwap5, 2),
        "range_pos": round(range_pos, 3),
        "close_strength": round(close_strength, 2),
        "is_green_body": is_green_body,
    }


def fetch_intraday_15m_timing(symbols: list, now_ist: datetime = None) -> dict:
    results = {}
    if not symbols:
        return results
    now_ist = now_ist or get_ist_now()
    ns_tickers = [f"{s}.NS" for s in symbols]
    try:
        raw = yf.download(
            tickers=ns_tickers,
            period="5d",
            interval="15m",
            group_by="ticker",
            threads=True,
            progress=False,
            auto_adjust=True,
        )
        if raw is None or raw.empty:
            return results

        for ticker in ns_tickers:
            sym = ticker.replace(".NS", "")
            try:
                sub = extract_ticker_ohlcv(raw, ticker, allow_single=len(ns_tickers) == 1)
                sub = _normalize_single_df(sub)
                if sub.empty:
                    continue
                if len(sub) < 4:
                    continue

                timestamps = pd.DatetimeIndex(sub.index)
                timestamps_ist = (
                    timestamps.tz_localize(IST) if timestamps.tz is None
                    else timestamps.tz_convert(IST)
                )
                today_mask = np.asarray(timestamps_ist.date == now_ist.date())
                day_df = sub.loc[today_mask]
                now_timestamp = pd.Timestamp(now_ist)
                bars = []
                for position, (bar_time, row) in enumerate(sub.iterrows()):
                    bar_timestamp = normalize_ist_timestamp(bar_time)
                    if (
                        bar_timestamp is None
                        or timestamps_ist[position] + pd.Timedelta(minutes=15) > now_timestamp
                    ):
                        continue
                    bars.append({
                        "timestamp": bar_timestamp.isoformat(),
                        "open": round(safe_float(row["Open"]), 2),
                        "high": round(safe_float(row["High"]), 2),
                        "low": round(safe_float(row["Low"]), 2),
                        "close": round(safe_float(row["Close"]), 2),
                    })

                all_close = sub["Close"].astype(float)
                last_px = safe_float(all_close.iloc[-1], 0.0)
                if not today_mask.any() or len(day_df) < 2:
                    results[sym] = {
                        "passed": False,
                        "status": "No fresh current-session 15m data",
                        "ltp": round(last_px, 2),
                        "vwap_15m": 0.0,
                        "fade_from_high_pct": 0.0,
                        "bars": bars,
                    }
                    continue

                latest_bar = timestamps_ist[-1].to_pydatetime()
                stale_during_market = (
                    check_market_status(now_ist) == "LIVE_MARKET"
                    and (now_ist - latest_bar).total_seconds() > 45 * 60
                )
                c = day_df["Close"].astype(float)
                h = day_df["High"].astype(float)
                l = day_df["Low"].astype(float)
                v = day_df["Volume"].astype(float).fillna(0.0)
                last_px = safe_float(c.iloc[-1], last_px)
                day_high = safe_float(h.max(), last_px)
                tp = (h + l + c) / 3.0
                v_sum = safe_float(v.sum(), 0.0)
                vwap_15m = safe_float((tp * v).sum() / v_sum, last_px) if v_sum > 0 else safe_float(c.mean(), last_px)

                fade_pct = ((day_high - last_px) / day_high * 100.0) if day_high > 0 else 0.0
                above_vwap = last_px >= (vwap_15m * 0.996)
                not_fading = fade_pct <= 2.2

                recent_c = c.tail(4).values
                hard_dump = len(recent_c) >= 4 and (recent_c[-1] < recent_c[-2] < recent_c[-3] < recent_c[-4])

                passed = above_vwap and not_fading and (not hard_dump) and not stale_during_market
                if stale_during_market:
                    status = "Stale 15m data"
                elif passed:
                    status = "15m VWAP OK"
                elif not above_vwap:
                    status = "Below 15m VWAP"
                elif hard_dump:
                    status = "15m Selling Pressure"
                else:
                    status = f"Faded -{fade_pct:.1f}% from High"

                results[sym] = {
                    "passed": passed,
                    "status": status,
                    "ltp": round(last_px, 2),
                    "vwap_15m": round(vwap_15m, 2),
                    "fade_from_high_pct": round(fade_pct, 2),
                    "bars": bars,
                }
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                print(f"[15M TIMING WARNING] Could not process {sym}: {exc}")
                continue
    except Exception as exc:
        print(f"[15M TIMING INFO] Batch 15m check skipped: {exc}")
    return results


def fetch_google_news_headlines(symbol: str, company_name: str = "", max_items: int = 3) -> tuple:
    clean_co = re.sub(r"\b(Ltd\.?|Limited|India|Industries|Corporation|Corp\.?)\b", "", company_name or "", flags=re.I).strip()
    query_term = f'"{symbol}" OR "{clean_co}" NSE stock' if clean_co and len(clean_co) >= 4 else f'"{symbol}" NSE stock'
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query_term)}&hl=en-IN&gl=IN&ceid=IN:en"

    headlines = []
    red_flags = []
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; StockIntelBot/4.4)"},
            timeout=5,
        )
        if resp.status_code != 200 or not resp.text:
            print(f"[NEWS WARNING] RSS returned HTTP {resp.status_code} or an empty response for {symbol}.")
            return [], [], False

        root = ET.fromstring(resp.text)
        for item in root.findall(".//item")[:max_items]:
            title_el = item.find("title")
            pub_el = item.find("pubDate")
            if title_el is None or not title_el.text:
                continue
            title = html.unescape(title_el.text).strip()
            title = re.sub(r"\s+-\s+[^-]{2,35}$", "", title).strip()[:120]
            pub_short = ""
            if pub_el is not None and pub_el.text:
                parts = pub_el.text.strip().split(" ")
                if len(parts) >= 4:
                    pub_short = f" ({parts[1]} {parts[2]})"
            entry = f"{title}{pub_short}"
            headlines.append(entry)

            low_t = title.lower()
            for flag in NEWS_RED_FLAGS:
                if flag in low_t and flag.strip() not in red_flags:
                    red_flags.append(flag.strip())
    except Exception as exc:
        print(f"[NEWS WARNING] Could not fetch/parse headlines for {symbol}: {exc}")
        return [], [], False
    return headlines, red_flags, True


def check_fundamentals_and_earnings(symbol: str, known_sector: str = "Equity") -> tuple:
    metrics = {"roe_pct": None, "pe_ratio": None, "debt_eq": None, "fund_passed": 0, "fund_total": 0}
    try:
        ticker = yf.Ticker(f"{symbol}.NS")
        info = ticker.info or {}
        sector = info.get("sector") or known_sector or "Equity"

        try:
            cal = ticker.calendar
            earnings_dates = []
            if isinstance(cal, dict) and "Earnings Date" in cal:
                raw = cal["Earnings Date"]
                earnings_dates = raw if isinstance(raw, list) else [raw]
            elif hasattr(cal, "loc") and "Earnings Date" in cal.index:
                earnings_dates = list(cal.loc["Earnings Date"].values)

            today = get_ist_now().date()
            for ed in earnings_dates:
                if hasattr(ed, "date"):
                    ed = ed.date()
                if isinstance(ed, date):
                    days_left = (ed - today).days
                    if 0 <= days_left <= 2:
                        return False, f"Results in {days_left}d", sector, metrics
        except Exception as exc:
            print(f"[QUALITY INFO] Earnings calendar unavailable for {symbol}: {exc}")

        quote_type = str(info.get("quoteType") or "").upper()
        if quote_type == "ETF":
            return True, "ETF", sector, metrics

        checks_run = 0
        checks_passed = 0

        roe = info.get("returnOnEquity")
        if roe is not None and math.isfinite(safe_float(roe, float("nan"))):
            metrics["roe_pct"] = round(float(roe) * 100.0, 1)
            checks_run += 1
            if float(roe) >= 0.14:
                checks_passed += 1

        pe = info.get("trailingPE") or info.get("forwardPE")
        if pe is not None and math.isfinite(safe_float(pe, float("nan"))) and float(pe) > 0:
            metrics["pe_ratio"] = round(float(pe), 1)

        is_financial = "FINANCIAL" in str(sector).upper() or "BANK" in str(sector).upper()
        if not is_financial:
            d_e = info.get("debtToEquity")
            if d_e is not None and math.isfinite(safe_float(d_e, float("nan"))):
                metrics["debt_eq"] = round(float(d_e) / 100.0, 2)
                checks_run += 1
                if float(d_e) <= 120.0:
                    checks_passed += 1

        rev_g = info.get("revenueGrowth")
        earn_g = info.get("earningsQuarterlyGrowth")
        has_rev = rev_g is not None and math.isfinite(safe_float(rev_g, float("nan")))
        has_earn = earn_g is not None and math.isfinite(safe_float(earn_g, float("nan")))
        growth_ok = False
        if has_rev or has_earn:
            checks_run += 1
            if (has_rev and float(rev_g) > 0) or (has_earn and float(earn_g) > 0):
                checks_passed += 1
                growth_ok = True

        metrics["fund_passed"] = checks_passed
        metrics["fund_total"] = checks_run

        if metrics["pe_ratio"] is not None and metrics["pe_ratio"] > 105 and (has_earn and not growth_ok):
            return False, f"Bubble P/E ({metrics['pe_ratio']})", sector, metrics

        if checks_run >= 3 and checks_passed == 0:
            return False, "Weak Fund (0/3)", sector, metrics

        pe_tag = f" • P/E {metrics['pe_ratio']}" if metrics["pe_ratio"] else ""
        if checks_run == 0:
            return False, "Fundamentals unavailable", sector, metrics
        note = f"Fund {checks_passed}/{checks_run}{pe_tag}"
        return True, note, sector, metrics
    except Exception as exc:
        print(f"[QUALITY INFO] Skipped fundamental check for {symbol}: {exc}")
        return False, "Fundamentals unavailable", known_sector, metrics


def score_stage1_setup(ind: dict, rs_rank: int, rs_21d: float, deliv_pct: float, real_deliv: bool, module: str) -> int:
    score = 35.0
    if ind["ltp"] > ind["ema20"]:
        score += 8
    if ind["ema20"] > ind["ema50"]:
        score += 7
    if ind["ema200_valid"]:
        if ind["above_ema200"]:
            score += 7
        elif module == "DELIVERY":
            score -= 6

    if rs_rank >= 85:
        score += 14
    elif rs_rank >= 70:
        score += 10
    elif rs_rank >= 55:
        score += 5
    elif rs_rank < 40:
        score -= 8
    if rs_21d > 2.0:
        score += 4
    elif rs_21d < -2.0:
        score -= 5

    if 50 <= ind["rsi"] <= 66:
        score += 8
    elif 45 <= ind["rsi"] <= 72:
        score += 4
    elif ind["rsi"] > 76:
        score -= 10
    if ind["macd_hist"] > 0:
        score += 4

    if ind["vol_ratio"] >= 1.6:
        score += 8
    elif ind["vol_ratio"] >= 1.15:
        score += 5
    elif ind["vol_ratio"] < 0.75:
        score -= 4

    if ind["accum_ratio"] >= 1.25:
        score += 7
    elif ind["accum_ratio"] >= 1.0:
        score += 3
    elif ind["accum_ratio"] < 0.85:
        score -= 6

    if ind["ltp"] >= ind["vwap5"]:
        score += 4
    if ind["close_strength"] >= 0.65:
        score += 4
    elif ind["close_strength"] < 0.35:
        score -= 6
    if ind["pct_from_52w_high"] >= -18.0:
        score += 2
    if real_deliv and deliv_pct >= 48.0:
        score += 4

    if ind["dist_ema20_pct"] > 6.5:
        score -= 10
    elif ind["dist_ema20_pct"] > 4.5:
        score -= 4
    if ind["change_pct"] > 5.0:
        score -= 8

    return max(10, min(98, int(round(score))))


def build_quant_reason(ind: dict, rs_rank: int) -> str:
    reasons = []
    if ind["ltp"] <= ind["ema20"]:
        reasons.append("Below EMA20")
    elif ind["ema200_valid"] and not ind["above_ema200"]:
        reasons.append("Below EMA200")
    if ind["vol_ratio"] < 1.1:
        reasons.append(f"Quiet Vol ({ind['vol_ratio']}x)")
    if ind["dist_ema20_pct"] > 5.0:
        reasons.append("Slightly Extended")
    if ind["rsi"] > 68:
        reasons.append(f"High RSI ({ind['rsi']})")
    elif ind["rsi"] < 46:
        reasons.append(f"Base/Dip RSI ({ind['rsi']})")
    if ind["accum_ratio"] < 0.95:
        reasons.append("Mixed Volume Flow")
    if rs_rank >= 75 and not reasons:
        reasons.append("Strong RS Watchlist")
    elif not reasons:
        reasons.append("Developing Uptrend")
    return " • ".join(reasons[:2])


def heuristic_setup_score(ind: dict, delivery_pct: float, rs_rank: int, real_delivery: bool = False) -> float:
    z = -0.60
    if ind["ltp"] > ind["ema20"]:
        z += 0.35
    if ind["ema20"] > ind["ema50"]:
        z += 0.30
    if ind["ema200_valid"] and ind["above_ema200"]:
        z += 0.25
    if ind["ltp"] >= ind["vwap5"]:
        z += 0.20
    if 48 <= ind["rsi"] <= 66:
        z += 0.35
    elif ind["rsi"] > 74:
        z -= 0.55
    if ind["macd_hist"] > 0:
        z += 0.25
    if ind["vol_ratio"] >= 1.3:
        z += 0.30
    if ind["accum_ratio"] >= 1.15:
        z += 0.30
    elif ind["accum_ratio"] < 0.85:
        z -= 0.30
    if rs_rank >= 80:
        z += 0.45
    elif rs_rank >= 60:
        z += 0.25
    elif rs_rank < 45:
        z -= 0.35
    if ind["close_strength"] >= 0.65:
        z += 0.20
    if ind["dist_ema20_pct"] > 5.5:
        z -= 0.35
    if real_delivery and delivery_pct >= 50.0:
        z += 0.30

    score = 1.0 / (1.0 + math.exp(-z))
    return round(min(max(score * 100.0, 35.0), 91.0), 1)


def resolve_long_barrier_exit(bar_open: float, bar_high: float, bar_low: float,
                              stop_loss: float, target_price: float):
    stop_hit = bar_low <= stop_loss
    target_hit = bar_high >= target_price

    # If both barriers are touched in one candle, use the conservative stop-first outcome.
    if stop_hit:
        fill_price = bar_open if bar_open <= stop_loss else stop_loss
        return round(fill_price, 2), "STOP_LOSS_HIT"
    if target_hit:
        fill_price = bar_open if bar_open >= target_price else target_price
        return round(fill_price, 2), "TARGET_HIT"
    return None


def normalize_ist_timestamp(value):
    if value is None:
        return None
    try:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            return None
        return timestamp.tz_localize(IST) if timestamp.tzinfo is None else timestamp.tz_convert(IST)
    except (TypeError, ValueError):
        return None


def compute_dynamic_etf_signal(sym: str, name: str, sector: str, ind: dict, vix_val) -> dict:
    ltp = ind["ltp"]
    rsi = ind["rsi"]
    bull = 66
    bear = 28

    if rsi < 42:
        bull += 14
        bear -= 4
        thesis = f"Oversold SIP dip zone (RSI {rsi}); strong long-term index compounding entry."
    elif rsi <= 55:
        bull += 9
        thesis = f"Healthy accumulation zone (RSI {rsi}, {ind['pct_from_52w_high']}% from 52W high) for monthly SIP."
    elif rsi <= 68:
        bull += 4
        bear += 5
        thesis = f"Steady uptrend (above EMA20 ₹{ind['ema20']}); continue staggered SIP without lump-sum chasing."
    else:
        bull -= 4
        bear += 14
        thesis = f"Stretched near highs (RSI {rsi}); stick to small SIP tranches instead of lump-sum."

    if ind["ema200_valid"]:
        if ind["above_ema200"]:
            bull += 5
        else:
            bear += 8

    if vix_val and vix_val > 18:
        bear += 7
        risk = f"Elevated India VIX ({vix_val}) signals short-term index volatility; stagger SIP entries."
    else:
        risk = f"Broad Nifty drawdown risk if global cues weaken (current 21D return {ind['ret_21d']:+.1f}%)."

    bull = max(45, min(92, int(bull)))
    bear = max(16, min(65, int(bear)))
    heuristic_score = round(min(88.0, max(58.0, 74.0 + (52.0 - rsi) * 0.35)), 1)
    final_score = max(45, min(92, int(round(bull * 0.45 + (100 - bear) * 0.30 + heuristic_score * 0.25))))
    verdict = "STRONG BUY" if final_score >= 78 else ("BUY" if final_score >= 66 else "HOLD")

    return {
        "symbol": sym,
        "company_name": name,
        "sector": sector,
        "module": "SIP_MF",
        "ltp": ltp,
        "change_pct": ind["change_pct"],
        "delivery_pct": 85.0,
        "rsi": rsi,
        "volume_ratio": ind["vol_ratio"],
        "accum_ratio": ind["accum_ratio"],
        "rs_rank": 50,
        "rr_ratio": 2.0,
        "turnover_cr": ind["avg_turnover_cr"],
        "quality_note": "Index ETF",
        "intraday_timing": "SIP Core",
        "intraday_timing_passed": True,
        "news_headlines": [],
        "ml_win_prob": heuristic_score,
        "bull_score": bull,
        "bear_score": bear,
        "final_score": final_score,
        "verdict": verdict,
        "entry_price": ltp,
        "target_price": round(ltp * 1.12, 2),
        "stop_loss": round(ltp * 0.94, 2),
        "bull_thesis": thesis,
        "bear_risk": risk,
        "ai_verified": False,
        "ai_source": "rule_based",
    }


def compute_dynamic_bond_signal(sym: str, name: str, sector: str, df, vix_val, breadth_regime: str) -> dict:
    if df is None or len(df) < 15:
        print(f"[BOND INFO] Skipping {sym}: insufficient market data.")
        return None
    ind = compute_indicators(df)
    ltp = ind["ltp"]
    chg = ind["change_pct"]
    rsi = ind["rsi"]

    bull = 72
    bear = 22
    if vix_val and vix_val >= 16:
        bull += 10
        bear -= 4
    if breadth_regime == "WEAK":
        bull += 8
    elif breadth_regime == "STRONG":
        bull -= 4
        bear += 4
    if "LTGILT" in sym:
        bear += 5 if rsi > 60 else 0
        bull += 4 if rsi < 48 else 0

    bull = max(55, min(92, int(bull)))
    bear = max(12, min(45, int(bear)))
    heuristic_score = 86.0 if "LIQUID" in sym else 80.0
    final_score = max(58, min(92, int(round(bull * 0.45 + (100 - bear) * 0.30 + heuristic_score * 0.25))))
    verdict = "BUY" if final_score >= 66 else "HOLD"

    return {
        "symbol": sym,
        "company_name": name,
        "sector": sector,
        "module": "BOND_DEBT",
        "ltp": ltp,
        "change_pct": chg,
        "delivery_pct": 99.0,
        "rsi": rsi,
        "volume_ratio": 1.0,
        "accum_ratio": 1.0,
        "rs_rank": 50,
        "rr_ratio": 4.5,
        "turnover_cr": 0.0,
        "quality_note": "Sovereign Debt",
        "intraday_timing": "Hold 1M+",
        "intraday_timing_passed": True,
        "news_headlines": [],
        "ml_win_prob": heuristic_score,
        "bull_score": bull,
        "bear_score": bear,
        "final_score": final_score,
        "verdict": verdict,
        "entry_price": ltp,
        "target_price": round(ltp * 1.068, 2),
        "stop_loss": round(ltp * 0.985, 2),
        "bull_thesis": f"Sovereign T-Bill/G-Sec capital shield (~6.8% annualized yield); useful when breadth is {breadth_regime}.",
        "bear_risk": "Designed for 1M+ idle cash parking, not short-term trading gains.",
        "ai_verified": False,
        "ai_source": "rule_based",
    }


def extract_json_object(text: str) -> dict:
    if not text:
        return {}
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            parsed, _ = decoder.raw_decode(cleaned[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


class MultiAgentDebateEngine:
    def __init__(self):
        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.live_calls = 0
        self.partial_calls = 0
        self.fallback_calls = 0
        self.failure_counts = {}
        if self.groq_key and self.gemini_key:
            self.mode = "Groq (Bull) + Gemini (Bear)"
        elif self.gemini_key:
            self.mode = "Gemini Dual (Bull + Bear)"
        elif self.groq_key:
            self.mode = "Groq Dual (Bull + Bear)"
        else:
            self.mode = "Quant + Heuristic Fallback"

    def _record_failure(self, reason: str):
        self.failure_counts[reason] = self.failure_counts.get(reason, 0) + 1

    def _call_groq(self, prompt: str) -> dict:
        if not self.groq_key:
            return {}
        for attempt in range(2):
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
                        "temperature": 0.25,
                        "max_tokens": 450,
                        "response_format": {"type": "json_object"},
                    },
                    timeout=18,
                )
                if resp.status_code == 200:
                    content = resp.json()["choices"][0]["message"]["content"]
                    parsed = extract_json_object(content)
                    if parsed:
                        return parsed
                    self._record_failure("groq_invalid_json")
                elif resp.status_code == 429 and attempt == 0:
                    self._record_failure("groq_http_429")
                    time.sleep(3.0)
                    continue
                else:
                    self._record_failure(f"groq_http_{resp.status_code}")
                    print(f"[AI WARNING] Groq HTTP {resp.status_code}: {resp.text[:160]}")
            except requests.RequestException as exc:
                self._record_failure("groq_request_exception")
                print(f"[AI WARNING] Groq call failed: {exc}")
            except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                self._record_failure("groq_response_parse_exception")
                print(f"[AI WARNING] Groq call failed: {exc}")
            break
        return {}

    def _call_gemini(self, prompt: str, schema_props: dict = None, required_keys: list = None) -> dict:
        if not self.gemini_key:
            self._record_failure("gemini_key_missing")
            return {}
        model_configs = [
            ("gemini-3.5-flash-lite", 900),
            ("gemini-3.6-flash", 700),
        ]
        for model, max_tokens in model_configs:
            gen_cfg = {
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            }
            if schema_props:
                gen_cfg["responseSchema"] = {
                    "type": "OBJECT",
                    "properties": schema_props,
                    "required": required_keys or list(schema_props.keys()),
                }
            for attempt in range(2):
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                    resp = requests.post(
                        url,
                        headers={
                            "Content-Type": "application/json",
                            "x-goog-api-key": self.gemini_key,
                        },
                        json={
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": gen_cfg,
                        },
                        timeout=22,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        candidates = data.get("candidates") or []
                        if not candidates:
                            self._record_failure("gemini_empty_candidates")
                            block_reason = data.get("promptFeedback", {}).get("blockReason", "none")
                            print(f"[AI WARNING] Gemini ({model}) returned no candidates; blockReason={block_reason}.")
                            break
                        candidate = candidates[0]
                        parts = candidate.get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                        parsed = extract_json_object(text)
                        if parsed:
                            return parsed
                        self._record_failure("gemini_invalid_json")
                        finish_reason = candidate.get("finishReason", "unknown")
                        print(f"[AI WARNING] Gemini ({model}) returned no JSON object; finishReason={finish_reason}.")
                        break
                    elif resp.status_code == 429 and attempt == 0:
                        self._record_failure("gemini_http_429")
                        print(f"[AI INFO] Gemini ({model}) 429 rate-limit; cooling 4s before retry...")
                        time.sleep(4.0)
                        continue
                    else:
                        self._record_failure(f"gemini_http_{resp.status_code}")
                        print(f"[AI WARNING] Gemini ({model}) HTTP {resp.status_code}: {resp.text[:180]}")
                        break
                except requests.RequestException as exc:
                    self._record_failure("gemini_request_exception")
                    print(f"[AI WARNING] Gemini ({model}) call failed: {exc}")
                    break
                except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                    self._record_failure("gemini_response_parse_exception")
                    print(f"[AI WARNING] Gemini ({model}) response could not be parsed: {exc}")
                    break
                break
        return {}

    def evaluate_candidate(self, candidate: dict, market_ctx: dict) -> dict:
        sym = candidate["symbol"]
        mod = candidate["module"]
        ltp = candidate["ltp"]
        rsi = candidate["rsi"]
        vol_r = candidate["volume_ratio"]
        chg = candidate["change_pct"]
        heuristic_score = candidate["ml_win_prob"]
        deliv = candidate["delivery_pct"]
        dist_ema = candidate.get("dist_ema20_pct", 0.0)
        range_pos = candidate.get("range_pos", 0.5)
        turnover_cr = candidate.get("turnover_cr", 0.0)
        qual = candidate.get("quality_note", "N/A")
        rs_rank = candidate.get("rs_rank", 50)
        rs_21d = candidate.get("rs_21d", 0.0)
        accum = candidate.get("accum_ratio", 1.0)
        rr = candidate.get("rr_ratio", 1.8)
        timing_15m = candidate.get("intraday_timing", "N/A")
        q_score = candidate.get("quant_score", 65)
        headlines = candidate.get("news_headlines", [])
        red_flags = candidate.get("news_red_flags", [])

        news_str = (
            " | ".join(headlines[:3]) if headlines
            else "News feed unavailable; absence of headlines is not confirmed."
            if candidate.get("news_check_available") is False
            else "No recent breaking news."
        )
        flag_str = f"RED FLAGS DETECTED: {', '.join(red_flags)}" if red_flags else "None"

        context_str = (
            f"{sym} ({mod}, {candidate.get('sector', 'Equity')}): LTP=Rs.{ltp}, DayChg={chg:+.2f}%, "
            f"RSI={rsi}, QuantScore={q_score}/100, RS_Rank={rs_rank}/99 (1M Alpha vs Nifty={rs_21d:+.1f}%), "
            f"AboveEMA200={candidate.get('above_ema200', True)}, AccumRatio={accum}x, "
            f"DistEMA20={dist_ema:+.2f}%, 20DRangePos={range_pos:.2f}, VolRatio={vol_r}x, "
            f"Turnover=Rs.{turnover_cr}Cr, Delivery={deliv}%, R:R=1:{rr}, "
            f"15mTiming={timing_15m}, Fundamentals={qual}, "
            f"RuleBasedSetupScore={heuristic_score}/100 (heuristic, not a calibrated probability), "
            f"MarketBreadth={market_ctx.get('market_breadth_pct', 50)}% Above EMA20, "
            f"NiftyChg={market_ctx.get('nifty_change_pct', 0.0):+.2f}%, IndiaVIX={market_ctx.get('india_vix')}. "
            f"RecentNews=[{news_str}]. NewsRedFlags=[{flag_str}]"
        )

        bull_prompt = (
            f"You live and breathe the Indian NSE tape—no textbook fluff, no hype. "
            f"Hunt ONLY for real smart-money footing: rising volume on up-days (AccumRatio), "
            f"outperformance vs Nifty (RS_Rank), clean delivery, healthy pullback/breakout structure, "
            f"solid fundamentals, and fresh catalysts. Treat weak breadth or chasing (>3.5% up / near 20D high) "
            f"skeptically; reserve 80+ ONLY for rare high-conviction leaders. "
            f"Analyze: {context_str}. "
            f'Return ONLY JSON: {{"bull_score": <int 35-92>, "bull_thesis": "<crisp 18-word market-truth reason>"}}'
        )
        bear_prompt = (
            f"You are a cynical, battle-scarred NSE risk desk trader who assumes every breakout is a trap "
            f"until proven otherwise. Look for operator distribution, sell-on-news, retail FOMO chasing, "
            f"weak volume behind green candles, 15m fade/VWAP loss, resistance ceilings, fragile market breadth, "
            f"stretched valuation, or bad headlines. If NewsRedFlags exist or 15mTiming failed, assign bear_score >= 65. "
            f"First job: protect capital. Critique: {context_str}. "
            f'Return ONLY JSON: {{"bear_score": <int 22-92>, "bear_risk": "<crisp 18-word trap/downside risk>"}}'
        )
        bull_schema = {
            "bull_score": {"type": "INTEGER"},
            "bull_thesis": {"type": "STRING"},
        }
        bear_schema = {
            "bear_score": {"type": "INTEGER"},
            "bear_risk": {"type": "STRING"},
        }

        bull_res = {}
        bear_res = {}
        if self.groq_key and self.gemini_key:
            bull_res = self._call_groq(bull_prompt) or self._call_gemini(
                bull_prompt, bull_schema, ["bull_score", "bull_thesis"]
            )
            bear_res = self._call_gemini(
                bear_prompt, bear_schema, ["bear_score", "bear_risk"]
            ) or self._call_groq(bear_prompt)
        elif self.gemini_key:
            bull_res = self._call_gemini(
                bull_prompt, bull_schema, ["bull_score", "bull_thesis"]
            )
            time.sleep(0.7)
            bear_res = self._call_gemini(
                bear_prompt, bear_schema, ["bear_score", "bear_risk"]
            )
            time.sleep(0.8)
        elif self.groq_key:
            bull_res = self._call_groq(bull_prompt)
            bear_res = self._call_groq(bear_prompt)

        def valid_live_score(response: dict, key: str, minimum: int, maximum: int):
            try:
                score = int(float(response[key]))
            except (KeyError, TypeError, ValueError, OverflowError):
                return None
            return score if minimum <= score <= maximum else None

        live_bull_score = valid_live_score(bull_res, "bull_score", 35, 92)
        live_bear_score = valid_live_score(bear_res, "bear_score", 22, 92)
        if live_bull_score is not None and live_bear_score is None and self.gemini_key:
            rescue_bear = self._call_gemini(
                bear_prompt, bear_schema, ["bear_score", "bear_risk"]
            )
            live_bear_score = valid_live_score(rescue_bear, "bear_score", 22, 92)
            if rescue_bear:
                bear_res = {**bear_res, **rescue_bear}
        elif live_bear_score is not None and live_bull_score is None and self.gemini_key:
            rescue_bull = self._call_gemini(
                bull_prompt, bull_schema, ["bull_score", "bull_thesis"]
            )
            live_bull_score = valid_live_score(rescue_bull, "bull_score", 35, 92)
            if rescue_bull:
                bull_res = {**bull_res, **rescue_bull}
        used_live_ai = live_bull_score is not None or live_bear_score is not None
        fully_live_ai = live_bull_score is not None and live_bear_score is not None
        if (bull_res or bear_res) and not used_live_ai:
            self._record_failure("ai_invalid_score_payload")
        elif (live_bull_score is None) != (live_bear_score is None):
            self._record_failure("ai_partial_score_payload")
        if fully_live_ai:
            self.live_calls += 1
        elif used_live_ai:
            self.partial_calls += 1
        else:
            self.fallback_calls += 1

        default_bull = min(78, max(45, int(q_score * 0.6 + heuristic_score * 0.35)))
        default_bear = max(32, min(78, int(105 - q_score * 0.8 + (10 if rsi > 68 else 0) + (12 if red_flags else 0))))

        bull_score = live_bull_score if live_bull_score is not None else default_bull
        bear_score = live_bear_score if live_bear_score is not None else default_bear

        if red_flags:
            bear_score = max(bear_score, 72)
        if candidate.get("intraday_timing_passed") is False:
            bear_score = max(bear_score, 65)

        bull_thesis = str(bull_res.get(
            "bull_thesis",
            f"RS {rs_rank} setup (Quant {q_score}) with {accum}x accumulation, {vol_r}x volume ({qual})."
        ))[:175]
        bear_risk = str(bear_res.get(
            "bear_risk",
            f"Watch 20D resistance ({int(range_pos*100)}% range), 15m timing ({timing_15m}), and RSI {rsi}."
        ))[:175]

        final_score = int(round((bull_score * 0.40) + ((100 - bear_score) * 0.30) + (q_score * 0.15) + (heuristic_score * 0.15)))
        if not used_live_ai:
            final_score = min(final_score, 75)
        if red_flags:
            final_score = min(final_score, 50)
        final_score = max(1, min(99, final_score))

        if final_score >= 78 and bear_score <= 42 and not red_flags and candidate.get("intraday_timing_passed", True):
            verdict = "STRONG BUY"
        elif final_score >= 66 and not red_flags:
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
            "ai_verified": fully_live_ai,
            "ai_source": (
                "live_ai" if fully_live_ai
                else "partial_ai" if used_live_ai
                else "quant_fallback"
            ),
        }


def atomic_write_json(filepath: str, payload: dict):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    tmp_path = f"{filepath}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, filepath)


def load_existing_payload(json_path: str) -> dict:
    if not os.path.exists(json_path):
        return {}
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def run_engine():
    scan_start_ts = time.time()
    now_ist = get_ist_now()
    ist_str = now_ist.strftime("%d %b %Y, %I:%M %p IST")
    today_date_label = now_ist.strftime("%d %b %Y")
    today_str = now_ist.strftime("%Y-%m-%d")
    market_status = check_market_status(now_ist)
    mins_ist = now_ist.hour * 60 + now_ist.minute

    dispatch_mode = os.getenv("DISPATCH_MODE", "auto").strip().lower()
    target_close_id = os.getenv("TARGET_TRADE_ID", "").strip()

    print(f"=== StockIntel Auto v4.4 Pro (Bug-Fixed + 50-80 Watchlist) | {ist_str} | Status: {market_status} | Mode: {dispatch_mode} ===")

    prev_payload = load_existing_payload("docs/data.json")
    prev_summary = prev_payload.get("summary", {}) if isinstance(prev_payload, dict) else {}

    db = DatabaseManager()
    db_ok = db.init_schema()

    prev_json_count = int(prev_summary.get("scan_count_today", 0)) if prev_summary.get("scan_date") == today_str else 0
    db_today_count = db.get_today_scan_count(today_date_label) if db_ok else 0
    scan_count_today = max(prev_json_count, db_today_count) + 1

    feed = MarketDataFeed()
    ai_engine = MultiAgentDebateEngine()

    trades = db.load_paper_trades() if db_ok else []
    if not trades:
        trades = prev_payload.get("paper_trades", []) if isinstance(prev_payload, dict) else []

    # India VIX Regime
    india_vix, vix_regime, vix_allow_buys, vix_size_mult = get_india_vix_regime()
    print(f"[VIX] India VIX: {india_vix} | Regime: {vix_regime} | Size Multiplier: {vix_size_mult}x")

    universe = feed.fetch_nifty500_universe(max_symbols=250)
    fii_dii = feed.fetch_fii_dii_activity()
    delivery_map = feed.fetch_nse_delivery_map()
    meta_lookup = {u[0]: (u[1], u[2]) for u in universe}
    for sym, name, sec in SIP_ETF_INSTRUMENTS + BOND_DEBT_INSTRUMENTS:
        meta_lookup[sym] = (name, sec)

    all_symbols = [u[0] for u in universe]
    etf_symbols = [x[0] for x in SIP_ETF_INSTRUMENTS] + [x[0] for x in BOND_DEBT_INSTRUMENTS]
    all_trade_symbols = list({
        t["symbol"] for t in trades if t.get("status") == "OPEN"
    })
    fetch_list = list(dict.fromkeys(all_symbols + etf_symbols + all_trade_symbols))

    ohlcv_map = feed.download_batch_ohlcv(fetch_list, period="1y", interval="1d")
    print(f"[FEED] Downloaded 1Y OHLCV history for {len(ohlcv_map)} / {len(fetch_list)} symbols.")
    trade_timing_map = fetch_intraday_15m_timing(
        list({t["symbol"] for t in trades if t.get("status") == "OPEN"}),
        now_ist=now_ist,
    )

    # Nifty 50 Benchmark (via NIFTYBEES)
    nifty_change_pct = 0.0
    nifty_ret_21d = 0.0
    nifty_ret_63d = 0.0
    nifty_below_ema20 = False
    benchmark_df = ohlcv_map.get("NIFTYBEES")
    if benchmark_df is None or len(benchmark_df) < 25:
        try:
            raw_benchmark = yf.download("^NSEI", period="1y", progress=False, auto_adjust=True)
            benchmark_df = _normalize_single_df(raw_benchmark)
        except Exception as exc:
            print(f"[MARKET WARNING] Could not fetch Nifty benchmark: {exc}")
            benchmark_df = pd.DataFrame()
    nifty_benchmark_available = benchmark_df is not None and len(benchmark_df) >= 25
    if nifty_benchmark_available:
        nifty_ind = compute_indicators(benchmark_df)
        nifty_change_pct = nifty_ind["change_pct"]
        nifty_ret_21d = nifty_ind["ret_21d"]
        nifty_ret_63d = nifty_ind["ret_63d"]
        nifty_below_ema20 = nifty_ind["ltp"] < nifty_ind["ema20"]
    else:
        print("[MARKET WARNING] Nifty benchmark unavailable; RS ranking is neutral and new entries are blocked.")
    nifty_crash_guard = nifty_change_pct <= NIFTY_CRASH_THRESHOLD_PCT

    # Market Breadth & Relative Strength Percentile Rank (1-99)
    ind_cache = {}
    above_ema20_count = 0
    advancing_count = 0
    rs_composite_scores = {}

    for sym in all_symbols:
        df = ohlcv_map.get(sym)
        if df is None or len(df) < 30:
            continue
        ind = compute_indicators(df)
        ind_cache[sym] = ind
        if ind["ltp"] > ind["ema20"]:
            above_ema20_count += 1
        if ind["change_pct"] > 0:
            advancing_count += 1
        rs_21 = ind["ret_21d"] - nifty_ret_21d if nifty_benchmark_available else 0.0
        rs_63 = ind["ret_63d"] - nifty_ret_63d if nifty_benchmark_available else 0.0
        rs_composite_scores[sym] = (rs_21 * 0.60) + (rs_63 * 0.40)

    valid_univ_n = max(1, len(ind_cache))
    market_breadth_pct = round((above_ema20_count / valid_univ_n) * 100.0, 1)
    adv_pct = round((advancing_count / valid_univ_n) * 100.0, 1)
    if market_breadth_pct >= 55.0:
        breadth_regime = "STRONG"
    elif market_breadth_pct >= 38.0:
        breadth_regime = "NEUTRAL"
    else:
        breadth_regime = "WEAK"

    print(
        f"[MARKET REGIME] Breadth: {market_breadth_pct}% > EMA20 ({breadth_regime}) | "
        f"Advancing: {adv_pct}% | Nifty: {nifty_change_pct:+.2f}% (1M: {nifty_ret_21d:+.1f}%)"
    )

    rs_rank_map = {sym: 50 for sym in ind_cache}
    if nifty_benchmark_available:
        sorted_rs_syms = sorted(rs_composite_scores.keys(), key=lambda s: rs_composite_scores[s])
        total_rs_n = max(1, len(sorted_rs_syms))
        for i, sym in enumerate(sorted_rs_syms):
            rs_rank_map[sym] = max(1, min(99, int(round(((i + 1) / total_rs_n) * 99))))

    # Auto Trailing Stop-Loss + Sold Shares Today's Price Update
    is_eod_squareoff = mins_ist >= 15 * 60 + 15
    for t in trades:
        sym = t["symbol"]
        t["strategy_version"] = t.get("strategy_version") or "legacy"
        if not t.get("sector") or t.get("sector") == "Equity":
            t["sector"] = meta_lookup.get(sym, (sym, "Equity"))[1]

        entry_px = safe_float(t.get("entry_price"), 0.0)
        fallback_px = safe_float(t.get("current_price"), entry_px)
        if t["status"] != "OPEN":
            t["todays_price"] = fallback_px
            t["pnl"] = round(safe_float(t.get("pnl"), 0.0), 2)
            t["pnl_pct"] = round(safe_float(t.get("pnl_pct"), 0.0), 2)
            continue

        live_quote = trade_timing_map.get(sym)
        if not live_quote:
            if dispatch_mode == "close_trade" and t.get("trade_id") == target_close_id:
                print(f"[TRADE WARNING] Cannot close {sym}: no current-session 15m quote.")
            continue

        latest_px = safe_float(live_quote.get("ltp"), fallback_px)
        if latest_px <= 0:
            continue
        t["todays_price"] = latest_px
        qty = int(safe_float(t.get("qty"), 0))
        last_processed = normalize_ist_timestamp(t.get("last_processed_bar_at"))
        if last_processed is None:
            opened_ts = parse_ist_label_ts(t.get("opened_at", ""))
            if opened_ts > 0:
                last_processed = pd.Timestamp(opened_ts, unit="s", tz="UTC").tz_convert(IST)

        for bar in live_quote.get("bars", []):
            bar_timestamp = normalize_ist_timestamp(bar.get("timestamp"))
            if bar_timestamp is None or (last_processed is not None and bar_timestamp <= last_processed):
                continue
            if bar_timestamp + pd.Timedelta(minutes=15) > pd.Timestamp(now_ist):
                continue

            bar_open = safe_float(bar.get("open"), safe_float(bar.get("close"), latest_px))
            bar_high = safe_float(bar.get("high"), bar_open)
            bar_low = safe_float(bar.get("low"), bar_open)
            bar_close = safe_float(bar.get("close"), latest_px)
            curr_sl = safe_float(t.get("stop_loss"), 0.0)
            barrier_exit = resolve_long_barrier_exit(
                bar_open,
                bar_high,
                bar_low,
                curr_sl,
                safe_float(t.get("target_price"), float("inf")),
            )
            t["last_processed_bar_at"] = bar_timestamp.isoformat()
            last_processed = bar_timestamp

            if barrier_exit:
                exit_px, close_reason = barrier_exit
                if close_reason == "STOP_LOSS_HIT" and curr_sl >= entry_px:
                    close_reason = "TRAILING_SL_HIT"
                t["status"] = "CLOSED"
                t["close_reason"] = close_reason
                t["current_price"] = exit_px
                t["pnl"] = round((exit_px - entry_px) * qty, 2)
                t["pnl_pct"] = round(((exit_px - entry_px) / entry_px) * 100.0, 2) if entry_px > 0 else 0.0
                t["closed_at"] = (bar_timestamp + pd.Timedelta(minutes=15)).strftime("%d %b %Y, %I:%M %p IST")
                print(f"[TRADE] {close_reason}: {sym} filled at ₹{exit_px} from 15m OHLC.")
                break

            bar_pnl_pct = ((bar_close - entry_px) / entry_px) * 100.0 if entry_px > 0 else 0.0
            t["current_price"] = bar_close
            t["pnl"] = round((bar_close - entry_px) * qty, 2)
            t["pnl_pct"] = round(bar_pnl_pct, 2)
            if bar_pnl_pct >= 5.0:
                trailed_sl = round(bar_close * 0.975, 2)
                if trailed_sl > curr_sl:
                    t["stop_loss"] = trailed_sl
                    print(f"[TRAILING SL] {sym} (+{bar_pnl_pct:.2f}%): SL trailed to ₹{trailed_sl} for the next bar.")
            elif bar_pnl_pct >= 3.0:
                be_sl = round(entry_px * 1.002, 2)
                if be_sl > curr_sl:
                    t["stop_loss"] = be_sl
                    print(f"[TRAILING SL] {sym} (+{bar_pnl_pct:.2f}%): SL locked at ₹{be_sl} for the next bar.")

        if t["status"] != "OPEN":
            continue

        t["current_price"] = latest_px
        t["pnl"] = round((latest_px - entry_px) * qty, 2)
        t["pnl_pct"] = round(((latest_px - entry_px) / entry_px) * 100.0, 2) if entry_px > 0 else 0.0

        if dispatch_mode == "close_trade" and t["trade_id"] == target_close_id:
            t["status"] = "CLOSED"
            t["close_reason"] = "MANUAL_DASHBOARD_CLOSE"
            t["closed_at"] = ist_str
            print(f"[TRADE] Manually closed trade {target_close_id} ({sym}) at ₹{latest_px}; P&L ₹{t['pnl']}.")
        elif t["module"] == "INTRADAY" and is_eod_squareoff:
            t["status"] = "CLOSED"
            t["close_reason"] = "EOD_315PM_SQUAREOFF"
            t["closed_at"] = ist_str

    # Stage-1 Screening + Full Universe 50-80 Analyzed Capture
    intraday_pool = []
    delivery_pool = []
    quant_watchlist_50_80 = []

    for sym, ind in ind_cache.items():
        ltp = ind["ltp"]
        if ltp < 40 or ltp > 15000:
            continue

        rs_rank = rs_rank_map.get(sym, 50)
        rs_21d = round(ind["ret_21d"] - nifty_ret_21d, 2) if nifty_benchmark_available else 0.0
        rs_63d = round(ind["ret_63d"] - nifty_ret_63d, 2) if nifty_benchmark_available else 0.0
        real_deliv = sym in delivery_map
        deliv_pct = delivery_map[sym] if real_deliv else round(40.0 + min(22.0, ind["vol_ratio"] * 6.0), 1)
        name, sector = meta_lookup.get(sym, (sym, "Equity"))

        is_intraday = (
            ind["ltp"] > ind["ema20"]
            and ind["vol_ratio"] >= 1.25
            and 48 <= ind["rsi"] <= 73
            and 0.4 <= ind["change_pct"] <= 5.5
            and ind["close_strength"] >= 0.45
            and ind["macd_hist"] > -0.15
        )
        is_delivery = (
            ind["ltp"] > ind["ema20"]
            and ind["ema20"] >= ind["ema50"] * 0.995
            and 44 <= ind["rsi"] <= 68
            and -0.8 <= ind["change_pct"] <= 5.0
            and ind["macd_hist"] > -0.10
            and ind["accum_ratio"] >= 0.90
            and rs_rank >= 50
        )

        module = "INTRADAY" if (is_intraday and (ind["vol_ratio"] >= 1.45 or not is_delivery)) else "DELIVERY"
        q_score = score_stage1_setup(ind, rs_rank, rs_21d, deliv_pct, real_deliv, module)

        if module == "INTRADAY":
            target_px = round(ltp + max(ind["atr"] * 1.65, ltp * 0.017), 2)
            sl_px = round(ltp - max(ind["atr"] * 0.90, ltp * 0.009), 2)
        else:
            target_px = round(ltp + max(ind["atr"] * 2.8, ltp * 0.048), 2)
            sl_px = round(ltp - max(ind["atr"] * 1.45, ltp * 0.023), 2)

        risk = ltp - sl_px
        reward = target_px - ltp
        rr_ratio = round(reward / risk, 2) if risk > 0 else 0.0
        heuristic_score = heuristic_setup_score(ind, deliv_pct, rs_rank=rs_rank, real_delivery=real_deliv)

        # Capture liquid stocks analyzed in the 50 to 80 score band for separate Watchlist tab
        if ind["avg_turnover_cr"] >= MIN_TURNOVER_CR and 50 <= q_score <= 80:
            quant_watchlist_50_80.append({
                "symbol": sym,
                "company_name": name,
                "sector": sector,
                "module": module,
                "ltp": ltp,
                "change_pct": ind["change_pct"],
                "score": q_score,
                "verdict": "BUY WATCH" if q_score >= 70 else ("WATCH" if q_score >= 60 else "NEUTRAL"),
                "analysis_type": "Quant Screener",
                "rsi": ind["rsi"],
                "volume_ratio": ind["vol_ratio"],
                "accum_ratio": ind["accum_ratio"],
                "rs_rank": rs_rank,
                "rs_21d": rs_21d,
                "delivery_pct": deliv_pct,
                "turnover_cr": ind["avg_turnover_cr"],
                "rr_ratio": rr_ratio,
                "target_price": target_px,
                "stop_loss": sl_px,
                "ml_win_prob": heuristic_score,
                "reason": build_quant_reason(ind, rs_rank),
            })

        # Non-negotiable safety gates for Stage-1 AI Shortlist
        if ind["avg_turnover_cr"] < MIN_TURNOVER_CR or ind["atr_pct"] > 6.0:
            continue
        if ind["change_pct"] > 6.0 or ind["dist_ema20_pct"] > 7.5:
            continue
        if not (is_intraday or is_delivery) or q_score < 58 or rr_ratio < MIN_RR_RATIO:
            continue

        item = {
            "symbol": sym,
            "company_name": name,
            "sector": sector,
            "module": module,
            "ltp": ltp,
            "change_pct": ind["change_pct"],
            "delivery_pct": deliv_pct,
            "delivery_real": real_deliv,
            "rsi": ind["rsi"],
            "volume_ratio": ind["vol_ratio"],
            "accum_ratio": ind["accum_ratio"],
            "rs_rank": rs_rank,
            "rs_21d": rs_21d,
            "rs_63d": rs_63d,
            "above_ema200": ind["above_ema200"],
            "ema200_valid": ind["ema200_valid"],
            "pct_from_52w_high": ind["pct_from_52w_high"],
            "turnover_cr": ind["avg_turnover_cr"],
            "dist_ema20_pct": ind["dist_ema20_pct"],
            "range_pos": ind["range_pos"],
            "rr_ratio": rr_ratio,
            "quant_score": q_score,
            "ml_win_prob": heuristic_score,
            "entry_price": ltp,
            "target_price": target_px,
            "stop_loss": sl_px,
        }
        if module == "INTRADAY":
            intraday_pool.append(item)
        else:
            delivery_pool.append(item)

    intraday_pool.sort(key=lambda x: (x["quant_score"], x["volume_ratio"], x["rs_rank"]), reverse=True)
    delivery_pool.sort(key=lambda x: (x["quant_score"], x["rs_rank"], x["accum_ratio"]), reverse=True)
    stage1_total = len(intraday_pool) + len(delivery_pool)
    print(f"[STAGE-1] Passed: {stage1_total} (Intraday: {len(intraday_pool)}, Delivery: {len(delivery_pool)})")

    pre_shortlist = intraday_pool[:5] + delivery_pool[:7]
    if len(pre_shortlist) < 8:
        extras = [c for c in (intraday_pool[5:] + delivery_pool[7:])]
        extras.sort(key=lambda x: x["quant_score"], reverse=True)
        pre_shortlist.extend(extras[: max(0, 10 - len(pre_shortlist))])

    timing_15m_map = fetch_intraday_15m_timing([c["symbol"] for c in pre_shortlist], now_ist=now_ist)
    if market_status == "LIVE_MARKET" and not timing_15m_map:
        market_status = "MARKET_DATA_UNAVAILABLE"

    quality_shortlist = []
    quality_rejected = 0
    intra_selected = 0
    deliv_selected = 0

    for cand in pre_shortlist:
        if len(quality_shortlist) >= 8:
            break
        if cand["module"] == "INTRADAY" and intra_selected >= 4 and deliv_selected < 4:
            continue
        if cand["module"] == "DELIVERY" and deliv_selected >= 5 and intra_selected < 3:
            continue

        ok, qual_note, det_sector, fund_metrics = check_fundamentals_and_earnings(cand["symbol"], cand["sector"])
        if not ok:
            quality_rejected += 1
            print(f"[QUALITY FILTER] Rejected {cand['symbol']}: {qual_note}")
            continue

        cand["quality_note"] = qual_note
        cand["pe_ratio"] = fund_metrics.get("pe_ratio")
        cand["roe_pct"] = fund_metrics.get("roe_pct")
        if cand["sector"] == "Equity" and det_sector:
            cand["sector"] = det_sector

        t15 = timing_15m_map.get(cand["symbol"])
        if t15:
            cand["intraday_timing"] = t15["status"]
            cand["intraday_timing_passed"] = t15["passed"]
        else:
            cand["intraday_timing"] = "15m N/A"
            cand["intraday_timing_passed"] = False

        headlines, red_flags, news_available = fetch_google_news_headlines(
            cand["symbol"], cand["company_name"], max_items=3
        )
        cand["news_headlines"] = headlines
        cand["news_red_flags"] = red_flags
        cand["news_check_available"] = news_available
        if red_flags:
            print(f"[NEWS RED FLAG] {cand['symbol']}: {red_flags}")

        quality_shortlist.append(cand)
        if cand["module"] == "INTRADAY":
            intra_selected += 1
        else:
            deliv_selected += 1

    market_ctx = {
        "india_vix": india_vix,
        "vix_regime": vix_regime,
        "nifty_change_pct": nifty_change_pct,
        "nifty_below_ema20": nifty_below_ema20,
        "market_breadth_pct": market_breadth_pct,
        "breadth_regime": breadth_regime,
    }

    final_signals = []
    for cand in quality_shortlist:
        debate = ai_engine.evaluate_candidate(cand, market_ctx)
        cand.update(debate)
        final_signals.append(cand)

    final_signals.sort(key=lambda x: (x["final_score"], x.get("rs_rank", 50)), reverse=True)

    # Build Separate 50-80 Analyzed Stocks List (AI-evaluated 50-80 + Top Quant 50-80, deduplicated)
    analyzed_50_80_map = {}
    ai_evaluated_syms = {s["symbol"] for s in final_signals}

    for s in final_signals:
        if 50 <= int(s["final_score"]) <= 80:
            analyzed_50_80_map[s["symbol"]] = {
                "symbol": s["symbol"],
                "company_name": s["company_name"],
                "sector": s["sector"],
                "module": s["module"],
                "ltp": s["ltp"],
                "change_pct": s["change_pct"],
                "score": int(s["final_score"]),
                "verdict": s["verdict"],
                "analysis_type": (
                    "AI + Quant" if s["ai_source"] == "live_ai"
                    else "Partial AI + Quant" if s["ai_source"] == "partial_ai"
                    else "Fallback + Quant"
                ),
                "rsi": s["rsi"],
                "volume_ratio": s["volume_ratio"],
                "accum_ratio": s.get("accum_ratio", 1.0),
                "rs_rank": s.get("rs_rank", 50),
                "rs_21d": s.get("rs_21d", 0.0),
                "delivery_pct": s["delivery_pct"],
                "turnover_cr": s.get("turnover_cr", 0.0),
                "rr_ratio": s.get("rr_ratio", 1.8),
                "target_price": s["target_price"],
                "stop_loss": s["stop_loss"],
                "ml_win_prob": s["ml_win_prob"],
                "bull_score": s["bull_score"],
                "bear_score": s["bear_score"],
                "bull_thesis": s["bull_thesis"],
                "bear_risk": s["bear_risk"],
                "intraday_timing": s.get("intraday_timing", "N/A"),
                "quality_note": s.get("quality_note", "N/A"),
                "reason": s["bear_risk"],
            }

    # Add Quant-analyzed 50-80 stocks (excluding ones that scored >80 in AI debate)
    quant_watchlist_50_80.sort(key=lambda x: (x["score"], x["rs_rank"], x["turnover_cr"]), reverse=True)
    for q in quant_watchlist_50_80:
        sym = q["symbol"]
        if sym in ai_evaluated_syms:
            continue
        if sym not in analyzed_50_80_map:
            analyzed_50_80_map[sym] = q

    analyzed_50_80 = sorted(
        analyzed_50_80_map.values(),
        key=lambda x: (x["score"], x["analysis_type"] == "AI + Quant", x.get("rs_rank", 50)),
        reverse=True,
    )[:40]

    # Dynamic SIP ETF Signals
    for sym, name, sector in SIP_ETF_INSTRUMENTS[:2]:
        df = ohlcv_map.get(sym)
        if df is not None and len(df) >= 15:
            ind = compute_indicators(df)
            final_signals.append(compute_dynamic_etf_signal(sym, name, sector, ind, india_vix))

    # Dynamic Bond / G-Sec Signals
    for sym, name, sector in BOND_DEBT_INSTRUMENTS[:2]:
        df = ohlcv_map.get(sym)
        bond_signal = compute_dynamic_bond_signal(sym, name, sector, df, india_vix, breadth_regime)
        if bond_signal:
            final_signals.append(bond_signal)

    # Portfolio & True Daily Drawdown Calculation (Fixes Bug #4)
    realized_pnl = round(sum(safe_float(t.get("pnl")) for t in trades if t["status"] == "CLOSED"), 2)
    unrealized_pnl = round(sum(safe_float(t.get("pnl")) for t in trades if t["status"] == "OPEN"), 2)
    total_pnl = round(realized_pnl + unrealized_pnl, 2)

    prior_history = (db.load_daily_history(limit=10) if db_ok else []) or prev_payload.get("daily_history", [])
    prev_day_pnl = 0.0
    for h in reversed(prior_history):
        if str(h.get("trade_date")) < today_str:
            prev_day_pnl = safe_float(h.get("total_pnl"), 0.0)
            break
    today_pnl_delta = round(total_pnl - prev_day_pnl, 2)
    daily_drawdown_pct = (today_pnl_delta / INITIAL_CAPITAL) * 100.0

    open_trades = [t for t in trades if t["status"] == "OPEN"]
    open_symbols_set = {t["symbol"] for t in open_trades}
    sector_counts = {}
    for t in open_trades:
        sec_key = str(t.get("sector") or "Equity").strip().upper()
        sector_counts[sec_key] = sector_counts.get(sec_key, 0) + 1

    current_invested = sum(safe_float(t.get("entry_price")) * int(safe_float(t.get("qty"))) for t in open_trades)
    available_cash_now = INITIAL_CAPITAL + realized_pnl - current_invested

    trades_opened_today = sum(1 for t in trades if str(t.get("opened_at", "")).startswith(today_date_label))
    circuit_breaker_active = (
        (daily_drawdown_pct <= DAILY_DRAWDOWN_LIMIT_PCT)
        or nifty_crash_guard
        or not nifty_benchmark_available
        or (not vix_allow_buys)
    )
    # Fix Bug #6: Never open new paper trades during AFTER_HOURS / WEEKEND even if user clicks Scan Now
    can_buy_now = market_status == "LIVE_MARKET" and bool(timing_15m_map)
    is_intraday_entry_window = (9 * 60 + 30 <= mins_ist <= 14 * 60 + 30) and market_status == "LIVE_MARKET"

    min_buy_score = 78
    if nifty_below_ema20 or breadth_regime == "WEAK":
        min_buy_score = 82
    breadth_mult = 1.0 if breadth_regime == "STRONG" else (0.85 if breadth_regime == "NEUTRAL" else 0.6)
    regime_size_mult = vix_size_mult * breadth_mult * (0.75 if nifty_below_ema20 else 1.0)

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
            if sig["verdict"] != "STRONG BUY" or sig["final_score"] < min_buy_score:
                continue
            if sig["symbol"] in open_symbols_set:
                continue
            if sig["module"] == "INTRADAY" and not is_intraday_entry_window:
                print(f"[TIME WINDOW] Skipped INTRADAY entry for {sig['symbol']} outside 9:30 AM–2:30 PM IST.")
                continue
            if sig.get("intraday_timing_passed") is False:
                print(f"[15M TIMING] Skipped {sig['symbol']} ({sig.get('intraday_timing')}).")
                continue
            if sig.get("news_check_available") is False:
                print(f"[NEWS GUARD] Skipped {sig['symbol']} — news feed unavailable.")
                continue

            sec_key = str(sig.get("sector") or "Equity").strip().upper()
            if sector_counts.get(sec_key, 0) >= MAX_TRADES_PER_SECTOR:
                print(f"[SECTOR GUARD] Skipped {sig['symbol']} — already {MAX_TRADES_PER_SECTOR} open trades in {sec_key}.")
                continue

            base_alloc = 13000.0 if sig["final_score"] >= 85 else 10000.0
            alloc = round(base_alloc * max(0.4, min(1.0, regime_size_mult)), 2)
            entry_px_sig = safe_float(sig.get("entry_price"), 0.0)
            if entry_px_sig <= 0:
                continue

            qty = int(alloc // entry_px_sig)
            if qty < 1:
                print(f"[ALLOCATION] Skipped {sig['symbol']} — one share exceeds the ₹{alloc:,.0f} trade allocation.")
                continue
            cost = round(qty * entry_px_sig, 2)
            if (available_cash_now - cost) < MIN_CASH_RESERVE:
                print(f"[CASH SHIELD] Preserving ₹{MIN_CASH_RESERVE:,.0f} cash reserve (Available: ₹{available_cash_now:,.0f}).")
                continue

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
                "strategy_version": "v4.4",
                "last_processed_bar_at": None,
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
    win_rate = round((wins / len(closed_trades)) * 100.0, 1) if closed_trades else 0.0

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

    scan_duration_sec = round(time.time() - scan_start_ts, 1)
    recent_durations = [
        safe_float(d, 0.0) for d in prev_summary.get("recent_durations", []) if safe_float(d, 0.0) > 1.0
    ][-9:]
    recent_durations.append(scan_duration_sec)
    avg_scan_duration_sec = round(sum(recent_durations) / len(recent_durations), 1)
    ai_source_counts = {
        source: sum(1 for signal in final_signals if signal.get("ai_source") == source)
        for source in ("live_ai", "partial_ai", "quant_fallback", "rule_based")
    }

    summary = {
        "app_version": "StockIntel Auto v4.4 Pro",
        "scan_timestamp": now_ist.isoformat(),
        "ist_time_str": ist_str,
        "scan_date": today_str,
        "scan_count_today": scan_count_today,
        "scan_duration_sec": scan_duration_sec,
        "avg_scan_duration_sec": avg_scan_duration_sec,
        "recent_durations": recent_durations,
        "market_status": market_status,
        "ai_mode": ai_engine.mode,
        "ai_live_calls": ai_engine.live_calls,
        "ai_partial_calls": ai_engine.partial_calls,
        "ai_fallback_calls": ai_engine.fallback_calls,
        "ai_source_counts": ai_source_counts,
        "ai_failure_counts": dict(ai_engine.failure_counts),
        "db_connected": db_ok,
        "universe_count": len(all_symbols),
        "stage1_passed": stage1_total,
        "analyzed_50_80_count": len(analyzed_50_80),
        "quality_rejected": quality_rejected,
        "daily_score": daily_score,
        "today_pnl_delta": today_pnl_delta,
        "circuit_breaker_active": circuit_breaker_active,
        "india_vix": india_vix,
        "vix_regime": vix_regime,
        "nifty_change_pct": nifty_change_pct,
        "nifty_benchmark_available": nifty_benchmark_available,
        "nifty_below_ema20": nifty_below_ema20,
        "market_breadth_pct": market_breadth_pct,
        "breadth_regime": breadth_regime,
        "fii_net_cr": fii_dii["fii_net_cr"],
        "dii_net_cr": fii_dii["dii_net_cr"],
    }

    portfolio = {
        "initial_capital": INITIAL_CAPITAL,
        "total_capital": total_capital,
        "invested_amount": invested_amount,
        "available_cash": round(INITIAL_CAPITAL + realized_pnl - invested_amount, 2),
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
    current_scan = {
        "scan_count_today": scan_count_today,
        "ist_time_str": ist_str,
        "market_status": market_status,
        "ai_mode": ai_engine.mode,
        "universe_count": len(all_symbols),
        "stage1_passed": stage1_total,
        "picks_count": len(final_signals),
        "daily_score": daily_score,
        "scan_duration_sec": scan_duration_sec,
        "ai_source_counts": ai_source_counts,
    }

    def merge_daily_history(*sources):
        merged = {}
        for source in sources:
            for item in source or []:
                if isinstance(item, dict) and item.get("trade_date"):
                    merged[str(item["trade_date"])] = item
        return [merged[key] for key in sorted(merged)[-30:]]

    if db_ok:
        db.upsert_paper_trades(trades)
        scan_saved = db.save_scan_and_history(summary, final_signals, history_row)
        history_list = merge_daily_history(
            prev_payload.get("daily_history", []),
            db.load_daily_history(limit=30),
            [history_row],
        )
        scan_history = db.load_scan_history(limit=100)
        if not scan_saved:
            scan_history = [current_scan] + (scan_history or [
                item for item in prev_payload.get("scan_history", []) if isinstance(item, dict)
            ])[:99]
        elif not scan_history:
            scan_history = [current_scan] + [
                item for item in prev_payload.get("scan_history", []) if isinstance(item, dict)
            ][:99]
    else:
        history_list = merge_daily_history(prev_payload.get("daily_history", []), [history_row])
        scan_history = [current_scan] + [
            item for item in prev_payload.get("scan_history", []) if isinstance(item, dict)
        ][:99]

    output_payload = {
        "summary": summary,
        "portfolio": portfolio,
        "signals": final_signals,
        "analyzed_50_80": analyzed_50_80,
        "paper_trades": trades,
        "daily_history": history_list,
        "scan_history": scan_history,
    }

    atomic_write_json("docs/data.json", output_payload)
    print(
        f"[DONE] Scan #{scan_count_today} completed in {scan_duration_sec}s | "
        f"Breadth: {market_breadth_pct}% ({breadth_regime}) | Signals: {len(final_signals)} "
        f"(Intra: {intra_selected}, Deliv: {deliv_selected}) | 50-80 Watchlist: {len(analyzed_50_80)} | "
        f"AI Live/Partial/Fallback: {ai_engine.live_calls}/{ai_engine.partial_calls}/{ai_engine.fallback_calls} | "
        f"Open Trades: {len(open_trades)} | Total P&L: ₹{total_pnl}"
    )


if __name__ == "__main__":
    run_engine()
