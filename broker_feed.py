import io
import os
import time
import random
from datetime import datetime, timedelta
import pytz
import requests
import pandas as pd
import yfinance as yf

IST = pytz.timezone("Asia/Kolkata")

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

FALLBACK_UNIVERSE = [
    ("RELIANCE", "Reliance Industries Ltd", "Energy"),
    ("TCS", "Tata Consultancy Services Ltd", "IT"),
    ("HDFCBANK", "HDFC Bank Ltd", "Financial Services"),
    ("ICICIBANK", "ICICI Bank Ltd", "Financial Services"),
    ("BHARTIARTL", "Bharti Airtel Ltd", "Telecom"),
    ("SBIN", "State Bank of India", "Financial Services"),
    ("INFY", "Infosys Ltd", "IT"),
    ("LICI", "Life Insurance Corporation of India", "Financial Services"),
    ("ITC", "ITC Ltd", "FMCG"),
    ("HINDUNILVR", "Hindustan Unilever Ltd", "FMCG"),
    ("LT", "Larsen & Toubro Ltd", "Construction"),
    ("BAJFINANCE", "Bajaj Finance Ltd", "Financial Services"),
    ("HCLTECH", "HCL Technologies Ltd", "IT"),
    ("MARUTI", "Maruti Suzuki India Ltd", "Automobile"),
    ("SUNPHARMA", "Sun Pharmaceutical Industries Ltd", "Pharma"),
    ("ADANIENT", "Adani Enterprises Ltd", "Metals & Mining"),
    ("KOTAKBANK", "Kotak Mahindra Bank Ltd", "Financial Services"),
    ("TITAN", "Titan Company Ltd", "Consumer Durables"),
    ("ONGC", "Oil & Natural Gas Corporation Ltd", "Energy"),
    ("TATAMOTORS", "Tata Motors Ltd", "Automobile"),
    ("NTPC", "NTPC Ltd", "Power"),
    ("AXISBANK", "Axis Bank Ltd", "Financial Services"),
    ("ADANIPORTS", "Adani Ports and SEZ Ltd", "Services"),
    ("DMART", "Avenue Supermarts Ltd", "Consumer Services"),
    ("ULTRACEMCO", "UltraTech Cement Ltd", "Construction Materials"),
    ("BAJAJFINSV", "Bajaj Finserv Ltd", "Financial Services"),
    ("WIPRO", "Wipro Ltd", "IT"),
    ("POWERGRID", "Power Grid Corporation of India Ltd", "Power"),
    ("M&M", "Mahindra & Mahindra Ltd", "Automobile"),
    ("HAL", "Hindustan Aeronautics Ltd", "Capital Goods"),
    ("COALINDIA", "Coal India Ltd", "Metals & Mining"),
    ("BEL", "Bharat Electronics Ltd", "Capital Goods"),
    ("TRENT", "Trent Ltd", "Consumer Services"),
    ("SIEMENS", "Siemens Ltd", "Capital Goods"),
    ("JSWSTEEL", "JSW Steel Ltd", "Metals & Mining"),
    ("TATASTEEL", "Tata Steel Ltd", "Metals & Mining"),
    ("INDIGO", "InterGlobe Aviation Ltd", "Services"),
    ("ZOMATO", "Zomato Ltd", "Consumer Services"),
    ("VBL", "Varun Beverages Ltd", "FMCG"),
    ("DLF", "DLF Ltd", "Realty"),
    ("GRASIM", "Grasim Industries Ltd", "Construction Materials"),
    ("TECHM", "Tech Mahindra Ltd", "IT"),
    ("HINDALCO", "Hindalco Industries Ltd", "Metals & Mining"),
    ("SBILIFE", "SBI Life Insurance Company Ltd", "Financial Services"),
    ("HDFCLIFE", "HDFC Life Insurance Company Ltd", "Financial Services"),
    ("PIDILITIND", "Pidilite Industries Ltd", "Chemicals"),
    ("IOC", "Indian Oil Corporation Ltd", "Energy"),
    ("BAJAJ-AUTO", "Bajaj Auto Ltd", "Automobile"),
    ("CIPLA", "Cipla Ltd", "Pharma"),
    ("DRREDDY", "Dr. Reddy's Laboratories Ltd", "Pharma"),
    ("DIVISLAB", "Divi's Laboratories Ltd", "Pharma"),
    ("APOLLOHOSP", "Apollo Hospitals Enterprise Ltd", "Healthcare"),
    ("EICHERMOT", "Eicher Motors Ltd", "Automobile"),
    ("HEROMOTOCO", "Hero MotoCorp Ltd", "Automobile"),
    ("BRITANNIA", "Britannia Industries Ltd", "FMCG"),
    ("NESTLEIND", "Nestle India Ltd", "FMCG"),
    ("TATACONSUM", "Tata Consumer Products Ltd", "FMCG"),
    ("BPCL", "Bharat Petroleum Corporation Ltd", "Energy"),
    ("GAIL", "GAIL (India) Ltd", "Energy"),
    ("CHOLAFIN", "Cholamandalam Investment and Finance", "Financial Services"),
    ("BANKBARODA", "Bank of Baroda", "Financial Services"),
    ("PNB", "Punjab National Bank", "Financial Services"),
    ("CANBK", "Canara Bank", "Financial Services"),
    ("RECLTD", "REC Ltd", "Financial Services"),
    ("PFC", "Power Finance Corporation Ltd", "Financial Services"),
    ("IRCTC", "Indian Railway Catering & Tourism Corp", "Services"),
    ("IRFC", "Indian Railway Finance Corporation Ltd", "Financial Services"),
    ("RVNL", "Rail Vikas Nigam Ltd", "Construction"),
    ("MAZDOCK", "Mazagon Dock Shipbuilders Ltd", "Capital Goods"),
    ("CGPOWER", "CG Power and Industrial Solutions Ltd", "Capital Goods"),
    ("ABB", "ABB India Ltd", "Capital Goods"),
    ("HAVELLS", "Havells India Ltd", "Consumer Durables"),
    ("POLYCAB", "Polycab India Ltd", "Capital Goods"),
    ("DIXON", "Dixon Technologies (India) Ltd", "Consumer Durables"),
    ("PERSISTENT", "Persistent Systems Ltd", "IT"),
    ("COFORGE", "Coforge Ltd", "IT"),
    ("LTIM", "LTIMindtree Ltd", "IT"),
    ("MPHASIS", "Mphasis Ltd", "IT"),
    ("AUROPHARMA", "Aurobindo Pharma Ltd", "Pharma"),
    ("LUPIN", "Lupin Ltd", "Pharma"),
    ("MAXHEALTH", "Max Healthcare Institute Ltd", "Healthcare"),
    ("MUTHOOTFIN", "Muthoot Finance Ltd", "Financial Services"),
    ("SHRIRAMFIN", "Shriram Finance Ltd", "Financial Services"),
    ("ICICIGI", "ICICI Lombard General Insurance", "Financial Services"),
    ("TVSMOTOR", "TVS Motor Company Ltd", "Automobile"),
    ("ASHOKLEY", "Ashok Leyland Ltd", "Automobile"),
    ("MOTHERSON", "Samvardhana Motherson International", "Automobile"),
    ("BHARATFORG", "Bharat Forge Ltd", "Capital Goods"),
    ("CUMMINSIND", "Cummins India Ltd", "Capital Goods"),
    ("SUZLON", "Suzlon Energy Ltd", "Capital Goods"),
    ("TATAPOWER", "Tata Power Company Ltd", "Power"),
    ("ADANIGREEN", "Adani Green Energy Ltd", "Power"),
    ("ADANIPOWER", "Adani Power Ltd", "Power"),
    ("JINDALSTEL", "Jindal Steel & Power Ltd", "Metals & Mining"),
    ("VEDL", "Vedanta Ltd", "Metals & Mining"),
    ("NMDC", "NMDC Ltd", "Metals & Mining"),
    ("GODREJCP", "Godrej Consumer Products Ltd", "FMCG"),
    ("MARICO", "Marico Ltd", "FMCG"),
    ("DABUR", "Dabur India Ltd", "FMCG"),
    ("COLPAL", "Colgate-Palmolive (India) Ltd", "FMCG"),
]

SIP_ETF_INSTRUMENTS = [
    ("NIFTYBEES", "Nippon India ETF Nifty 50 BeES", "Index ETF"),
    ("BANKBEES", "Nippon India ETF Bank BeES", "Sector ETF"),
    ("ITBEES", "Nippon India ETF Nifty IT", "Sector ETF"),
    ("JUNIORBEES", "Nippon India ETF Nifty Next 50", "Index ETF"),
    ("GOLDBEES", "Nippon India ETF Gold BeES", "Commodity ETF"),
]

BOND_DEBT_INSTRUMENTS = [
    ("LIQUIDBEES", "Nippon India ETF Liquid BeES (T-Bills/G-Sec)", "Debt / Liquid ETF"),
    ("LTGILTBEES", "Nippon India ETF Nifty 8-13 yr G-Sec Long Term", "Sovereign G-Sec"),
    ("SDL26BEES", "Nippon India Nifty SDL Plus G-Sec 2026 ETF", "Target Maturity Bond"),
]


def _normalize_single_df(df: pd.DataFrame) -> pd.DataFrame:
    """Safely flatten MultiIndex columns returned by newer yfinance versions."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        ohlcv_keys = {"Open", "High", "Low", "Close", "Volume"}
        lvl0 = set(map(str, out.columns.get_level_values(0)))
        lvl1 = set(map(str, out.columns.get_level_values(1)))
        if len(ohlcv_keys & lvl0) >= 3:
            out.columns = out.columns.get_level_values(0)
        elif len(ohlcv_keys & lvl1) >= 3:
            out.columns = out.columns.get_level_values(1)
        else:
            out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]
    out = out.loc[:, ~out.columns.duplicated()]
    required = {"High", "Low", "Close", "Volume"}
    if not required.issubset(set(out.columns)):
        return pd.DataFrame()
    return out.dropna(subset=["Close"])


def extract_ticker_ohlcv(df: pd.DataFrame, ticker: str, allow_single: bool = False) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if not isinstance(df.columns, pd.MultiIndex):
        return df if allow_single else pd.DataFrame()

    for level in range(df.columns.nlevels):
        if ticker in df.columns.get_level_values(level):
            return df.xs(ticker, axis=1, level=level, drop_level=True)
    return df if allow_single else pd.DataFrame()


class MarketDataFeed:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(NSE_HEADERS)

    def _parse_nse_csv(self, csv_text: str) -> list:
        df = pd.read_csv(io.StringIO(csv_text))
        records = []
        for _, row in df.iterrows():
            sym = str(row.get("Symbol", "")).strip()
            if not sym or sym.lower() == "nan" or "DUMMY" in sym.upper():
                continue
            name = str(row.get("Company Name", sym)).strip()
            sector = str(row.get("Industry", "Equity")).strip()
            records.append((sym, name, sector))
        return records

    def fetch_nifty500_universe(self, max_symbols: int = 250) -> list:
        """
        Fixed A-Z Coverage:
        1. Loads Nifty 200 (full A-Z top 200 large+midcap leaders) first.
        2. Supplements with evenly distributed A-Z Nifty 500 midcaps up to max_symbols.
        3. Guarantees all liquid A-Z core giants (RELIANCE, TCS, SBIN, TITAN, TRENT, etc.) are included.
        """
        selected = []
        seen = set()

        def add_record(rec):
            sym = rec[0]
            if sym not in seen:
                seen.add(sym)
                selected.append(rec)

        nifty200_urls = [
            "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
            "https://archives.nseindia.com/content/indices/ind_nifty200list.csv",
        ]
        n200_records = []
        for url in nifty200_urls:
            try:
                resp = self.session.get(url, timeout=12)
                if resp.status_code == 200 and "Symbol" in resp.text:
                    n200_records = self._parse_nse_csv(resp.text)
                    if len(n200_records) >= 100:
                        break
            except Exception as exc:
                print(f"[FEED INFO] Nifty 200 CSV fallback ({url}): {exc}")

        nifty500_urls = [
            "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
            "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
        ]
        n500_records = []
        for url in nifty500_urls:
            try:
                resp = self.session.get(url, timeout=12)
                if resp.status_code == 200 and "Symbol" in resp.text:
                    n500_records = self._parse_nse_csv(resp.text)
                    if len(n500_records) >= 200:
                        break
            except Exception as exc:
                print(f"[FEED WARNING] Nifty 500 CSV fetch failed ({url}): {exc}")

        n500_meta = {r[0]: r for r in n500_records}

        for rec in FALLBACK_UNIVERSE:
            add_record(n500_meta.get(rec[0], rec))

        for rec in n200_records:
            if len(selected) >= max_symbols:
                break
            add_record(rec)

        remaining_n500 = [r for r in n500_records if r[0] not in seen]
        slots_left = max(0, max_symbols - len(selected))
        if slots_left > 0 and remaining_n500:
            if len(remaining_n500) <= slots_left:
                for rec in remaining_n500:
                    add_record(rec)
            else:
                step = len(remaining_n500) / float(slots_left)
                for i in range(slots_left):
                    idx = min(len(remaining_n500) - 1, int(i * step))
                    add_record(remaining_n500[idx])

        if selected:
            first_letters = sorted({r[0][0].upper() for r in selected if r[0]})
            print(
                f"[FEED] Loaded {len(selected)} A-Z NSE liquid symbols "
                f"(N200: {len(n200_records)}, N500: {len(n500_records)}, Letters: {first_letters[0]}..{first_letters[-1]})."
            )
            return selected[:max_symbols]

        print(f"[FEED] Using built-in resilient Nifty 100 liquid universe ({len(FALLBACK_UNIVERSE)} symbols).")
        return FALLBACK_UNIVERSE

    def fetch_fii_dii_activity(self) -> dict:
        try:
            self.session.get("https://www.nseindia.com", timeout=8)
            resp = self.session.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                fii_net = 0.0
                dii_net = 0.0
                fii_found = False
                dii_found = False
                for row in data:
                    cat = str(row.get("category", "")).upper()
                    val = float(str(row.get("netValue", "0")).replace(",", ""))
                    if "FII" in cat or "FPI" in cat:
                        fii_net = val
                        fii_found = True
                    elif "DII" in cat:
                        dii_net = val
                        dii_found = True
                return {
                    "fii_net_cr": round(fii_net, 2) if fii_found else None,
                    "dii_net_cr": round(dii_net, 2) if dii_found else None,
                }
        except Exception as exc:
            print(f"[FEED INFO] FII/DII endpoint unavailable: {exc}")
        return {"fii_net_cr": None, "dii_net_cr": None}

    def fetch_nse_delivery_map(self) -> dict:
        """
        Fixed Market-Hours MTO Delivery Fetch:
        Uses IST date and falls back to the most recent trading day (up to 5 days back)
        because NSE publishes today's MTO file only after ~6:30 PM IST.
        """
        now_ist = datetime.now(IST)
        last_error = "no valid MTO rows found"
        for days_back in range(0, 6):
            target_dt = now_ist - timedelta(days=days_back)
            if target_dt.weekday() >= 5:
                continue
            date_tag = target_dt.strftime("%d%m%Y")
            url = f"https://archives.nseindia.com/archives/equities/mto/MTO_{date_tag}.DAT"
            try:
                resp = self.session.get(url, timeout=8)
                if resp.status_code != 200:
                    last_error = f"HTTP {resp.status_code} for MTO_{date_tag}"
                    continue
                if "20," not in resp.text:
                    last_error = f"no equity records in MTO_{date_tag}"
                    continue

                delivery_map = {}
                for line in resp.text.splitlines():
                    parts = line.split(",")
                    if len(parts) < 7 or parts[0].strip() != "20":
                        continue
                    sym = parts[2].strip()
                    try:
                        delivery_map[sym] = round(float(parts[6].strip()), 1)
                    except ValueError:
                        continue
                if delivery_map:
                    print(f"[FEED] Loaded real NSE delivery % for {len(delivery_map)} stocks (MTO_{date_tag}).")
                    return delivery_map
                last_error = f"no parseable equity rows in MTO_{date_tag}"
            except requests.RequestException as exc:
                last_error = f"MTO_{date_tag} request failed: {exc}"
        print(f"[FEED INFO] NSE MTO unavailable ({last_error}); using volume-based estimate.")
        return {}

    def download_batch_ohlcv(self, symbols: list, period: str = "1y", interval: str = "1d") -> dict:
        ns_symbols = [f"{s}.NS" for s in symbols]
        chunk_size = 50
        ohlcv_map = {}

        for idx in range(0, len(ns_symbols), chunk_size):
            chunk = ns_symbols[idx:idx + chunk_size]
            for attempt in range(1, 4):
                try:
                    raw = yf.download(
                        tickers=chunk,
                        period=period,
                        interval=interval,
                        group_by="ticker",
                        threads=True,
                        progress=False,
                        auto_adjust=True,
                    )
                    if raw is None or raw.empty:
                        raise ValueError("Empty dataframe returned from yfinance")

                    if len(chunk) == 1:
                        sym_clean = chunk[0].replace(".NS", "")
                        sub = extract_ticker_ohlcv(raw, chunk[0], allow_single=True)
                        norm = _normalize_single_df(sub)
                        if not norm.empty and len(norm) >= 15:
                            ohlcv_map[sym_clean] = norm
                    elif isinstance(raw.columns, pd.MultiIndex):
                        for ticker in chunk:
                            sym_clean = ticker.replace(".NS", "")
                            sub = extract_ticker_ohlcv(raw, ticker)
                            norm = _normalize_single_df(sub)
                            if not norm.empty and len(norm) >= 15:
                                ohlcv_map[sym_clean] = norm
                    else:
                        print(
                            f"[FEED WARNING] yfinance returned an unlabelled flat frame for "
                            f"{len(chunk)} tickers; retrying individually."
                        )
                        for ticker in chunk:
                            sym_clean = ticker.replace(".NS", "")
                            try:
                                single_raw = yf.download(
                                    tickers=ticker,
                                    period=period,
                                    interval=interval,
                                    progress=False,
                                    auto_adjust=True,
                                )
                                norm = _normalize_single_df(
                                    extract_ticker_ohlcv(single_raw, ticker, allow_single=True)
                                )
                                if not norm.empty and len(norm) >= 15:
                                    ohlcv_map[sym_clean] = norm
                                else:
                                    print(f"[FEED WARNING] No usable OHLCV rows for {sym_clean}.")
                            except Exception as exc:
                                print(f"[FEED WARNING] Individual yfinance download failed for {sym_clean}: {exc}")
                    break
                except Exception as exc:
                    wait_s = (1.8 ** attempt) + random.uniform(0.3, 1.0)
                    print(f"[FEED RETRY] Chunk {idx // chunk_size + 1} attempt {attempt} failed: {exc}. Sleeping {wait_s:.1f}s")
                    time.sleep(wait_s)

            if idx + chunk_size < len(ns_symbols):
                time.sleep(random.uniform(0.6, 1.2))

        return ohlcv_map
