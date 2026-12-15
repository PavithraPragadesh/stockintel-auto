import io
import os
import time
import random
import requests
import pandas as pd
import yfinance as yf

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


class MarketDataFeed:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(NSE_HEADERS)

    def fetch_nifty500_universe(self, max_symbols: int = 250) -> list:
        urls = [
            "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
            "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
        ]
        for url in urls:
            try:
                resp = self.session.get(url, timeout=12)
                if resp.status_code == 200 and "Symbol" in resp.text:
                    df = pd.read_csv(io.StringIO(resp.text))
                    records = []
                    for _, row in df.iterrows():
                        sym = str(row.get("Symbol", "")).strip()
                        if not sym or sym == "nan" or "DUMMY" in sym.upper():
                            continue
                        name = str(row.get("Company Name", sym)).strip()
                        sector = str(row.get("Industry", "Equity")).strip()
                        records.append((sym, name, sector))
                    if len(records) >= 100:
                        print(f"[FEED] Loaded {len(records)} Nifty 500 symbols from NSE (scanning top {min(len(records), max_symbols)}).")
                        return records[:max_symbols]
            except Exception as exc:
                print(f"[FEED WARNING] NSE CSV fetch failed ({url}): {exc}")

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
                for row in data:
                    cat = str(row.get("category", "")).upper()
                    val = float(str(row.get("netValue", "0")).replace(",", ""))
                    if "FII" in cat or "FPI" in cat:
                        fii_net = val
                    elif "DII" in cat:
                        dii_net = val
                return {"fii_net_cr": round(fii_net, 2), "dii_net_cr": round(dii_net, 2)}
        except Exception as exc:
            print(f"[FEED INFO] FII/DII endpoint unavailable: {exc}")
        return {"fii_net_cr": 0.0, "dii_net_cr": 0.0}

    def fetch_nse_delivery_map(self) -> dict:
        delivery_map = {}
        try:
            url = "https://archives.nseindia.com/archives/equities/mto/MTO_" + time.strftime("%d%m%Y") + ".DAT"
            resp = self.session.get(url, timeout=8)
            if resp.status_code == 200:
                for line in resp.text.splitlines():
                    parts = line.split(",")
                    if len(parts) >= 7 and parts[0].strip() == "20":
                        sym = parts[2].strip()
                        try:
                            deliv_pct = float(parts[6].strip())
                            delivery_map[sym] = deliv_pct
                        except ValueError:
                            pass
        except Exception:
            pass
        return delivery_map

    def download_batch_ohlcv(self, symbols: list, period: str = "3mo", interval: str = "1d") -> dict:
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
                        df_single = raw.dropna(how="all")
                        if not df_single.empty:
                            ohlcv_map[sym_clean] = df_single
                    else:
                        for ticker in chunk:
                            sym_clean = ticker.replace(".NS", "")
                            if ticker in raw.columns.get_level_values(0):
                                sub = raw[ticker].dropna(how="all")
                                if not sub.empty and len(sub) >= 15:
                                    ohlcv_map[sym_clean] = sub
                    break
                except Exception as exc:
                    wait_s = (1.8 ** attempt) + random.uniform(0.3, 1.0)
                    print(f"[FEED RETRY] Chunk {idx // chunk_size + 1} attempt {attempt} failed: {exc}. Sleeping {wait_s:.1f}s")
                    time.sleep(wait_s)

            if idx + chunk_size < len(ns_symbols):
                time.sleep(random.uniform(0.8, 1.5))

        return ohlcv_map
