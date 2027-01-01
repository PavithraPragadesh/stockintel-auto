import os
import re
import time
import json
from datetime import datetime
import pytz
import psycopg2
from psycopg2.extras import RealDictCursor

IST = pytz.timezone("Asia/Kolkata")


def sanitize_database_url(raw_url: str) -> str:
    """Clean accidental psql wrappers, quotes, or whitespace from Neon connection strings."""
    if not raw_url:
        return ""
    url = raw_url.strip()
    match = re.search(r"(postgres(?:ql)?://[^\s'\"]+)", url)
    if match:
        url = match.group(1)
    url = url.strip("'\" ")
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if "sslmode=" not in url:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}sslmode=require"
    return url


def parse_ist_label_ts(opened_at: str) -> float:
    """Parse '15 Dec 2026, 10:48 PM IST' into a sortable Unix timestamp across months/years."""
    if not opened_at:
        return 0.0
    cleaned = str(opened_at).replace(" IST", "").strip()
    for fmt in ("%d %b %Y, %I:%M %p", "%Y-%m-%d %H:%M:%S", "%d %b %Y"):
        try:
            dt = datetime.strptime(cleaned, fmt)
            return IST.localize(dt).timestamp()
        except Exception:
            continue
    return 0.0


class DatabaseManager:
    def __init__(self, raw_url: str = None):
        self.db_url = sanitize_database_url(raw_url or os.getenv("DATABASE_URL", ""))
        self.enabled = bool(self.db_url)

    def get_connection(self, retries: int = 3, delay: float = 2.5):
        if not self.enabled:
            return None
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                conn = psycopg2.connect(self.db_url, connect_timeout=15)
                return conn
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(delay * attempt)
        print(f"[DB WARNING] Could not connect to Neon PostgreSQL after {retries} attempts: {last_err}")
        return None

    def init_schema(self):
        conn = self.get_connection()
        if not conn:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS scan_runs (
                        id SERIAL PRIMARY KEY,
                        run_timestamp TIMESTAMPTZ NOT NULL,
                        ist_time_str VARCHAR(64) NOT NULL,
                        market_status VARCHAR(32) NOT NULL,
                        ai_mode VARCHAR(64) NOT NULL,
                        universe_count INT DEFAULT 0,
                        stage1_passed INT DEFAULT 0,
                        picks_count INT DEFAULT 0,
                        daily_score INT DEFAULT 0,
                        fii_net_cr NUMERIC(12, 2) DEFAULT 0,
                        dii_net_cr NUMERIC(12, 2) DEFAULT 0,
                        scan_count_today INT DEFAULT 0,
                        scan_duration_sec NUMERIC(8, 1) DEFAULT 0,
                        ai_source_counts JSONB DEFAULT '{}'::jsonb
                    );
                """)
                cur.execute("ALTER TABLE scan_runs ADD COLUMN IF NOT EXISTS scan_count_today INT DEFAULT 0;")
                cur.execute("ALTER TABLE scan_runs ADD COLUMN IF NOT EXISTS scan_duration_sec NUMERIC(8, 1) DEFAULT 0;")
                cur.execute("ALTER TABLE scan_runs ADD COLUMN IF NOT EXISTS ai_source_counts JSONB DEFAULT '{}'::jsonb;")
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS stock_signals (
                        id SERIAL PRIMARY KEY,
                        run_id INT REFERENCES scan_runs(id) ON DELETE CASCADE,
                        symbol VARCHAR(32) NOT NULL,
                        company_name VARCHAR(128),
                        sector VARCHAR(64),
                        module VARCHAR(32) NOT NULL,
                        ltp NUMERIC(12, 2) NOT NULL,
                        change_pct NUMERIC(8, 2) DEFAULT 0,
                        delivery_pct NUMERIC(8, 2) DEFAULT 0,
                        rsi NUMERIC(6, 2) DEFAULT 50,
                        volume_ratio NUMERIC(6, 2) DEFAULT 1.0,
                        ml_win_prob NUMERIC(6, 2) DEFAULT 50,
                        bull_score INT DEFAULT 50,
                        bear_score INT DEFAULT 50,
                        final_score INT DEFAULT 50,
                        verdict VARCHAR(32) NOT NULL,
                        entry_price NUMERIC(12, 2),
                        target_price NUMERIC(12, 2),
                        stop_loss NUMERIC(12, 2),
                        bull_thesis TEXT,
                        bear_risk TEXT,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    );
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS paper_trades (
                        trade_id VARCHAR(32) PRIMARY KEY,
                        symbol VARCHAR(32) NOT NULL,
                        company_name VARCHAR(128),
                        sector VARCHAR(64) DEFAULT 'Equity',
                        module VARCHAR(32) NOT NULL,
                        side VARCHAR(16) DEFAULT 'BUY',
                        qty INT NOT NULL,
                        entry_price NUMERIC(12, 2) NOT NULL,
                        current_price NUMERIC(12, 2) NOT NULL,
                        target_price NUMERIC(12, 2) NOT NULL,
                        stop_loss NUMERIC(12, 2) NOT NULL,
                        pnl NUMERIC(12, 2) DEFAULT 0,
                        pnl_pct NUMERIC(8, 2) DEFAULT 0,
                        status VARCHAR(16) DEFAULT 'OPEN',
                        close_reason VARCHAR(64),
                        opened_at VARCHAR(64) NOT NULL,
                        closed_at VARCHAR(64),
                        opened_ts TIMESTAMPTZ DEFAULT NOW(),
                        strategy_version VARCHAR(16) NOT NULL DEFAULT 'legacy',
                        last_processed_bar_at TIMESTAMPTZ
                    );
                """)
                # Non-destructive schema upgrades for existing Neon DBs
                cur.execute("ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS sector VARCHAR(64) DEFAULT 'Equity';")
                cur.execute("ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS opened_ts TIMESTAMPTZ DEFAULT NOW();")
                cur.execute("ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS strategy_version VARCHAR(16) NOT NULL DEFAULT 'legacy';")
                cur.execute("ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS last_processed_bar_at TIMESTAMPTZ;")
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS daily_history (
                        trade_date DATE PRIMARY KEY,
                        total_capital NUMERIC(14, 2) DEFAULT 100000,
                        invested_amount NUMERIC(14, 2) DEFAULT 0,
                        realized_pnl NUMERIC(14, 2) DEFAULT 0,
                        unrealized_pnl NUMERIC(14, 2) DEFAULT 0,
                        total_pnl NUMERIC(14, 2) DEFAULT 0,
                        win_rate NUMERIC(6, 2) DEFAULT 0,
                        daily_score INT DEFAULT 0,
                        top_gainer VARCHAR(32),
                        top_gainer_pct NUMERIC(8, 2) DEFAULT 0,
                        updated_at TIMESTAMPTZ DEFAULT NOW()
                    );
                """)
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            print(f"[DB ERROR] Schema init failed: {exc}")
            return False
        finally:
            conn.close()

    def get_today_scan_count(self, today_date_label: str) -> int:
        conn = self.get_connection()
        if not conn:
            return 0
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM scan_runs WHERE ist_time_str LIKE %s;",
                    (f"{today_date_label}%",),
                )
                row = cur.fetchone()
                return int(row[0]) if row else 0
        except Exception as exc:
            print(f"[DB WARNING] Failed counting today's scans: {exc}")
            return 0
        finally:
            conn.close()

    def load_paper_trades(self) -> list:
        conn = self.get_connection()
        if not conn:
            return []
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT trade_id, symbol, company_name, sector, module, side, qty,
                           entry_price, current_price, target_price, stop_loss,
                           pnl, pnl_pct, status, close_reason, opened_at, closed_at,
                           strategy_version, last_processed_bar_at
                    FROM paper_trades
                    ORDER BY opened_ts DESC NULLS LAST, trade_id DESC
                """)
                rows = cur.fetchall()
                result = []
                for r in rows:
                    item = dict(r)
                    for k in ("entry_price", "current_price", "target_price", "stop_loss", "pnl", "pnl_pct"):
                        if item.get(k) is not None:
                            item[k] = float(item[k])
                    if item.get("last_processed_bar_at") is not None:
                        item["last_processed_bar_at"] = item["last_processed_bar_at"].isoformat()
                    if not item.get("sector"):
                        item["sector"] = "Equity"
                    result.append(item)
                # Sort accurately by parsed IST date (works reliably across Dec 2026 -> Jan 2027)
                result.sort(key=lambda x: (x.get("status") == "OPEN", parse_ist_label_ts(x.get("opened_at", ""))), reverse=True)
                return result
        except Exception as exc:
            print(f"[DB WARNING] Failed loading paper trades: {exc}")
            return []
        finally:
            conn.close()

    def upsert_paper_trades(self, trades: list):
        if not trades:
            return
        conn = self.get_connection()
        if not conn:
            return
        try:
            with conn.cursor() as cur:
                for t in trades:
                    ts_val = parse_ist_label_ts(t.get("opened_at", ""))
                    opened_dt = datetime.fromtimestamp(ts_val, tz=IST) if ts_val > 0 else datetime.now(IST)
                    cur.execute("""
                        INSERT INTO paper_trades (
                            trade_id, symbol, company_name, sector, module, side, qty,
                            entry_price, current_price, target_price, stop_loss,
                            pnl, pnl_pct, status, close_reason, opened_at, closed_at, opened_ts,
                            strategy_version, last_processed_bar_at
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                        ON CONFLICT (trade_id) DO UPDATE SET
                            sector = COALESCE(NULLIF(EXCLUDED.sector, 'Equity'), paper_trades.sector, 'Equity'),
                            current_price = EXCLUDED.current_price,
                            stop_loss = EXCLUDED.stop_loss,
                            target_price = EXCLUDED.target_price,
                            pnl = EXCLUDED.pnl,
                            pnl_pct = EXCLUDED.pnl_pct,
                            status = EXCLUDED.status,
                            close_reason = EXCLUDED.close_reason,
                            closed_at = EXCLUDED.closed_at,
                            last_processed_bar_at = COALESCE(EXCLUDED.last_processed_bar_at, paper_trades.last_processed_bar_at);
                    """, (
                        t["trade_id"], t["symbol"], t.get("company_name", t["symbol"]),
                        t.get("sector", "Equity"), t["module"], t.get("side", "BUY"), int(t["qty"]),
                        float(t["entry_price"]), float(t["current_price"]),
                        float(t["target_price"]), float(t["stop_loss"]),
                        float(t["pnl"]), float(t["pnl_pct"]),
                        t["status"], t.get("close_reason"),
                        t["opened_at"], t.get("closed_at"), opened_dt,
                        t.get("strategy_version", "legacy"), t.get("last_processed_bar_at")
                    ))
            conn.commit()
        except Exception as exc:
            conn.rollback()
            print(f"[DB WARNING] Failed upserting paper trades: {exc}")
        finally:
            conn.close()

    def save_scan_and_history(self, summary: dict, signals: list, history_row: dict):
        conn = self.get_connection()
        if not conn:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO scan_runs (
                        run_timestamp, ist_time_str, market_status, ai_mode,
                        universe_count, stage1_passed, picks_count, daily_score,
                        fii_net_cr, dii_net_cr, scan_count_today, scan_duration_sec,
                        ai_source_counts
                    ) VALUES (NOW(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    RETURNING id;
                """, (
                    summary["ist_time_str"], summary["market_status"], summary["ai_mode"],
                    summary["universe_count"], summary["stage1_passed"],
                    len(signals), summary["daily_score"],
                    summary.get("fii_net_cr", 0.0), summary.get("dii_net_cr", 0.0),
                    summary.get("scan_count_today", 0), summary.get("scan_duration_sec", 0.0),
                    json.dumps(summary.get("ai_source_counts", {}))
                ))
                run_id = cur.fetchone()[0]

                for s in signals:
                    cur.execute("""
                        INSERT INTO stock_signals (
                            run_id, symbol, company_name, sector, module, ltp,
                            change_pct, delivery_pct, rsi, volume_ratio, ml_win_prob,
                            bull_score, bear_score, final_score, verdict,
                            entry_price, target_price, stop_loss, bull_thesis, bear_risk
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s);
                    """, (
                        run_id, s["symbol"], s.get("company_name", s["symbol"]),
                        s.get("sector", "Equity"), s["module"], float(s["ltp"]),
                        float(s["change_pct"]), float(s.get("delivery_pct", 0)),
                        float(s.get("rsi", 50)), float(s.get("volume_ratio", 1.0)),
                        float(s.get("ml_win_prob", 50)), int(s["bull_score"]),
                        int(s["bear_score"]), int(s["final_score"]), s["verdict"],
                        float(s["entry_price"]), float(s["target_price"]),
                        float(s["stop_loss"]), s.get("bull_thesis", ""), s.get("bear_risk", "")
                    ))

                cur.execute("""
                    INSERT INTO daily_history (
                        trade_date, total_capital, invested_amount, realized_pnl,
                        unrealized_pnl, total_pnl, win_rate, daily_score,
                        top_gainer, top_gainer_pct, updated_at
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,NOW())
                    ON CONFLICT (trade_date) DO UPDATE SET
                        total_capital = EXCLUDED.total_capital,
                        invested_amount = EXCLUDED.invested_amount,
                        realized_pnl = EXCLUDED.realized_pnl,
                        unrealized_pnl = EXCLUDED.unrealized_pnl,
                        total_pnl = EXCLUDED.total_pnl,
                        win_rate = EXCLUDED.win_rate,
                        daily_score = EXCLUDED.daily_score,
                        top_gainer = EXCLUDED.top_gainer,
                        top_gainer_pct = EXCLUDED.top_gainer_pct,
                        updated_at = NOW();
                """, (
                    history_row["trade_date"], float(history_row["total_capital"]),
                    float(history_row["invested_amount"]), float(history_row["realized_pnl"]),
                    float(history_row["unrealized_pnl"]), float(history_row["total_pnl"]),
                    float(history_row["win_rate"]), int(history_row["daily_score"]),
                    history_row.get("top_gainer", "-"), float(history_row.get("top_gainer_pct", 0.0))
                ))
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            print(f"[DB WARNING] Failed saving scan/history: {exc}")
            return False
        finally:
            conn.close()

    def load_scan_history(self, limit: int = 100) -> list:
        conn = self.get_connection()
        if not conn:
            return []
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT scan_count_today, ist_time_str, market_status, ai_mode,
                           universe_count, stage1_passed, picks_count, daily_score,
                           scan_duration_sec, ai_source_counts
                    FROM scan_runs
                    ORDER BY id DESC
                    LIMIT %s;
                """, (limit,))
                rows = cur.fetchall()
                history = []
                for row in rows:
                    item = dict(row)
                    item["scan_duration_sec"] = float(item.get("scan_duration_sec") or 0)
                    item["ai_source_counts"] = item.get("ai_source_counts") or {}
                    history.append(item)
                return history
        except Exception as exc:
            print(f"[DB WARNING] Failed loading scan history: {exc}")
            return []
        finally:
            conn.close()

    def load_daily_history(self, limit: int = 30) -> list:
        conn = self.get_connection()
        if not conn:
            return []
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT trade_date::text AS trade_date, total_capital, invested_amount,
                           realized_pnl, unrealized_pnl, total_pnl, win_rate,
                           daily_score, top_gainer, top_gainer_pct
                    FROM daily_history
                    ORDER BY trade_date DESC
                    LIMIT %s;
                """, (limit,))
                rows = cur.fetchall()
                out = []
                for r in reversed(rows):
                    d = dict(r)
                    for k in ("total_capital", "invested_amount", "realized_pnl", "unrealized_pnl", "total_pnl", "win_rate", "top_gainer_pct"):
                        if d.get(k) is not None:
                            d[k] = float(d[k])
                    out.append(d)
                return out
        except Exception as exc:
            print(f"[DB WARNING] Failed loading daily history: {exc}")
            return []
        finally:
            conn.close()
