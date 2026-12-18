import unittest
from datetime import datetime
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import broker_feed
import engine_runner


def make_ohlcv(index, close):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.full(len(close), 100_000.0),
        },
        index=index,
    )


class ScannerRegressionTests(unittest.TestCase):
    def test_rsi_handles_gain_only_and_flat_price_series(self):
        index = pd.date_range("2026-01-01", periods=30, freq="D")
        rising = engine_runner.compute_indicators(make_ohlcv(index, range(100, 130)))
        flat = engine_runner.compute_indicators(make_ohlcv(index, [100] * 30))

        self.assertEqual(rising["rsi"], 100.0)
        self.assertEqual(flat["rsi"], 50.0)

    def test_short_history_does_not_substitute_ema50_for_ema200(self):
        index = pd.date_range("2026-01-01", periods=150, freq="D")
        indicators = engine_runner.compute_indicators(make_ohlcv(index, range(100, 250)))

        self.assertFalse(indicators["ema200_valid"])
        self.assertNotEqual(indicators["ema200"], indicators["ema50"])
        self.assertIsNone(indicators["above_ema200"])

    def test_bond_signal_is_omitted_without_market_data(self):
        self.assertIsNone(
            engine_runner.compute_dynamic_bond_signal(
                "LTGILTBEES", "G-Sec ETF", "Sovereign G-Sec", None, 18, "WEAK"
            )
        )

    def test_vix_fetch_failure_blocks_new_entries(self):
        with patch.object(engine_runner.yf, "download", side_effect=RuntimeError("offline")):
            value, regime, allow_buys, size_multiplier = engine_runner.get_india_vix_regime()

        self.assertIsNone(value)
        self.assertEqual(regime, "UNKNOWN")
        self.assertFalse(allow_buys)
        self.assertEqual(size_multiplier, 0.0)

    def test_intraday_timing_rejects_previous_session_data(self):
        index = pd.date_range("2026-12-17 10:00", periods=6, freq="15min")
        frame = make_ohlcv(index, [100, 101, 100, 102, 101, 102])
        now = engine_runner.IST.localize(datetime(2026, 12, 18, 10, 30))
        with patch.object(engine_runner.yf, "download", return_value=frame):
            result = engine_runner.fetch_intraday_15m_timing(["AAA"], now_ist=now)

        self.assertEqual(result, {})

    def test_flat_multi_symbol_yfinance_response_retries_individually(self):
        index = pd.date_range("2026-01-01", periods=20, freq="D")
        frame = make_ohlcv(index, range(100, 120))
        with patch.object(broker_feed.yf, "download", side_effect=[frame, frame, frame]) as download:
            result = broker_feed.MarketDataFeed().download_batch_ohlcv(["AAA", "BBB"])

        self.assertEqual(set(result), {"AAA", "BBB"})
        self.assertEqual(download.call_count, 3)

    def test_groq_http_error_is_in_failure_telemetry(self):
        engine = engine_runner.MultiAgentDebateEngine()
        engine.groq_key = "test-key"
        response = type("Response", (), {"status_code": 503, "text": "unavailable"})()
        with patch.object(engine_runner.requests, "post", return_value=response):
            self.assertEqual(engine._call_groq("prompt"), {})

        self.assertEqual(engine.failure_counts.get("groq_http_503"), 1)

    def test_missing_fii_dii_data_is_not_reported_as_zero(self):
        feed = broker_feed.MarketDataFeed()
        empty_response = Mock(status_code=200)
        empty_response.json.return_value = []
        with patch.object(feed.session, "get", side_effect=[Mock(), empty_response]):
            result = feed.fetch_fii_dii_activity()

        self.assertIsNone(result["fii_net_cr"])
        self.assertIsNone(result["dii_net_cr"])


if __name__ == "__main__":
    unittest.main()
