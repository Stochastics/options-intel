"""Offline unit and regression tests for Put Selling Scanner v3 (CSP Wheel)."""
import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

from cache_utils import usable_expirations
from put_scanner import (
    classify_iv_elevation,
    compute_entry_timing,
    compute_iv_rank,
    compute_trend,
    fetch_and_analyze,
    fetch_wheel_options,
    generate_html,
    load_watchlist,
    put_sell_score,
)


def make_price_history(start=100.0, end=130.0, n=120, last_move=-1.0):
    close = np.linspace(start, end, n)
    close[-1] = close[-2] + last_move
    return pd.DataFrame(
        {
            "Open": close + 0.2,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": 1000,
        },
        index=pd.bdate_range("2026-01-01", periods=n),
    )


class WatchlistTests(unittest.TestCase):
    def test_loads_options_bag_yaml_and_bucket_overrides(self):
        yaml_text = """
options_bag:
  buckets:
    blue_chip: {target_delta: 0.20-0.30, dte: 30-45}
  tickers:
    - {ticker: AAPL, risk_bucket: blue_chip}
    - {ticker: TSLA, risk_bucket: blue_chip, note: "Lower delta (0.15-0.20)"}
    - {ticker: SOFI, risk_bucket: medium_risk}
    - {ticker: HOOD, risk_bucket: high_risk}
    - {ticker: PURR, risk_bucket: very_high_risk}
"""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "watchlist.yaml")
            with open(path, "w") as handle:
                handle.write(yaml_text)
            by_sym = {x["symbol"]: x for x in load_watchlist(path)}
        bands = {s: (x["bucket_label"], x["delta_min"], x["delta_max"]) for s, x in by_sym.items()}
        self.assertEqual(bands, {
            "AAPL": ("Blue Chip", 0.20, 0.30),
            "TSLA": ("Blue Chip", 0.15, 0.20),  # the note overrides the bucket
            "SOFI": ("Medium Risk", 0.15, 0.20),
            "HOOD": ("High Risk", 0.10, 0.15),
            "PURR": ("Very High Risk", 0.05, 0.10),
        })
        self.assertEqual((by_sym["AAPL"]["dte_min"], by_sym["AAPL"]["dte_max"]), (30, 45))


class WheelPutTests(unittest.TestCase):
    @staticmethod
    def chain(strikes, bid=1.0):
        return {side: pd.DataFrame({
            "strike": [float(s) for s in strikes], "bid": bid, "ask": 1.2, "lastPrice": 1.1,
            "impliedVolatility": 0.6, "openInterest": 10, "volume": 5}) for side in ("calls", "puts")}

    def fetch(self, near, far):
        days = [(datetime.now() + timedelta(days=d)).strftime("%Y-%m-%d") for d in (38, 52)]
        data = {"spot": 100.0, "expirations": days, "chains": dict(zip(days, (near, far)))}
        with patch("put_scanner.load_options", return_value=data):
            return days, fetch_wheel_options("X", 0.10, 0.15, cache_dir="cache")

    def test_moves_to_next_expiry_instead_of_a_riskier_strike(self):
        days, out = self.fetch(self.chain([95, 100, 110]), self.chain(range(60, 111)))
        self.assertEqual(out["expiry"], days[1])
        self.assertTrue(0.10 <= abs(out["delta"]) <= 0.15)

    def test_never_offers_a_put_above_the_delta_limit(self):
        _, out = self.fetch(self.chain([95, 100, 110]), self.chain([95, 100, 110]))
        self.assertIsNone(out["strike"])
        self.assertEqual(out["atm_iv"], 60.0)

    def test_sparse_expiry_is_skipped(self):
        data = {"spot": 100.0, "expirations": ["a", "b"],
                "chains": {"a": self.chain([110]), "b": self.chain([90, 95, 100])}}
        self.assertEqual(usable_expirations(data), ["b"])


class TrendAndEntryTests(unittest.TestCase):
    def test_trend_classification_up_flat_down(self):
        up_df = make_price_history(100, 135, 120, last_move=-1.0)
        self.assertEqual(compute_trend(up_df)["trend_state"], "UP")

        flat_df = make_price_history(100, 100.5, 120, last_move=-0.5)
        self.assertEqual(compute_trend(flat_df)["trend_state"], "FLAT")

        down_df = make_price_history(140, 100, 120, last_move=-1.0)
        self.assertEqual(compute_trend(down_df)["trend_state"], "DOWN")

    def test_red_day_entry_favors_orderly_pullbacks_in_up_or_flat(self):
        # Prior ATR is ~2.0, so -1.0 is ~-0.5 ATR -> Sweet-Spot Red (30 pts)
        up_red = compute_entry_timing(make_price_history(100, 130, 120, -1.0), "UP")
        self.assertEqual(up_red["entry_setup"], "Sweet-Spot Red")
        self.assertEqual(up_red["entry_points"], 30)

        flat_red = compute_entry_timing(make_price_history(100, 100.5, 120, -1.0), "FLAT")
        self.assertEqual(flat_red["entry_setup"], "Sweet-Spot Red")
        self.assertEqual(flat_red["entry_points"], 30)

        green = compute_entry_timing(make_price_history(100, 130, 120, +1.5), "UP")
        self.assertEqual(green["entry_setup"], "Green / Wait")
        self.assertEqual(green["entry_points"], 4)

        down = compute_entry_timing(make_price_history(140, 100, 120, -1.0), "DOWN")
        self.assertEqual(down["entry_setup"], "Downtrend")
        self.assertEqual(down["entry_points"], 0)

        crash = compute_entry_timing(make_price_history(100, 130, 120, -6.0), "UP")
        self.assertEqual(crash["entry_setup"], "Knife / Crash")
        self.assertEqual(crash["entry_points"], 8)


class ScoringAndRiskTests(unittest.TestCase):
    def test_score_rewards_up_or_flat_red_elevated_iv(self):
        ideal_up, bk = put_sell_score({
            "trend_state": "UP",
            "entry_points": 30,
            "iv_rank": 75,
            "iv_hv_ratio": 1.35,
            "opt_yield_annual": 26.0,
            "earnings_dte": None,
        })
        self.assertEqual(ideal_up, 100)
        self.assertEqual(bk, {"trend": 25, "entry": 30, "iv": 25, "yield": 20, "earnings": 0})

        ideal_flat, _ = put_sell_score({
            "trend_state": "FLAT",
            "entry_points": 30,
            "iv_rank": 75,
            "iv_hv_ratio": 1.35,
            "opt_yield_annual": 26.0,
        })
        self.assertEqual(ideal_flat, 95)

        green_day, _ = put_sell_score({
            "trend_state": "UP",
            "entry_points": 4,
            "iv_rank": 75,
            "iv_hv_ratio": 1.35,
            "opt_yield_annual": 26.0,
        })
        self.assertLess(green_day, ideal_flat)

        ern_risk, _ = put_sell_score({
            "trend_state": "UP",
            "entry_points": 30,
            "iv_rank": 75,
            "iv_hv_ratio": 1.35,
            "opt_yield_annual": 26.0,
            "earnings_dte": 5,
            "opt_dte": 38,
        })
        self.assertEqual(ern_risk, 80)

    def test_iv_rank_from_cache_samples(self):
        samples = [20.0 + i for i in range(20)]  # 20..39
        ivr, lo, hi, src = compute_iv_rank(35.0, make_price_history()["Close"], samples)
        self.assertEqual((lo, hi), (20.0, 39.0))
        self.assertEqual(ivr, 79)
        self.assertIn("cache 20d", src)

    def test_iv_elevation_is_ticker_relative(self):
        ratio, status = classify_iv_elevation(26.0, 20.0)
        self.assertEqual(ratio, 1.3)
        self.assertEqual(status, "HIGH")

        ratio_low, status_low = classify_iv_elevation(45.0, 60.0)
        self.assertEqual(ratio_low, 0.75)
        self.assertEqual(status_low, "CHEAP")


class DashboardTests(unittest.TestCase):
    def test_analysis_and_dashboard_render_lightweight_charts(self):
        with patch("put_scanner.load_price", side_effect=lambda *args: make_price_history()), \
             contextlib.redirect_stdout(io.StringIO()):
            rows, charts = fetch_and_analyze(
                [{"symbol": "AAPL", "risk_bucket": "blue_chip", "sector": "Tech Hardware"}],
                skip_iv=True,
                skip_earnings=True,
                cache_dir="offline",
            )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["trend_state"], "UP")
        self.assertEqual(rows[0]["entry_points"], 30)
        html = generate_html(rows, charts)
        self.assertIn("lightweight-charts", html)
        self.assertIn("createPriceLine", html)
        data = json.loads(re.search(r"const tableData = (.*?);\n", html).group(1))
        self.assertEqual(data[0]["ticker"], "AAPL")
        self.assertEqual(data[0]["risk_bucket"], "blue_chip")

    def test_short_history_ipo_scores_using_20ma_fallback(self):
        ipo_df = make_price_history(start=160.0, end=145.0, n=22, last_move=-5.0)
        with patch("put_scanner.load_price", side_effect=lambda *args: ipo_df), \
             contextlib.redirect_stdout(io.StringIO()):
            rows, _ = fetch_and_analyze(
                [{"symbol": "ANT", "risk_bucket": "medium_risk", "sector": "AI"}],
                skip_iv=True,
                skip_earnings=True,
                cache_dir="offline",
            )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ticker"], "ANT")
        self.assertEqual(rows[0]["trend_state"], "DOWN")
        self.assertIsNone(rows[0]["ma50"])
        self.assertIsNone(rows[0]["dist_50ma_pct"])


if __name__ == "__main__":
    unittest.main()
