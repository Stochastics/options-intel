"""Offline regression coverage for pullback entry timing."""
import contextlib
import io
import json
import re
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from put_scanner import compute_entry_timing, fetch_and_analyze, generate_html, put_sell_score


def price_history(move=-1.0):
    close = np.linspace(100, 130, 100)
    close[-1] = close[-2] + move
    return pd.DataFrame({
        "Open": close + 0.2, "High": close + 1,
        "Low": close - 1, "Close": close, "Volume": 1000,
    }, index=pd.bdate_range("2026-01-01", periods=100))


class EntryTimingTests(unittest.TestCase):
    def test_pullback_sizes_and_no_chasing(self):
        for move, points in [(-0.1, 4), (-0.5, 10), (-1, 10), (-2, 10),
                             (-2.5, 4), (-3, 4), (-3.1, 0), (0, 0), (1, 0)]:
            with self.subTest(move=move):
                result = compute_entry_timing(price_history(move), True)
                self.assertTrue(result["trend_intact"])
                self.assertEqual(result["entry_points"], points)

    def test_requires_cloud_price_support_and_rising_average(self):
        self.assertEqual(compute_entry_timing(price_history(), False)["entry_points"], 0)
        self.assertEqual(compute_entry_timing(price_history(-12), True)["entry_points"], 0)
        df = price_history()
        close = np.linspace(140, 100, 100)
        close[-2:] = [125, 124]  # Red day above MA, but MA still falling.
        df["Close"] = close
        self.assertEqual(compute_entry_timing(df, True)["entry_points"], 0)

    def test_close_to_close_includes_gap_and_excludes_current_range(self):
        df = price_history()
        df.loc[df.index[-1], "Open"] = df["Close"].iloc[-1] - 2
        baseline = compute_entry_timing(df, True)
        self.assertLess(baseline["day_change_pct"], 0)  # Green candle, red day.
        self.assertEqual(baseline["entry_points"], 10)
        df.loc[df.index[-1], ["High", "Low"]] = [200, 50]
        self.assertEqual(compute_entry_timing(df, True), baseline)

    def test_unavailable_baseline_does_not_earn_bonus(self):
        df = price_history().tail(10)
        self.assertEqual(compute_entry_timing(df, True)["entry_points"], 0)
        df = price_history()
        df.loc[df.index[-2], "Close"] = 0
        result = compute_entry_timing(df, True)
        self.assertIsNone(result["day_change_pct"])
        self.assertEqual(result["entry_points"], 0)

    def test_timing_changes_ranking_even_when_original_score_saturates(self):
        row = {"above_cloud": True, "RSI_14": 40, "iv": 60,
               "ROC_10": 3, "accel": 4, "ndx_rel_strength": 3,
               "dist_to_fib_618_pct": 0, "dist_to_fib_50_pct": 0,
               "opt_roc": 3}
        self.assertEqual(put_sell_score(row), 90)
        self.assertEqual(put_sell_score(dict(row, entry_points=10)), 100)
        modest = {"above_cloud": True, "entry_points": 10}
        self.assertLess(put_sell_score(dict(modest, earnings_dte=2)), put_sell_score(modest))

    def test_analysis_and_dashboard_carry_entry_fields(self):
        with patch("put_scanner.load_price", side_effect=lambda *args: price_history()), \
             contextlib.redirect_stdout(io.StringIO()):
            rows, charts, ndx = fetch_and_analyze(
                [{"symbol": "TEST"}], skip_iv=True, skip_earnings=True, cache_dir="offline")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["entry_points"], 10)
        html = generate_html(rows, charts, ndx)
        data = json.loads(re.search(r"const tableData = (.*?);\n", html).group(1))
        self.assertEqual(data[0]["entryPoints"], 10)
        self.assertLess(data[0]["dayChange"], 0)
        self.assertEqual(data[0]["priceAsOf"], price_history().index[-1].strftime("%Y-%m-%d"))
        self.assertIn("Uptrend + Pullback", html)


if __name__ == "__main__":
    unittest.main()
