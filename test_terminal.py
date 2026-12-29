"""Offline tests for the Strike Desk data layer."""

import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

import terminal_data as td
from scanner_v3_ui import compute_overlays


def chain(bid=1.0, ask=1.2, spot=100.0):
    puts = pd.DataFrame([{"strike": 95.0, "bid": bid, "ask": ask, "lastPrice": 9.0}])
    return {"spot": spot, "chains": {"2027-02-05": {"puts": puts, "calls": puts}}}


PUT = {"id": 1, "ticker": "ABC", "type": "short_put", "strike": 95.0,
       "expiry": "2027-02-05", "qty": 2, "price": 3.0}


class MarkTests(unittest.TestCase):
    def test_short_put_profit_and_flags(self):
        out = td.mark(PUT, chain(), "2027-01-20", today=date(2026, 12, 28))
        self.assertEqual(out["pnl"], 380.0)
        self.assertEqual(out["cushion"], 5.0)
        self.assertIn("63% of premium captured", out["flags"])
        self.assertIn("Earnings 2027-01-20 before expiry", out["flags"])

    def test_missing_quote_uses_last_and_says_so(self):
        out = td.mark(PUT, chain(bid=0, ask=0, spot=90), None, today=date(2026, 12, 28))
        self.assertEqual((out["mark"], out["quoted"]), (9.0, False))
        self.assertIn("In the money", out["flags"])

    def test_unknown_contract_has_no_pnl(self):
        out = td.mark({**PUT, "strike": 50.0}, chain(), None, today=date(2026, 12, 28))
        self.assertIsNone(out["pnl"])


class WatchlistTests(unittest.TestCase):
    ORIGINAL = ("bag:\n  tickers:\n    # core\n    - ticker: AAA\n      sector: X\n"
                "      note: \"n\"\n    - ticker: BBB\n      sector: Y\n")

    def test_add_then_remove_restores_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "watchlist.yaml"
            path.write_text(self.ORIGINAL)
            with mock.patch.object(td, "WATCHLIST", path), mock.patch.object(td, "OUT", Path(folder)):
                td.edit_watchlist("add", "ccc", "blue_chip", "Tech: bad")
                self.assertEqual(td.watchlist(), ["AAA", "BBB", "CCC"])
                self.assertIn("sector: Tech bad", path.read_text())
                td.edit_watchlist("bucket", "CCC", "very_high_risk")
                self.assertEqual(td.watchlist_buckets()["CCC"], "very_high_risk")
                self.assertIn("sector: Tech bad", path.read_text())
                self.assertRaises(ValueError, td.edit_watchlist, "bucket", "CCC", "yolo")
                td.edit_watchlist("remove", "CCC")
                self.assertEqual(path.read_text(), self.ORIGINAL)
                td.edit_watchlist("remove", "AAA")
                self.assertNotIn("note", path.read_text())
                self.assertRaises(ValueError, td.edit_watchlist, "add", "BBB")


class ParseTests(unittest.TestCase):
    def test_embedded_json_and_non_finite_values(self):
        data = td.embedded('<script>const tableData = [{"a": Infinity}];</script>', "tableData")
        self.assertEqual(td.clean(data), [{"a": None}])


class OverlayTests(unittest.TestCase):
    def test_ichimoku_fibs_and_rsi(self):
        days = pd.bdate_range("2026-01-01", periods=120)
        close = pd.Series(range(100, 220), index=days, dtype=float)
        out = compute_overlays(pd.DataFrame({"High": close + 1, "Low": close - 1, "Close": close}), 50)
        self.assertEqual(len(out["tenkan"]), 50)
        # Last 9 bars span highs of 220 and lows of 210.
        self.assertEqual(out["tenkan"][-1]["value"], 215.0)
        # The cloud is shifted 26 bars: 52-bar midpoint ending at close 193.
        self.assertEqual(out["senkou_b"][-1]["value"], 167.5)
        self.assertEqual(out["rsi"][-1]["value"], 100.0)
        fibs = {f["label"]: f["price"] for f in out["fibs"]}
        self.assertEqual((fibs["0"], fibs["0.5"], fibs["1"]), (220.0, 189.5, 159.0))


if __name__ == "__main__":
    unittest.main()
