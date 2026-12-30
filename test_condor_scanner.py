"""Offline tests for the iron condor scanner."""

import re
import subprocess
import tempfile
import unittest
from datetime import date

import numpy as np
import pandas as pd

import condor_scanner as cs

TODAY = date(2026, 12, 29)


def chain(days, vol=0.3, spot=100.0, spread=0.02):
    """Quotes priced from a known volatility."""
    out = {}
    for side, call in (("puts", False), ("calls", True)):
        rows = []
        for strike in np.arange(70, 131, 1.0):
            mid = cs.bs_price(spot, strike, days / 365, vol, call)
            rows.append({"strike": strike, "bid": max(mid - spread, 0), "ask": mid + spread})
        out[side] = pd.DataFrame(rows)
    return out


def options(**expiries):
    chains = {e.replace("_", "-")[1:]: c for e, c in expiries.items()}
    return {"spot": 100.0, "expirations": list(chains), "chains": chains}


class BuildTests(unittest.TestCase):
    def test_strikes_credit_and_risk(self):
        t = cs.build_condor(options(d2027_01_22=chain(24)), "blue_chip", today=TODAY)
        self.assertTrue(t["long_put"] < t["short_put"] < 100 < t["short_call"] < t["long_call"])
        self.assertAlmostEqual(t["put_delta"], 0.20, delta=0.04)
        self.assertAlmostEqual(t["iv"], 30, delta=0.5)
        width = max(t["short_put"] - t["long_put"], t["long_call"] - t["short_call"])
        self.assertAlmostEqual(t["max_loss"] + t["max_profit"], width * 100, delta=1)
        self.assertAlmostEqual(t["credit"] - t["natural"], 0.08, delta=0.011)  # four legs, $0.02 each

    def test_riskier_buckets_sell_further_away(self):
        o = options(d2027_01_22=chain(24))
        safe, wild = (cs.build_condor(o, b, today=TODAY) for b in ("blue_chip", "very_high_risk"))
        self.assertLess(wild["short_put"], safe["short_put"])
        self.assertGreater(wild["short_call"], safe["short_call"])

    def test_expiry_avoids_earnings_then_thin_chains(self):
        o = options(d2027_01_15=chain(17), d2027_01_22=chain(24), d2027_01_29=chain(31))
        self.assertEqual(cs.build_condor(o, "blue_chip", today=TODAY)["expiry"], "2027-01-22")
        self.assertEqual(cs.build_condor(o, "blue_chip", "2027-01-20", TODAY)["expiry"], "2027-01-15")
        late = cs.build_condor(o, "blue_chip", "2027-01-10", TODAY)
        self.assertTrue(late["earnings_inside"])
        o["chains"]["2027-01-22"]["calls"] = o["chains"]["2027-01-22"]["calls"].iloc[:0]
        self.assertEqual(cs.build_condor(o, "blue_chip", today=TODAY)["expiry"], "2027-01-29")

    def test_no_quotes_means_no_trade(self):
        self.assertIsNone(cs.build_condor(options(d2027_03_19=chain(80)), "blue_chip", today=TODAY))


class ScoreTests(unittest.TestCase):
    def row(self, **trade):
        base = cs.build_condor(options(d2027_01_22=chain(24)), "blue_chip", today=TODAY)
        row = {"trade": {**base, **trade}, "held": 85, "adx": 12, "iv_rv": 1.5, "rsi": 50}
        row["parts"] = cs.score_parts(row)
        return cs.score(row)

    def test_earnings_and_bad_fills_pull_the_score_down(self):
        best = self.row(fill_pct=90)
        self.assertEqual(best, 100)
        self.assertEqual(self.row(fill_pct=90, earnings_inside=True), 70)
        self.assertLessEqual(self.row(natural=-0.1), 25)

    def test_held_rate_counts_past_periods(self):
        trade = {"dte": 24, "low_be": 95, "high_be": 105, "spot": 100}
        self.assertEqual(cs.held_rate(pd.Series([100.0] * 200), trade), 100)
        self.assertEqual(cs.held_rate(pd.Series(100 * 1.01 ** np.arange(200)), trade), 0)
        self.assertIsNone(cs.held_rate(pd.Series([100.0] * 30), trade))


class PageTests(unittest.TestCase):
    def test_page_is_complete_and_valid(self):
        row = {"ticker": "AAA", "risk_bucket": "blue_chip", "bucket_label": "Blue Chip", "sector": "", "price": 1.0,
               "notes": "</script>", "day_change_pct": 0.1, "score": 0, "trade": None, "parts": {}}
        html = cs.render([row], {})
        self.assertNotIn("@@", html)
        self.assertEqual(html.count("</script>"), 2)
        with tempfile.NamedTemporaryFile("w", suffix=".js") as f:
            f.write(re.findall(r"<script>(.*?)</script>", html, re.S)[0])
            f.flush()
            check = subprocess.run(["node", "--check", f.name], capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stderr)


if __name__ == "__main__":
    unittest.main()
