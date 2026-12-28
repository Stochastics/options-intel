import os
import tempfile
import unittest
from datetime import datetime, timezone

import pandas as pd

import cache_utils
import morning_briefing as mb


class MorningBriefingTests(unittest.TestCase):
    def test_parse_rss_handles_utf8_bom(self):
        xml = (
            b'\xef\xbb\xbf<?xml version="1.0" encoding="utf-8"?>'
            b'<rss version="2.0"><channel>'
            b'<item><title>FOMC Statement</title>'
            b'<link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm</link>'
            b'<pubDate>Wed, 09 Dec 2026 19:00:00 GMT</pubDate></item>'
            b'<item><title>Bad Link Item</title>'
            b'<link>javascript:alert(1)</link>'
            b'<pubDate>Tue, 08 Dec 2026 14:00:00 GMT</pubDate></item>'
            b'</channel></rss>'
        )
        items = mb._parse_rss_xml(xml)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["title"], "FOMC Statement")
        self.assertTrue(items[0]["link"].startswith("https://"))
        self.assertEqual(items[1]["link"], "")

    def test_parse_econ_calendar_filters_usd_and_flags_fed(self):
        raw = [
            {
                "title": "Core PCE Price Index m/m",
                "country": "USD",
                "date": "2026-12-23T08:30:00-05:00",
                "impact": "High",
                "forecast": "0.2%",
                "previous": "0.3%",
            },
            {
                "title": "ECB Press Conference",
                "country": "EUR",
                "date": "2026-12-23T08:45:00-05:00",
                "impact": "High",
                "forecast": "",
                "previous": "",
            },
            {
                "title": "Fed Chair Powell Speaks",
                "country": "USD",
                "date": "2026-12-22T14:00:00-05:00",
                "impact": "Medium",
                "forecast": "",
                "previous": "",
            },
            {
                "title": "Christmas Day",
                "country": "USD",
                "date": "2026-12-25T00:00:00-05:00",
                "impact": "Holiday",
                "forecast": "",
                "previous": "",
            },
        ]
        now = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        evs = mb.parse_econ_calendar(raw, now_local=now)
        self.assertEqual([e["title"] for e in evs], [
            "Fed Chair Powell Speaks",
            "Core PCE Price Index m/m",
            "Christmas Day",
        ])
        self.assertTrue(evs[0]["is_fed"])
        self.assertFalse(evs[1]["is_fed"])
        self.assertEqual(evs[2]["time"], "ALL DAY")

    def test_classify_headline_tags_category_and_watchlist_aliases(self):
        cat, tickers = mb.classify_headline(
            "Washington weighs AI chip curbs on Nvidia as crude oil tops $90",
            "MARKETS",
            ["NVDA", "XLE", "AAPL"],
        )
        self.assertEqual(cat, "GEO/ENERGY")
        self.assertIn("NVDA", tickers)
        self.assertIn("XLE", tickers)

        cat2, tickers2 = mb.classify_headline(
            "Core PCE inflation in focus after Federal Reserve rate hike",
            "MARKETS",
            ["TLT", "AAPL"],
        )
        self.assertEqual(cat2, "MACRO/FED")
        self.assertEqual(tickers2, [])

    def test_local_cache_breadth_and_options_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx = pd.date_range("2026-01-01", periods=60, freq="B")
            up_df = pd.DataFrame({"Close": [100 + i for i in range(60)]}, index=idx)
            dn_df = pd.DataFrame({"Close": [200 - i for i in range(60)]}, index=idx)
            cache_utils.save_price(tmp, "AAA", up_df)
            cache_utils.save_price(tmp, "BBB", dn_df)
            cache_utils.save_meta(tmp, ["AAA", "BBB"], "2y")

            calls = pd.DataFrame([
                {"strike": 160.0, "bid": 2.4, "ask": 2.6, "lastPrice": 2.5, "volume": 1000, "openInterest": 250, "impliedVolatility": 0.42},
                {"strike": 165.0, "bid": 0.01, "ask": 0.02, "lastPrice": 0.01, "volume": 500, "openInterest": 50, "impliedVolatility": 0.50},
            ])
            puts = pd.DataFrame([
                {"strike": 140.0, "bid": 1.9, "ask": 2.1, "lastPrice": 2.0, "volume": 600, "openInterest": 300, "impliedVolatility": 0.45},
            ])
            cache_utils.save_options(tmp, "AAA", {
                "expirations": ["2027-01-15"],
                "spot": 159.0,
                "chains": {"2027-01-15": {"calls": calls, "puts": puts}},
            })
            cache_utils.save_earnings(tmp, "AAA", 12, "2027-01-02")
            cache_utils.save_earnings(tmp, "BBB", None, None)

            breadth = mb.compute_watchlist_breadth(tmp)
            self.assertEqual(breadth["total"], 2)
            self.assertEqual(breadth["adv"], 1)
            self.assertEqual(breadth["dec"], 1)
            self.assertEqual(breadth["pct_above_20"], 50)
            self.assertEqual(breadth["pct_above_50"], 50)
            self.assertIsNone(breadth["pct_above_200"])

            flow = mb.compute_options_flow(tmp)
            self.assertEqual(flow["status"], "ok")
            self.assertEqual(flow["agg"]["call_vol"], 1500)
            self.assertEqual(flow["agg"]["put_vol"], 600)
            # Penny option (mid 0.015) should be excluded from unusual list
            self.assertEqual(len(flow["unusual"]), 2)
            self.assertEqual(flow["unusual"][0]["side"], "CALL")
            self.assertEqual(flow["unusual"][0]["vol_oi"], 4.0)

            ern = mb.pull_earnings_radar(tmp, offline=True)
            self.assertEqual(ern["nearest_dte"], 12)
            self.assertEqual(ern["watchlist"][0]["risk"], "CAUTION")
            self.assertEqual(ern["etf_or_none"], 1)

    def test_page_escapes_script_close_tag(self):
        intel = mb.collect_intel(None, None, offline=True)
        intel["headlines"]["items"] = [{
            "source": "CNBC",
            "category": "MARKETS",
            "tickers": [],
            "title": "Test </script><script>alert(1)</script>",
            "link": "https://example.com",
            "age": "1m ago",
        }]
        html = mb.page(intel, "Monday // 21 Dec 2026 // 10:30", "OFFLINE")
        self.assertNotIn("Test </script>", html)
        self.assertIn(r"Test <\/script>", html)
        for mod_id in ("sec-econ", "sec-fed", "sec-sectors", "sec-breadth", "sec-flow", "sec-earnings", "sec-headlines"):
            self.assertIn(f'id="{mod_id}"', html)


if __name__ == "__main__":
    unittest.main()
