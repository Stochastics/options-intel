"""Offline tests for the Breaking tab."""

import unittest
from datetime import datetime, timedelta, timezone

import pandas as pd

import wild
from morning_briefing import classify_headline

NOW = datetime(2026, 12, 29, 18, tzinfo=timezone.utc)


def story(title, outlet, hours=1):
    return {"title": title, "outlet": outlet, "link": "https://x.test", "at": NOW - timedelta(hours=hours)}


def closes(last):
    steps = [100 + (i % 2) for i in range(60)]  # about 1% a day
    return pd.Series([*steps, last], index=pd.bdate_range("2026-01-01", periods=61), dtype=float)


class MoveTests(unittest.TestCase):
    def test_only_big_moves_count(self):
        self.assertIsNone(wild.move_item("AAA", "AAA", closes(102)))
        self.assertIn("down 30.7%", wild.move_item("AAA", "AAA", closes(70))["title"])

    def test_after_hours_drop(self):
        item = wild.move_item("AAA", "AAA", closes(101), late=(80.0, "after hours"))
        self.assertIn("down 20.8% after hours", item["title"])

    def test_volume_spike_without_a_move(self):
        volume = pd.Series([100.0] * 60 + [900.0], index=closes(101).index)
        self.assertIn("volume is 9x", wild.move_item("AAA", "AAA", closes(101), volume)["title"])


class FlowTests(unittest.TestCase):
    def test_flags_new_contracts_and_lopsided_trading(self):
        def row(ticker, vol, ratio, notional):
            return {"ticker": ticker, "side": "PUT", "strike": 600.0, "exp": "2027-01-15", "vol": vol,
                    "oi": 100, "vol_oi": ratio, "notional": notional}
        flow = {"notional": [row("QQQ", 12000, 18, 11e6), row("DULL", 5000, 1.2, 50e6)],
                "by_ticker": [{"ticker": "IWM", "call_vol": 10_000, "put_vol": 80_000, "total_vol": 90_000},
                              {"ticker": "TINY", "call_vol": 1, "put_vol": 90, "total_vol": 91}]}
        self.assertEqual({i["ticker"] for i in wild.find_flow(flow)}, {"QQQ", "IWM"})

    def test_volatility_needs_a_fresh_jump(self):
        days = {"2026-12-28": 30.0, "2026-12-29": 45.0}
        self.assertEqual(len(wild.find_volatility({"AAA": days}, "2026-12-29")), 1)
        self.assertEqual(wild.find_volatility({"AAA": days}, "2026-12-30"), [])


class NewsTests(unittest.TestCase):
    def news(self, *rows):
        return wild.group_news(rows, ["NVDA", "V", "C"], NOW)

    def test_needs_more_than_one_outlet(self):
        one = story("Jensen Huang resigns", "A")
        self.assertEqual(self.news(one), [])
        self.assertEqual(self.news(one, story("Nvidia CEO resigns amid probe", "B"))[0]["ticker"], "NVDA")

    def test_a_return_leads_over_the_exit(self):
        items = self.news(story("Jensen Huang resigns", "A"),
                          story("Jensen Huang reinstated as Nvidia CEO", "B", 20))
        self.assertIn("reinstated", items[0]["title"])

    def test_world_events_need_wide_coverage(self):
        rows = [story(f"US strikes on Cuba, report {i}", f"Outlet {i}") for i in range(4)]
        self.assertEqual(self.news(*rows[:3]), [])
        self.assertEqual(len(self.news(*rows)), 1)

    def test_ignores_old_stories_and_guesswork(self):
        self.assertEqual(self.news(story("Nvidia CEO resigns", "A", 40), story("Nvidia CEO ousted", "B", 40)), [])
        self.assertIsNone(wild.subject("Could Nvidia's CEO be fired?", ["NVDA"]))

    def test_ignores_local_crime_and_law_firm_adverts(self):
        for title in ("Apple Valley man arrested over October death", "Walmart worker fired",
                      "ServiceNow class action alleges fraud", "Jury award against Walmart reinstated"):
            self.assertIsNone(wild.subject(title, ["AAPL", "WMT", "NOW"]), title)

    def test_short_symbols_do_not_match_ordinary_letters(self):
        self.assertEqual(classify_headline("Storm hits Washington D.C. in Trump V. Smith", "TOP", ["C", "V"])[1], [])
        self.assertEqual(classify_headline("Citigroup and Visa (NYSE: V) report", "TOP", ["C", "V"])[1], ["C", "V"])


if __name__ == "__main__":
    unittest.main()
