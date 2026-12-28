"""Offline unit tests for shared v3 Lightweight Charts UI (butterfly, long call, straddle)."""
import json
import os
import re
import subprocess
import tempfile
import unittest

import numpy as np
import pandas as pd

from scanner_v3_ui import (
    build_lwc_data,
    render_butterfly_html,
    render_long_call_html,
    render_straddle_html,
    safe_json,
)


def _sample_df(n=40):
    idx = pd.bdate_range("2026-09-01", periods=n)
    close = np.linspace(50.0, 62.0, n)
    df = pd.DataFrame(
        {
            "Open": close - 0.3,
            "High": close + 0.8,
            "Low": close - 0.8,
            "Close": close,
            "Volume": np.full(n, 250_000.0),
        },
        index=idx,
    )
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["MA_50"] = df["Close"].rolling(50).mean()
    df["BB_upper"] = df["MA_20"] + 2.0
    df["BB_ma"] = df["MA_20"]
    df["BB_lower"] = df["MA_20"] - 2.0
    return df


def _check_inline_js(html):
    """Extract inline <script> bodies and syntax-check with node --check when available."""
    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
    assert scripts, "Expected inline <script> block in rendered HTML"
    for src in scripts:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tmp:
            tmp.write(src)
            tmp_path = tmp.name
        try:
            proc = subprocess.run(
                ["node", "--check", tmp_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise AssertionError(f"node --check failed:\n{proc.stderr}")
        finally:
            os.unlink(tmp_path)


class BuildLwcDataTests(unittest.TestCase):
    def test_dedupes_dates_skips_nans_and_sorts_markers(self):
        df = _sample_df(30)
        # Inject duplicate timestamp and a NaN bar
        dup = df.iloc[[-1]].copy()
        dup["Close"] = 99.0
        bad = df.iloc[[0]].copy()
        bad.index = pd.DatetimeIndex(["2026-08-31"])
        bad["Open"] = np.nan
        combined = pd.concat([df, dup, bad])

        d1 = df.index[5].strftime("%Y-%m-%d")
        d2 = df.index[20].strftime("%Y-%m-%d")
        markers = [
            {"time": d2, "position": "belowBar", "color": "#34d399", "shape": "arrowUp", "text": "+8%"},
            {"time": d1, "position": "belowBar", "color": "#f87171", "shape": "arrowUp", "text": "-3%"},
            {"time": d1, "position": "belowBar", "color": "#fbbf24", "shape": "arrowUp", "text": "dup"},
            {"time": "1999-01-01", "position": "belowBar", "color": "#60a5fa", "shape": "arrowUp", "text": "oor"},
        ]

        lwc = build_lwc_data(
            combined,
            max_bars=50,
            line_cols={"ma20": "MA_20", "ma50": "MA_50"},
            markers=markers,
        )
        self.assertEqual(len(lwc["candles"]), 30)
        self.assertEqual(lwc["candles"][-1]["close"], 99.0)
        self.assertEqual(len(lwc["ma20"]), 11)  # 30 - 20 + 1
        self.assertEqual(len(lwc["ma50"]), 0)   # all NaN for 30 bars
        self.assertEqual([m["time"] for m in lwc["markers"]], [d1, d2])

    def test_safe_json_escapes_script_close(self):
        encoded = safe_json({"note": "</script><script>alert(1)</script>"})
        self.assertNotIn("</script>", encoded)
        self.assertEqual(json.loads(encoded)["note"], "</script><script>alert(1)</script>")


class RenderV3HtmlTests(unittest.TestCase):
    def setUp(self):
        df = _sample_df(40)
        self.chart = {
            "CELH": build_lwc_data(
                df,
                line_cols={
                    "ma20": "MA_20",
                    "ma50": "MA_50",
                    "ma200": "MA_50",
                    "bb_upper": "BB_upper",
                    "bb_mid": "BB_ma",
                    "bb_lower": "BB_lower",
                },
                markers=[{"time": df.index[-5].strftime("%Y-%m-%d"), "position": "belowBar", "color": "#34d399", "shape": "arrowUp", "text": "+12%"}],
            ),
            "MSFT": build_lwc_data(df, line_cols={"ma20": "MA_20", "ma50": "MA_50"}),
        }

    def test_render_butterfly_v3(self):
        rows = [
            {
                "ticker": "CELH", "risk_bucket": "medium_risk", "bucket_label": "Medium Risk",
                "sector": "Consumer / Beverages", "notes": "Test </script> note",
                "price": 34.5, "day_change_pct": -1.2, "score": 84,
                "adx": 14.2, "adx_slope": -1.4, "adx_accel": -0.3,
                "bb_width": 8.4, "bb_width_pctile": 18.0,
                "range_10d_pct": 5.1, "range_20d_pct": 8.8, "range_30d_pct": 11.4,
                "RSI_14": 49.5, "realized_vol_20": 32.0, "atr_pct": 2.9,
                "iv": 48.0, "iv_rv_ratio": 1.5,
                "trade": {"lower_strike": 32.5, "center_strike": 35.0, "upper_strike": 37.5, "wing_width": 2.5, "debit": 0.45, "max_profit": 2.05, "risk_reward": 4.6, "expiry": "2027-01-15", "dte": 22},
                "earnings_dte": 42, "earnings_date": "2027-02-04",
            },
            {
                "ticker": "MSFT", "risk_bucket": "blue_chip", "bucket_label": "Blue Chip",
                "sector": "Tech", "notes": "",
                "price": 245.0, "day_change_pct": 0.5, "score": 60,
                "adx": 22.0, "adx_slope": 0.4, "adx_accel": 0.1,
                "bb_width": 10.2, "bb_width_pctile": 45.0,
                "range_10d_pct": 4.0, "range_20d_pct": 7.5, "range_30d_pct": 10.0,
                "RSI_14": 54.0, "realized_vol_20": None, "atr_pct": 1.4,
                "iv": None, "iv_rv_ratio": None, "trade": None,
                "earnings_dte": 10, "earnings_date": "2027-01-03",
            },
        ]
        html = render_butterfly_html(rows, self.chart)
        self.assertIn("lightweight-charts@4.2.1", html)
        self.assertIn("BUTTERFLY <span>PIN</span> SCANNER", html)
        self.assertIn("CELH", html)
        self.assertNotIn("Test </script> note", html)
        _check_inline_js(html)

    def test_render_long_call_v3(self):
        rows = [
            {
                "ticker": "CELH", "risk_bucket": "medium_risk", "bucket_label": "Medium Risk",
                "sector": "Consumer / Beverages", "notes": "Pullback",
                "price": 34.5, "day_change_pct": 0.8, "score": 82,
                "signal_fires": True, "trend_up": True, "pullback_present": True, "structure_intact": True,
                "rsi": 44.2, "roc_21": -4.5, "roc_63": 12.0, "ret_1y": 24.5, "mdd_1y": -18.2,
                "dd_from_20h": -7.4, "dd_from_52wh": -14.0, "dist_50ma_pct": -1.2, "dist_200ma_pct": 9.8,
                "cloud_status": "Above", "macd_turning_up": True, "atr_pct": 3.1, "rel_strength": 6.4,
                "iv": 48.0, "iv_rank": 35.0,
                "conservative_strike": 30.0, "aggressive_strike": 35.0, "suggested_dte": "180-270",
                "earnings_dte": 42, "earnings_date": "2027-02-04",
                "bt_stats": {"n_signals": 4, "win_rate_45d": 75.0, "avg_ret_45d": 6.1, "win_rate_90d": 75.0, "avg_ret_90d": 14.3, "pf_90d": 2.8, "win_rate_180d": 100.0, "avg_ret_180d": 22.0},
            },
            {
                "ticker": "MSFT", "risk_bucket": "blue_chip", "bucket_label": "Blue Chip",
                "sector": "Tech", "notes": "",
                "price": 245.0, "day_change_pct": None, "score": 40,
                "signal_fires": False, "trend_up": False, "pullback_present": False, "structure_intact": False,
                "rsi": 55.0, "roc_21": 1.0, "roc_63": 2.0, "ret_1y": None, "mdd_1y": -10.0,
                "dd_from_20h": -1.0, "dd_from_52wh": -3.0, "dist_50ma_pct": 2.0, "dist_200ma_pct": 5.0,
                "cloud_status": "In Cloud", "macd_turning_up": False, "atr_pct": 1.4, "rel_strength": -1.0,
                "iv": None, "iv_rank": None,
                "conservative_strike": 220.0, "aggressive_strike": 245.0, "suggested_dte": "180-270",
                "earnings_dte": None, "earnings_date": None,
                "bt_stats": None,
            },
        ]
        html = render_long_call_html(rows, self.chart, {"price": 21500, "roc_10": 1.8, "accel_10": 0.4})
        self.assertIn("lightweight-charts@4.2.1", html)
        self.assertIn("LONG CALL <span>LEAPS</span> SCANNER", html)
        self.assertIn("Active Signals: <strong>1</strong>", html)
        _check_inline_js(html)

    def test_render_straddle_v3(self):
        rows = [
            {
                "ticker": "CELH", "risk_bucket": "medium_risk", "bucket_label": "Medium Risk",
                "sector": "Consumer / Beverages", "notes": "",
                "price": 34.5, "day_change_pct": -0.4, "score": 78,
                "adx": 16.0, "adx_slope": -0.5, "bb_width": 9.2, "bb_width_pctile": 15.0,
                "RSI_14": 48.0, "realized_vol_20": 42.0, "avg_abs_move_20d": 8.5,
                "vol_surge": 1.35, "atr_pct": 3.0,
                "iv": 36.0, "iv_rank": 14.0, "iv_pctile": 12.0, "iv_rv_ratio": 0.86,
                "iv_near": 34.0, "iv_far": 38.0, "iv_term_ratio": 0.89,
                "trade": {"strike": 35.0, "debit": 3.20, "call_ask": 1.55, "put_ask": 1.65, "be_lower": 31.8, "be_upper": 38.2, "be_pct": 9.3, "expiry": "2027-01-15", "dte": 22, "implied_move_pct": 9.3},
                "be_pct": 9.3, "hist_vs_implied": 0.91,
                "earnings_dte": 15, "earnings_date": "2027-01-08",
            },
            {
                "ticker": "MSFT", "risk_bucket": "blue_chip", "bucket_label": "Blue Chip",
                "sector": "Tech", "notes": "",
                "price": 245.0, "day_change_pct": 0.2, "score": 45,
                "adx": 20.0, "adx_slope": 0.1, "bb_width": 7.0, "bb_width_pctile": 50.0,
                "RSI_14": 52.0, "realized_vol_20": None, "avg_abs_move_20d": None,
                "vol_surge": 1.0, "atr_pct": 1.2,
                "iv": None, "iv_rank": None, "iv_pctile": None, "iv_rv_ratio": None,
                "iv_near": None, "iv_far": None, "iv_term_ratio": None,
                "trade": None, "be_pct": None, "hist_vs_implied": None,
                "earnings_dte": None, "earnings_date": None,
            },
        ]
        html = render_straddle_html(rows, self.chart)
        self.assertIn("lightweight-charts@4.2.1", html)
        self.assertIn("LONG STRADDLE <span>VOL</span> SCANNER", html)
        self.assertIn("Cheapest Vol (IVR &lt; 20): <strong>1</strong>", html)
        _check_inline_js(html)


if __name__ == "__main__":
    unittest.main()
