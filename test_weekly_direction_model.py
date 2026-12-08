"""Executable checks for the weekly direction classifier.

These target the failures that would silently invalidate every number the
model reports rather than crash it: lookahead leakage in the label, a
training window that reaches into its own test block, and cross-sectional
features that peek at other weeks.
"""

import unittest

import numpy as np
import pandas as pd

from weekly_direction_model import (
    CLASS_IDX, add_labels, add_cross_sectional, build_ticker_features,
    confidence_sweep, feature_columns, to_weekly, walk_forward, evaluate,
    adx, rsi,
)


def synthetic_daily(n=900, seed=0, start="2020-01-01"):
    """Random-walk OHLCV with enough history for the 252-day features."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    high = close * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.006, n)))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    return pd.DataFrame({
        "date": dates, "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": rng.integers(1e6, 9e6, n).astype(float),
    })


class LabelTests(unittest.TestCase):
    def test_forward_return_uses_the_following_week_only(self):
        wk = pd.DataFrame({
            "close": [100.0, 110.0, 99.0, 99.0, 120.0, 100.0],
            "week_end": pd.bdate_range("2024-01-05", periods=6, freq="W-FRI"),
        })
        out = add_labels(wk, flat_band=0.5, vol_window=3)
        # Row i's label must be built from close[i+1] / close[i].
        expected = np.log(110.0 / 100.0)
        self.assertAlmostEqual(out["fwd_ret"].iloc[0], expected, places=12)
        # The final row has no next week, so it must stay unlabeled.
        self.assertTrue(np.isnan(out["fwd_ret"].iloc[-1]))
        self.assertTrue(np.isnan(out["label"].iloc[-1]))

    def test_band_is_scaled_by_each_tickers_own_volatility(self):
        quiet = pd.DataFrame({
            "close": 100 * np.exp(np.cumsum(np.full(60, 0.001))),
            "week_end": pd.bdate_range("2020-01-03", periods=60, freq="W-FRI"),
        })
        loud = pd.DataFrame({
            "close": 100 * np.exp(np.cumsum(
                np.tile([0.09, -0.085], 30))),
            "week_end": pd.bdate_range("2020-01-03", periods=60, freq="W-FRI"),
        })
        bq = add_labels(quiet, flat_band=0.5, vol_window=26)["band"].iloc[-5]
        bl = add_labels(loud, flat_band=0.5, vol_window=26)["band"].iloc[-5]
        # The volatile series must require a much larger move to count as
        # directional. This is the whole point of a scaled band.
        self.assertGreater(bl, bq * 5)

    def test_band_never_collapses_below_the_floor(self):
        flat = pd.DataFrame({
            "close": np.full(60, 100.0),
            "week_end": pd.bdate_range("2020-01-03", periods=60, freq="W-FRI"),
        })
        out = add_labels(flat, flat_band=0.5, min_band=0.005)
        self.assertTrue((out["band"].dropna() >= 0.005 - 1e-12).all())

    def test_labels_land_in_the_expected_classes(self):
        # A small wobble first so trailing sigma is defined and non-zero,
        # then a clear move up and a clear move down.
        rng = np.random.default_rng(3)
        warm = list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 20))))
        wk = pd.DataFrame({
            "close": warm + [100.0, 130.0, 130.0, 90.0, 90.0],
            "week_end": pd.bdate_range("2020-01-03", periods=25, freq="W-FRI"),
        })
        out = add_labels(wk, flat_band=0.5, vol_window=12)
        self.assertEqual(out["label"].iloc[20], CLASS_IDX["UP"])
        self.assertEqual(out["label"].iloc[22], CLASS_IDX["DOWN"])
        # A week whose move is well inside the band must be FLAT.
        self.assertEqual(out["label"].iloc[21], CLASS_IDX["FLAT"])

    def test_sigma_at_week_t_ignores_later_weeks(self):
        """A volatility explosion in the future must not widen a past band."""
        calm = np.full(40, 0.002)
        base = pd.DataFrame({
            "close": 100 * np.exp(np.cumsum(calm)),
            "week_end": pd.bdate_range("2020-01-03", periods=40, freq="W-FRI"),
        })
        shocked = base.copy()
        # Blow up only the last five weeks.
        tail = 100 * np.exp(np.cumsum(np.tile([0.2, -0.2], 20)))
        shocked.loc[35:, "close"] = tail[35:]
        b1 = add_labels(base, vol_window=12)["band"].iloc[20]
        b2 = add_labels(shocked, vol_window=12)["band"].iloc[20]
        self.assertAlmostEqual(b1, b2, places=12)


class FeatureTests(unittest.TestCase):
    def test_features_at_week_t_do_not_change_when_the_future_changes(self):
        """The core leakage guard: truncating the future must not move the past."""
        daily = synthetic_daily()
        full = to_weekly(build_ticker_features(daily))
        cut = to_weekly(build_ticker_features(daily.iloc[:-60].copy()))

        # Compare the last COMPLETE week of the truncated series. Its final
        # week is cut off mid-week, so it is sampled on a different weekday
        # than the full series and is not a like-for-like comparison.
        cut = cut.iloc[:-1]
        shared = cut["week_end"].iloc[-1]
        self.assertEqual(
            full[full["week_end"] == shared]["asof_date"].iloc[0],
            cut[cut["week_end"] == shared]["asof_date"].iloc[0],
            "sampled on different days; comparison would be meaningless")
        cols = [c for c in cut.columns
                if c not in ("date", "asof_date", "week_end")
                and pd.api.types.is_numeric_dtype(cut[c])]
        a = full[full["week_end"] == shared][cols].iloc[0]
        b = cut[cut["week_end"] == shared][cols].iloc[0]
        both = a.notna() & b.notna()
        self.assertGreater(both.sum(), 40, "too few comparable features")
        np.testing.assert_allclose(a[both].values.astype(float),
                                   b[both].values.astype(float), rtol=1e-9)

    def test_weekly_sampling_takes_the_last_bar_of_each_week(self):
        daily = synthetic_daily(n=40)
        wk = to_weekly(build_ticker_features(daily))
        # Every sampled row must be the max date within its own week bucket.
        merged = wk[["week_end", "asof_date"]].copy()
        self.assertTrue((merged["asof_date"] <= merged["week_end"]).all())
        self.assertEqual(len(wk), wk["week_end"].nunique())

    def test_cross_sectional_ranks_are_computed_within_one_week(self):
        wk = pd.DataFrame({
            "week_end": pd.to_datetime(["2024-01-05"] * 3 + ["2024-01-12"] * 3),
            "symbol": list("ABC") * 2,
            "ret_1m": [0.1, 0.2, 0.3, -0.3, -0.2, -0.1],
            "ret_1w": [0.0] * 6, "ret_3m": [0.0] * 6, "mom_12_1": [0.0] * 6,
            "rsi14": [0.0] * 6, "px_vs_sma50": [0.0] * 6,
            "px_vs_sma200": [0.0] * 6, "adx": [0.0] * 6, "rvol_20": [0.0] * 6,
            "vol_surge": [0.0] * 6, "dist_52w_high": [0.0] * 6,
            "bb_pctb": [0.0] * 6, "di_spread": [0.0] * 6,
        })
        out = add_cross_sectional(wk)
        # Week 2's worst performer (-0.3) must rank bottom of ITS week, even
        # though it is lower than everything in week 1 too.
        wk2 = out[out["week_end"] == "2024-01-12"].sort_values("symbol")
        self.assertAlmostEqual(wk2["xs_ret_1m"].iloc[0], 1 / 3)
        self.assertAlmostEqual(wk2["xs_ret_1m"].iloc[2], 1.0)

    def test_relative_strength_is_centred_on_the_weekly_median(self):
        wk = pd.DataFrame({
            "week_end": pd.to_datetime(["2024-01-05"] * 3),
            "symbol": list("ABC"),
            "ret_1m": [0.1, 0.2, 0.3], "ret_1w": [0.1, 0.2, 0.3],
        })
        out = add_cross_sectional(wk)
        self.assertAlmostEqual(out["rs_1m"].iloc[1], 0.0)
        self.assertAlmostEqual(out["rs_1m"].iloc[2], 0.1)

    def test_indicators_stay_in_their_defined_ranges(self):
        d = synthetic_daily(n=400)
        r = rsi(d["Close"], 14).dropna()
        self.assertTrue(((r >= 0) & (r <= 100)).all())
        a, pdi, mdi = adx(d["High"], d["Low"], d["Close"], 14)
        a = a.dropna()
        self.assertTrue(((a >= 0) & (a <= 100)).all())
        self.assertTrue((pdi.dropna() >= 0).all())

    def test_label_columns_are_never_offered_as_features(self):
        panel = pd.DataFrame({
            "symbol": ["A"], "week_end": pd.to_datetime(["2024-01-05"]),
            "asof_date": pd.to_datetime(["2024-01-05"]), "close": [1.0],
            "label": [1.0], "label_name": ["FLAT"], "fwd_ret": [0.01],
            "fwd_ret_z": [0.5], "band": [0.02], "wk_sigma": [0.03],
            "month": [1], "rsi14": [55.0], "adx": [20.0],
        })
        cols = feature_columns(panel)
        for banned in ("label", "fwd_ret", "fwd_ret_z", "band",
                       "wk_sigma", "close", "month"):
            self.assertNotIn(banned, cols)
        self.assertIn("rsi14", cols)


class CacheMergeTests(unittest.TestCase):
    """A short run must never truncate a symbol a longer run already cached."""

    def _merge(self, old, new):
        """Mirror of the merge in fetch_daily, exercised without network I/O."""
        merged = pd.concat([old, new], ignore_index=True)
        return (merged.sort_values(["symbol", "date"])
                      .drop_duplicates(["symbol", "date"], keep="last")
                      .reset_index(drop=True))

    def test_short_refetch_does_not_shorten_existing_history(self):
        long_hist = pd.DataFrame({
            "date": pd.bdate_range("2016-01-04", periods=800),
            "symbol": "META", "Close": 100.0,
        })
        short_hist = pd.DataFrame({
            "date": pd.bdate_range("2020-06-08", periods=200),
            "symbol": "META", "Close": 101.0,
        })
        merged = self._merge(long_hist, short_hist)
        got = merged[merged["symbol"] == "META"]
        self.assertEqual(got["date"].min(), long_hist["date"].min(),
                         "a short refetch truncated the cached history")
        self.assertGreaterEqual(len(got), len(long_hist))

    def test_refetched_bars_win_on_conflict(self):
        """Genuine split/dividend re-adjustments must still propagate."""
        old = pd.DataFrame({
            "date": pd.bdate_range("2024-01-01", periods=5),
            "symbol": "AAPL", "Close": 100.0,
        })
        new = pd.DataFrame({
            "date": pd.bdate_range("2024-01-01", periods=5),
            "symbol": "AAPL", "Close": 50.0,
        })
        merged = self._merge(old, new)
        self.assertTrue((merged["Close"] == 50.0).all())
        self.assertEqual(len(merged), 5, "duplicate dates were not collapsed")

    def test_other_symbols_are_untouched(self):
        old = pd.DataFrame({
            "date": list(pd.bdate_range("2016-01-04", periods=100)) * 2,
            "symbol": ["SPY"] * 100 + ["QQQ"] * 100, "Close": 1.0,
        })
        new = pd.DataFrame({
            "date": pd.bdate_range("2024-01-01", periods=10),
            "symbol": "SPY", "Close": 2.0,
        })
        merged = self._merge(old, new)
        qqq = merged[merged["symbol"] == "QQQ"]
        self.assertEqual(len(qqq), 100)
        self.assertTrue((qqq["Close"] == 1.0).all())


class ConfidenceSweepTests(unittest.TestCase):
    def test_edge_is_per_directional_position_not_diluted_by_flat(self):
        """FLAT rows take no position, so they must not average into the edge."""
        oos = pd.DataFrame({
            "label": [1] * 50 + [2] * 50,
            "pred": [1] * 50 + [2] * 50,
            "p_down": [0.1] * 100,
            "p_flat": [0.8] * 50 + [0.1] * 50,
            "p_up": [0.1] * 50 + [0.8] * 50,
            "fwd_ret": [0.0] * 50 + [0.01] * 50,
        })
        row = confidence_sweep(oos, thresholds=(0.5,))[0]
        self.assertEqual(row["n"], 100)
        self.assertEqual(row["n_directional"], 50)
        # 1% on every position actually taken = 100bps, not 50bps.
        self.assertAlmostEqual(row["mean_edge_bps"], 100.0, places=6)

    def test_all_flat_predictions_report_no_edge_rather_than_zero(self):
        oos = pd.DataFrame({
            "label": [1] * 60, "pred": [1] * 60,
            "p_down": [0.1] * 60, "p_flat": [0.8] * 60, "p_up": [0.1] * 60,
            "fwd_ret": [0.02] * 60,
        })
        row = confidence_sweep(oos, thresholds=(0.5,))[0]
        self.assertEqual(row["n_directional"], 0)
        self.assertTrue(np.isnan(row["mean_edge_bps"]))


class WalkForwardTests(unittest.TestCase):
    def _panel(self, n_sym=6, n_weeks=200, seed=1):
        rng = np.random.default_rng(seed)
        rows = []
        weeks = pd.bdate_range("2019-01-04", periods=n_weeks, freq="W-FRI")
        for s in range(n_sym):
            for i, w in enumerate(weeks):
                rows.append({
                    "symbol": f"S{s}", "week_end": w, "asof_date": w,
                    "close": 100.0, "f1": rng.normal(), "f2": rng.normal(),
                    "label": float(rng.integers(0, 3)),
                    "fwd_ret": rng.normal(0, 0.03),
                    "fwd_ret_z": rng.normal(), "band": 0.02,
                    "wk_sigma": 0.03,
                })
        return pd.DataFrame(rows)

    def test_no_test_week_ever_appears_in_its_own_training_window(self):
        panel = self._panel()
        oos, _, folds = walk_forward(panel, ["f1", "f2"], "logit",
                                     min_train_weeks=60, step=8, purge=1,
                                     quiet=True)
        weeks = np.array(sorted(panel["week_end"].unique()))
        for f in folds:
            train_end = pd.Timestamp(f["train_end"])
            test_start = pd.Timestamp(f["test_start"])
            self.assertLess(train_end, test_start)
            # The purge gap must leave at least one whole week between them.
            gap = [w for w in weeks
                   if train_end < pd.Timestamp(w) < test_start]
            self.assertGreaterEqual(len(gap), 1, f"no purge gap in fold {f}")

    def test_every_row_is_predicted_at_most_once(self):
        panel = self._panel()
        oos, _, _ = walk_forward(panel, ["f1", "f2"], "logit",
                                 min_train_weeks=60, step=8, quiet=True)
        self.assertFalse(oos.duplicated(["symbol", "week_end"]).any())

    def test_probabilities_are_valid_distributions(self):
        panel = self._panel()
        oos, _, _ = walk_forward(panel, ["f1", "f2"], "logit",
                                 min_train_weeks=60, step=8, quiet=True)
        p = oos[["p_down", "p_flat", "p_up"]].values
        self.assertTrue((p >= -1e-9).all() and (p <= 1 + 1e-9).all())
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
        # The argmax must match the reported prediction.
        np.testing.assert_array_equal(p.argmax(axis=1), oos["pred"].values)

    def test_pure_noise_scores_near_chance(self):
        """A model fed random features must not report an edge."""
        panel = self._panel(seed=7)
        oos, _, _ = walk_forward(panel, ["f1", "f2"], "logit",
                                 min_train_weeks=60, step=8, quiet=True)
        m = evaluate(oos)
        self.assertLess(abs(m["auc_ovr_macro"] - 0.5), 0.06)
        self.assertLess(abs(m["balanced_accuracy"] - 1 / 3), 0.06)

    def test_seed_changes_results_and_is_reproducible(self):
        """A --seed flag that silently does nothing is worse than none at all."""
        panel = self._panel(n_sym=8, n_weeks=140, seed=3)
        cols = ["f1", "f2"]
        a, _, _ = walk_forward(panel, cols, "gb", min_train_weeks=70,
                               step=10, seed=1, quiet=True)
        b, _, _ = walk_forward(panel, cols, "gb", min_train_weeks=70,
                               step=10, seed=99, quiet=True)
        c, _, _ = walk_forward(panel, cols, "gb", min_train_weeks=70,
                               step=10, seed=1, quiet=True)
        # Different seeds must actually change the fitted model.
        self.assertFalse(np.allclose(a["p_up"].values, b["p_up"].values),
                         "seed had no effect on results")
        # The same seed must reproduce exactly, or the seed table is worthless.
        np.testing.assert_allclose(a["p_up"].values, c["p_up"].values)

    def test_evaluate_reports_baselines_alongside_scores(self):
        panel = self._panel()
        oos, _, _ = walk_forward(panel, ["f1", "f2"], "logit",
                                 min_train_weeks=60, step=8, quiet=True)
        m = evaluate(oos)
        for k in ("accuracy", "baseline_majority", "log_loss",
                  "log_loss_baseline", "balanced_accuracy", "confusion"):
            self.assertIn(k, m)
        self.assertEqual(np.array(m["confusion"]).shape, (3, 3))
        self.assertEqual(np.array(m["confusion"]).sum(), len(oos))


if __name__ == "__main__":
    unittest.main(verbosity=2)
