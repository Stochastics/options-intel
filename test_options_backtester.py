"""Focused executable checks for the quote-aware backtest engine."""

import unittest
from pathlib import Path

import pandas as pd

from options_backtester import BacktestConfig, OptionBacktester, normalize_orats


def chain(days):
    rows = []
    for trade_date, bid, ask, stock in days:
        rows.append({
            "ticker": "TEST", "trade_date": pd.Timestamp(trade_date),
            "expiration": pd.Timestamp("2024-02-16"), "dte": 45,
            "strike": 95.0, "underlying": stock, "right": "PUT",
            "bid": bid, "ask": ask, "iv": 0.3, "delta": -0.3,
            "volume": 100, "open_interest": 1000,
        })
    return pd.DataFrame(rows)


class BacktesterTests(unittest.TestCase):
    def test_normalize_strike_rows_into_call_and_put_contracts(self):
        raw = pd.DataFrame([{
            "ticker": "test", "tradeDate": "2024-01-02", "expirDate": "2024-02-16",
            "dte": 45, "strike": 100, "stockPrice": 101,
            "callBidPrice": 2.0, "callAskPrice": 2.2, "callMidIv": 0.32,
            "putBidPrice": 1.5, "putAskPrice": 1.7, "putMidIv": 0.29, "delta": 0.7,
        }])
        contracts = normalize_orats(raw, Path("fixture.parquet"))
        self.assertEqual(set(contracts["right"]), {"CALL", "PUT"})
        self.assertEqual(contracts.loc[contracts["right"] == "PUT", "bid"].iloc[0], 1.5)
        self.assertAlmostEqual(contracts.loc[contracts["right"] == "PUT", "delta"].iloc[0], -0.3)

    def test_cash_secured_put_closes_at_profit_target_using_ask(self):
        config = BacktestConfig(
            strategy="cash_secured_put", tickers=("TEST",), initial_capital=20_000,
            entry_every=99, profit_target=0.50, stop_loss=None, min_dte=30, max_dte=60,
            target_dte=45, target_delta=0.30, fee_per_contract=0.0,
        )
        result = OptionBacktester(chain([
            ("2024-01-02", 2.00, 2.20, 100.0),
            ("2024-01-03", 0.80, 0.95, 101.0),
        ]), config).run()
        self.assertEqual(len(result.trades), 1)
        trade = result.trades.iloc[0]
        self.assertEqual(trade["reason"], "profit_target")
        self.assertAlmostEqual(trade["pnl"], 105.0)  # sold at 2.00, bought at 0.95
        self.assertAlmostEqual(result.equity.iloc[0]["equity"], 19_980.0)  # mark short at 2.20 ask

    def test_covered_call_includes_stock_and_option_legs(self):
        calls = chain([
            ("2024-01-02", 2.00, 2.20, 100.0),
            ("2024-01-03", 0.80, 0.95, 105.0),
        ])
        calls["right"] = "CALL"
        calls["strike"] = 105.0
        calls["delta"] = 0.30
        config = BacktestConfig(
            strategy="covered_call", tickers=("TEST",), initial_capital=20_000,
            entry_every=99, profit_target=0.50, stop_loss=None, min_dte=30, max_dte=60,
            target_dte=45, target_delta=0.30, fee_per_contract=0.0,
        )
        result = OptionBacktester(calls, config).run()
        self.assertEqual(result.trades.iloc[0]["reason"], "profit_target")
        self.assertAlmostEqual(result.trades.iloc[0]["pnl"], 605.0)


if __name__ == "__main__":
    unittest.main()
