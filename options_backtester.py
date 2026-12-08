#!/usr/bin/env python3
"""Local, quote-aware backtester for ORATS historical option-chain data.

This is deliberately separate from the idea-generation scanners.  It uses the
historical chains written by ``orats_import.py`` and never substitutes the
underlying's return for option P&L.

V1 strategies:
  * ``cash_secured_put`` -- sell one put against fully reserved strike cash.
  * ``covered_call`` -- buy 100 shares and sell one call against them.

The engine records an entry and exit fill for every trade, marks open positions
to the executable closing side of the quote every available trading day, and
handles expiration/assignment.  It is intentionally conservative: short
options open at bid, close at ask, and quote/liquidity filters reject contracts
that cannot be reasonably traded.

Examples (after importing ORATS data):
  python3 options_backtester.py --strategy cash_secured_put --tickers PLTR,NVDA
  python3 options_backtester.py --strategy covered_call --start 2024-01-01 \
      --end 2025-01-01 --entry-every 21
  python3 options_backtester.py --inspect-data
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = ROOT / "data" / "orats"
DEFAULT_OUTPUT_ROOT = ROOT / "data" / "backtests"
MULTIPLIER = 100


class BacktestError(RuntimeError):
    """Raised when the selected data cannot support a real-P&L simulation."""


def _first(frame: pd.DataFrame, names: Iterable[str], default: Any = np.nan) -> pd.Series:
    """Return the first present provider column, case-insensitively."""
    by_lower = {str(column).lower(): column for column in frame.columns}
    for name in names:
        column = by_lower.get(name.lower())
        if column is not None:
            return frame[column]
    return pd.Series(default, index=frame.index)


def _number(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _date(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce").dt.normalize()


def normalize_orats(frame: pd.DataFrame, source: Path) -> pd.DataFrame:
    """Map ORATS field variants into one long, contract-per-row data model.

    ``hist/strikes`` normally returns one row per strike with ``call*`` and
    ``put*`` fields.  A few ORATS exports use short aliases, so aliases are
    accepted here instead of leaking provider-specific names into the engine.
    """
    if frame.empty:
        return pd.DataFrame()

    common = pd.DataFrame({
        "ticker": _first(frame, ["ticker", "symbol"]).astype("string").str.upper(),
        "trade_date": _date(_first(frame, ["tradeDate", "trade_date", "date"])),
        "expiration": _date(_first(frame, ["expirDate", "expiration", "expirationDate", "expDate"])),
        "dte": _number(_first(frame, ["dte", "daysToExpiration"])),
        "strike": _number(_first(frame, ["strike", "strikePrice"])),
        "underlying": _number(_first(frame, ["stockPrice", "underlyingPrice", "stock_price"])),
        "source_file": str(source),
    })
    if common["trade_date"].isna().all() or common["ticker"].isna().all():
        raise BacktestError(f"{source} does not contain ticker and trade-date fields")

    legs: list[pd.DataFrame] = []
    # ORATS's strikes endpoint exposes a single ``delta``: the call delta.
    # The equivalent put delta is call delta - 1.  Some export formats provide
    # separate leg deltas, which take precedence when present.
    call_delta = _number(_first(frame, ["callDelta", "call_delta", "delta"]))
    put_delta = _number(_first(frame, ["putDelta", "put_delta"]))
    if put_delta.isna().all():
        put_delta = call_delta - 1.0
    for right, prefix in (("call", "call"), ("put", "put")):
        leg = common.copy()
        leg["right"] = right.upper()
        leg["bid"] = _number(_first(frame, [f"{prefix}BidPrice", f"{prefix}Bid", f"{prefix}_bid", f"{prefix}BidAsk"] ))
        leg["ask"] = _number(_first(frame, [f"{prefix}AskPrice", f"{prefix}Ask", f"{prefix}_ask"]))
        leg["iv"] = _number(_first(frame, [f"{prefix}MidIv", f"{prefix}Iv", f"{prefix}IV", f"{prefix}_iv"]))
        leg["delta"] = call_delta if right == "call" else put_delta
        leg["volume"] = _number(_first(frame, [f"{prefix}Volume", f"{prefix}_volume"]))
        leg["open_interest"] = _number(_first(frame, [f"{prefix}OpenInterest", f"{prefix}Oi", f"{prefix}_open_interest"]))
        # A valid option must be quoted on both sides.  Keeping the original
        # strike rows but dropping unquoted legs avoids invented fills.
        leg = leg.dropna(subset=["ticker", "trade_date", "strike", "underlying", "bid", "ask"])
        legs.append(leg)
    result = pd.concat(legs, ignore_index=True)
    result = result[(result["bid"] >= 0) & (result["ask"] >= result["bid"]) & (result["underlying"] > 0)]
    result["expiration"] = result["expiration"].fillna(result["trade_date"] + pd.to_timedelta(result["dte"], unit="D"))
    result["dte"] = result["dte"].fillna((result["expiration"] - result["trade_date"]).dt.days)
    return result.dropna(subset=["expiration", "dte"]).reset_index(drop=True)


def load_chains(data_root: Path, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
    files = sorted((data_root / "parquet").glob("trade_date=*/*.parquet"))
    if not files:
        raise BacktestError(f"No ORATS Parquet files found under {data_root / 'parquet'}")
    frames: list[pd.DataFrame] = []
    for file in files:
        match = re.search(r"trade_date=(\d{4}-\d{2}-\d{2})", str(file))
        if match:
            file_day = pd.Timestamp(match.group(1))
            if start is not None and file_day < start:
                continue
            if end is not None and file_day > end:
                continue
        raw = pd.read_parquet(file)
        if not raw.empty:
            frames.append(normalize_orats(raw, file))
    if not frames:
        raise BacktestError("No non-empty chains in the requested date range")
    chains = pd.concat(frames, ignore_index=True)
    chains = chains.drop_duplicates(subset=["ticker", "trade_date", "expiration", "strike", "right"], keep="last")
    return chains.sort_values(["trade_date", "ticker", "expiration", "right", "strike"]).reset_index(drop=True)


@dataclass(frozen=True)
class BacktestConfig:
    strategy: str
    tickers: tuple[str, ...]
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    initial_capital: float = 100_000.0
    contracts: int = 1
    target_dte: int = 45
    min_dte: int = 30
    max_dte: int = 60
    target_delta: float = 0.30
    entry_every: int = 21
    profit_target: float | None = 0.50
    stop_loss: float | None = 2.00
    min_bid: float = 0.05
    max_spread_pct: float = 0.25
    min_volume: int = 0
    min_open_interest: int = 0
    fee_per_contract: float = 0.65
    stock_fee: float = 0.00


@dataclass
class Position:
    trade_id: int
    ticker: str
    strategy: str
    right: str
    opened: pd.Timestamp
    expiration: pd.Timestamp
    strike: float
    contracts: int
    entry_option: float
    entry_stock: float
    entry_cashflow: float
    entry_fee: float
    last_option: float
    last_stock: float
    days_held: int = 0


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.DataFrame
    summary: dict[str, Any]


class OptionBacktester:
    def __init__(self, chains: pd.DataFrame, config: BacktestConfig):
        self.chains = chains.copy()
        self.config = config
        self.cash = config.initial_capital
        self.positions: list[Position] = []
        self.closed: list[dict[str, Any]] = []
        self.equity_rows: list[dict[str, Any]] = []
        self.next_trade_id = 1
        self.entry_counts: dict[str, int] = {ticker: 0 for ticker in config.tickers}

    def _quote_filter(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.copy()
        midpoint = (rows["bid"] + rows["ask"]) / 2
        spread = np.where(midpoint > 0, (rows["ask"] - rows["bid"]) / midpoint, np.inf)
        return rows[
            (rows["bid"] >= self.config.min_bid)
            & (spread <= self.config.max_spread_pct)
            & (rows["volume"].fillna(0) >= self.config.min_volume)
            & (rows["open_interest"].fillna(0) >= self.config.min_open_interest)
        ]

    def _select_contract(self, day: pd.DataFrame, ticker: str, right: str) -> pd.Series | None:
        rows = day[(day["ticker"] == ticker) & (day["right"] == right)].copy()
        rows = rows[(rows["dte"] >= self.config.min_dte) & (rows["dte"] <= self.config.max_dte)]
        rows = self._quote_filter(rows)
        if rows.empty:
            return None
        # Calls have positive delta; ORATS puts conventionally have negative
        # delta.  abs() is robust to vendor exports using a positive put delta.
        rows["distance"] = (rows["dte"] - self.config.target_dte).abs() * 0.02
        rows["distance"] += (rows["delta"].abs() - self.config.target_delta).abs().fillna(1.0)
        return rows.sort_values(["distance", "expiration", "strike"]).iloc[0]

    def _has_position(self, ticker: str) -> bool:
        return any(position.ticker == ticker for position in self.positions)

    def _open(self, day: pd.DataFrame, ticker: str) -> None:
        right = "PUT" if self.config.strategy == "cash_secured_put" else "CALL"
        contract = self._select_contract(day, ticker, right)
        if contract is None:
            return
        n = self.config.contracts
        option_credit = float(contract["bid"]) * MULTIPLIER * n
        stock_price = float(contract["underlying"])
        fee = self.config.fee_per_contract * n
        if self.config.strategy == "cash_secured_put":
            collateral = float(contract["strike"]) * MULTIPLIER * n
            if self.cash < collateral:
                return
            cashflow = option_credit - fee
            entry_stock = 0.0
        else:
            stock_cost = stock_price * MULTIPLIER * n
            total_cost = stock_cost + fee + self.config.stock_fee
            if self.cash < total_cost:
                return
            cashflow = option_credit - stock_cost - fee - self.config.stock_fee
            entry_stock = stock_price
        self.cash += cashflow
        self.positions.append(Position(
            trade_id=self.next_trade_id, ticker=ticker, strategy=self.config.strategy,
            right=right, opened=pd.Timestamp(contract["trade_date"]),
            expiration=pd.Timestamp(contract["expiration"]), strike=float(contract["strike"]),
            contracts=n, entry_option=float(contract["bid"]), entry_stock=entry_stock,
            entry_cashflow=cashflow, entry_fee=fee, last_option=float(contract["ask"]),
            last_stock=stock_price,
        ))
        self.next_trade_id += 1

    @staticmethod
    def _contract_quote(day: pd.DataFrame, position: Position) -> pd.Series | None:
        rows = day[
            (day["ticker"] == position.ticker)
            & (day["right"] == position.right)
            & (day["expiration"] == position.expiration)
            & np.isclose(day["strike"], position.strike)
        ]
        return None if rows.empty else rows.iloc[0]

    def _unrealized(self, position: Position) -> float:
        option_pnl = (position.entry_option - position.last_option) * MULTIPLIER * position.contracts
        if position.strategy == "cash_secured_put":
            return option_pnl - position.entry_fee
        stock_pnl = (position.last_stock - position.entry_stock) * MULTIPLIER * position.contracts
        return option_pnl + stock_pnl - position.entry_fee - self.config.stock_fee

    def _close(self, position: Position, day: pd.DataFrame, reason: str, quote: pd.Series | None) -> None:
        stock = float(quote["underlying"]) if quote is not None else position.last_stock
        option = float(quote["ask"]) if quote is not None else position.last_option
        fee = 0.0 if reason == "expiration" else self.config.fee_per_contract * position.contracts
        n_shares = MULTIPLIER * position.contracts
        expiry = reason == "expiration"
        assigned = expiry and ((position.right == "PUT" and stock < position.strike) or (position.right == "CALL" and stock >= position.strike))

        if position.strategy == "cash_secured_put":
            # On assignment, buy at strike then immediately mark/liquidate at
            # spot. This makes the result cash-comparable to an unhedged CSP.
            close_debit = 0.0 if expiry else option * n_shares
            assignment_pnl = (stock - position.strike) * n_shares if assigned else 0.0
            cashflow = -close_debit + assignment_pnl - fee
        else:
            close_debit = 0.0 if expiry else option * n_shares
            exit_stock = position.strike if assigned else stock
            cashflow = -close_debit + exit_stock * n_shares - fee - self.config.stock_fee

        self.cash += cashflow
        realized = position.entry_cashflow + cashflow
        self.closed.append({
            "trade_id": position.trade_id, "ticker": position.ticker, "strategy": position.strategy,
            "opened": position.opened.date().isoformat(), "closed": pd.Timestamp(day["trade_date"].iloc[0]).date().isoformat(),
            "expiration": position.expiration.date().isoformat(), "right": position.right, "strike": position.strike,
            "contracts": position.contracts, "entry_option": position.entry_option, "exit_option": option if not expiry else 0.0,
            "entry_stock": position.entry_stock, "exit_stock": stock, "entry_cashflow": position.entry_cashflow,
            "exit_cashflow": cashflow, "pnl": realized, "return_on_risk": realized / (position.strike * n_shares) if position.strategy == "cash_secured_put" else realized / (position.entry_stock * n_shares),
            "days_held": position.days_held, "reason": reason, "assigned_or_called": assigned,
        })

    def _mark_and_exit(self, day: pd.DataFrame) -> None:
        survivors: list[Position] = []
        day_date = pd.Timestamp(day["trade_date"].iloc[0])
        for position in self.positions:
            quote = self._contract_quote(day, position)
            if quote is not None:
                position.last_option = float(quote["ask"])
                position.last_stock = float(quote["underlying"])
            position.days_held = max(0, (day_date - position.opened).days)
            pnl = self._unrealized(position)
            credit = position.entry_option * MULTIPLIER * position.contracts
            if day_date >= position.expiration:
                self._close(position, day, "expiration", quote)
            elif self.config.profit_target is not None and pnl >= credit * self.config.profit_target:
                self._close(position, day, "profit_target", quote)
            elif self.config.stop_loss is not None and pnl <= -credit * self.config.stop_loss:
                self._close(position, day, "stop_loss", quote)
            else:
                survivors.append(position)
        self.positions = survivors

    def _equity(self, day: pd.DataFrame) -> None:
        value = self.cash
        reserved = 0.0
        for position in self.positions:
            n_shares = MULTIPLIER * position.contracts
            if position.strategy == "cash_secured_put":
                # Collateral is cash already included above; report it separately
                # but never double-count it in net liquidation value.
                reserved += position.strike * n_shares
                # The entry premium is already in cash.  Only the executable
                # ask required to buy back the short option is a liability.
                value -= position.last_option * n_shares
            else:
                value += position.last_stock * n_shares - position.last_option * n_shares
        self.equity_rows.append({
            "date": pd.Timestamp(day["trade_date"].iloc[0]).date().isoformat(), "equity": value,
            "cash": self.cash, "open_positions": len(self.positions), "reserved_collateral": reserved,
        })

    def run(self) -> BacktestResult:
        if not self.config.tickers:
            raise BacktestError("At least one ticker is required")
        chains = self.chains[self.chains["ticker"].isin(self.config.tickers)]
        if chains.empty:
            raise BacktestError("None of the selected tickers exist in the local ORATS data")
        for _, day in chains.groupby("trade_date", sort=True):
            self._mark_and_exit(day)
            for ticker in self.config.tickers:
                if self._has_position(ticker):
                    continue
                attempt = self.entry_counts[ticker]
                self.entry_counts[ticker] += 1
                if attempt % self.config.entry_every == 0:
                    self._open(day, ticker)
            self._equity(day)
        # Mark the remaining positions on the final chain date, but do not
        # fabricate a close if the historical window ends before expiration.
        trades = pd.DataFrame(self.closed)
        equity = pd.DataFrame(self.equity_rows)
        return BacktestResult(trades=trades, equity=equity, summary=build_summary(trades, equity, self.config))


def build_summary(trades: pd.DataFrame, equity: pd.DataFrame, config: BacktestConfig) -> dict[str, Any]:
    end_equity = float(equity["equity"].iloc[-1]) if not equity.empty else config.initial_capital
    summary: dict[str, Any] = {
        "strategy": config.strategy, "tickers": list(config.tickers), "initial_capital": config.initial_capital,
        "ending_equity": end_equity, "net_pnl": end_equity - config.initial_capital,
        "return_pct": (end_equity / config.initial_capital - 1) * 100,
        "trades": int(len(trades)), "open_positions_at_end": int(equity["open_positions"].iloc[-1]) if not equity.empty else 0,
    }
    if trades.empty:
        return summary
    pnl = trades["pnl"]
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    summary.update({
        "win_rate_pct": float((pnl > 0).mean() * 100), "average_pnl": float(pnl.mean()),
        "expectancy": float(pnl.mean()), "profit_factor": float(wins.sum() / abs(losses.sum())) if not losses.empty else None,
        "average_return_on_risk_pct": float(trades["return_on_risk"].mean() * 100),
        "assigned_or_called": int(trades["assigned_or_called"].sum()),
    })
    curve = equity["equity"].astype(float)
    drawdown = curve / curve.cummax() - 1
    summary["max_drawdown_pct"] = float(drawdown.min() * 100)
    return summary


def parse_tickers(value: str | None, chains: pd.DataFrame | None = None) -> tuple[str, ...]:
    if value:
        return tuple(dict.fromkeys(ticker.strip().upper() for ticker in value.split(",") if ticker.strip()))
    if chains is not None:
        return tuple(sorted(chains["ticker"].dropna().unique()))
    return ()


def parse_date(value: str | None) -> pd.Timestamp | None:
    return pd.Timestamp(value) if value else None


def write_result(result: BacktestResult, output_root: Path, config: BacktestConfig) -> Path:
    stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    directory = output_root / f"{config.strategy}-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    result.trades.to_csv(directory / "trades.csv", index=False)
    result.equity.to_csv(directory / "equity_curve.csv", index=False)
    (directory / "summary.json").write_text(json.dumps(result.summary, indent=2, default=str) + "\n")
    (directory / "config.json").write_text(json.dumps(asdict(config), indent=2, default=str) + "\n")
    return directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quote-aware historical options backtester")
    parser.add_argument("--strategy", choices=["cash_secured_put", "covered_call"], default="cash_secured_put")
    parser.add_argument("--tickers", help="comma-separated symbols; default is every imported ticker")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--start", help="first trade date (YYYY-MM-DD)")
    parser.add_argument("--end", help="last trade date (YYYY-MM-DD)")
    parser.add_argument("--initial-capital", type=float, default=100_000)
    parser.add_argument("--contracts", type=int, default=1)
    parser.add_argument("--target-dte", type=int, default=45)
    parser.add_argument("--dte-range", default="30,60", help="eligible DTE range, e.g. 30,60")
    parser.add_argument("--target-delta", type=float, default=0.30)
    parser.add_argument("--entry-every", type=int, default=21, help="open again every N chain dates after a position closes")
    parser.add_argument("--profit-target", type=float, default=0.50, help="close after this fraction of entry credit; use -1 to disable")
    parser.add_argument("--stop-loss", type=float, default=2.00, help="close after this multiple of entry credit is lost; use -1 to disable")
    parser.add_argument("--min-bid", type=float, default=0.05)
    parser.add_argument("--max-spread-pct", type=float, default=0.25)
    parser.add_argument("--min-volume", type=int, default=0)
    parser.add_argument("--min-open-interest", type=int, default=0)
    parser.add_argument("--fee-per-contract", type=float, default=0.65)
    parser.add_argument("--stock-fee", type=float, default=0.0)
    parser.add_argument("--inspect-data", action="store_true", help="print available coverage and exit")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.contracts < 1 or args.entry_every < 1:
        raise SystemExit("--contracts and --entry-every must be positive")
    try:
        min_dte, max_dte = (int(value) for value in args.dte_range.split(",", 1))
    except ValueError as exc:
        raise SystemExit("--dte-range must be MIN,MAX") from exc
    if min_dte < 0 or max_dte < min_dte:
        raise SystemExit("--dte-range is invalid")
    start, end = parse_date(args.start), parse_date(args.end)
    chains = load_chains(Path(args.data_root).expanduser().resolve(), start, end)
    if args.inspect_data:
        coverage = chains.groupby("ticker").agg(first=("trade_date", "min"), last=("trade_date", "max"), quotes=("strike", "size"))
        print(coverage.to_string())
        return 0
    tickers = parse_tickers(args.tickers, chains)
    config = BacktestConfig(
        strategy=args.strategy, tickers=tickers, start=start, end=end, initial_capital=args.initial_capital,
        contracts=args.contracts, target_dte=args.target_dte, min_dte=min_dte, max_dte=max_dte,
        target_delta=args.target_delta, entry_every=args.entry_every,
        profit_target=None if args.profit_target < 0 else args.profit_target,
        stop_loss=None if args.stop_loss < 0 else args.stop_loss, min_bid=args.min_bid,
        max_spread_pct=args.max_spread_pct, min_volume=args.min_volume,
        min_open_interest=args.min_open_interest, fee_per_contract=args.fee_per_contract, stock_fee=args.stock_fee,
    )
    result = OptionBacktester(chains, config).run()
    output = write_result(result, Path(args.output_root).expanduser().resolve(), config)
    print(json.dumps(result.summary, indent=2))
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
