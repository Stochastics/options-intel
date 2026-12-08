#!/usr/bin/env python3
"""
0DTE VERTICAL SPREAD / IRON CONDOR BACKTESTER
=============================================
An intraday, multi-leg backtest engine for same-day-expiry SPX/XSP options.

It is deliberately separate from `options_backtester.py`, which is a daily,
single-leg engine. Nothing about a 0DTE spread survives a daily loop: the
position is opened and closed inside one session, gamma dominates the payoff
in the final hours, and the bid/ask spread is a large fraction of the credit.
Those three facts drive every design choice below.

STRATEGIES
    put_credit      short put spread          (bullish, credit)
    call_credit     short call spread         (bearish, credit)
    put_debit       long put spread           (bearish, debit)
    call_debit      long call spread          (bullish, debit)
    iron_condor     short put spread + short call spread (neutral, credit)

WHAT THIS ENGINE REFUSES TO DO
------------------------------
1. It never fills at the midpoint. Every leg you sell fills at the bid and
   every leg you buy fills at the ask, on entry AND exit. On a 0DTE SPX spread
   the round-trip spread cost is routinely 20-40% of the credit collected, so
   mid-fills are the single most common way a losing strategy backtests as a
   winner. `--fill mid` exists only so you can measure how much of your
   "edge" is really just optimistic fills. It is not a realistic setting.

2. It does not silently skip untradeable quotes. A leg with a zero bid, a
   crossed market, or a spread wider than `--max-spread-pct` is rejected and
   counted in `skipped_reasons`. A backtest that quietly drops the bad days is
   reporting a strategy you could not have traded.

3. It does not hide the tail, and it is specific about which tail.
   With a genuinely defined-risk spread on cash-settled SPX, no single day can
   ruin you: max loss is (width - credit) x 100 per contract and it is known
   before you enter. The risk is not one catastrophic day. It is arithmetic
   plus clustering:

     - The payoff is lopsided. A 25-wide condor for $2.00 risks $2,300 to make
       $200, i.e. one loss cancels ~11 wins. At ~250 trades/yr and a 90% win
       rate you take ~25 losses, which cancels ~275 wins. There are not 275
       winning days in a year. The strategy is near break-even BEFORE costs.

     - Losses cluster. They arrive in trending or gapping regimes (Feb 2018,
       Mar 2020, Aug 2024, Apr 2025), not evenly. Five max losses in a fortnight
       is ~57 winning days of P&L, every trade individually capped.

     - Defined risk is defined AT EXPIRY. If you stop out intraday, you pay the
       spread the market shows you, and in a fast tape a 0DTE quote widens from
       $0.10 to $2.00. That gap between theoretical max loss and realized exit
       is where the real damage happens.

   So the summary leads with worst DAY, worst RUN, max consecutive losses, max
   drawdown and the loss percentiles, and reports the win rate last. A 90% win
   rate is the least informative number this engine produces.

USAGE
    # Once you have intraday data (see DATA below):
    python3 zerodte_backtester.py --data data/0dte/spx --strategy iron_condor \\
        --entry 10:00 --exit 15:45 --short-delta 0.16 --width 25

    # Sweep entry times to see if any hour actually carries an edge:
    python3 zerodte_backtester.py --data data/0dte/spx --strategy put_credit \\
        --sweep-entry 09:45,10:30,11:30,13:00,14:00

    # Prove to yourself how much of the result is fill assumptions:
    python3 zerodte_backtester.py ... --fill mid      # optimistic, unrealistic
    python3 zerodte_backtester.py ... --fill cross    # honest (default)

    # Validate the engine with no vendor data at all:
    python3 zerodte_backtester.py --synthetic --strategy iron_condor

DATA
    Expects one Parquet/CSV per day, or a single file, with intraday option
    quotes. Required columns (aliases are auto-detected, see COLUMN_ALIASES):

        timestamp    datetime, intraday (tz-naive, exchange local)
        expiration   date; rows where expiration == timestamp.date() are 0DTE
        strike       float
        right        'C'/'P' (or 'CALL'/'PUT')
        bid, ask     float
        underlying   float, spot at that timestamp
        delta        float, optional but needed for --short-delta selection

    ORATS end-of-day data CANNOT drive this engine. You need intraday quotes:
    ThetaData, Polygon.io, CBOE DataShop, or Databento.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

MULTIPLIER = 100.0          # SPX/XSP index option contract multiplier
CREDIT_STRATEGIES = {"put_credit", "call_credit", "iron_condor"}
DEBIT_STRATEGIES = {"put_debit", "call_debit"}
ALL_STRATEGIES = sorted(CREDIT_STRATEGIES | DEBIT_STRATEGIES)

COLUMN_ALIASES = {
    "timestamp": ("timestamp", "datetime", "quote_datetime", "ts", "time"),
    "expiration": ("expiration", "expirDate", "expiry", "exp_date", "expire_date"),
    "strike": ("strike", "strike_price", "k"),
    "right": ("right", "type", "option_type", "cp_flag", "call_put"),
    "bid": ("bid", "bid_price", "bid_px"),
    "ask": ("ask", "ask_price", "ask_px"),
    "underlying": ("underlying", "underlying_price", "spot", "stock_price",
                   "active_underlying_price"),
    "delta": ("delta", "greeks_delta"),
}


class BacktestError(RuntimeError):
    """Raised for unusable data or an impossible configuration."""


# ═══════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def _resolve(frame: pd.DataFrame, canonical: str) -> str | None:
    """Find the vendor's column name for one canonical field."""
    lower = {c.lower(): c for c in frame.columns}
    for alias in COLUMN_ALIASES[canonical]:
        if alias.lower() in lower:
            return lower[alias.lower()]
    return None


def normalize_quotes(frame: pd.DataFrame, source: str = "") -> pd.DataFrame:
    """
    Map a vendor's intraday option file onto the canonical schema.

    Vendors disagree on almost every column name and on how they encode the
    call/put flag. Normalizing once here means the engine below never has to
    care which vendor the bytes came from.
    """
    out = pd.DataFrame()
    missing = []
    for canon in ("timestamp", "expiration", "strike", "right", "bid", "ask",
                  "underlying"):
        col = _resolve(frame, canon)
        if col is None:
            missing.append(canon)
            continue
        out[canon] = frame[col]
    if missing:
        raise BacktestError(
            f"{source or 'input'} is missing required column(s): "
            f"{', '.join(missing)}. Known aliases: "
            + "; ".join(f"{m}={'/'.join(COLUMN_ALIASES[m])}" for m in missing))

    dcol = _resolve(frame, "delta")
    out["delta"] = pd.to_numeric(frame[dcol], errors="coerce") if dcol else np.nan

    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    if getattr(out["timestamp"].dtype, "tz", None) is not None:
        out["timestamp"] = out["timestamp"].dt.tz_localize(None)
    out["expiration"] = pd.to_datetime(out["expiration"], errors="coerce").dt.normalize()

    for c in ("strike", "bid", "ask", "underlying"):
        out[c] = pd.to_numeric(out[c], errors="coerce")

    # Normalize the call/put flag. Vendors use C/P, CALL/PUT, c/p, and 0/1.
    r = out["right"].astype(str).str.strip().str.upper()
    out["right"] = np.where(r.str.startswith("C"), "C",
                            np.where(r.str.startswith("P"), "P", ""))

    out = out.dropna(subset=["timestamp", "expiration", "strike", "bid", "ask",
                             "underlying"])
    out = out[out["right"].isin(("C", "P"))]
    out["trade_date"] = out["timestamp"].dt.normalize()
    # 0DTE only: the contract expires on the session being traded.
    out = out[out["expiration"] == out["trade_date"]]
    return out.sort_values(["timestamp", "right", "strike"]).reset_index(drop=True)


def load_quotes(path: str, start: str | None = None,
                end: str | None = None, quiet: bool = False) -> pd.DataFrame:
    """Load one file or a directory of per-day files into the canonical schema."""
    p = Path(path)
    if not p.exists():
        raise BacktestError(f"data path does not exist: {path}")

    files: list[Path]
    if p.is_dir():
        files = sorted([f for f in p.rglob("*")
                        if f.suffix.lower() in (".parquet", ".csv", ".csv.gz")])
        if not files:
            raise BacktestError(
                f"no .parquet or .csv files under {path}. This engine needs "
                "INTRADAY option quotes; see the DATA section of --help.")
    else:
        files = [p]

    frames = []
    for f in files:
        try:
            raw = (pd.read_parquet(f) if f.suffix.lower() == ".parquet"
                   else pd.read_csv(f))
        except Exception as exc:
            print(f"  skip {f.name}: unreadable ({exc})")
            continue
        try:
            frames.append(normalize_quotes(raw, str(f)))
        except BacktestError as exc:
            print(f"  skip {f.name}: {exc}")
            continue

    if not frames:
        raise BacktestError(f"no usable 0DTE rows found under {path}")

    df = pd.concat(frames, ignore_index=True)
    if start:
        df = df[df["trade_date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["trade_date"] <= pd.Timestamp(end)]
    if df.empty:
        raise BacktestError("no rows left after applying --start/--end")

    if not quiet:
        print(f"  loaded {len(df):,} 0DTE quote rows across "
              f"{df['trade_date'].nunique()} sessions "
              f"({df['trade_date'].min().date()} -> {df['trade_date'].max().date()})")
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG AND POSITION TYPES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    strategy: str
    entry_time: str = "10:00"
    exit_time: str = "15:45"          # before the 16:00 cash settle
    short_delta: float = 0.16         # ~1 sigma; ignored if --otm-points given
    otm_points: float | None = None   # select strikes N points OTM instead
    width: float = 25.0               # distance between short and long leg
    contracts: int = 1
    initial_capital: float = 100_000.0

    # Risk management
    profit_target: float | None = 0.50   # close at 50% of credit captured
    stop_loss: float | None = 2.00       # close at 2x credit lost
    hold_to_expiry: bool = False         # ignore both and let it settle

    # Quote quality gates. A backtest that trades untradeable quotes is fiction.
    min_credit: float = 0.20          # reject a spread paying less than this
    max_spread_pct: float = 0.30      # per-leg (ask-bid)/mid ceiling
    min_bid: float = 0.05

    # Costs
    fill: str = "cross"               # cross | mid
    slippage_per_leg: float = 0.0     # extra adverse $ per leg, per side
    fee_per_contract: float = 0.65    # per leg, per side


@dataclass
class Leg:
    right: str          # 'C' or 'P'
    strike: float
    qty: int            # +1 long, -1 short
    entry_price: float  # per-share price actually paid/received
    exit_price: float = 0.0
    entry_delta: float = float("nan")


@dataclass
class Trade:
    trade_date: pd.Timestamp
    strategy: str
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    entry_spot: float
    exit_spot: float
    legs: list[Leg]
    entry_cash: float       # + = credit received, - = debit paid (net of fees)
    exit_cash: float
    fees: float
    pnl: float
    max_loss: float         # defined risk at entry
    max_gain: float
    reason: str             # profit_target | stop_loss | expiry | close
    contracts: int


# ═══════════════════════════════════════════════════════════════════════════
#  FILL MODEL
# ═══════════════════════════════════════════════════════════════════════════
#
#  This is the most important code in the file. On a 25-wide SPX 0DTE condor
#  collecting ~$2.00, the four legs each carry a $0.10-$0.30 spread. Crossing
#  all four on entry and again on exit costs $0.40-$1.20 round trip, which is
#  20-60% of the gross credit. Any backtest that fills at mid is measuring a
#  strategy that does not exist.
# ═══════════════════════════════════════════════════════════════════════════

def leg_fill(bid: float, ask: float, side: int, cfg: Config) -> float:
    """
    Price for one leg. `side` is +1 to BUY, -1 to SELL.

    cross (default): buy at the ask, sell at the bid. What a market order gets.
    mid:             the midpoint. Provided ONLY as a diagnostic, so you can
                     quantify how much of a result is fill optimism.

    `slippage_per_leg` is applied adversely on top, for modelling a fast tape
    where the quote you see is not the quote you get.
    """
    if not np.isfinite(bid) or not np.isfinite(ask) or ask < bid:
        return float("nan")
    if cfg.fill == "mid":
        px = (bid + ask) / 2.0
    else:
        px = ask if side > 0 else bid
    return px + cfg.slippage_per_leg * (1 if side > 0 else -1)


def leg_ok(bid: float, ask: float, cfg: Config) -> tuple[bool, str]:
    """Is this leg's quote tradeable? Returns (ok, reason_if_not)."""
    if not np.isfinite(bid) or not np.isfinite(ask):
        return False, "nan_quote"
    if ask < bid:
        return False, "crossed_market"
    if bid < cfg.min_bid:
        return False, "bid_below_min"
    mid = (bid + ask) / 2.0
    if mid <= 0:
        return False, "zero_mid"
    if (ask - bid) / mid > cfg.max_spread_pct:
        return False, "spread_too_wide"
    return True, ""


# ═══════════════════════════════════════════════════════════════════════════
#  STRIKE SELECTION
# ═══════════════════════════════════════════════════════════════════════════

def _snap(frame: pd.DataFrame, ts: pd.Timestamp) -> pd.DataFrame:
    """All quotes at (or immediately before) a timestamp."""
    at = frame[frame["timestamp"] == ts]
    if len(at):
        return at
    before = frame[frame["timestamp"] <= ts]
    if before.empty:
        return before
    return frame[frame["timestamp"] == before["timestamp"].max()]


def pick_short_strike(snap: pd.DataFrame, right: str, spot: float,
                      cfg: Config) -> float | None:
    """
    Choose the short strike, either by delta or by fixed distance OTM.

    Delta selection is the standard approach and is what `--short-delta`
    does: 0.16 delta is roughly a one-sigma move, so the short leg sits
    where the market prices ~16% odds of finishing in the money.

    `--otm-points` is the fallback for data with no delta column, and is
    also more reproducible: a fixed distance does not drift with the
    vendor's greeks model.
    """
    side = snap[snap["right"] == right]
    if side.empty:
        return None

    if cfg.otm_points is not None:
        target = spot - cfg.otm_points if right == "P" else spot + cfg.otm_points
        idx = (side["strike"] - target).abs().idxmin()
        return float(side.loc[idx, "strike"])

    if side["delta"].notna().any():
        # Puts have negative delta; compare on magnitude.
        d = side["delta"].abs()
        cand = side[d.notna()]
        idx = (cand["delta"].abs() - cfg.short_delta).abs().idxmin()
        return float(cand.loc[idx, "strike"])

    raise BacktestError(
        "no delta column in the data, so --short-delta cannot be used. "
        "Pass --otm-points N to select strikes by distance instead.")


def _quote(snap: pd.DataFrame, right: str, strike: float) -> pd.Series | None:
    row = snap[(snap["right"] == right) & (np.isclose(snap["strike"], strike))]
    return None if row.empty else row.iloc[0]


def build_legs(snap: pd.DataFrame, spot: float, cfg: Config
               ) -> tuple[list[tuple[str, float, int]] | None, str]:
    """
    Return the (right, strike, qty) triples for the configured strategy,
    or (None, reason) if the structure cannot be formed from this snapshot.

    Sign convention: qty -1 is short, +1 is long. Credit structures are short
    the near strike and long the far one; debit structures are the reverse.
    """
    strikes = sorted(snap["strike"].unique())
    if len(strikes) < 2:
        return None, "too_few_strikes"

    def nearest(target: float) -> float:
        return min(strikes, key=lambda k: abs(k - target))

    s = cfg.strategy
    try:
        if s in ("put_credit", "put_debit"):
            short_k = pick_short_strike(snap, "P", spot, cfg)
            if short_k is None:
                return None, "no_put_strikes"
            long_k = nearest(short_k - cfg.width)
            if long_k >= short_k:
                return None, "width_unavailable"
            qty = (-1, 1) if s == "put_credit" else (1, -1)
            return [("P", short_k, qty[0]), ("P", long_k, qty[1])], ""

        if s in ("call_credit", "call_debit"):
            short_k = pick_short_strike(snap, "C", spot, cfg)
            if short_k is None:
                return None, "no_call_strikes"
            long_k = nearest(short_k + cfg.width)
            if long_k <= short_k:
                return None, "width_unavailable"
            qty = (-1, 1) if s == "call_credit" else (1, -1)
            return [("C", short_k, qty[0]), ("C", long_k, qty[1])], ""

        if s == "iron_condor":
            ps = pick_short_strike(snap, "P", spot, cfg)
            cs = pick_short_strike(snap, "C", spot, cfg)
            if ps is None or cs is None:
                return None, "missing_side"
            pl = nearest(ps - cfg.width)
            cl = nearest(cs + cfg.width)
            if pl >= ps or cl <= cs:
                return None, "width_unavailable"
            if ps >= cs:
                return None, "inverted_condor"
            return [("P", ps, -1), ("P", pl, 1),
                    ("C", cs, -1), ("C", cl, 1)], ""
    except BacktestError:
        raise
    return None, "unknown_strategy"


# ═══════════════════════════════════════════════════════════════════════════
#  EXECUTION
# ═══════════════════════════════════════════════════════════════════════════

def _parse_hhmm(s: str) -> dtime:
    try:
        h, m = s.split(":")
        return dtime(int(h), int(m))
    except Exception:
        raise BacktestError(f"bad time '{s}', expected HH:MM")


def structure_value(snap: pd.DataFrame, legs: list[Leg], cfg: Config,
                    closing: bool) -> tuple[float, str]:
    """
    Cost to close the structure right now, per share.

    Closing reverses every leg: a short leg is bought back at the ask, a long
    leg is sold at the bid. Returns (net_debit_to_close, reason_if_unavailable).
    Positive means it costs money to close, which is the normal case for a
    credit structure still carrying value.
    """
    total = 0.0
    for leg in legs:
        q = _quote(snap, leg.right, leg.strike)
        if q is None:
            return float("nan"), "leg_quote_missing"
        # Closing a short (-1) means BUYING (+1) and vice versa.
        side = 1 if leg.qty < 0 else -1
        px = leg_fill(float(q["bid"]), float(q["ask"]), side, cfg)
        if not np.isfinite(px):
            return float("nan"), "bad_close_quote"
        total += px * side * abs(leg.qty)
    return total, ""


def intrinsic_settle(legs: list[Leg], settle_spot: float) -> float:
    """
    Cash-settled value of the structure at expiry, per share.

    SPX and XSP settle to cash against the index, so there is no assignment
    and no overnight risk. This returns what the position is worth at expiry
    from the holder's perspective: sum over legs of qty * intrinsic.
    """
    total = 0.0
    for leg in legs:
        if leg.right == "C":
            intr = max(0.0, settle_spot - leg.strike)
        else:
            intr = max(0.0, leg.strike - settle_spot)
        total += leg.qty * intr
    return total


def run_day(day: pd.DataFrame, cfg: Config) -> tuple[Trade | None, str]:
    """
    Trade one session. Returns (trade, skip_reason).

    The sequence is: form the structure at the entry time, then walk forward
    through the session checking the profit target and stop, and finally either
    close at the exit time or let it cash-settle.
    """
    entry_t = _parse_hhmm(cfg.entry_time)
    exit_t = _parse_hhmm(cfg.exit_time)
    date = day["trade_date"].iloc[0]
    entry_ts = pd.Timestamp(date) + pd.Timedelta(hours=entry_t.hour, minutes=entry_t.minute)
    exit_ts = pd.Timestamp(date) + pd.Timedelta(hours=exit_t.hour, minutes=exit_t.minute)

    snap = _snap(day, entry_ts)
    if snap.empty:
        return None, "no_quotes_at_entry"
    spot = float(snap["underlying"].iloc[0])

    spec, why = build_legs(snap, spot, cfg)
    if spec is None:
        return None, why

    # ── open ───────────────────────────────────────────────────────────────
    legs: list[Leg] = []
    net = 0.0     # + = we receive cash
    for right, strike, qty in spec:
        q = _quote(snap, right, strike)
        if q is None:
            return None, "entry_quote_missing"
        ok, bad = leg_ok(float(q["bid"]), float(q["ask"]), cfg)
        if not ok:
            return None, bad
        side = 1 if qty > 0 else -1        # buying a long leg, selling a short
        px = leg_fill(float(q["bid"]), float(q["ask"]), side, cfg)
        if not np.isfinite(px):
            return None, "bad_entry_quote"
        net -= px * qty                    # long leg costs, short leg pays
        legs.append(Leg(right=right, strike=strike, qty=qty, entry_price=px,
                        entry_delta=float(q.get("delta", np.nan))))

    is_credit = cfg.strategy in CREDIT_STRATEGIES
    if is_credit and net < cfg.min_credit:
        return None, "credit_below_min"
    if not is_credit and -net <= 0:
        return None, "no_debit_paid"

    n = cfg.contracts
    fees_per_side = cfg.fee_per_contract * len(legs) * n
    entry_cash = net * MULTIPLIER * n - fees_per_side

    # Defined risk. For a vertical this is width minus credit; for a condor the
    # two sides cannot both lose, so risk is the wider single side minus credit.
    if is_credit:
        if cfg.strategy == "iron_condor":
            put_w = abs(legs[0].strike - legs[1].strike)
            call_w = abs(legs[3].strike - legs[2].strike)
            worst_w = max(put_w, call_w)
        else:
            worst_w = abs(legs[0].strike - legs[1].strike)
        max_loss = (worst_w - net) * MULTIPLIER * n + fees_per_side * 2
        max_gain = net * MULTIPLIER * n - fees_per_side * 2
    else:
        debit = -net
        width = abs(legs[0].strike - legs[1].strike)
        max_loss = debit * MULTIPLIER * n + fees_per_side * 2
        max_gain = (width - debit) * MULTIPLIER * n - fees_per_side * 2

    # ── manage ─────────────────────────────────────────────────────────────
    stamps = sorted(t for t in day["timestamp"].unique()
                    if entry_ts < pd.Timestamp(t) <= exit_ts)
    reason, exit_ts_actual, close_debit = "expiry", exit_ts, None

    if not cfg.hold_to_expiry:
        for t in stamps:
            t = pd.Timestamp(t)
            s2 = _snap(day, t)
            if s2.empty:
                continue
            val, _ = structure_value(s2, legs, cfg, closing=True)
            if not np.isfinite(val):
                continue
            if is_credit:
                # Captured fraction of the credit: 1.0 means it went to zero.
                captured = (net - val) / net if net > 0 else 0.0
                if cfg.profit_target is not None and captured >= cfg.profit_target:
                    reason, exit_ts_actual, close_debit = "profit_target", t, val
                    break
                # Loss multiple of the credit received.
                if cfg.stop_loss is not None and net > 0 and (val - net) / net >= cfg.stop_loss:
                    reason, exit_ts_actual, close_debit = "stop_loss", t, val
                    break
            else:
                debit0 = -net
                gain = (-val - debit0) / debit0 if debit0 > 0 else 0.0
                if cfg.profit_target is not None and gain >= cfg.profit_target:
                    reason, exit_ts_actual, close_debit = "profit_target", t, val
                    break
                if cfg.stop_loss is not None and gain <= -min(cfg.stop_loss, 1.0):
                    reason, exit_ts_actual, close_debit = "stop_loss", t, val
                    break

    # ── close or settle ────────────────────────────────────────────────────
    end_snap = _snap(day, exit_ts_actual)
    exit_spot = float(end_snap["underlying"].iloc[0]) if len(end_snap) else spot

    if close_debit is not None:
        exit_cash = -close_debit * MULTIPLIER * n - fees_per_side
        exit_fees = fees_per_side
    elif cfg.hold_to_expiry:
        # Cash settlement: no closing fees, no assignment on a cash index.
        settle = float(day.sort_values("timestamp")["underlying"].iloc[-1])
        exit_spot = settle
        exit_cash = intrinsic_settle(legs, settle) * MULTIPLIER * n
        exit_fees = 0.0
        reason = "expiry"
    else:
        val, why2 = structure_value(end_snap, legs, cfg, closing=True)
        if np.isfinite(val):
            exit_cash = -val * MULTIPLIER * n - fees_per_side
            exit_fees = fees_per_side
            reason = "close"
        else:
            settle = float(day.sort_values("timestamp")["underlying"].iloc[-1])
            exit_spot = settle
            exit_cash = intrinsic_settle(legs, settle) * MULTIPLIER * n
            exit_fees = 0.0
            reason = "expiry"

    for leg in legs:
        q = _quote(end_snap, leg.right, leg.strike)
        leg.exit_price = float((q["bid"] + q["ask"]) / 2) if q is not None else 0.0

    pnl = entry_cash + exit_cash
    return Trade(
        trade_date=pd.Timestamp(date), strategy=cfg.strategy,
        entry_ts=entry_ts, exit_ts=pd.Timestamp(exit_ts_actual),
        entry_spot=spot, exit_spot=exit_spot, legs=legs,
        entry_cash=entry_cash, exit_cash=exit_cash,
        fees=fees_per_side + exit_fees, pnl=pnl,
        max_loss=max_loss, max_gain=max_gain, reason=reason, contracts=n), ""


# ═══════════════════════════════════════════════════════════════════════════
#  METRICS
# ═══════════════════════════════════════════════════════════════════════════
#
#  Ordering here is deliberate. With a defined-risk spread the win rate is the
#  least informative number available: 90% is normal and says nothing about
#  whether the strategy makes money. What matters is the payoff ratio, whether
#  losses cluster, and how much of the gross edge the spread and fees consume.
# ═══════════════════════════════════════════════════════════════════════════

def _max_consecutive(mask: Iterable[bool]) -> int:
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def _worst_window(pnl: np.ndarray, w: int) -> float:
    if len(pnl) < w:
        return float(pnl.sum()) if len(pnl) else 0.0
    c = np.convolve(pnl, np.ones(w), mode="valid")
    return float(c.min())


def summarize(trades: list[Trade], cfg: Config, n_sessions: int,
              skipped: dict[str, int]) -> dict[str, Any]:
    if not trades:
        return {"n_trades": 0, "note": "no trades were taken",
                "skipped_reasons": skipped, "sessions_available": n_sessions}

    df = pd.DataFrame([{
        "date": t.trade_date, "pnl": t.pnl, "reason": t.reason,
        "max_loss": t.max_loss, "max_gain": t.max_gain,
        "entry_cash": t.entry_cash, "fees": t.fees,
        "move": t.exit_spot - t.entry_spot,
    } for t in trades]).sort_values("date").reset_index(drop=True)

    pnl = df["pnl"].values
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    equity = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    dd = equity - peak

    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    total_fees = float(df["fees"].sum())

    s: dict[str, Any] = {}
    s["strategy"] = cfg.strategy
    s["fill_model"] = cfg.fill
    s["n_trades"] = int(len(df))
    s["sessions_available"] = int(n_sessions)
    s["participation"] = round(len(df) / n_sessions, 4) if n_sessions else 0.0

    # ── the numbers that decide whether this is tradeable ──────────────────
    s["total_pnl"] = round(float(pnl.sum()), 2)
    s["mean_pnl_per_trade"] = round(float(pnl.mean()), 2)
    s["median_pnl"] = round(float(np.median(pnl)), 2)
    s["profit_factor"] = round(gross_win / gross_loss, 3) if gross_loss > 0 else float("inf")
    s["expectancy_per_trade"] = round(float(pnl.mean()), 2)

    # ── tail and clustering: the real risk in a defined-risk strategy ──────
    s["worst_trade"] = round(float(pnl.min()), 2)
    s["worst_5_day_run"] = round(_worst_window(pnl, 5), 2)
    s["worst_10_day_run"] = round(_worst_window(pnl, 10), 2)
    s["worst_20_day_run"] = round(_worst_window(pnl, 20), 2)
    s["max_drawdown"] = round(float(dd.min()) if len(dd) else 0.0, 2)
    s["max_consecutive_losses"] = _max_consecutive(pnl <= 0)
    if len(losses):
        s["loss_p50"] = round(float(np.percentile(losses, 50)), 2)
        s["loss_p95"] = round(float(np.percentile(losses, 5)), 2)   # 5th pct = deep loss
        s["mean_loss"] = round(float(losses.mean()), 2)
    s["mean_win"] = round(float(wins.mean()), 2) if len(wins) else 0.0
    # How many wins one average loss cancels. The core arithmetic of the trade.
    if len(wins) and len(losses):
        s["wins_cancelled_per_loss"] = round(abs(losses.mean()) / wins.mean(), 2)

    # ── cost transparency ──────────────────────────────────────────────────
    s["total_fees"] = round(total_fees, 2)
    s["fees_as_pct_of_gross_win"] = (round(100 * total_fees / gross_win, 1)
                                     if gross_win > 0 else None)
    s["pnl_before_fees"] = round(float(pnl.sum() + total_fees), 2)

    # ── risk-adjusted ──────────────────────────────────────────────────────
    if pnl.std(ddof=1) > 0 and len(pnl) > 2:
        s["sharpe_per_trade"] = round(float(pnl.mean() / pnl.std(ddof=1)), 3)
        s["annualized_sharpe"] = round(
            float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(252)), 2)
    ret_on_risk = pnl / df["max_loss"].replace(0, np.nan).values
    s["mean_return_on_risk"] = round(float(np.nanmean(ret_on_risk)), 4)

    # ── exits ──────────────────────────────────────────────────────────────
    s["exit_reasons"] = df["reason"].value_counts().to_dict()

    # ── reported last, on purpose ──────────────────────────────────────────
    s["win_rate"] = round(float((pnl > 0).mean()), 4)
    s["win_rate_note"] = ("A high win rate is expected and is NOT evidence of "
                          "edge. Read profit_factor and worst_20_day_run first.")

    s["skipped_reasons"] = skipped
    s["period"] = {"start": str(df["date"].min().date()),
                   "end": str(df["date"].max().date())}
    return s


def monthly_table(trades: list[Trade]) -> list[dict[str, Any]]:
    """P&L by month. Clustering shows up here before it shows up anywhere else."""
    if not trades:
        return []
    df = pd.DataFrame([{"date": t.trade_date, "pnl": t.pnl} for t in trades])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    g = df.groupby("month")["pnl"].agg(["sum", "count", "min"])
    return [{"month": m, "pnl": round(float(r["sum"]), 2),
             "trades": int(r["count"]), "worst": round(float(r["min"]), 2)}
            for m, r in g.iterrows()]
