#!/usr/bin/env python3
"""
PUT SELLING SCANNER v2
----------------------
Scans a watchlist, computes technicals (Ichimoku, Fibs, RSI, ROC, NDX
momentum + acceleration) + implied volatility from options chain, scores
each for put-selling attractiveness, and generates an interactive HTML
dashboard with price / IV / cloud filters.

INSTALL:
    pip install yfinance pandas numpy pyyaml

USAGE:
    python put_scanner.py                          # default 55-ticker list
    python put_scanner.py -w my_tickers.txt        # one ticker per line
    python put_scanner.py -w my_tickers.csv        # CSV with ticker/symbol column
    python put_scanner.py -w my_tickers.yaml       # YAML list
    python put_scanner.py --min-price 10 --max-price 200
    python put_scanner.py --skip-iv                # skip options chain (faster)

WATCHLIST FILE FORMATS:
    .txt   one ticker per line, # comments allowed
    .csv   needs a column named ticker, symbol, or Ticker (or just first col)
           can also have sector, notes columns (passed through to dashboard)
    .yaml  either a flat list:
               - AAPL
               - TSLA
           or keyed with metadata:
               tickers:
                 - symbol: AAPL
                   sector: Tech
                 - symbol: TSLA
                   sector: EV
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timedelta
from math import log, sqrt, exp

import numpy as np
import pandas as pd
import yfinance as yf

from cache_utils import load_price, load_options, load_earnings, latest_cache_dir

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


# ── DEFAULT WATCHLIST ───────────────────────────────────────────────────────
DEFAULT_WATCHLIST = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "AMD", "INTC", "MU",
    "SOFI", "HOOD", "JPM", "GS", "BAC", "C", "SCHW",
    "COIN", "MARA", "MSTR",
    "NKE", "SBUX", "DIS", "NFLX", "ABNB", "UBER",
    "XOM", "CVX", "ET", "MPLX", "OXY",
    "F", "GM", "RIVN", "LCID", "BA",
    "PFE", "MRNA", "ABBV", "JNJ",
    "AVGO", "QCOM", "TSM", "ASML", "ARM",
    "PLTR", "SNAP", "SQ", "PYPL", "ROKU", "RBLX",
    "SPY", "QQQ", "IWM", "IBIT",
]


# ═══════════════════════════════════════════════════════════════════════════
#  WATCHLIST LOADERS
# ═══════════════════════════════════════════════════════════════════════════

def load_watchlist(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".yaml", ".yml"):
        return _load_yaml(path)
    elif ext == ".csv":
        return _load_csv(path)
    else:
        return _load_txt(path)


def _load_txt(path):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            items.append({"symbol": line.split()[0].upper()})
    return items


def _load_csv(path):
    items = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        headers = [h.strip().lower() for h in (reader.fieldnames or [])]
        ticker_col = None
        for candidate in ("ticker", "symbol", "sym", "stock"):
            if candidate in headers:
                ticker_col = reader.fieldnames[headers.index(candidate)]
                break
        if ticker_col is None and reader.fieldnames:
            ticker_col = reader.fieldnames[0]

        sector_col = notes_col = None
        for candidate in ("sector", "group", "category"):
            if candidate in headers:
                sector_col = reader.fieldnames[headers.index(candidate)]
                break
        for candidate in ("notes", "note", "comment"):
            if candidate in headers:
                notes_col = reader.fieldnames[headers.index(candidate)]
                break

        for row in reader:
            sym = (row.get(ticker_col) or "").strip().upper()
            if not sym:
                continue
            item = {"symbol": sym}
            if sector_col and row.get(sector_col):
                item["sector"] = row[sector_col].strip()
            if notes_col and row.get(notes_col):
                item["notes"] = row[notes_col].strip()
            items.append(item)
    return items


def _load_yaml(path):
    if not HAS_YAML:
        print("ERROR: pyyaml not installed. Run: pip install pyyaml")
        sys.exit(1)
    with open(path) as f:
        data = yaml.safe_load(f)

    items = []
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        entries = data.get("tickers") or data.get("watchlist") or data.get("symbols") or []
    else:
        print(f"ERROR: Unrecognized YAML structure in {path}")
        sys.exit(1)

    for entry in entries:
        if isinstance(entry, str):
            items.append({"symbol": entry.upper()})
        elif isinstance(entry, dict):
            sym = (entry.get("symbol") or entry.get("ticker") or "").upper()
            if sym:
                item = {"symbol": sym}
                if entry.get("sector"):
                    item["sector"] = entry["sector"]
                if entry.get("notes"):
                    item["notes"] = entry["notes"]
                items.append(item)
    return items


# ═══════════════════════════════════════════════════════════════════════════
#  TECHNICAL INDICATORS
# ═══════════════════════════════════════════════════════════════════════════

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_ichimoku(df):
    high, low, close = df["High"], df["Low"], df["Close"]
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    chikou = close.shift(-26)
    return tenkan, kijun, senkou_a, senkou_b, chikou


def compute_fibonacci_levels(df, lookback=60):
    recent = df.tail(lookback)
    sh = recent["High"].max()
    sl = recent["Low"].min()
    d = sh - sl
    return {
        "0.0 (High)": sh, "0.236": sh - 0.236 * d, "0.382": sh - 0.382 * d,
        "0.5": sh - 0.5 * d, "0.618": sh - 0.618 * d, "0.786": sh - 0.786 * d,
        "1.0 (Low)": sl,
    }


def compute_roc(series, period=10):
    return ((series - series.shift(period)) / series.shift(period)) * 100


def _norm_cdf(x):
    """Standard normal CDF."""
    from math import erf
    return 0.5 * (1 + erf(x / sqrt(2)))


def _bs_put_delta(S, K, T, r, sigma):
    """Black-Scholes put delta. Returns negative value (e.g. -0.17).
    Only used to FIND the right strike — premium comes from real market bid."""
    if T <= 0 or sigma <= 0 or S <= 0:
        return 0.0
    d1 = (log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    return _norm_cdf(d1) - 1


def fetch_iv(ticker_str, cache_dir=None):
    """
    ATM put IV — skips expiries < 7 days out (garbage near-term IV).
    Uses the first expiry that's 7+ days away for reliable data.
    """
    try:
        if cache_dir:
            opts = load_options(cache_dir, ticker_str)
            if not opts or not opts["expirations"]:
                return None
            spot = opts["spot"]
            expirations = opts["expirations"]
        else:
            t = yf.Ticker(ticker_str)
            expirations = t.options
            if not expirations:
                return None
            spot = t.fast_info.get("lastPrice") or t.info.get("regularMarketPrice")

        if spot is None:
            return None

        today = datetime.now().date()
        target_exp = None
        for exp_str in expirations:
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
            if (exp_date - today).days >= 7:
                target_exp = exp_str
                break
        if target_exp is None:
            target_exp = expirations[-1]

        if cache_dir:
            chain_data = opts["chains"].get(target_exp)
            if not chain_data:
                return None
            puts = chain_data["puts"]
        else:
            chain = t.option_chain(target_exp)
            puts = chain.puts

        if puts.empty:
            return None
        puts = puts.copy()
        puts["dist"] = abs(puts["strike"] - spot)
        atm = puts.loc[puts["dist"].idxmin()]
        iv = float(atm["impliedVolatility"]) * 100
        if iv < 5:
            return None
        return round(iv, 1)
    except Exception:
        return None


def _find_expiry(expirations, target_days, min_days=3):
    """Find the expiry closest to target_days from today."""
    today = datetime.now().date()
    best_exp, best_diff = None, 9999
    for exp_str in expirations:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        diff = (exp_date - today).days
        if diff < min_days:
            continue
        if abs(diff - target_days) < best_diff:
            best_diff = abs(diff - target_days)
            best_exp = exp_str
    return best_exp


def fetch_earnings_dte(ticker_str, cache_dir=None):
    """
    Fetch days-to-next-earnings via yfinance.Ticker.calendar.
    Returns (dte_int, date_str) or (None, None) if not available.

    Why this matters for put selling:
      - Elevated pre-earnings IV is actually GOOD for put selling (more premium)
      - BUT binary gap-down risk at earnings can easily wipe out months of premium
      - Selling a put 5 days before earnings = accepting a 5-10% gap-down tail risk
      - The sweet spot is selling puts 2-4 weeks AFTER earnings, when IV is still
        somewhat elevated but the binary event has passed.
    """
    if cache_dir:
        return load_earnings(cache_dir, ticker_str)
    try:
        t = yf.Ticker(ticker_str)
        cal = t.calendar
        if cal is None:
            return None, None
        earnings_date = None
        if isinstance(cal, dict):
            earnings_date = cal.get("Earnings Date")
            if isinstance(earnings_date, list) and earnings_date:
                earnings_date = earnings_date[0]
        elif hasattr(cal, "loc"):
            try:
                earnings_date = cal.loc["Earnings Date"].iloc[0] if "Earnings Date" in cal.index else None
            except Exception:
                earnings_date = None
        if earnings_date is None:
            return None, None
        if hasattr(earnings_date, "date"):
            ed = earnings_date.date() if hasattr(earnings_date, "to_pydatetime") else earnings_date
            if hasattr(ed, "date"):
                ed = ed.date()
        else:
            try:
                ed = datetime.strptime(str(earnings_date)[:10], "%Y-%m-%d").date()
            except Exception:
                return None, None
        today = datetime.now().date()
        dte = (ed - today).days
        if dte < -1:
            return None, None
        return max(dte, 0), ed.strftime("%Y-%m-%d")
    except Exception:
        return None, None


def fetch_trade_data(ticker_str, atm_iv_pct, target_delta=0.17, target_dte=14, cache_dir=None, max_delta=None):
    """
    Find the ~Δ17 put on the ~2-week expiry and compute ROC.
    Separate from IV fetch — IV comes from fetch_iv().

    max_delta: if set, prefer strikes with |Δ| <= max_delta (falls back to
    closest-to-target when no strike clears the cap).
    """
    try:
        if cache_dir:
            opts = load_options(cache_dir, ticker_str)
            if not opts or not opts["expirations"]:
                return None
            spot = opts["spot"]
            expirations = opts["expirations"]
        else:
            t = yf.Ticker(ticker_str)
            expirations = t.options
            if not expirations:
                return None
            spot = t.fast_info.get("lastPrice") or t.info.get("regularMarketPrice")

        if spot is None or spot <= 0:
            return None
        spot = float(spot)

        trade_exp = _find_expiry(expirations, target_days=target_dte)
        if trade_exp is None:
            return None

        exp_date = datetime.strptime(trade_exp, "%Y-%m-%d").date()
        dte = (exp_date - datetime.now().date()).days
        T = dte / 365.0
        r = 0.05

        if cache_dir:
            chain_data = opts["chains"].get(trade_exp)
            if not chain_data:
                return None
            puts = chain_data["puts"]
        else:
            chain = t.option_chain(trade_exp)
            puts = chain.puts

        if puts.empty:
            return None

        puts = puts.copy()
        puts["iv_dec"] = puts["impliedVolatility"].astype(float)

        # Use ATM IV as fallback for delta calc when strike IV is stale
        fallback_sigma = (atm_iv_pct / 100) if atm_iv_pct and atm_iv_pct > 5 else 0.35
        puts["delta"] = puts.apply(
            lambda row: _bs_put_delta(
                spot, float(row["strike"]), T, r,
                float(row["iv_dec"]) if row["iv_dec"] > 0.01 else fallback_sigma
            ),
            axis=1
        )

        # OTM puts only
        otm = puts[puts["strike"] < spot].copy()
        if otm.empty:
            otm = puts

        # Find put closest to target delta
        pool = otm
        if max_delta is not None:
            capped = otm[otm["delta"].abs() <= max_delta]
            if not capped.empty:
                pool = capped.copy()
        pool["delta_dist"] = abs(pool["delta"] + target_delta)
        best_idx = pool["delta_dist"].idxmin()
        best = pool.loc[best_idx]

        strike = float(best["strike"])
        delta_actual = round(float(best["delta"]), 3)

        bid = float(best.get("bid", 0))
        if bid <= 0:
            ask = float(best.get("ask", 0))
            last = float(best.get("lastPrice", 0))
            if ask > 0:
                bid = (max(bid, 0) + ask) / 2
            elif last > 0:
                bid = last
            else:
                bid = 0

        roc_pct = round((bid / strike) * 100, 2) if strike > 0 else 0
        roc_annual = round(roc_pct * (365 / dte), 1) if dte > 0 else 0

        return {
            "strike": round(strike, 2),
            "bid": round(bid, 2),
            "delta": delta_actual,
            "dte": dte,
            "roc_pct": roc_pct,
            "roc_annual": roc_annual,
            "expiry": trade_exp,
        }

    except Exception:
        return None


def fetch_weekly_put(ticker_str, atm_iv_pct, target_delta=0.18, max_delta=0.20,
                     target_dte=7, cache_dir=None):
    """
    Find the CLOSEST ~1-week-out put at ~Δ18, hard-capped at |Δ| <= 0.20
    (nothing above 20-delta). Uses the MIDPOINT of bid/ask as the premium,
    computes a cash-secured yield (premium / strike) and ANNUALIZES it — a
    ~1-week option must be annualized to be comparable — then reports a
    per-month yield (annual / 12).

    Returns dict with strike / mid / delta / dte / expiry and:
      yield_pct    : premium / strike, for THIS holding period (~1 week)
      yield_annual : that yield annualized (× 365/dte)
      yield_month  : per-month yield (yield_annual / 12)
    or None if no suitable strike/quote is found.
    """
    try:
        if cache_dir:
            opts = load_options(cache_dir, ticker_str)
            if not opts or not opts["expirations"]:
                return None
            spot = opts["spot"]
            expirations = opts["expirations"]
        else:
            t = yf.Ticker(ticker_str)
            expirations = t.options
            if not expirations:
                return None
            spot = t.fast_info.get("lastPrice") or t.info.get("regularMarketPrice")

        if spot is None or spot <= 0:
            return None
        spot = float(spot)

        # Closest expiry to ~1 week out (min 3 days so we skip 0-2 DTE noise)
        trade_exp = _find_expiry(expirations, target_days=target_dte, min_days=3)
        if trade_exp is None:
            return None

        exp_date = datetime.strptime(trade_exp, "%Y-%m-%d").date()
        dte = (exp_date - datetime.now().date()).days
        if dte <= 0:
            return None
        T = dte / 365.0
        r = 0.05

        if cache_dir:
            chain_data = opts["chains"].get(trade_exp)
            if not chain_data:
                return None
            puts = chain_data["puts"]
        else:
            chain = t.option_chain(trade_exp)
            puts = chain.puts

        if puts.empty:
            return None

        puts = puts.copy()
        puts["iv_dec"] = puts["impliedVolatility"].astype(float)
        fallback_sigma = (atm_iv_pct / 100) if atm_iv_pct and atm_iv_pct > 5 else 0.35
        puts["delta"] = puts.apply(
            lambda row: _bs_put_delta(
                spot, float(row["strike"]), T, r,
                float(row["iv_dec"]) if row["iv_dec"] > 0.01 else fallback_sigma
            ),
            axis=1
        )

        # OTM puts only
        otm = puts[puts["strike"] < spot].copy()
        if otm.empty:
            otm = puts

        # Hard cap: nothing above 20-delta. Prefer strikes at/under the cap and
        # pick the one closest to the ~18 target. Fall back to the lowest-delta
        # strike available only if nothing clears the cap.
        capped = otm[otm["delta"].abs() <= max_delta].copy()
        if not capped.empty:
            capped["delta_dist"] = (capped["delta"].abs() - target_delta).abs()
            best = capped.loc[capped["delta_dist"].idxmin()]
        else:
            # No strike at or below the cap — take the closest to the cap
            # (lowest available delta) so we still surface something, but this
            # is the fallback, not the intended pick.
            otm["cap_dist"] = (otm["delta"].abs() - max_delta).abs()
            best = otm.loc[otm["cap_dist"].idxmin()]

        strike = float(best["strike"])
        delta_actual = round(float(best["delta"]), 3)

        # Midpoint premium (bid+ask)/2 — fall back to last, then bid/ask alone
        bid = float(best.get("bid", 0) or 0)
        ask = float(best.get("ask", 0) or 0)
        last = float(best.get("lastPrice", 0) or 0)
        if bid > 0 and ask > 0:
            mid = (bid + ask) / 2
        elif ask > 0:
            mid = ask / 2 if bid <= 0 else (bid + ask) / 2
        elif bid > 0:
            mid = bid
        elif last > 0:
            mid = last
        else:
            return None
        if mid <= 0 or strike <= 0:
            return None

        yield_pct = round((mid / strike) * 100, 3)
        yield_annual = round(yield_pct * (365 / dte), 1) if dte > 0 else 0
        yield_month = round(yield_annual / 12, 2)

        return {
            "strike": round(strike, 2),
            "mid": round(mid, 2),
            "delta": delta_actual,
            "dte": dte,
            "expiry": trade_exp,
            "yield_pct": yield_pct,
            "yield_annual": yield_annual,
            "yield_month": yield_month,
        }

    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  NDX DERIVATIVES: 1st derivative (momentum/velocity) + 2nd (acceleration)
# ═══════════════════════════════════════════════════════════════════════════

def compute_ndx_derivatives(ndx_close):
    """
    NDX  = price level (the index itself)
    NDX' = 1st derivative = ROC = velocity = how fast NDX is moving
    NDX''= 2nd derivative = change in velocity = acceleration
           Positive accel + positive momentum = ideal put selling environment
           Negative accel even w/ positive momentum = momentum fading, be selective
    Uses absolute difference for 2nd derivative (not ROC of ROC, which blows up
    near zero-crossings).
    """
    roc_10 = compute_roc(ndx_close, 10)
    roc_21 = compute_roc(ndx_close, 21)
    # 2nd derivative: absolute change in ROC over 5 days (in percentage points)
    accel_10 = roc_10 - roc_10.shift(5)
    accel_21 = roc_21 - roc_21.shift(5)
    return {
        "ndx_roc_10": roc_10, "ndx_roc_21": roc_21,
        "ndx_accel_10": accel_10, "ndx_accel_21": accel_21,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  SCORING
# ═══════════════════════════════════════════════════════════════════════════

def compute_entry_timing(df, above_cloud):
    """Heuristic red-day preference, conditional on an intact medium-term trend.

    Measure the latest bar against the prior close (not today's open). Use
    the prior 14 bars' mean true range so today's selloff cannot inflate its
    own volatility baseline. Thresholds are heuristics, not backtested edges.
    """
    close = df["Close"]
    price, previous = float(close.iloc[-1]), float(close.iloc[-2])
    ma50 = close.rolling(50).mean()
    trend_intact = bool(above_cloud and price > ma50.iloc[-1]
                        and ma50.iloc[-1] > ma50.iloc[-6])
    previous_close = close.shift(1)
    true_range = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    prior_atr = float(true_range.rolling(14).mean().shift(1).iloc[-1])
    day_change = (price / previous - 1) * 100 if np.isfinite(previous) and previous > 0 else None
    move_atr = ((price - previous) / prior_atr
                if day_change is not None and np.isfinite(prior_atr) and prior_atr > 0 else None)
    # Stabilize inclusive thresholds against floating-point price arithmetic.
    if move_atr is not None:
        move_atr = round(move_atr, 10)
    points = 0
    if move_atr is None:
        setup = "Insufficient data"
    elif not trend_intact:
        setup = "Trend not intact"
    elif move_atr >= 0:
        setup = "Awaiting pullback"
    elif move_atr < -1.5:
        setup = "Large selloff"
    elif move_atr < -1:
        setup, points = "Deep pullback", 4
    elif move_atr <= -0.25:
        setup, points = "Orderly pullback", 10
    else:
        setup, points = "Small pullback", 4
    return {
        "price_as_of": df.index[-1].strftime("%Y-%m-%d"),
        "day_change_pct": day_change,
        "day_move_atr": move_atr,
        "trend_intact": trend_intact,
        "entry_setup": setup,
        "entry_points": points,
    }


def put_sell_score(row):
    """
    Score 0-100: 90% of the original setup score plus 0-10 entry points.
    Reserve room for timing so capped base scores still favor pullbacks.
    Original setup weights (max swing):
      Cloud:  +20/-15  (35pt) — THE dominant signal
      RSI:    +12/-10  (22pt)
      IV:     +10/-3   (13pt)
      Fibs:   +8/+5    (13pt)
      f′:     +6/-8    (14pt)
      f″:     +5/-6    (11pt) — useful but noisy, kept moderate
      vs NDX: +6/-4    (10pt)
      50MA:   +5       (5pt)
      ROC:    +6/-3    (9pt)
    """
    score = 50

    # ── ICHIMOKU CLOUD (strongest signal) ──
    if row.get("above_cloud"): score += 20
    elif row.get("in_cloud"): score += 5
    else: score -= 15  # BELOW cloud = bearish, big penalty

    # ── RSI sweet spot ──
    rsi = row.get("RSI_14", 50)
    if 30 <= rsi <= 45: score += 12
    elif 25 <= rsi < 30: score += 8
    elif 45 < rsi <= 55: score += 4
    elif rsi < 25: score -= 10
    elif rsi > 70: score -= 5

    # ── Fib support proximity ──
    if abs(row.get("dist_to_fib_618_pct", 999)) < 2: score += 8
    elif abs(row.get("dist_to_fib_618_pct", 999)) < 5: score += 4
    if abs(row.get("dist_to_fib_50_pct", 999)) < 2: score += 5

    # ── Velocity (f′) ──
    roc = row.get("ROC_10", 0)
    if 0 < roc <= 5: score += 6
    elif -3 <= roc <= 0: score += 2
    elif roc > 10: score -= 2
    elif -10 <= roc < -3: score -= 4
    elif roc < -10: score -= 8

    # ── Acceleration (f″) — moderate weight, noisy signal ──
    accel = row.get("accel", 0)
    if accel > 3: score += 5
    elif accel > 1: score += 3
    elif 0 < accel <= 1: score += 1
    elif -3 <= accel < 0: score -= 3
    elif accel < -3: score -= 6

    # ── NDX relative strength ──
    rel = row.get("ndx_rel_strength", 0)
    if rel > 2: score += 6
    elif rel > 0: score += 3
    elif rel < -5: score -= 4

    # ── 50MA proximity ──
    ma_dist = row.get("dist_50ma_pct", 0)
    if -5 <= ma_dist <= 0: score += 5
    elif ma_dist > 0: score += 2

    # ── Implied Volatility ──
    iv = row.get("iv")
    if iv is not None:
        if iv >= 60: score += 10
        elif iv >= 45: score += 7
        elif iv >= 30: score += 4
        elif iv < 20: score -= 3

    # ── Actual put ROC ──
    opt_roc = row.get("opt_roc")
    if opt_roc is not None:
        if opt_roc >= 2.0: score += 6
        elif opt_roc >= 1.0: score += 3
        elif opt_roc < 0.3: score -= 3

    # ── Earnings proximity (gap risk penalty only) ──
    # For put selling the picture is more nuanced than LEAPS:
    #  - Elevated pre-earnings IV = more premium = GOOD for the seller
    #  - BUT binary gap-down risk at the print can wipe out months of premium
    #  - The right move is usually to sell puts 1-3 weeks AFTER earnings
    #    when IV is still elevated but the binary event has passed
    earnings_dte = row.get("earnings_dte")
    if earnings_dte is not None:
        if earnings_dte <= 3: score -= 12   # imminent print, don't sell puts right now
        elif earnings_dte <= 7: score -= 8  # still too close — gap risk dominates premium
        elif earnings_dte <= 14: score -= 3 # acceptable if IV is juicy, but be careful
        # 15-30d: no penalty, this is often the sweet spot for elevated IV without binary risk

    return round(0.9 * max(0, min(100, score)) + row.get("entry_points", 0))


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def fetch_and_analyze(watchlist_items, period="9mo", skip_iv=False,
                      skip_earnings=False,
                      min_price=None, max_price=None, cache_dir=None):
    source = "cache" if cache_dir else "yfinance"
    print(f"Fetching data for {len(watchlist_items)} tickers (source: {source})...")

    # NDX
    if cache_dir:
        ndx = load_price(cache_dir, "^IXIC")
        if ndx is None:
            print("WARNING: NDX not in cache, fetching live...")
            ndx = yf.download("^IXIC", period=period, progress=False)
    else:
        ndx = yf.download("^IXIC", period=period, progress=False)
    if isinstance(ndx.columns, pd.MultiIndex):
        ndx.columns = ndx.columns.droplevel(1)
    ndx_close = ndx["Close"]
    ndx_derivs = compute_ndx_derivatives(ndx_close)

    def safe_last(s):
        try:
            v = float(s.iloc[-1])
            return round(v, 2) if not np.isnan(v) else 0.0
        except: return 0.0

    ndx_snapshot = {
        "price": safe_last(ndx_close),
        "roc_10": safe_last(ndx_derivs["ndx_roc_10"]),
        "roc_21": safe_last(ndx_derivs["ndx_roc_21"]),
        "accel_10": safe_last(ndx_derivs["ndx_accel_10"]),
        "accel_21": safe_last(ndx_derivs["ndx_accel_21"]),
    }
    print(f"  NDX {ndx_snapshot['price']:.0f}  "
          f"Momentum(10d):{ndx_snapshot['roc_10']:+.2f}%  "
          f"Accel:{ndx_snapshot['accel_10']:+.2f}  |  "
          f"Momentum(21d):{ndx_snapshot['roc_21']:+.2f}%  "
          f"Accel:{ndx_snapshot['accel_21']:+.2f}")

    results = []
    chart_data = {}
    ndx_roc_20 = compute_roc(ndx_close, 20)

    for i, item in enumerate(watchlist_items):
        ticker = item["symbol"]
        sector = item.get("sector", "")
        notes = item.get("notes", "")
        try:
            print(f"  [{i+1}/{len(watchlist_items)}] {ticker}...", end=" ", flush=True)
            if cache_dir:
                df = load_price(cache_dir, ticker)
                if df is None:
                    print("SKIP (not in cache)")
                    continue
            else:
                df = yf.download(ticker, period=period, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if len(df) < 60:
                print("SKIP (insufficient data)")
                continue

            close = df["Close"]
            price = float(close.iloc[-1])

            if np.isnan(price) or price <= 0:
                print("SKIP (bad price data)")
                continue

            if min_price and price < min_price:
                print(f"SKIP (${price:.2f} < ${min_price})")
                continue
            if max_price and price > max_price:
                print(f"SKIP (${price:.2f} > ${max_price})")
                continue

            df["RSI_14"] = compute_rsi(close)
            rsi_val = float(df["RSI_14"].iloc[-1])
            df["ROC_10"] = compute_roc(close, 10)
            df["ROC_21"] = compute_roc(close, 21)
            roc_10 = float(df["ROC_10"].iloc[-1])
            roc_21 = float(df["ROC_21"].iloc[-1])
            # Per-stock acceleration: change in 10d ROC over 5 days (pp)
            accel_series = df["ROC_10"] - df["ROC_10"].shift(5)
            accel = float(accel_series.iloc[-1]) if not np.isnan(accel_series.iloc[-1]) else 0.0
            df["MA_20"] = close.rolling(20).mean()
            df["MA_50"] = close.rolling(50).mean()
            ma50 = float(df["MA_50"].iloc[-1]) if not np.isnan(df["MA_50"].iloc[-1]) else price
            dist_50ma = ((price - ma50) / ma50) * 100

            tenkan, kijun, senkou_a, senkou_b, _ = compute_ichimoku(df)
            df["tenkan"], df["kijun"] = tenkan, kijun
            df["senkou_a"], df["senkou_b"] = senkou_a, senkou_b
            sa = float(senkou_a.iloc[-1]) if not np.isnan(senkou_a.iloc[-1]) else price
            sb = float(senkou_b.iloc[-1]) if not np.isnan(senkou_b.iloc[-1]) else price
            above_cloud = price > max(sa, sb)
            in_cloud = min(sa, sb) <= price <= max(sa, sb)

            fib_levels = compute_fibonacci_levels(df)
            dist_fib_618 = ((price - fib_levels["0.618"]) / fib_levels["0.618"]) * 100
            dist_fib_50 = ((price - fib_levels["0.5"]) / fib_levels["0.5"]) * 100

            ticker_roc_20 = compute_roc(close, 20)
            common = ticker_roc_20.index.intersection(ndx_roc_20.index)
            ndx_rel = float(ticker_roc_20.loc[common[-1]]) - float(ndx_roc_20.loc[common[-1]]) if len(common) > 0 else 0.0

            iv = fetch_iv(ticker, cache_dir=cache_dir) if not skip_iv else None
            trade = fetch_trade_data(ticker, iv, cache_dir=cache_dir) if not skip_iv else None
            opt_strike = trade["strike"] if trade else None
            opt_bid = trade["bid"] if trade else None
            opt_delta = trade["delta"] if trade else None
            opt_dte = trade["dte"] if trade else None
            opt_roc = trade["roc_pct"] if trade else None
            opt_roc_annual = trade["roc_annual"] if trade else None
            opt_expiry = trade["expiry"] if trade else None

            # Closest ~1-week-out Δ≤20 put, midpoint premium, per-month yield
            wk = fetch_weekly_put(ticker, iv, cache_dir=cache_dir) if not skip_iv else None
            wk_strike = wk["strike"] if wk else None
            wk_mid = wk["mid"] if wk else None
            wk_delta = wk["delta"] if wk else None
            wk_dte = wk["dte"] if wk else None
            wk_expiry = wk["expiry"] if wk else None
            wk_yield_month = wk["yield_month"] if wk else None
            wk_yield_annual = wk["yield_annual"] if wk else None
            wk_yield_pct = wk["yield_pct"] if wk else None

            # Earnings proximity — fetch unless caller opted out
            earnings_dte, earnings_date = fetch_earnings_dte(ticker, cache_dir=cache_dir) if not skip_earnings else (None, None)

            row = {
                "ticker": ticker, "sector": sector, "notes": notes,
                "price": price, "RSI_14": rsi_val,
                "ROC_10": roc_10, "ROC_21": roc_21, "accel": accel,
                "dist_50ma_pct": dist_50ma,
                "above_cloud": above_cloud, "in_cloud": in_cloud,
                "cloud_status": "ABOVE" if above_cloud else ("IN" if in_cloud else "BELOW"),
                "dist_to_fib_618_pct": dist_fib_618,
                "dist_to_fib_50_pct": dist_fib_50,
                "ndx_rel_strength": ndx_rel,
                "iv": iv,
                "opt_strike": opt_strike, "opt_bid": opt_bid,
                "opt_delta": opt_delta, "opt_dte": opt_dte,
                "opt_roc": opt_roc, "opt_roc_annual": opt_roc_annual,
                "opt_expiry": opt_expiry,
                "wk_strike": wk_strike, "wk_mid": wk_mid,
                "wk_delta": wk_delta, "wk_dte": wk_dte,
                "wk_expiry": wk_expiry,
                "wk_yield_month": wk_yield_month,
                "wk_yield_annual": wk_yield_annual,
                "wk_yield_pct": wk_yield_pct,
                "earnings_dte": earnings_dte,
                "earnings_date": earnings_date,
                "fib_levels": fib_levels,
            }
            row.update(compute_entry_timing(df, above_cloud))
            row["score"] = put_sell_score(row)
            results.append(row)

            cdf = df.tail(150).copy()
            chart_data[ticker] = {
                "dates": [d.strftime("%Y-%m-%d") for d in cdf.index],
                "open": [round(float(x), 2) for x in cdf["Open"]],
                "high": [round(float(x), 2) for x in cdf["High"]],
                "low": [round(float(x), 2) for x in cdf["Low"]],
                "close": [round(float(x), 2) for x in cdf["Close"]],
                "volume": [int(x) for x in cdf["Volume"]],
                "rsi": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["RSI_14"]],
                "tenkan": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["tenkan"]],
                "kijun": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["kijun"]],
                "senkou_a": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["senkou_a"]],
                "senkou_b": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["senkou_b"]],
                "ma20": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["MA_20"]],
                "ma50": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["MA_50"]],
                "fib_levels": {k: round(v, 2) for k, v in fib_levels.items()},
                "score": row["score"], "iv": iv,
                "opt_strike": opt_strike, "opt_bid": opt_bid,
                "opt_delta": opt_delta, "opt_dte": opt_dte,
                "opt_roc": opt_roc, "opt_roc_annual": opt_roc_annual,
                "wk_strike": wk_strike, "wk_mid": wk_mid,
                "wk_delta": wk_delta, "wk_dte": wk_dte,
                "wk_expiry": wk_expiry,
                "wk_yield_month": wk_yield_month,
                "wk_yield_annual": wk_yield_annual,
                "wk_yield_pct": wk_yield_pct,
                "earnings_dte": earnings_dte,
                "earnings_date": earnings_date,
            }

            iv_s = f"IV:{iv:.0f}%" if iv else "IV:—"
            roc_s = f"ROC:{opt_roc:.1f}%" if opt_roc else ""
            wk_s = f"1wk/mo:{wk_yield_month:.1f}%" if wk_yield_month is not None else ""
            ern_s = f"ERN:{earnings_dte}d" if earnings_dte is not None and earnings_dte <= 14 else ""
            print(f"OK (score:{row['score']}  {iv_s}  {roc_s}  {wk_s}  {ern_s})")

        except Exception as e:
            print(f"ERROR: {e}")

    results.sort(key=lambda x: x["score"], reverse=True)
    return results, chart_data, ndx_snapshot


# ═══════════════════════════════════════════════════════════════════════════
#  HTML DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════

def generate_html(results, chart_data, ndx_snapshot):
    table_json = json.dumps([{
        "ticker": r["ticker"], "sector": r.get("sector", ""),
        "notes": r.get("notes", ""),
        "price": round(r["price"], 2), "score": r["score"],
        "dayChange": r.get("day_change_pct"),
        "dayMoveAtr": r.get("day_move_atr"),
        "priceAsOf": r.get("price_as_of"),
        "entrySetup": r.get("entry_setup", "Insufficient data"),
        "entryPoints": r.get("entry_points", 0),
        "rsi": round(r["RSI_14"], 1),
        "roc10": round(r["ROC_10"], 1), "roc21": round(r["ROC_21"], 1),
        "accel": round(r.get("accel", 0), 2),
        "cloud": r["cloud_status"],
        "dist50ma": round(r["dist_50ma_pct"], 1),
        "distFib618": round(r["dist_to_fib_618_pct"], 1),
        "ndxRel": round(r["ndx_rel_strength"], 1),
        "iv": r["iv"],
        "optStrike": r.get("opt_strike"),
        "optBid": r.get("opt_bid"),
        "optDelta": r.get("opt_delta"),
        "optDte": r.get("opt_dte"),
        "optRoc": r.get("opt_roc"),
        "optRocAnnual": r.get("opt_roc_annual"),
        "optExpiry": r.get("opt_expiry"),
        "wkStrike": r.get("wk_strike"),
        "wkMid": r.get("wk_mid"),
        "wkDelta": r.get("wk_delta"),
        "wkDte": r.get("wk_dte"),
        "wkExpiry": r.get("wk_expiry"),
        "wkYieldMonth": r.get("wk_yield_month"),
        "wkYieldAnnual": r.get("wk_yield_annual"),
        "wkYieldPct": r.get("wk_yield_pct"),
        "earningsDte": r.get("earnings_dte"),
        "earningsDate": r.get("earnings_date"),
    } for r in results])

    charts_json = json.dumps(chart_data)
    ndx_json = json.dumps(ndx_snapshot)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Put Selling Scanner v2</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
  :root {{
    --bg: #0a0a0f; --surface: #12121a; --surface2: #1a1a26;
    --border: #2a2a3a; --text: #e0e0e8; --text-dim: #7a7a8e;
    --green: #00e676; --green-dim: #00e67633;
    --red: #ff5252; --red-dim: #ff525233;
    --amber: #ffab40; --amber-dim: #ffab4033;
    --blue: #448aff; --purple: #b388ff; --cyan: #18ffff;
  }}
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:var(--bg); color:var(--text); font-family:'JetBrains Mono',monospace; font-size:13px; overflow-x:hidden; }}

  .header {{ padding:12px 20px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:var(--surface); flex-wrap:wrap; gap:8px; }}
  .header h1 {{ font-family:'Space Grotesk',sans-serif; font-size:18px; font-weight:700; color:var(--green); letter-spacing:-0.5px; }}
  .ndx-strip {{ display:flex; gap:4px; align-items:center; flex-wrap:wrap; }}
  .ndx-chip {{ background:var(--surface2); border:1px solid var(--border); border-radius:4px; padding:3px 8px; font-size:11px; display:flex; flex-direction:column; align-items:center; gap:0; min-width:85px; }}
  .ndx-chip .label {{ font-size:8px; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; }}
  .ndx-chip .val {{ font-size:12px; font-weight:600; }}
  .header .meta {{ color:var(--text-dim); font-size:11px; }}

  .layout {{ display:grid; grid-template-columns:640px 1fr; height:calc(100vh - 60px); }}

  .table-panel {{ border-right:1px solid var(--border); overflow-y:auto; display:flex; flex-direction:column; }}
  .table-panel::-webkit-scrollbar {{ width:4px; }}
  .table-panel::-webkit-scrollbar-thumb {{ background:var(--border); border-radius:2px; }}

  .filter-bar {{ position:sticky; top:0; z-index:10; background:var(--surface); padding:7px 10px; border-bottom:1px solid var(--border); display:flex; gap:5px; align-items:center; flex-wrap:wrap; }}
  .filter-bar input[type="text"] {{ width:110px; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:4px 7px; border-radius:4px; font-family:inherit; font-size:11px; outline:none; }}
  .filter-bar input[type="text"]:focus {{ border-color:var(--green); }}
  .range-filter {{ display:flex; align-items:center; gap:2px; font-size:10px; color:var(--text-dim); }}
  .range-filter input[type="number"] {{ width:52px; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:4px 4px; border-radius:3px; font-family:inherit; font-size:11px; outline:none; -moz-appearance:textfield; }}
  .range-filter input[type="number"]::-webkit-outer-spin-button,
  .range-filter input[type="number"]::-webkit-inner-spin-button {{ -webkit-appearance:none; }}
  .range-filter input:focus {{ border-color:var(--green); }}
  .filter-btn {{ background:var(--surface2); border:1px solid var(--border); color:var(--text-dim); padding:4px 7px; border-radius:4px; cursor:pointer; font-family:inherit; font-size:10px; white-space:nowrap; }}
  .filter-btn:hover {{ color:var(--text); border-color:var(--text-dim); }}
  .filter-btn.active {{ color:var(--green); border-color:var(--green); }}
  .filter-sep {{ width:1px; height:18px; background:var(--border); }}

  table {{ width:100%; border-collapse:collapse; }}
  thead th {{ position:sticky; top:38px; background:var(--surface); padding:5px 5px; text-align:left; font-size:9px; font-weight:600; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; border-bottom:1px solid var(--border); cursor:pointer; user-select:none; white-space:nowrap; }}
  thead th:hover {{ color:var(--text); }}
  thead th.sorted {{ color:var(--green); }}
  tbody tr {{ border-bottom:1px solid var(--border); cursor:pointer; transition:background 0.15s; }}
  tbody tr:hover {{ background:var(--surface2); }}
  tbody tr.selected {{ background:var(--green-dim); }}
  td {{ padding:5px 5px; white-space:nowrap; font-size:11px; }}
  td.ticker-cell {{ font-weight:600; color:var(--text); font-size:12px; }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}

  .score-bar {{ display:inline-flex; align-items:center; gap:4px; }}
  .score-bar .bar {{ width:30px; height:5px; background:var(--surface2); border-radius:3px; overflow:hidden; }}
  .score-bar .bar .fill {{ height:100%; border-radius:3px; }}
  .pill {{ padding:2px 5px; border-radius:3px; font-size:9px; font-weight:600; }}
  .pill-green {{ background:var(--green-dim); color:var(--green); }}
  .pill-red {{ background:var(--red-dim); color:var(--red); }}
  .pill-amber {{ background:var(--amber-dim); color:var(--amber); }}

  .chart-panel {{ display:flex; flex-direction:column; overflow:hidden; }}
  .chart-header {{ padding:10px 20px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; background:var(--surface); }}
  .chart-ticker {{ font-family:'Space Grotesk',sans-serif; font-size:22px; font-weight:700; }}
  .chart-price {{ font-size:18px; margin-left:12px; color:var(--text-dim); }}
  .chart-nav {{ display:flex; gap:8px; }}
  .chart-nav button {{ background:var(--surface2); border:1px solid var(--border); color:var(--text); padding:6px 14px; border-radius:4px; cursor:pointer; font-family:inherit; font-size:12px; font-weight:500; }}
  .chart-nav button:hover {{ border-color:var(--green); color:var(--green); }}
  .chart-stats {{ display:flex; gap:12px; padding:7px 20px; border-bottom:1px solid var(--border); background:var(--surface); flex-wrap:wrap; }}
  .stat-item {{ display:flex; flex-direction:column; gap:0; }}
  .stat-label {{ font-size:8px; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; }}
  .stat-value {{ font-size:13px; font-weight:600; }}
  .chart-area {{ flex:1; position:relative; overflow:hidden; }}
  canvas {{ display:block; width:100%; height:100%; }}
  .chart-legend {{ padding:7px 20px; border-top:1px solid var(--border); display:flex; gap:16px; flex-wrap:wrap; font-size:10px; color:var(--text-dim); background:var(--surface); }}
  .legend-item {{ display:flex; align-items:center; gap:4px; cursor:pointer; opacity:0.8; }}
  .legend-item:hover {{ opacity:1; }}
  .legend-item.disabled {{ opacity:0.3; }}
  .legend-dot {{ width:8px; height:8px; border-radius:2px; }}
  .empty-state {{ display:flex; align-items:center; justify-content:center; height:100%; color:var(--text-dim); font-size:14px; flex-direction:column; gap:8px; }}
  .empty-state .arrow {{ font-size:24px; }}
  .keyboard-hint {{ position:fixed; bottom:10px; right:14px; background:var(--surface); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font-size:10px; color:var(--text-dim); display:flex; gap:12px; z-index:100; }}
  .keyboard-hint kbd {{ background:var(--surface2); padding:1px 5px; border-radius:3px; border:1px solid var(--border); font-family:inherit; font-size:10px; }}
</style>
</head>
<body>

<div class="header">
  <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
    <h1>PUT SELLING SCANNER</h1>
    <div class="ndx-strip" id="ndxStrip"></div>
  </div>
  <div class="meta">Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} &middot; <span id="tickerCount"></span> tickers</div>
</div>

<div class="layout">
  <div class="table-panel">
    <div class="filter-bar">
      <input type="text" id="searchInput" placeholder="Search...">
      <div class="filter-sep"></div>
      <div class="range-filter">
        <span>$</span>
        <input type="number" id="priceMin" placeholder="Min">
        <span>&ndash;</span>
        <input type="number" id="priceMax" placeholder="Max">
      </div>
      <div class="filter-sep"></div>
      <div class="range-filter">
        <span>IV</span>
        <input type="number" id="ivMin" placeholder="Min">
        <span>&ndash;</span>
        <input type="number" id="ivMax" placeholder="Max">
      </div>
      <div class="filter-sep"></div>
      <button class="filter-btn" id="topBtn" onclick="toggleFilter('top10')">Top 10</button>
      <button class="filter-btn" id="cloudBtn" onclick="toggleFilter('cloud')">Above Cloud</button>
      <button class="filter-btn" id="pullbackBtn" onclick="toggleFilter('pullback')" title="Down day within 1.5 prior ATR; above cloud and a rising 50-day average">Uptrend + Pullback</button>
      <button class="filter-btn" id="hivBtn" onclick="toggleFilter('highiv')">High IV</button>
      <button class="filter-btn" id="noErnBtn" onclick="toggleFilter('noern')" title="Hide tickers with earnings in &le;7 days">No Earnings Risk</button>
    </div>
    <table>
      <thead><tr>
        <th onclick="sortTable('ticker')">Ticker</th>
        <th onclick="sortTable('score')" class="sorted">Score</th>
        <th onclick="sortTable('price')">Price</th>
        <th onclick="sortTable('dayChange')" title="Latest price bar versus prior close; see tooltip for bar date">Day %</th>
        <th onclick="sortTable('entryPoints')" title="Entry timing contributes up to 10 points; hover for setup">Entry</th>
        <th onclick="sortTable('iv')">IV%</th>
        <th onclick="sortTable('optRoc')">ROC%</th>
        <th onclick="sortTable('wkYieldMonth')" title="Closest ~1-week put, |&Delta;|&le;20, midpoint premium &divide; strike, annualized then per month">1wk %/mo</th>
        <th onclick="sortTable('roc10')">f&prime;</th>
        <th onclick="sortTable('accel')">f&Prime;</th>
        <th onclick="sortTable('rsi')">RSI</th>
        <th onclick="sortTable('cloud')">Cloud</th>
        <th onclick="sortTable('earningsDte')" title="Days until next earnings">ERN</th>
        <th onclick="sortTable('ndxRel')">vs NDX</th>
      </tr></thead>
      <tbody id="tableBody"></tbody>
    </table>
  </div>

  <div class="chart-panel">
    <div class="chart-header" id="chartHeader" style="display:none;">
      <div style="display:flex;align-items:baseline;">
        <span class="chart-ticker" id="chartTicker"></span>
        <span class="chart-price" id="chartPrice"></span>
      </div>
      <div class="chart-nav">
        <button onclick="prevTicker()">&#9664; Prev</button>
        <button onclick="nextTicker()">Next &#9654;</button>
      </div>
    </div>
    <div class="chart-stats" id="chartStats" style="display:none;"></div>
    <div class="chart-area" id="chartArea">
      <div class="empty-state" id="emptyState">
        <div class="arrow">&larr;</div>
        <div>Select a ticker to view chart</div>
        <div style="font-size:11px;">Arrow keys to navigate</div>
      </div>
      <canvas id="mainChart" style="display:none;"></canvas>
    </div>
    <div class="chart-legend" id="chartLegend" style="display:none;">
      <div class="legend-item" data-layer="ichimoku" onclick="toggleLayer('ichimoku')"><div class="legend-dot" style="background:var(--cyan);"></div>Ichimoku</div>
      <div class="legend-item" data-layer="fib" onclick="toggleLayer('fib')"><div class="legend-dot" style="background:var(--amber);"></div>Fibs</div>
      <div class="legend-item" data-layer="ma" onclick="toggleLayer('ma')"><div class="legend-dot" style="background:var(--purple);"></div>MAs</div>
      <div class="legend-item" data-layer="volume" onclick="toggleLayer('volume')"><div class="legend-dot" style="background:var(--blue);opacity:0.5;"></div>Vol</div>
    </div>
  </div>
</div>

<div class="keyboard-hint">
  <span><kbd>&uarr;</kbd><kbd>&darr;</kbd> Navigate</span>
  <span><kbd>Enter</kbd> Select</span>
</div>

<script>
const tableData = {table_json};
const chartData = {charts_json};
const ndxSnap = {ndx_json};

let sortCol='score', sortDir=-1, selectedTicker=null, selectedIdx=-1;
let activeFilters=new Set(), filteredData=[...tableData];
let layers={{ichimoku:true,fib:true,ma:true,volume:true}};

document.getElementById('tickerCount').textContent = tableData.length;

// NDX derivatives header — 3 values: level, velocity, acceleration
(function() {{
  const el = document.getElementById('ndxStrip');
  const c = v => v > 0 ? 'var(--green)' : v < 0 ? 'var(--red)' : 'var(--text)';
  const s = v => v > 0 ? '+' : '';
  el.innerHTML = `
    <div class="ndx-chip"><span class="label">NDX</span><span class="val">${{ndxSnap.price.toFixed(0)}}</span></div>
    <div class="ndx-chip"><span class="label">NDX\u2032 velocity</span><span class="val" style="color:${{c(ndxSnap.roc_10)}}">${{s(ndxSnap.roc_10)}}${{ndxSnap.roc_10.toFixed(2)}}%</span></div>
    <div class="ndx-chip"><span class="label">NDX\u2033 accel</span><span class="val" style="color:${{c(ndxSnap.accel_10)}}">${{s(ndxSnap.accel_10)}}${{ndxSnap.accel_10.toFixed(2)}}pp</span></div>
  `;
}})();

function getFilters() {{
  return {{
    search: document.getElementById('searchInput').value.toUpperCase(),
    priceMin: parseFloat(document.getElementById('priceMin').value) || null,
    priceMax: parseFloat(document.getElementById('priceMax').value) || null,
    ivMin: parseFloat(document.getElementById('ivMin').value) || null,
    ivMax: parseFloat(document.getElementById('ivMax').value) || null,
  }};
}}

function applyFilters(data) {{
  const f = getFilters();
  if (f.search) data = data.filter(r => r.ticker.includes(f.search) || (r.sector||'').toUpperCase().includes(f.search));
  if (f.priceMin !== null) data = data.filter(r => r.price >= f.priceMin);
  if (f.priceMax !== null) data = data.filter(r => r.price <= f.priceMax);
  if (f.ivMin !== null) data = data.filter(r => r.iv !== null && r.iv >= f.ivMin);
  if (f.ivMax !== null) data = data.filter(r => r.iv !== null && r.iv <= f.ivMax);
  if (activeFilters.has('cloud')) data = data.filter(r => r.cloud === 'ABOVE');
  if (activeFilters.has('pullback')) data = data.filter(r => r.entryPoints > 0);
  if (activeFilters.has('highiv')) data = data.filter(r => r.iv !== null && r.iv >= 40);
  if (activeFilters.has('noern')) data = data.filter(r => r.earningsDte === null || r.earningsDte === undefined || r.earningsDte > 7);
  data.sort((a,b) => {{ let av=a[sortCol]??-9999, bv=b[sortCol]??-9999; return (av>bv?1:av<bv?-1:0)*sortDir; }});
  if (activeFilters.has('top10')) data = data.slice(0,10);
  return data;
}}

function renderTable() {{
  filteredData = applyFilters([...tableData]);
  document.getElementById('tableBody').innerHTML = filteredData.map((r,i) => {{
    const ernCol = r.earningsDte===null||r.earningsDte===undefined?'var(--text-dim)':r.earningsDte<=7?'var(--red)':r.earningsDte<=14?'var(--amber)':'var(--green)';
    const ernTxt = r.earningsDte===null||r.earningsDte===undefined?'—':(r.earningsDte<=7?'⚠':'')+r.earningsDte+'d';
    const ernTitle = r.earningsDate?'Next earnings: '+r.earningsDate:'No earnings date available';
    return `
    <tr class="${{r.ticker===selectedTicker?'selected':''}}" onclick="selectTicker('${{r.ticker}}',${{i}})" id="row-${{r.ticker}}">
      <td class="ticker-cell">${{r.ticker}}${{r.sector?'<br><span style=\"font-size:8px;color:var(--text-dim);font-weight:400\">'+r.sector+'</span>':''}}</td>
      <td class="num"><div class="score-bar"><span>${{r.score}}</span><div class="bar"><div class="fill" style="width:${{r.score}}%;background:${{r.score>=70?'var(--green)':r.score>=50?'var(--amber)':'var(--red)'}}"></div></div></div></td>
      <td class="num">${{r.price.toFixed(2)}}</td>
      <td class="num" title="Price bar: ${{r.priceAsOf||'unknown'}}" style="color:${{r.dayChange===null?'var(--text-dim)':r.dayChange<0?'var(--red)':'var(--green)'}}">${{r.dayChange===null?'—':(r.dayChange>0?'+':'')+r.dayChange.toFixed(2)+'%'}}</td>
      <td class="num" title="${{r.entrySetup}}${{r.dayMoveAtr===null?'':'; '+r.dayMoveAtr.toFixed(2)+' prior ATR'}}" style="color:${{r.entryPoints>0?'var(--green)':'var(--text-dim)'}}">+${{r.entryPoints}}</td>
      <td class="num" style="color:${{r.iv===null?'var(--text-dim)':r.iv>=50?'var(--green)':r.iv>=30?'var(--amber)':'var(--text)'}}">${{r.iv!==null?r.iv.toFixed(0)+'%':'—'}}</td>
      <td class="num" style="color:${{r.optRoc===null?'var(--text-dim)':r.optRoc>=1.5?'var(--green)':r.optRoc>=0.8?'var(--amber)':'var(--text)'}}" title="${{r.optStrike?'$'+r.optStrike+' put @ $'+r.optBid+' ('+r.optDte+'d, \u0394'+r.optDelta+')':''}}">${{r.optRoc!==null?r.optRoc.toFixed(1)+'%':'—'}}</td>
      <td class="num" style="color:${{r.wkYieldMonth===null||r.wkYieldMonth===undefined?'var(--text-dim)':r.wkYieldMonth>=3?'var(--green)':r.wkYieldMonth>=1.5?'var(--amber)':'var(--text)'}}" title="${{r.wkStrike?'~1wk: $'+r.wkStrike+' put @ $'+r.wkMid+' mid ('+r.wkDte+'d, \u0394'+r.wkDelta+') \u2192 '+(r.wkYieldPct!==null?r.wkYieldPct.toFixed(2)+'% for the week, '+r.wkYieldAnnual.toFixed(0)+'%/yr':''):''}}">${{r.wkYieldMonth!==null&&r.wkYieldMonth!==undefined?r.wkYieldMonth.toFixed(1)+'%':'\u2014'}}</td>
      <td class="num" style="color:${{r.roc10>0?'var(--green)':'var(--red)'}}">${{r.roc10>0?'+':''}}\u200B${{r.roc10.toFixed(1)}}%</td>
      <td class="num" style="color:${{r.accel>0?'var(--green)':'var(--red)'}}">${{r.accel>0?'+':''}}\u200B${{r.accel.toFixed(1)}}</td>
      <td class="num" style="color:${{r.rsi<30?'var(--green)':r.rsi>70?'var(--red)':'var(--text)'}}">${{r.rsi.toFixed(0)}}</td>
      <td><span class="pill ${{r.cloud==='ABOVE'?'pill-green':r.cloud==='IN'?'pill-amber':'pill-red'}}">${{r.cloud}}</span></td>
      <td class="num" style="color:${{ernCol}}" title="${{ernTitle}}">${{ernTxt}}</td>
      <td class="num" style="color:${{r.ndxRel>0?'var(--green)':'var(--red)'}}">${{r.ndxRel>0?'+':''}}\u200B${{r.ndxRel.toFixed(1)}}</td>
    </tr>
  `;}}).join('');
}}

function sortTable(col) {{
  if (sortCol===col) sortDir*=-1; else {{ sortCol=col; sortDir=col==='ticker'||col==='cloud'?1:-1; }}
  document.querySelectorAll('th').forEach(t=>t.classList.remove('sorted'));
  event.target.classList.add('sorted');
  renderTable();
}}

function toggleFilter(name) {{
  activeFilters.has(name)?activeFilters.delete(name):activeFilters.add(name);
  document.getElementById('topBtn').classList.toggle('active',activeFilters.has('top10'));
  document.getElementById('cloudBtn').classList.toggle('active',activeFilters.has('cloud'));
  document.getElementById('pullbackBtn').classList.toggle('active',activeFilters.has('pullback'));
  document.getElementById('hivBtn').classList.toggle('active',activeFilters.has('highiv'));
  document.getElementById('noErnBtn').classList.toggle('active',activeFilters.has('noern'));
  renderTable();
}}

['searchInput','priceMin','priceMax','ivMin','ivMax'].forEach(id=>document.getElementById(id).addEventListener('input',renderTable));

function selectTicker(t,i){{ selectedTicker=t; selectedIdx=i; renderTable(); drawChart(t); }}
function prevTicker(){{ if(!filteredData.length)return; selectedIdx=(selectedIdx-1+filteredData.length)%filteredData.length; selectTicker(filteredData[selectedIdx].ticker,selectedIdx); document.getElementById('row-'+filteredData[selectedIdx].ticker)?.scrollIntoView({{block:'nearest'}}); }}
function nextTicker(){{ if(!filteredData.length)return; selectedIdx=(selectedIdx+1)%filteredData.length; selectTicker(filteredData[selectedIdx].ticker,selectedIdx); document.getElementById('row-'+filteredData[selectedIdx].ticker)?.scrollIntoView({{block:'nearest'}}); }}
function toggleLayer(l){{ layers[l]=!layers[l]; document.querySelector(`[data-layer="${{l}}"]`).classList.toggle('disabled',!layers[l]); if(selectedTicker)drawChart(selectedTicker); }}

function drawChart(ticker) {{
  const d=chartData[ticker]; if(!d) return;
  const info=tableData.find(r=>r.ticker===ticker);
  document.getElementById('chartHeader').style.display='flex';
  document.getElementById('chartStats').style.display='flex';
  document.getElementById('chartLegend').style.display='flex';
  document.getElementById('emptyState').style.display='none';
  const canvas=document.getElementById('mainChart'); canvas.style.display='block';
  document.getElementById('chartTicker').textContent=ticker;
  document.getElementById('chartTicker').style.color=info.score>=70?'var(--green)':info.score>=50?'var(--amber)':'var(--red)';
  document.getElementById('chartPrice').textContent='$'+d.close[d.close.length-1].toFixed(2);

  const ivS=info.iv!==null?info.iv.toFixed(0)+'%':'n/a';
  const ivC=info.iv===null?'var(--text-dim)':info.iv>=50?'var(--green)':info.iv>=30?'var(--amber)':'var(--text)';
  const rocS=info.optRoc!==null?info.optRoc.toFixed(1)+'%':'—';
  const rocC=info.optRoc===null?'var(--text-dim)':info.optRoc>=1.5?'var(--green)':info.optRoc>=0.8?'var(--amber)':'var(--text)';
  const putStr=info.optStrike?'$'+info.optStrike+' put @ $'+info.optBid+' ('+info.optDte+'d, \u0394'+info.optDelta+')':'—';
  const annS=info.optRocAnnual!==null?info.optRocAnnual.toFixed(0)+'%':'—';
  const wkHas=info.wkYieldMonth!==null&&info.wkYieldMonth!==undefined;
  const wkMoS=wkHas?info.wkYieldMonth.toFixed(1)+'%':'—';
  const wkMoC=!wkHas?'var(--text-dim)':info.wkYieldMonth>=3?'var(--green)':info.wkYieldMonth>=1.5?'var(--amber)':'var(--text)';
  const wkPutStr=info.wkStrike?'$'+info.wkStrike+' put @ $'+info.wkMid+' mid ('+info.wkDte+'d, Δ'+info.wkDelta+')':'—';
  const ernC=info.earningsDte===null||info.earningsDte===undefined?'var(--text-dim)':info.earningsDte<=7?'var(--red)':info.earningsDte<=14?'var(--amber)':'var(--green)';
  const ernS=info.earningsDte===null||info.earningsDte===undefined?'—':(info.earningsDte<=7?'\u26a0 ':'')+info.earningsDte+'d';
  const ernTitle=info.earningsDate?'Next earnings: '+info.earningsDate:'no earnings date';
  const ernWarnBlock=(info.earningsDte!==null&&info.earningsDte!==undefined&&info.earningsDte<=7)
    ? `<div style="padding:6px 20px;background:var(--red-dim);border-bottom:1px solid var(--red);color:var(--red);font-size:11px;font-weight:600;">\u26a0  EARNINGS IN ${{info.earningsDte}}d (${{info.earningsDate}}) — binary gap-down risk. Consider waiting until post-print for put selling.</div>`
    : '';
  document.getElementById('chartStats').innerHTML = ernWarnBlock + `
    <div style="display:flex;gap:12px;padding:7px 20px;flex-wrap:wrap;">
    <div class="stat-item"><span class="stat-label">Price bar</span><span class="stat-value">${{info.priceAsOf||'unknown'}}</span></div>
    <div class="stat-item"><span class="stat-label">Entry timing</span><span class="stat-value" title="90% of setup score + entry points; heuristic, not backtested">${{info.entrySetup}} (+${{info.entryPoints}}/10)</span></div>
    <div class="stat-item"><span class="stat-label">Score</span><span class="stat-value" style="color:${{info.score>=70?'var(--green)':info.score>=50?'var(--amber)':'var(--red)'}}">${{info.score}}</span></div>
    <div class="stat-item"><span class="stat-label">IV</span><span class="stat-value" style="color:${{ivC}}">${{ivS}}</span></div>
    <div class="stat-item"><span class="stat-label">~\u039417 Put</span><span class="stat-value" style="font-size:11px;color:var(--cyan)">${{putStr}}</span></div>
    <div class="stat-item"><span class="stat-label">ROC (cash)</span><span class="stat-value" style="color:${{rocC}}">${{rocS}}</span></div>
    <div class="stat-item"><span class="stat-label">Ann. ROC</span><span class="stat-value" style="color:${{rocC}}">${{annS}}</span></div>
    <div class="stat-item"><span class="stat-label">~1wk \u039420 Put</span><span class="stat-value" style="font-size:11px;color:var(--cyan)">${{wkPutStr}}</span></div>
    <div class="stat-item"><span class="stat-label">1wk Yield/mo</span><span class="stat-value" style="color:${{wkMoC}}" title="midpoint premium \u00f7 strike, annualized \u00f7 12">${{wkMoS}}</span></div>
    <div class="stat-item"><span class="stat-label">f\u2032</span><span class="stat-value" style="color:${{info.roc10>0?'var(--green)':'var(--red)'}}">${{info.roc10>0?'+':''}}${{info.roc10.toFixed(1)}}%</span></div>
    <div class="stat-item"><span class="stat-label">f\u2033</span><span class="stat-value" style="color:${{info.accel>0?'var(--green)':'var(--red)'}}">${{info.accel>0?'+':''}}${{info.accel.toFixed(2)}}pp</span></div>
    <div class="stat-item"><span class="stat-label">RSI</span><span class="stat-value" style="color:${{info.rsi<30?'var(--green)':info.rsi>70?'var(--red)':'var(--text)'}}">${{info.rsi.toFixed(0)}}</span></div>
    <div class="stat-item"><span class="stat-label">Cloud</span><span class="stat-value"><span class="pill ${{info.cloud==='ABOVE'?'pill-green':info.cloud==='IN'?'pill-amber':'pill-red'}}">${{info.cloud}}</span></span></div>
    <div class="stat-item"><span class="stat-label">Earnings</span><span class="stat-value" style="color:${{ernC}}" title="${{ernTitle}}">${{ernS}}</span></div>
    </div>
  `;

  const rect=canvas.parentElement.getBoundingClientRect();
  const dpr=window.devicePixelRatio||1;
  canvas.width=rect.width*dpr; canvas.height=rect.height*dpr;
  canvas.style.width=rect.width+'px'; canvas.style.height=rect.height+'px';
  const ctx=canvas.getContext('2d'); ctx.scale(dpr,dpr);
  const W=rect.width, H=rect.height;
  ctx.clearRect(0,0,W,H);
  const ml=60,mr=20,mt=20,mb=30,cw=W-ml-mr,ch=H-mt-mb,n=d.close.length;
  let ap=[...d.high,...d.low];
  if(layers.fib) Object.values(d.fib_levels).forEach(v=>ap.push(v));
  if(layers.ichimoku){{ d.senkou_a.forEach(v=>{{if(v!==null)ap.push(v);}}); d.senkou_b.forEach(v=>{{if(v!==null)ap.push(v);}}); }}
  ap=ap.filter(v=>v!==null&&!isNaN(v));
  let pMin=Math.min(...ap)*0.98, pMax=Math.max(...ap)*1.02;
  const xS=i=>ml+(i/(n-1))*cw, yS=v=>mt+ch-((v-pMin)/(pMax-pMin))*ch;

  ctx.strokeStyle='#1a1a26'; ctx.lineWidth=1;
  for(let i=0;i<=5;i++){{ const y=mt+(ch/5)*i; ctx.beginPath();ctx.moveTo(ml,y);ctx.lineTo(W-mr,y);ctx.stroke(); ctx.fillStyle='#4a4a5e';ctx.font='10px JetBrains Mono';ctx.textAlign='right';ctx.fillText('$'+(pMax-(pMax-pMin)*(i/5)).toFixed(2),ml-8,y+3); }}
  ctx.fillStyle='#4a4a5e';ctx.textAlign='center';
  const ds=Math.floor(n/6); for(let i=0;i<n;i+=ds)ctx.fillText(d.dates[i].slice(5),xS(i),H-8);

  if(layers.volume){{ const mx=Math.max(...d.volume),vh=ch*0.15; for(let i=0;i<n;i++){{ const x=xS(i),bw=Math.max(1,cw/n*0.6),bh=(d.volume[i]/mx)*vh; ctx.fillStyle=d.close[i]>=d.open[i]?'rgba(0,230,118,0.15)':'rgba(255,82,82,0.15)'; ctx.fillRect(x-bw/2,mt+ch-bh,bw,bh); }} }}

  if(layers.ichimoku){{
    for(let i=1;i<n;i++){{ const sa=d.senkou_a[i],sb=d.senkou_b[i],sap=d.senkou_a[i-1],sbp=d.senkou_b[i-1]; if(sa===null||sb===null||sap===null||sbp===null)continue; ctx.fillStyle=sa>=sb?'rgba(0,230,118,0.06)':'rgba(255,82,82,0.06)'; ctx.beginPath();ctx.moveTo(xS(i-1),yS(sap));ctx.lineTo(xS(i),yS(sa));ctx.lineTo(xS(i),yS(sb));ctx.lineTo(xS(i-1),yS(sbp));ctx.closePath();ctx.fill(); }}
    const dL=(arr,clr)=>{{ ctx.strokeStyle=clr;ctx.lineWidth=1;ctx.beginPath();let s=false;for(let i=0;i<n;i++){{if(arr[i]===null){{s=false;continue;}}if(!s){{ctx.moveTo(xS(i),yS(arr[i]));s=true;}}else ctx.lineTo(xS(i),yS(arr[i]));}}ctx.stroke(); }};
    dL(d.senkou_a,'rgba(0,230,118,0.35)');dL(d.senkou_b,'rgba(255,82,82,0.35)');
    ctx.lineWidth=1.2;dL(d.tenkan,'rgba(24,255,255,0.6)');dL(d.kijun,'rgba(179,136,255,0.6)');
  }}

  if(layers.fib){{
    const fc={{'0.236':'#ffab4066','0.382':'#ffab4088','0.5':'#ffab40aa','0.618':'#ffab40cc','0.786':'#ffab4088'}};
    Object.entries(d.fib_levels).forEach(([l,v])=>{{ if(l.includes('High')||l.includes('Low'))return; const y=yS(v);if(y<mt||y>mt+ch)return; ctx.strokeStyle=fc[l]||'#ffab4066';ctx.lineWidth=1;ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(ml,y);ctx.lineTo(W-mr,y);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#ffab40';ctx.font='9px JetBrains Mono';ctx.textAlign='right';ctx.fillText(l+' $'+v.toFixed(2),W-mr,y-3); }});
  }}

  if(layers.ma){{
    [[d.ma20,'rgba(68,138,255,0.6)'],[d.ma50,'rgba(179,136,255,0.6)']].forEach(([arr,clr])=>{{ ctx.strokeStyle=clr;ctx.lineWidth=1.5;ctx.setLineDash([]);ctx.beginPath();let s=false;for(let i=0;i<n;i++){{if(arr[i]===null){{s=false;continue;}}if(!s){{ctx.moveTo(xS(i),yS(arr[i]));s=true;}}else ctx.lineTo(xS(i),yS(arr[i]));}}ctx.stroke(); }});
  }}

  const cW=Math.max(1,Math.min(6,cw/n*0.7));
  for(let i=0;i<n;i++){{ const x=xS(i),o=d.open[i],h=d.high[i],l=d.low[i],c=d.close[i],bull=c>=o; ctx.strokeStyle=bull?'#00e676':'#ff5252';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,yS(h));ctx.lineTo(x,yS(l));ctx.stroke(); const tp=yS(Math.max(o,c)),bt=yS(Math.min(o,c)),bH=Math.max(1,bt-tp); if(bull){{ctx.fillStyle='#0a0a0f';ctx.fillRect(x-cW/2,tp,cW,bH);ctx.strokeRect(x-cW/2,tp,cW,bH);}}else{{ctx.fillStyle='#ff5252';ctx.fillRect(x-cW/2,tp,cW,bH);}} }}

  const lp=d.close[n-1]; ctx.strokeStyle='rgba(255,255,255,0.3)';ctx.lineWidth=1;ctx.setLineDash([2,3]);ctx.beginPath();ctx.moveTo(ml,yS(lp));ctx.lineTo(W-mr,yS(lp));ctx.stroke();ctx.setLineDash([]);
}}

document.addEventListener('keydown',e=>{{ if(e.target.tagName==='INPUT')return; if(e.key==='ArrowDown'||e.key==='ArrowRight'){{e.preventDefault();nextTicker();}} if(e.key==='ArrowUp'||e.key==='ArrowLeft'){{e.preventDefault();prevTicker();}} if(e.key==='Enter'&&filteredData.length>0&&selectedIdx<0)selectTicker(filteredData[0].ticker,0); }});
window.addEventListener('resize',()=>{{if(selectedTicker)drawChart(selectedTicker);}});

renderTable();
if(filteredData.length>0)selectTicker(filteredData[0].ticker,0);
</script>
</body>
</html>"""
    return html


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Put Selling Scanner v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
WATCHLIST FORMATS:
  .txt    one ticker per line (# for comments)
  .csv    column named 'ticker' or 'symbol' (+ optional sector, notes)
  .yaml   flat list or dict with 'tickers' key

EXAMPLES:
  %(prog)s                                 # default watchlist
  %(prog)s -w my_puts.csv                  # custom CSV
  %(prog)s -w universe.yaml --skip-iv      # YAML, skip IV (faster)
  %(prog)s --min-price 10 --max-price 200  # price filter
        """,
    )
    parser.add_argument("--watchlist", "-w", help="Watchlist file (.txt, .csv, .yaml)")
    parser.add_argument("--period", "-p", default="9mo", help="Data period (default: 9mo)")
    parser.add_argument("--output", "-o", default="put_scanner_dashboard.html")
    parser.add_argument("--skip-iv", action="store_true", help="Skip IV fetch (faster)")
    parser.add_argument("--skip-earnings", action="store_true", help="Skip earnings-date fetch (faster)")
    parser.add_argument("--min-price", type=float, default=None)
    parser.add_argument("--max-price", type=float, default=None)
    parser.add_argument("--cache", action="store_true",
                        help="Use cached data from data_pull.py instead of live yfinance")
    parser.add_argument("--cache-dir", default=None,
                        help="Specific cache directory (default: latest)")
    args = parser.parse_args()

    if args.watchlist:
        items = load_watchlist(args.watchlist)
        print(f"Loaded {len(items)} tickers from {args.watchlist}")
    else:
        items = [{"symbol": t} for t in DEFAULT_WATCHLIST]

    cache_d = None
    if args.cache or args.cache_dir:
        cache_d = args.cache_dir or latest_cache_dir()
        if cache_d is None:
            print("ERROR: No cache found. Run data_pull.py first.")
            sys.exit(1)
        from cache_utils import load_meta
        meta = load_meta(cache_d)
        if meta:
            print(f"Using cache: {cache_d} (pulled {meta['pulled_at'][:16]}, {meta['n_tickers']} tickers)")

    results, chart_data, ndx_snap = fetch_and_analyze(
        items, args.period, skip_iv=args.skip_iv,
        skip_earnings=args.skip_earnings,
        min_price=args.min_price, max_price=args.max_price,
        cache_dir=cache_d,
    )

    if not results:
        print("No results. Check your internet connection or watchlist.")
        sys.exit(1)

    html = generate_html(results, chart_data, ndx_snap)
    with open(args.output, "w") as f:
        f.write(html)

    print(f"\n{'='*70}")
    print(f"  Dashboard: {args.output}")
    print(f"{'='*70}")
    a = ndx_snap["accel_10"]
    regime = "ACCELERATING — favorable for selling puts" if a > 0.5 else \
             "DECELERATING — be selective, tighten strikes" if a < -0.5 else \
             "NEUTRAL — normal selectivity"
    print(f"\n  NDX   {ndx_snap['price']:.0f}")
    print(f"  NDX\u2032  {ndx_snap['roc_10']:+.2f}%  (velocity)")
    print(f"  NDX\u2033  {ndx_snap['accel_10']:+.2f}pp (acceleration)")
    print(f"  Regime: {regime}\n")

    print(f"  TOP 10:")
    print(f"  {'#':<3} {'Ticker':<7} {'Score':<6} {'Price':<9} {'IV%':<6} {'ROC%':<7} {'f\u2032':<7} {'f\u2033':<7} {'Cloud':<7} {'ERN':<7}")
    print(f"  {'-'*80}")
    for i, r in enumerate(results[:10]):
        iv_s = f"{r['iv']:.0f}%" if r["iv"] else "—"
        roc_s = f"{r['opt_roc']:.1f}%" if r.get("opt_roc") else "—"
        ern_s = f"{r.get('earnings_dte')}d⚠" if r.get('earnings_dte') is not None and r['earnings_dte'] <= 7 else (f"{r['earnings_dte']}d" if r.get('earnings_dte') is not None else "—")
        print(f"  {i+1:<3} {r['ticker']:<7} {r['score']:<6} ${r['price']:<8.2f} {iv_s:<6} {roc_s:<7} "
              f"{r['ROC_10']:<+6.1f}% {r.get('accel',0):<+6.1f} {r['cloud_status']:<7} {ern_s:<7}")

    # Earnings warning: highlight any top-ranked name with imminent earnings
    imminent = [r for r in results[:20] if r.get("earnings_dte") is not None and r["earnings_dte"] <= 7]
    if imminent:
        print(f"\n  \u26a0  EARNINGS WARNING: {len(imminent)} top-20 ticker(s) with earnings in \u22647 days:")
        for r in imminent:
            print(f"     {r['ticker']:<6}  earnings in {r['earnings_dte']:>2}d ({r['earnings_date']}) — binary gap risk for put sellers")


if __name__ == "__main__":
    main()
