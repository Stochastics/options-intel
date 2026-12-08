#!/usr/bin/env python3
"""
LONG CALL / LEAPS SCANNER v1
----------------------------
Finds stocks in strong uptrends that just had a significant pullback —
the classic "buy the dip in an uptrend" setup for 3–12 month calls.

Rules-based + embedded backtest. No options data required (uses spot
prices only). Backtest simulates the underlying move after each historical
signal, so you can see whether the rules actually have edge before
risking capital.

WHAT "GOOD" LOOKS LIKE:
  - Strong uptrend: price above rising 50MA and 200MA, 50>200 ("golden")
  - Recent pullback: drawdown from 20d high, RSI reset to 35-55 range
  - Structure intact: still above 200MA, ideally still above 50MA
  - Low-ish IV preferred (calls are cheaper when IV is low)
  - Historical signals on same ticker have positive win rate

INSTALL:
    pip install yfinance pandas numpy pyyaml

USAGE:
    python3 long_call_scanner.py -w watchlist.yaml
    python3 long_call_scanner.py -w watchlist.yaml --backtest-years 3
    python3 long_call_scanner.py -w watchlist.yaml --skip-backtest    # fast
    python3 long_call_scanner.py -w watchlist.yaml --signals-only     # only show tickers firing a signal today
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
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
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "AMD", "AVGO",
    "PLTR", "CRWD", "NOW", "PANW", "SNOW", "DDOG", "NET", "SHOP",
    "COIN", "MSTR", "HOOD", "SOFI",
    "NFLX", "UBER", "SBUX", "DIS", "CMG", "CAVA",
    "SPY", "QQQ", "IWM",
]


# ═══════════════════════════════════════════════════════════════════════════
#  WATCHLIST LOADERS (same as put scanner, reused)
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
#  INDICATORS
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
    high, low = df["High"], df["Low"]
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    return tenkan, kijun, senkou_a, senkou_b


def compute_atr(df, period=14):
    """Average True Range — volatility metric used for stop sizing."""
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def compute_macd(series, fast=12, slow=26, sig=9):
    ef = series.ewm(span=fast, adjust=False).mean()
    es = series.ewm(span=slow, adjust=False).mean()
    macd = ef - es
    signal = macd.ewm(span=sig, adjust=False).mean()
    return macd, signal, macd - signal  # line, signal, hist


def compute_roc(series, period):
    return ((series - series.shift(period)) / series.shift(period)) * 100


def compute_fib_levels(df, lookback=120):
    recent = df.tail(lookback)
    sh, sl = recent["High"].max(), recent["Low"].min()
    d = sh - sl
    return {
        "0.0 (High)": sh, "0.236": sh - 0.236 * d, "0.382": sh - 0.382 * d,
        "0.5": sh - 0.5 * d, "0.618": sh - 0.618 * d, "0.786": sh - 0.786 * d,
        "1.0 (Low)": sl,
    }


def max_drawdown(close):
    """Max drawdown over the series — trend quality metric. Smaller = smoother trend."""
    roll_max = close.cummax()
    dd = (close - roll_max) / roll_max
    return float(dd.min()) * 100  # percentage


def slope_pct(series, window=20):
    """% slope of a series over `window` days (e.g. is 200MA rising?)."""
    if len(series.dropna()) < window + 1:
        return 0.0
    try:
        recent = series.dropna().iloc[-window:]
        if len(recent) < 2:
            return 0.0
        first, last = float(recent.iloc[0]), float(recent.iloc[-1])
        if first <= 0:
            return 0.0
        return (last - first) / first * 100
    except Exception:
        return 0.0


# ═══════════════════════════════════════════════════════════════════════════
#  IV (optional — used only to flag expensive LEAPS, not to trade)
# ═══════════════════════════════════════════════════════════════════════════

def fetch_iv(ticker_str, cache_dir=None):
    """Grab a ~90-day ATM call IV. Skip the near-dated garbage."""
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
        target_exp, best_diff = None, 9999
        for exp_str in expirations:
            d = datetime.strptime(exp_str, "%Y-%m-%d").date()
            days = (d - today).days
            if days < 30:
                continue
            if abs(days - 90) < best_diff:
                best_diff = abs(days - 90)
                target_exp = exp_str
        if target_exp is None:
            target_exp = expirations[-1]

        if cache_dir:
            chain_data = opts["chains"].get(target_exp)
            if not chain_data:
                return None
            calls = chain_data["calls"]
        else:
            chain = t.option_chain(target_exp)
            calls = chain.calls

        if calls.empty:
            return None
        calls = calls.copy()
        calls["dist"] = abs(calls["strike"] - spot)
        atm = calls.loc[calls["dist"].idxmin()]
        iv = float(atm["impliedVolatility"]) * 100
        if iv < 5 or iv > 500:
            return None
        return round(iv, 1)
    except Exception:
        return None


def iv_rank(ticker_str, current_iv, lookback_days=252, cache_dir=None):
    """
    Approximate IV rank using historical realized vol as a proxy.
    True IV rank needs historical IV data (not free on yfinance).
    We use the percentile of current IV vs trailing realized vol.
    Returns 0-100. Higher = IV is elevated vs recent history.
    """
    if current_iv is None:
        return None
    try:
        if cache_dir:
            df = load_price(cache_dir, ticker_str)
            if df is None:
                return None
        else:
            df = yf.download(ticker_str, period="1y", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        if len(df) < 60:
            return None
        ret = np.log(df["Close"] / df["Close"].shift(1))
        rv = ret.rolling(20).std() * np.sqrt(252) * 100
        rv = rv.dropna()
        if len(rv) < 30:
            return None
        rank = (rv < current_iv).sum() / len(rv) * 100
        return round(float(rank), 1)
    except Exception:
        return None


def fetch_earnings_dte(ticker_str, cache_dir=None):
    """
    Fetch days-to-next-earnings via yfinance.Ticker.calendar.
    Returns (dte_int, date_str) or (None, None) if not available.

    Why this matters for LEAPS:
      - Buying a call <30 days before earnings means paying elevated IV
      - Post-earnings IV crush loses 15-30% of extrinsic overnight
      - Binary gap risk: miss = -10-20% instant, beat = most of the move
        already in the price
      - The "good technical setup + upcoming earnings" trap is the #1 way
        rule-based trend-followers lose money on LEAPS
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


# ═══════════════════════════════════════════════════════════════════════════
#  SIGNAL: TREND + PULLBACK
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_signal(df, i=-1):
    """
    Evaluate whether bar `i` fires a LONG CALL entry signal.
    Returns dict with booleans and raw metrics used by scoring and backtest.
    Uses ONLY data up to bar `i` (no lookahead).
    """
    if i < 0:
        i = len(df) + i
    if i < 220:  # need 200MA + buffer
        return None

    sub = df.iloc[:i + 1]
    close = sub["Close"]
    price = float(close.iloc[-1])

    ma20 = close.rolling(20).mean().iloc[-1]
    ma50 = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1]
    if any(pd.isna(x) for x in (ma20, ma50, ma200)):
        return None

    ma50_series = close.rolling(50).mean()
    ma200_series = close.rolling(200).mean()
    slope_50 = slope_pct(ma50_series, 20)
    slope_200 = slope_pct(ma200_series, 60)

    # Trend: price > 200MA, 50MA > 200MA, 200MA rising
    trend_up = (price > float(ma200)) and (float(ma50) > float(ma200)) and (slope_200 > 0)

    # RSI
    rsi_series = compute_rsi(close)
    rsi = float(rsi_series.iloc[-1]) if not pd.isna(rsi_series.iloc[-1]) else 50.0
    rsi_10d_ago = float(rsi_series.iloc[-11]) if len(rsi_series) > 11 and not pd.isna(rsi_series.iloc[-11]) else rsi

    # Pullback: drawdown from 20d high
    high_20 = sub["High"].iloc[-20:].max()
    dd_from_20h = (price - float(high_20)) / float(high_20) * 100  # negative number

    # Pullback from 52w high
    high_252 = sub["High"].iloc[-252:].max() if len(sub) >= 252 else sub["High"].max()
    dd_from_52wh = (price - float(high_252)) / float(high_252) * 100

    # Pullback conditions — must reflect an actual pullback, not noise near highs.
    # A valid entry requires MEANINGFUL PRICE DEPTH (not just a -1% wiggle) and
    # RSI that isn't still running hot. Shallow dips with RSI 60+ are sideways
    # drift near the top, not pullbacks — those get rejected.
    pull_depth_meaningful = -15 <= dd_from_20h <= -4   # need at least 4% off 20d high
    rsi_not_overheated = rsi <= 65                     # RSI must not be running hot still
    depth_entry = pull_depth_meaningful and rsi_not_overheated
    rsi_reset = 30 <= rsi <= 55 and rsi_10d_ago > 60   # clear momentum reset from OB
    rsi_oversold = 25 <= rsi <= 42                     # oversold in an uptrend = setup
    pullback_present = depth_entry or rsi_reset or rsi_oversold

    # Structure intact: still above 200MA, ideally above 50MA
    above_200 = price > float(ma200)
    above_50 = price > float(ma50)
    structure_intact = above_200  # hard requirement — below 200MA = not our setup

    # Support proximity: how close to 50MA (natural LEAPS entry zone)
    dist_50ma_pct = (price - float(ma50)) / float(ma50) * 100
    near_50ma = -4 <= dist_50ma_pct <= 6  # within +/- noise of 50MA
    dist_200ma_pct = (price - float(ma200)) / float(ma200) * 100

    # Ichimoku — useful confirmation
    tenkan, kijun, senk_a, senk_b = compute_ichimoku(sub)
    sa = float(senk_a.iloc[-1]) if not pd.isna(senk_a.iloc[-1]) else price
    sb = float(senk_b.iloc[-1]) if not pd.isna(senk_b.iloc[-1]) else price
    above_cloud = price > max(sa, sb)
    in_cloud = min(sa, sb) <= price <= max(sa, sb)

    # Momentum context (1st and 2nd derivatives)
    roc_21 = float(compute_roc(close, 21).iloc[-1]) if not pd.isna(compute_roc(close, 21).iloc[-1]) else 0.0
    roc_63 = float(compute_roc(close, 63).iloc[-1]) if len(close) > 63 and not pd.isna(compute_roc(close, 63).iloc[-1]) else 0.0

    # 1-year return (trend quality)
    ret_1y = float(compute_roc(close, 252).iloc[-1]) if len(close) > 252 and not pd.isna(compute_roc(close, 252).iloc[-1]) else None

    # MACD — momentum inflection check (want hist turning back up after pullback)
    _, _, hist = compute_macd(close)
    macd_hist = float(hist.iloc[-1]) if not pd.isna(hist.iloc[-1]) else 0.0
    macd_hist_prev = float(hist.iloc[-2]) if len(hist) > 2 and not pd.isna(hist.iloc[-2]) else 0.0
    macd_turning_up = macd_hist > macd_hist_prev  # histogram rising

    # ATR for stop sizing / volatility context
    atr = float(compute_atr(sub).iloc[-1]) if not pd.isna(compute_atr(sub).iloc[-1]) else price * 0.02
    atr_pct = atr / price * 100

    # Max drawdown over past year (trend quality)
    mdd_1y = max_drawdown(close.iloc[-252:]) if len(close) >= 252 else max_drawdown(close)

    # The binary "fire today?" flag — all three must hold
    signal_fires = trend_up and pullback_present and structure_intact

    return {
        "price": price,
        "ma20": float(ma20), "ma50": float(ma50), "ma200": float(ma200),
        "slope_50": slope_50, "slope_200": slope_200,
        "rsi": rsi, "rsi_10d_ago": rsi_10d_ago,
        "dd_from_20h": dd_from_20h,
        "dd_from_52wh": dd_from_52wh,
        "dist_50ma_pct": dist_50ma_pct,
        "dist_200ma_pct": dist_200ma_pct,
        "above_cloud": above_cloud, "in_cloud": in_cloud,
        "cloud_status": "ABOVE" if above_cloud else ("IN" if in_cloud else "BELOW"),
        "above_50ma": above_50, "above_200ma": above_200,
        "roc_21": roc_21, "roc_63": roc_63, "ret_1y": ret_1y,
        "macd_hist": macd_hist, "macd_turning_up": macd_turning_up,
        "atr": atr, "atr_pct": atr_pct,
        "mdd_1y": mdd_1y,
        "trend_up": trend_up,
        "pullback_present": pullback_present,
        "pull_depth_ok": pull_depth_meaningful,
        "rsi_reset": rsi_reset,
        "rsi_oversold": rsi_oversold,
        "near_50ma": near_50ma,
        "structure_intact": structure_intact,
        "signal_fires": signal_fires,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  SCORING — 0-100, higher = better LEAPS setup
# ═══════════════════════════════════════════════════════════════════════════

def long_call_score(s, iv=None, iv_rnk=None, bt_stats=None, earnings_dte=None):
    """
    Weights (rough max swing, tuned for interpretability):
      Trend strength:     +30
      Pullback quality:   +25
      Momentum inflection:+15
      Trend quality(mdd): +10
      IV (cheaper = good):+10
      Backtest win rate:  +10
      Earnings proximity: -15 if <=14d, -5 if <=30d (LEAPS hate IV crush)
    """
    score = 30  # baseline — we're starting below neutral because no-signal is default

    # ── TREND STRENGTH (0-30) ──
    if s["trend_up"]:
        score += 15
        if s["slope_200"] > 5: score += 5        # strongly rising 200MA
        if s["slope_50"] > 10: score += 5        # strong 50MA slope
        if s["above_cloud"]: score += 5
    else:
        score -= 15  # hard penalty — not our setup

    # ── PULLBACK QUALITY (0-25) ──
    if s["pullback_present"]:
        score += 10
        # sweet spot: 4–8% off 20d high
        if -8 <= s["dd_from_20h"] <= -4: score += 8
        elif -12 <= s["dd_from_20h"] < -8: score += 4  # deeper but still in range
        # RSI in the landing zone
        if 35 <= s["rsi"] <= 50: score += 5
        elif 30 <= s["rsi"] < 35: score += 3  # deeper reset
        # near 50MA (classic LEAPS entry)
        if s["near_50ma"]: score += 2
    else:
        score -= 5

    # ── MOMENTUM INFLECTION (0-15) ──
    if s["macd_turning_up"]: score += 5  # histogram rising = momentum returning
    if s["roc_21"] > 0 and s["roc_63"] > 5: score += 5  # still trending on longer TF
    if s["ret_1y"] and s["ret_1y"] > 10: score += 5

    # ── TREND QUALITY (0-10) — prefer smooth trends over whippy ones ──
    if s["mdd_1y"] > -15: score += 10      # shallow max DD = smooth uptrend
    elif s["mdd_1y"] > -25: score += 5
    elif s["mdd_1y"] < -40: score -= 5     # whippy = bad for LEAPS timing

    # ── IV (cheaper LEAPS = better) ──
    if iv is not None:
        if iv < 25: score += 7          # cheap calls, love it
        elif iv < 40: score += 3
        elif iv > 70: score -= 5        # expensive premium, fight the IV crush
    if iv_rnk is not None:
        if iv_rnk < 25: score += 3      # IV is in the bottom quartile vs history
        elif iv_rnk > 80: score -= 3    # IV elevated — wait for it to come in

    # ── BACKTEST EDGE (0-10) ──
    if bt_stats and bt_stats.get("n_signals", 0) >= 3:
        wr = bt_stats.get("win_rate_90d", 0)
        ar = bt_stats.get("avg_ret_90d", 0)
        if wr >= 70 and ar >= 5: score += 10
        elif wr >= 60: score += 6
        elif wr >= 50: score += 3
        elif wr < 40: score -= 5

    # ── EARNINGS PROXIMITY (penalty only) ──
    # LEAPS + imminent earnings = bad combo. IV is elevated into the print,
    # crushes post-print regardless of direction, and gap risk is binary.
    if earnings_dte is not None:
        if earnings_dte <= 14: score -= 15   # big penalty — the GLW case
        elif earnings_dte <= 30: score -= 5

    return max(0, min(100, score))


# ═══════════════════════════════════════════════════════════════════════════
#  BACKTEST — does the signal actually have edge on this ticker?
# ═══════════════════════════════════════════════════════════════════════════

def backtest_ticker(df, hold_days_list=(45, 90, 180), min_gap=20):
    """
    Walk through history, fire signals, simulate holding the underlying
    for N days, record % return.

    Why underlying and not options?
      - No historical options data on yfinance.
      - Underlying return IS the P&L driver for a call.
      - You can mentally apply leverage: a 15% move in a 90-DTE ATM
        call is roughly a 2-3x move in call value (delta ~0.5 + gamma).
      - If the signal has no edge on the underlying, it won't have
        edge on the call either. This is the necessary-but-not-sufficient
        test.

    Returns per-horizon stats + list of signal events for the chart.
    """
    if len(df) < 250 + max(hold_days_list):
        return None

    close = df["Close"].values
    dates = df.index
    events = []     # list of dicts for chart markers
    last_signal_i = -min_gap - 1

    # pre-compute everything we can vectorize
    ma50 = df["Close"].rolling(50).mean().values
    ma200 = df["Close"].rolling(200).mean().values
    rsi_arr = compute_rsi(df["Close"]).values
    high20 = df["High"].rolling(20).max().values

    # slope of 200MA (using 60-day window)
    ma200_60 = df["Close"].rolling(200).mean().shift(60).values  # ma200 60 days ago

    # iterate — skip early bars where indicators aren't set, stop before we'd look past end
    start = 220
    end = len(df) - max(hold_days_list) - 1
    for i in range(start, end):
        if i - last_signal_i < min_gap:
            continue

        price = close[i]
        if np.isnan(ma50[i]) or np.isnan(ma200[i]) or np.isnan(rsi_arr[i]):
            continue

        # Trend check
        slope_200_val = (ma200[i] - ma200_60[i]) / ma200_60[i] * 100 if not np.isnan(ma200_60[i]) and ma200_60[i] > 0 else 0
        trend_up = price > ma200[i] and ma50[i] > ma200[i] and slope_200_val > 0
        if not trend_up:
            continue

        # Pullback check — must be real depth with RSI not overheated,
        # or a clear RSI reset from overbought, or oversold.
        # Shallow dips near the highs are rejected (they're drift, not pullback).
        dd20 = (price - high20[i]) / high20[i] * 100
        rsi_now = rsi_arr[i]
        rsi_10d_ago = rsi_arr[i - 10] if i >= 10 and not np.isnan(rsi_arr[i - 10]) else rsi_now
        pull_depth = -15 <= dd20 <= -4
        rsi_ok = rsi_now <= 65
        depth_entry = pull_depth and rsi_ok
        rsi_reset_cond = 30 <= rsi_now <= 55 and rsi_10d_ago > 60
        rsi_os = 25 <= rsi_now <= 42
        if not (depth_entry or rsi_reset_cond or rsi_os):
            continue

        # Fire signal
        entry_price = price
        returns = {}
        for h in hold_days_list:
            exit_price = close[i + h]
            returns[h] = (exit_price - entry_price) / entry_price * 100

        events.append({
            "date": dates[i].strftime("%Y-%m-%d"),
            "idx": int(i),
            "entry_price": float(entry_price),
            "rsi": float(rsi_now),
            "dd20": float(dd20),
            "returns": {str(h): float(returns[h]) for h in hold_days_list},
        })
        last_signal_i = i

    # Aggregate stats per horizon
    stats = {"n_signals": len(events)}
    if events:
        for h in hold_days_list:
            rets = [e["returns"][str(h)] for e in events]
            stats[f"win_rate_{h}d"] = round(sum(1 for r in rets if r > 0) / len(rets) * 100, 1)
            stats[f"avg_ret_{h}d"] = round(float(np.mean(rets)), 2)
            stats[f"median_ret_{h}d"] = round(float(np.median(rets)), 2)
            stats[f"best_{h}d"] = round(max(rets), 2)
            stats[f"worst_{h}d"] = round(min(rets), 2)
            # profit factor: sum of wins / abs(sum of losses)
            wins = sum(r for r in rets if r > 0)
            losses = abs(sum(r for r in rets if r < 0))
            stats[f"pf_{h}d"] = round(wins / losses, 2) if losses > 0 else float("inf") if wins > 0 else 0
    return {"stats": stats, "events": events}


# ═══════════════════════════════════════════════════════════════════════════
#  SUGGESTED TRADE — simple heuristic strikes (no options chain needed)
# ═══════════════════════════════════════════════════════════════════════════

def suggest_trade(price, atr_pct, iv=None):
    """
    Suggest conservative (~ITM) and aggressive (~OTM) strikes for 90-120 DTE.
    Uses ATR to size the strike sensibly when IV isn't available.
    These are STRIKE SUGGESTIONS — you still pick expiry/delta on your broker.
    """
    # Conservative: ~5% ITM (deeper delta, less leverage, less theta risk)
    conservative_strike = round(price * 0.95, 2 if price > 20 else 1)
    # Aggressive: ~5-10% OTM (more leverage, more theta risk)
    aggressive_strike = round(price * 1.05, 2 if price > 20 else 1)
    return {
        "conservative_strike": conservative_strike,
        "aggressive_strike": aggressive_strike,
        "suggested_dte": 120,  # ~4 months — sweet spot for swing LEAPS
        "note": "Pick expiry 90-180 DTE. Conservative = ITM (safer), Aggressive = OTM (more leverage).",
    }


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def fetch_and_analyze(items, period="2y", skip_iv=False, skip_backtest=False,
                      skip_earnings=False,
                      min_price=None, max_price=None, signals_only=False,
                      backtest_years=3, cache_dir=None):
    source = "cache" if cache_dir else "yfinance"
    print(f"Fetching data for {len(items)} tickers (source: {source}, period={period}, backtest={'off' if skip_backtest else f'{backtest_years}y'})...")

    # Market context — use NDX for tech-heavy watchlist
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
    ndx_roc_10 = float(compute_roc(ndx_close, 10).iloc[-1])
    ndx_roc_21 = float(compute_roc(ndx_close, 21).iloc[-1])
    ndx_accel_10 = float((compute_roc(ndx_close, 10) - compute_roc(ndx_close, 10).shift(5)).iloc[-1])
    ndx_snapshot = {
        "price": float(ndx_close.iloc[-1]),
        "roc_10": ndx_roc_10,
        "roc_21": ndx_roc_21,
        "accel_10": ndx_accel_10,
    }
    print(f"  NDX {ndx_snapshot['price']:.0f}  "
          f"Momentum(10d):{ndx_roc_10:+.2f}%  "
          f"Accel:{ndx_accel_10:+.2f}pp")

    # Ticker to market relative strength: 60-day ROC diff
    ndx_roc_60 = compute_roc(ndx_close, 60)

    # Longer period for backtest (we want multiple years of signals)
    bt_period = f"{backtest_years}y" if not skip_backtest else period

    results = []
    chart_data = {}

    for idx, item in enumerate(items):
        ticker = item["symbol"]
        sector = item.get("sector", "")
        notes = item.get("notes", "")
        try:
            print(f"  [{idx+1}/{len(items)}] {ticker}...", end=" ", flush=True)
            if cache_dir:
                df = load_price(cache_dir, ticker)
                if df is None:
                    print("SKIP (not in cache)")
                    continue
            else:
                df = yf.download(ticker, period=bt_period, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if len(df) < 250:
                print(f"SKIP (only {len(df)} bars, need 250+)")
                continue

            # Current signal eval on full history (uses last bar)
            sig = evaluate_signal(df, i=-1)
            if sig is None:
                print("SKIP (indicator setup failed)")
                continue

            price = sig["price"]
            if np.isnan(price) or price <= 0:
                print("SKIP (bad price)")
                continue
            if min_price and price < min_price:
                print(f"SKIP (${price:.2f} < ${min_price})")
                continue
            if max_price and price > max_price:
                print(f"SKIP (${price:.2f} > ${max_price})")
                continue

            # Relative strength vs NDX (60-day ROC diff)
            stock_roc_60 = compute_roc(df["Close"], 60)
            common = stock_roc_60.index.intersection(ndx_roc_60.index)
            rel_strength = float(stock_roc_60.loc[common[-1]]) - float(ndx_roc_60.loc[common[-1]]) if len(common) > 0 else 0.0

            # IV (optional)
            iv = fetch_iv(ticker, cache_dir=cache_dir) if not skip_iv else None
            iv_rnk = iv_rank(ticker, iv, cache_dir=cache_dir) if iv is not None and not skip_iv else None

            # Earnings proximity — always fetch (cheap, critical for LEAPS)
            earnings_dte, earnings_date = fetch_earnings_dte(ticker, cache_dir=cache_dir) if not skip_earnings else (None, None)

            # Backtest
            bt = None
            if not skip_backtest:
                bt = backtest_ticker(df)

            bt_stats = bt["stats"] if bt else None

            score = long_call_score(sig, iv=iv, iv_rnk=iv_rnk, bt_stats=bt_stats, earnings_dte=earnings_dte)
            trade = suggest_trade(price, sig["atr_pct"], iv=iv)

            if signals_only and not sig["signal_fires"]:
                print(f"no-signal (score:{score})")
                continue

            row = {
                "ticker": ticker, "sector": sector, "notes": notes,
                "price": price,
                "score": score,
                "signal_fires": sig["signal_fires"],
                "trend_up": sig["trend_up"],
                "pullback_present": sig["pullback_present"],
                "structure_intact": sig["structure_intact"],
                "rsi": sig["rsi"],
                "roc_21": sig["roc_21"], "roc_63": sig["roc_63"],
                "ret_1y": sig["ret_1y"],
                "mdd_1y": sig["mdd_1y"],
                "dd_from_20h": sig["dd_from_20h"],
                "dd_from_52wh": sig["dd_from_52wh"],
                "dist_50ma_pct": sig["dist_50ma_pct"],
                "dist_200ma_pct": sig["dist_200ma_pct"],
                "slope_50": sig["slope_50"], "slope_200": sig["slope_200"],
                "cloud_status": sig["cloud_status"],
                "above_cloud": sig["above_cloud"],
                "macd_turning_up": sig["macd_turning_up"],
                "atr_pct": sig["atr_pct"],
                "rel_strength": rel_strength,
                "iv": iv, "iv_rank": iv_rnk,
                "earnings_dte": earnings_dte,
                "earnings_date": earnings_date,
                "conservative_strike": trade["conservative_strike"],
                "aggressive_strike": trade["aggressive_strike"],
                "suggested_dte": trade["suggested_dte"],
                "bt_stats": bt_stats,
            }
            results.append(row)

            # Chart data — last 300 bars + historical signal markers
            cdf = df.tail(300).copy()
            tenkan, kijun, senk_a, senk_b = compute_ichimoku(df)
            ma20 = df["Close"].rolling(20).mean()
            ma50 = df["Close"].rolling(50).mean()
            ma200 = df["Close"].rolling(200).mean()
            fib_levels = compute_fib_levels(df)

            cdf_tenkan = tenkan.loc[cdf.index]
            cdf_kijun = kijun.loc[cdf.index]
            cdf_senka = senk_a.loc[cdf.index]
            cdf_senkb = senk_b.loc[cdf.index]
            cdf_ma20 = ma20.loc[cdf.index]
            cdf_ma50 = ma50.loc[cdf.index]
            cdf_ma200 = ma200.loc[cdf.index]

            # Signal markers for the chart — only the ones within display window
            chart_signals = []
            if bt and bt["events"]:
                display_start = df.index.get_loc(cdf.index[0])
                for ev in bt["events"]:
                    if ev["idx"] >= display_start:
                        chart_signals.append({
                            "date": ev["date"],
                            "price": ev["entry_price"],
                            "ret_90d": ev["returns"].get("90"),
                        })

            chart_data[ticker] = {
                "dates": [d.strftime("%Y-%m-%d") for d in cdf.index],
                "open": [round(float(x), 2) for x in cdf["Open"]],
                "high": [round(float(x), 2) for x in cdf["High"]],
                "low": [round(float(x), 2) for x in cdf["Low"]],
                "close": [round(float(x), 2) for x in cdf["Close"]],
                "volume": [int(x) for x in cdf["Volume"]],
                "ma20": [round(float(x), 2) if not np.isnan(x) else None for x in cdf_ma20],
                "ma50": [round(float(x), 2) if not np.isnan(x) else None for x in cdf_ma50],
                "ma200": [round(float(x), 2) if not np.isnan(x) else None for x in cdf_ma200],
                "tenkan": [round(float(x), 2) if not np.isnan(x) else None for x in cdf_tenkan],
                "kijun": [round(float(x), 2) if not np.isnan(x) else None for x in cdf_kijun],
                "senkou_a": [round(float(x), 2) if not np.isnan(x) else None for x in cdf_senka],
                "senkou_b": [round(float(x), 2) if not np.isnan(x) else None for x in cdf_senkb],
                "fib_levels": {k: round(v, 2) for k, v in fib_levels.items()},
                "signals": chart_signals,
                "bt_stats": bt_stats,
            }

            flags = []
            if sig["signal_fires"]: flags.append("SIGNAL")
            if sig["trend_up"]: flags.append("trend")
            if sig["pullback_present"]: flags.append("pullback")
            if bt_stats and bt_stats.get("n_signals", 0) >= 3:
                flags.append(f"bt{bt_stats['win_rate_90d']:.0f}%")
            if earnings_dte is not None and earnings_dte <= 30:
                flags.append(f"ERN:{earnings_dte}d")
            flag_str = "[" + "/".join(flags) + "]" if flags else ""
            iv_str = f"IV:{iv:.0f}%" if iv else ""
            print(f"OK score:{score} {flag_str} {iv_str}")

        except Exception as e:
            print(f"ERROR: {e}")

    # sort: signals first, then by score
    results.sort(key=lambda x: (not x["signal_fires"], -x["score"]))
    return results, chart_data, ndx_snapshot


# ═══════════════════════════════════════════════════════════════════════════
#  HTML DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════

def generate_html(results, chart_data, ndx_snapshot):
    table_json = json.dumps([{
        "ticker": r["ticker"], "sector": r.get("sector", ""),
        "notes": r.get("notes", ""),
        "price": round(r["price"], 2),
        "score": r["score"],
        "signal": r["signal_fires"],
        "trend": r["trend_up"],
        "pullback": r["pullback_present"],
        "rsi": round(r["rsi"], 1),
        "roc21": round(r["roc_21"], 1),
        "roc63": round(r["roc_63"], 1),
        "ret1y": round(r["ret_1y"], 1) if r["ret_1y"] is not None else None,
        "mdd1y": round(r["mdd_1y"], 1),
        "dd20h": round(r["dd_from_20h"], 1),
        "dd52wh": round(r["dd_from_52wh"], 1),
        "dist50": round(r["dist_50ma_pct"], 1),
        "dist200": round(r["dist_200ma_pct"], 1),
        "slope50": round(r["slope_50"], 1),
        "slope200": round(r["slope_200"], 1),
        "cloud": r["cloud_status"],
        "macdUp": r["macd_turning_up"],
        "atrPct": round(r["atr_pct"], 2),
        "relStr": round(r["rel_strength"], 1),
        "iv": r["iv"],
        "ivRank": r["iv_rank"],
        "consStrike": r["conservative_strike"],
        "aggStrike": r["aggressive_strike"],
        "dte": r["suggested_dte"],
        "earningsDte": r.get("earnings_dte"),
        "earningsDate": r.get("earnings_date"),
        # backtest pulled out for sorting
        "btN": r["bt_stats"]["n_signals"] if r["bt_stats"] else None,
        "btWin90": r["bt_stats"].get("win_rate_90d") if r["bt_stats"] else None,
        "btAvg90": r["bt_stats"].get("avg_ret_90d") if r["bt_stats"] else None,
        "btWin45": r["bt_stats"].get("win_rate_45d") if r["bt_stats"] else None,
        "btAvg45": r["bt_stats"].get("avg_ret_45d") if r["bt_stats"] else None,
        "btWin180": r["bt_stats"].get("win_rate_180d") if r["bt_stats"] else None,
        "btAvg180": r["bt_stats"].get("avg_ret_180d") if r["bt_stats"] else None,
        "btPf90": r["bt_stats"].get("pf_90d") if r["bt_stats"] else None,
    } for r in results])

    charts_json = json.dumps(chart_data)
    ndx_json = json.dumps(ndx_snapshot)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Long Call / LEAPS Scanner</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
  :root {{
    --bg: #0a0a0f; --surface: #12121a; --surface2: #1a1a26;
    --border: #2a2a3a; --text: #e0e0e8; --text-dim: #7a7a8e;
    --green: #00e676; --green-dim: #00e67633;
    --red: #ff5252; --red-dim: #ff525233;
    --amber: #ffab40; --amber-dim: #ffab4033;
    --blue: #448aff; --purple: #b388ff; --cyan: #18ffff;
    --pink: #ff4081;
  }}
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:var(--bg); color:var(--text); font-family:'JetBrains Mono',monospace; font-size:13px; overflow-x:hidden; }}

  .header {{ padding:12px 20px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:var(--surface); flex-wrap:wrap; gap:8px; }}
  .header h1 {{ font-family:'Space Grotesk',sans-serif; font-size:18px; font-weight:700; color:var(--cyan); letter-spacing:-0.5px; }}
  .ndx-strip {{ display:flex; gap:4px; align-items:center; flex-wrap:wrap; }}
  .ndx-chip {{ background:var(--surface2); border:1px solid var(--border); border-radius:4px; padding:3px 8px; font-size:11px; display:flex; flex-direction:column; align-items:center; gap:0; min-width:85px; }}
  .ndx-chip .label {{ font-size:8px; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; }}
  .ndx-chip .val {{ font-size:12px; font-weight:600; }}
  .header .meta {{ color:var(--text-dim); font-size:11px; }}

  .layout {{ display:grid; grid-template-columns:720px 1fr; height:calc(100vh - 60px); }}

  .table-panel {{ border-right:1px solid var(--border); overflow-y:auto; display:flex; flex-direction:column; }}
  .table-panel::-webkit-scrollbar {{ width:4px; }}
  .table-panel::-webkit-scrollbar-thumb {{ background:var(--border); border-radius:2px; }}

  .filter-bar {{ position:sticky; top:0; z-index:10; background:var(--surface); padding:7px 10px; border-bottom:1px solid var(--border); display:flex; gap:5px; align-items:center; flex-wrap:wrap; }}
  .filter-bar input[type="text"] {{ width:110px; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:4px 7px; border-radius:4px; font-family:inherit; font-size:11px; outline:none; }}
  .filter-bar input[type="text"]:focus {{ border-color:var(--cyan); }}
  .range-filter {{ display:flex; align-items:center; gap:2px; font-size:10px; color:var(--text-dim); }}
  .range-filter input[type="number"] {{ width:52px; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:4px 4px; border-radius:3px; font-family:inherit; font-size:11px; outline:none; -moz-appearance:textfield; }}
  .range-filter input[type="number"]::-webkit-outer-spin-button,
  .range-filter input[type="number"]::-webkit-inner-spin-button {{ -webkit-appearance:none; }}
  .range-filter input:focus {{ border-color:var(--cyan); }}
  .filter-btn {{ background:var(--surface2); border:1px solid var(--border); color:var(--text-dim); padding:4px 7px; border-radius:4px; cursor:pointer; font-family:inherit; font-size:10px; white-space:nowrap; }}
  .filter-btn:hover {{ color:var(--text); border-color:var(--text-dim); }}
  .filter-btn.active {{ color:var(--cyan); border-color:var(--cyan); }}
  .filter-sep {{ width:1px; height:18px; background:var(--border); }}

  table {{ width:100%; border-collapse:collapse; }}
  thead th {{ position:sticky; top:38px; background:var(--surface); padding:5px 5px; text-align:left; font-size:9px; font-weight:600; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; border-bottom:1px solid var(--border); cursor:pointer; user-select:none; white-space:nowrap; }}
  thead th:hover {{ color:var(--text); }}
  thead th.sorted {{ color:var(--cyan); }}
  tbody tr {{ border-bottom:1px solid var(--border); cursor:pointer; transition:background 0.15s; }}
  tbody tr:hover {{ background:var(--surface2); }}
  tbody tr.selected {{ background:#18ffff22; }}
  tbody tr.signal td:first-child {{ border-left:3px solid var(--cyan); padding-left:4px; }}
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
  .pill-cyan {{ background:#18ffff22; color:var(--cyan); }}

  .chart-panel {{ display:flex; flex-direction:column; overflow:hidden; }}
  .chart-header {{ padding:10px 20px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; background:var(--surface); }}
  .chart-ticker {{ font-family:'Space Grotesk',sans-serif; font-size:22px; font-weight:700; }}
  .chart-price {{ font-size:18px; margin-left:12px; color:var(--text-dim); }}
  .chart-nav {{ display:flex; gap:8px; }}
  .chart-nav button {{ background:var(--surface2); border:1px solid var(--border); color:var(--text); padding:6px 14px; border-radius:4px; cursor:pointer; font-family:inherit; font-size:12px; font-weight:500; }}
  .chart-nav button:hover {{ border-color:var(--cyan); color:var(--cyan); }}
  .chart-stats {{ display:flex; gap:12px; padding:7px 20px; border-bottom:1px solid var(--border); background:var(--surface); flex-wrap:wrap; }}
  .stat-item {{ display:flex; flex-direction:column; gap:0; }}
  .stat-label {{ font-size:8px; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; }}
  .stat-value {{ font-size:13px; font-weight:600; }}
  .bt-panel {{ padding:8px 20px; border-bottom:1px solid var(--border); background:var(--surface); display:flex; gap:16px; font-size:11px; flex-wrap:wrap; }}
  .bt-horizon {{ display:flex; gap:6px; align-items:center; padding:3px 8px; background:var(--surface2); border:1px solid var(--border); border-radius:4px; }}
  .bt-horizon .h-label {{ font-size:9px; color:var(--text-dim); text-transform:uppercase; }}
  .trade-panel {{ padding:8px 20px; border-bottom:1px solid var(--border); background:var(--surface); display:flex; gap:14px; font-size:11px; flex-wrap:wrap; align-items:center; }}
  .trade-chip {{ background:var(--surface2); border:1px solid var(--border); padding:4px 10px; border-radius:4px; }}
  .trade-chip .t-label {{ font-size:9px; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; }}
  .trade-chip .t-value {{ font-weight:600; font-size:12px; }}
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
    <h1>LONG CALL / LEAPS SCANNER</h1>
    <div class="ndx-strip" id="ndxStrip"></div>
  </div>
  <div class="meta">Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} &middot; <span id="tickerCount"></span> tickers &middot; <span id="signalCount"></span> signals firing</div>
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
      <button class="filter-btn" id="sigBtn" onclick="toggleFilter('signal')">Signal Only</button>
      <button class="filter-btn" id="trendBtn" onclick="toggleFilter('trend')">Trend Up</button>
      <button class="filter-btn" id="edgeBtn" onclick="toggleFilter('edge')" title="Backtest win rate &ge;60% at 90d">BT Edge</button>
      <button class="filter-btn" id="cheapivBtn" onclick="toggleFilter('cheapiv')" title="IV under 35%">Cheap IV</button>
      <button class="filter-btn" id="noErnBtn" onclick="toggleFilter('noern')" title="Hide tickers with earnings in &le;21 days">No Earnings Risk</button>
      <button class="filter-btn" id="topBtn" onclick="toggleFilter('top10')">Top 10</button>
    </div>
    <table>
      <thead><tr>
        <th onclick="sortTable('ticker')">Ticker</th>
        <th onclick="sortTable('score')" class="sorted">Score</th>
        <th onclick="sortTable('price')">Price</th>
        <th onclick="sortTable('dd20h')" title="Drawdown from 20-day high">DD 20d</th>
        <th onclick="sortTable('rsi')">RSI</th>
        <th onclick="sortTable('ret1y')" title="1-year return">1Y</th>
        <th onclick="sortTable('dist50')" title="% distance from 50MA">vs 50MA</th>
        <th onclick="sortTable('cloud')">Cloud</th>
        <th onclick="sortTable('earningsDte')" title="Days until next earnings">ERN</th>
        <th onclick="sortTable('btWin90')" title="Backtest 90d win rate">BT Win</th>
        <th onclick="sortTable('btAvg90')" title="Backtest 90d avg return">BT Avg</th>
        <th onclick="sortTable('iv')">IV</th>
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
    <div class="trade-panel" id="tradePanel" style="display:none;"></div>
    <div class="bt-panel" id="btPanel" style="display:none;"></div>
    <div class="chart-area" id="chartArea">
      <div class="empty-state" id="emptyState">
        <div class="arrow">&larr;</div>
        <div>Select a ticker to view chart</div>
        <div style="font-size:11px;">Arrow keys to navigate</div>
      </div>
      <canvas id="mainChart" style="display:none;"></canvas>
    </div>
    <div class="chart-legend" id="chartLegend" style="display:none;">
      <div class="legend-item" data-layer="ma" onclick="toggleLayer('ma')"><div class="legend-dot" style="background:var(--purple);"></div>50/200 MA</div>
      <div class="legend-item" data-layer="ichimoku" onclick="toggleLayer('ichimoku')"><div class="legend-dot" style="background:var(--cyan);"></div>Cloud</div>
      <div class="legend-item" data-layer="fib" onclick="toggleLayer('fib')"><div class="legend-dot" style="background:var(--amber);"></div>Fibs</div>
      <div class="legend-item" data-layer="signals" onclick="toggleLayer('signals')"><div class="legend-dot" style="background:var(--cyan);border:1px solid var(--cyan);"></div>BT Signals</div>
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
let activeFilters=new Set(['signal']), filteredData=[...tableData];
let layers={{ma:true,ichimoku:true,fib:false,signals:true,volume:true}};

document.getElementById('sigBtn').classList.add('active');  // signal filter on by default
document.getElementById('tickerCount').textContent = tableData.length;
document.getElementById('signalCount').textContent = tableData.filter(r=>r.signal).length;

// Market context strip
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
  }};
}}

function applyFilters(data) {{
  const f = getFilters();
  if (f.search) data = data.filter(r => r.ticker.includes(f.search) || (r.sector||'').toUpperCase().includes(f.search));
  if (f.priceMin !== null) data = data.filter(r => r.price >= f.priceMin);
  if (f.priceMax !== null) data = data.filter(r => r.price <= f.priceMax);
  if (activeFilters.has('signal')) data = data.filter(r => r.signal);
  if (activeFilters.has('trend')) data = data.filter(r => r.trend);
  if (activeFilters.has('edge')) data = data.filter(r => r.btWin90 !== null && r.btN >= 3 && r.btWin90 >= 60);
  if (activeFilters.has('cheapiv')) data = data.filter(r => r.iv !== null && r.iv < 35);
  if (activeFilters.has('noern')) data = data.filter(r => r.earningsDte === null || r.earningsDte === undefined || r.earningsDte > 21);
  data.sort((a,b) => {{
    let av=a[sortCol], bv=b[sortCol];
    if (av===null||av===undefined) av = sortDir<0 ? -99999 : 99999;
    if (bv===null||bv===undefined) bv = sortDir<0 ? -99999 : 99999;
    return (av>bv?1:av<bv?-1:0)*sortDir;
  }});
  if (activeFilters.has('top10')) data = data.slice(0,10);
  return data;
}}

function fmtPct(v, digits=1) {{
  if (v===null||v===undefined) return '—';
  return (v>0?'+':'')+v.toFixed(digits)+'%';
}}

function renderTable() {{
  filteredData = applyFilters([...tableData]);
  document.getElementById('tableBody').innerHTML = filteredData.map((r,i) => {{
    const scoreCol = r.score>=70?'var(--green)':r.score>=50?'var(--amber)':'var(--red)';
    const rsiCol = r.rsi<35?'var(--cyan)':r.rsi>70?'var(--red)':r.rsi>=35&&r.rsi<=55?'var(--green)':'var(--text)';
    const dd20Col = r.dd20h<=-2&&r.dd20h>=-12?'var(--cyan)':r.dd20h<-12?'var(--red)':'var(--text)';
    const btWinCol = r.btWin90===null?'var(--text-dim)':r.btWin90>=70?'var(--green)':r.btWin90>=50?'var(--amber)':'var(--red)';
    const btAvgCol = r.btAvg90===null?'var(--text-dim)':r.btAvg90>=5?'var(--green)':r.btAvg90>=0?'var(--amber)':'var(--red)';
    const ivCol = r.iv===null?'var(--text-dim)':r.iv<30?'var(--green)':r.iv>60?'var(--red)':'var(--text)';
    const ernCol = r.earningsDte===null||r.earningsDte===undefined?'var(--text-dim)':r.earningsDte<=14?'var(--red)':r.earningsDte<=30?'var(--amber)':'var(--green)';
    const ernTxt = r.earningsDte===null||r.earningsDte===undefined?'—':(r.earningsDte<=14?'⚠':'')+r.earningsDte+'d';
    const ernTitle = r.earningsDate?'Next earnings: '+r.earningsDate:'No earnings date available';
    return `
    <tr class="${{r.ticker===selectedTicker?'selected':''}} ${{r.signal?'signal':''}}" onclick="selectTicker('${{r.ticker}}',${{i}})" id="row-${{r.ticker}}">
      <td class="ticker-cell">${{r.ticker}}${{r.sector?'<br><span style=\\"font-size:8px;color:var(--text-dim);font-weight:400\\">'+r.sector+'</span>':''}}</td>
      <td class="num"><div class="score-bar"><span>${{r.score}}</span><div class="bar"><div class="fill" style="width:${{r.score}}%;background:${{scoreCol}}"></div></div></div></td>
      <td class="num">${{r.price.toFixed(2)}}</td>
      <td class="num" style="color:${{dd20Col}}">${{r.dd20h.toFixed(1)}}%</td>
      <td class="num" style="color:${{rsiCol}}">${{r.rsi.toFixed(0)}}</td>
      <td class="num" style="color:${{r.ret1y===null?'var(--text-dim)':r.ret1y>0?'var(--green)':'var(--red)'}}">${{r.ret1y===null?'—':fmtPct(r.ret1y,0)}}</td>
      <td class="num" style="color:${{r.dist50>0?'var(--green)':'var(--red)'}}">${{fmtPct(r.dist50,1)}}</td>
      <td><span class="pill ${{r.cloud==='ABOVE'?'pill-green':r.cloud==='IN'?'pill-amber':'pill-red'}}">${{r.cloud}}</span></td>
      <td class="num" style="color:${{ernCol}}" title="${{ernTitle}}">${{ernTxt}}</td>
      <td class="num" style="color:${{btWinCol}}" title="${{r.btN?r.btN+' signals in backtest':'no backtest'}}">${{r.btWin90===null?'—':r.btWin90.toFixed(0)+'%'}}</td>
      <td class="num" style="color:${{btAvgCol}}">${{r.btAvg90===null?'—':fmtPct(r.btAvg90,1)}}</td>
      <td class="num" style="color:${{ivCol}}">${{r.iv===null?'—':r.iv.toFixed(0)+'%'}}</td>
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
  ['signal','trend','edge','cheapiv','noern','top10'].forEach(k=>{{
    const btnId = {{signal:'sigBtn',trend:'trendBtn',edge:'edgeBtn',cheapiv:'cheapivBtn',noern:'noErnBtn',top10:'topBtn'}}[k];
    document.getElementById(btnId).classList.toggle('active',activeFilters.has(k));
  }});
  renderTable();
}}

['searchInput','priceMin','priceMax'].forEach(id=>document.getElementById(id).addEventListener('input',renderTable));

function selectTicker(t,i){{ selectedTicker=t; selectedIdx=i; renderTable(); drawChart(t); }}
function prevTicker(){{ if(!filteredData.length)return; selectedIdx=(selectedIdx-1+filteredData.length)%filteredData.length; selectTicker(filteredData[selectedIdx].ticker,selectedIdx); document.getElementById('row-'+filteredData[selectedIdx].ticker)?.scrollIntoView({{block:'nearest'}}); }}
function nextTicker(){{ if(!filteredData.length)return; selectedIdx=(selectedIdx+1)%filteredData.length; selectTicker(filteredData[selectedIdx].ticker,selectedIdx); document.getElementById('row-'+filteredData[selectedIdx].ticker)?.scrollIntoView({{block:'nearest'}}); }}
function toggleLayer(l){{ layers[l]=!layers[l]; document.querySelector(`[data-layer="${{l}}"]`).classList.toggle('disabled',!layers[l]); if(selectedTicker)drawChart(selectedTicker); }}

function drawChart(ticker) {{
  const d=chartData[ticker]; if(!d) return;
  const info=tableData.find(r=>r.ticker===ticker);
  document.getElementById('chartHeader').style.display='flex';
  document.getElementById('chartStats').style.display='flex';
  document.getElementById('tradePanel').style.display='flex';
  document.getElementById('btPanel').style.display='flex';
  document.getElementById('chartLegend').style.display='flex';
  document.getElementById('emptyState').style.display='none';
  const canvas=document.getElementById('mainChart'); canvas.style.display='block';
  document.getElementById('chartTicker').textContent=ticker;
  document.getElementById('chartTicker').style.color=info.score>=70?'var(--green)':info.score>=50?'var(--amber)':'var(--red)';
  document.getElementById('chartPrice').textContent='$'+d.close[d.close.length-1].toFixed(2);

  const sigPill = info.signal ? '<span class="pill pill-cyan">SIGNAL</span>' : '<span class="pill pill-amber">no signal</span>';
  const trendPill = info.trend ? '<span class="pill pill-green">UP</span>' : '<span class="pill pill-red">NOT UP</span>';
  const pullPill = info.pullback ? '<span class="pill pill-cyan">YES</span>' : '<span class="pill pill-amber">no</span>';

  document.getElementById('chartStats').innerHTML = `
    <div class="stat-item"><span class="stat-label">Score</span><span class="stat-value" style="color:${{info.score>=70?'var(--green)':info.score>=50?'var(--amber)':'var(--red)'}}">${{info.score}}</span></div>
    <div class="stat-item"><span class="stat-label">Setup</span><span class="stat-value">${{sigPill}}</span></div>
    <div class="stat-item"><span class="stat-label">Trend</span><span class="stat-value">${{trendPill}}</span></div>
    <div class="stat-item"><span class="stat-label">Pullback</span><span class="stat-value">${{pullPill}}</span></div>
    <div class="stat-item"><span class="stat-label">DD 20d</span><span class="stat-value" style="color:var(--cyan)">${{info.dd20h.toFixed(1)}}%</span></div>
    <div class="stat-item"><span class="stat-label">RSI</span><span class="stat-value" style="color:${{info.rsi<35?'var(--cyan)':info.rsi>70?'var(--red)':'var(--green)'}}">${{info.rsi.toFixed(0)}}</span></div>
    <div class="stat-item"><span class="stat-label">1Y Ret</span><span class="stat-value" style="color:${{info.ret1y>0?'var(--green)':'var(--red)'}}">${{info.ret1y===null?'—':(info.ret1y>0?'+':'')+info.ret1y.toFixed(0)+'%'}}</span></div>
    <div class="stat-item"><span class="stat-label">Max DD 1y</span><span class="stat-value" style="color:${{info.mdd1y>-20?'var(--green)':info.mdd1y>-35?'var(--amber)':'var(--red)'}}">${{info.mdd1y.toFixed(0)}}%</span></div>
    <div class="stat-item"><span class="stat-label">200MA slope</span><span class="stat-value" style="color:${{info.slope200>0?'var(--green)':'var(--red)'}}">${{(info.slope200>0?'+':'')+info.slope200.toFixed(1)}}%</span></div>
    <div class="stat-item"><span class="stat-label">ATR%</span><span class="stat-value">${{info.atrPct.toFixed(1)}}%</span></div>
    <div class="stat-item"><span class="stat-label">IV</span><span class="stat-value" style="color:${{info.iv===null?'var(--text-dim)':info.iv<30?'var(--green)':info.iv>60?'var(--red)':'var(--text)'}}">${{info.iv===null?'—':info.iv.toFixed(0)+'%'}}</span></div>
    <div class="stat-item"><span class="stat-label">Earnings</span><span class="stat-value" style="color:${{info.earningsDte===null||info.earningsDte===undefined?'var(--text-dim)':info.earningsDte<=14?'var(--red)':info.earningsDte<=30?'var(--amber)':'var(--green)'}}" title="${{info.earningsDate||'no date'}}">${{info.earningsDte===null||info.earningsDte===undefined?'—':(info.earningsDte<=14?'⚠ ':'')+info.earningsDte+'d'}}</span></div>
    <div class="stat-item"><span class="stat-label">vs NDX (60d)</span><span class="stat-value" style="color:${{info.relStr>0?'var(--green)':'var(--red)'}}">${{(info.relStr>0?'+':'')+info.relStr.toFixed(1)}}%</span></div>
  `;

  // Trade suggestion panel — with earnings warning if relevant
  const ernWarn = (info.earningsDte !== null && info.earningsDte !== undefined && info.earningsDte <= 14)
    ? `<div class="trade-chip" style="border-color:var(--red);background:var(--red-dim);"><div class="t-label" style="color:var(--red);">⚠ EARNINGS RISK</div><div class="t-value" style="color:var(--red);font-size:11px;">${{info.earningsDte}}d to earnings (${{info.earningsDate}}) — LEAPS will take an IV crush hit regardless of direction</div></div>`
    : '';
  document.getElementById('tradePanel').innerHTML = `
    ${{ernWarn}}
    <div class="trade-chip"><div class="t-label">Conservative (ITM)</div><div class="t-value" style="color:var(--green)">$${{info.consStrike}} call</div></div>
    <div class="trade-chip"><div class="t-label">Aggressive (OTM)</div><div class="t-value" style="color:var(--cyan)">$${{info.aggStrike}} call</div></div>
    <div class="trade-chip"><div class="t-label">Suggested DTE</div><div class="t-value">${{info.dte}}d (90–180)</div></div>
    <div style="font-size:10px;color:var(--text-dim);font-style:italic;">Strike suggestions only — pick actual delta/expiry on your broker</div>
  `;

  // Backtest panel
  if (info.btN !== null && info.btN > 0) {{
    const h = (horizon, w, a) => {{
      const wc = w>=70?'var(--green)':w>=50?'var(--amber)':'var(--red)';
      const ac = a>=5?'var(--green)':a>=0?'var(--amber)':'var(--red)';
      return `<div class="bt-horizon"><span class="h-label">${{horizon}}</span><span style="color:${{wc}}">${{w===null?'—':w.toFixed(0)+'%'}} win</span><span style="color:${{ac}}">${{a===null?'—':(a>0?'+':'')+a.toFixed(1)+'%'}} avg</span></div>`;
    }};
    document.getElementById('btPanel').innerHTML = `
      <div style="display:flex;align-items:center;gap:4px;"><span style="font-size:9px;color:var(--text-dim);text-transform:uppercase;">Backtest</span><span style="font-size:10px;color:var(--text)">${{info.btN}} hist. signals</span></div>
      ${{h('45d', info.btWin45, info.btAvg45)}}
      ${{h('90d', info.btWin90, info.btAvg90)}}
      ${{h('180d', info.btWin180, info.btAvg180)}}
      ${{info.btPf90!==null?`<div class="bt-horizon"><span class="h-label">PF 90d</span><span style="color:${{info.btPf90>=1.5?'var(--green)':info.btPf90>=1?'var(--amber)':'var(--red)'}}">${{info.btPf90===Infinity||info.btPf90>99?'∞':info.btPf90.toFixed(2)}}</span></div>`:''}}
    `;
  }} else {{
    document.getElementById('btPanel').innerHTML = `<div style="font-size:10px;color:var(--text-dim);">No backtest data (insufficient history or disabled)</div>`;
  }}

  const rect=canvas.parentElement.getBoundingClientRect();
  const dpr=window.devicePixelRatio||1;
  canvas.width=rect.width*dpr; canvas.height=rect.height*dpr;
  canvas.style.width=rect.width+'px'; canvas.style.height=rect.height+'px';
  const ctx=canvas.getContext('2d'); ctx.scale(dpr,dpr);
  const W=rect.width, H=rect.height;
  ctx.clearRect(0,0,W,H);
  const ml=60,mr=20,mt=20,mb=30,cw=W-ml-mr,ch=H-mt-mb,n=d.close.length;
  let ap=[...d.high,...d.low];
  if(layers.ma){{ d.ma50.forEach(v=>{{if(v!==null)ap.push(v);}}); d.ma200.forEach(v=>{{if(v!==null)ap.push(v);}}); }}
  if(layers.ichimoku){{ d.senkou_a.forEach(v=>{{if(v!==null)ap.push(v);}}); d.senkou_b.forEach(v=>{{if(v!==null)ap.push(v);}}); }}
  ap=ap.filter(v=>v!==null&&!isNaN(v));
  let pMin=Math.min(...ap)*0.98, pMax=Math.max(...ap)*1.02;
  const xS=i=>ml+(i/(n-1))*cw, yS=v=>mt+ch-((v-pMin)/(pMax-pMin))*ch;

  // gridlines + y-axis labels
  ctx.strokeStyle='#1a1a26'; ctx.lineWidth=1;
  for(let i=0;i<=5;i++){{
    const y=mt+(ch/5)*i;
    ctx.beginPath();ctx.moveTo(ml,y);ctx.lineTo(W-mr,y);ctx.stroke();
    ctx.fillStyle='#4a4a5e';ctx.font='10px JetBrains Mono';ctx.textAlign='right';
    ctx.fillText('$'+(pMax-(pMax-pMin)*(i/5)).toFixed(2),ml-8,y+3);
  }}
  ctx.fillStyle='#4a4a5e';ctx.textAlign='center';
  const ds=Math.floor(n/6); for(let i=0;i<n;i+=ds)ctx.fillText(d.dates[i].slice(2),xS(i),H-8);

  // volume
  if(layers.volume){{
    const mx=Math.max(...d.volume),vh=ch*0.15;
    for(let i=0;i<n;i++){{
      const x=xS(i),bw=Math.max(1,cw/n*0.6),bh=(d.volume[i]/mx)*vh;
      ctx.fillStyle=d.close[i]>=d.open[i]?'rgba(0,230,118,0.15)':'rgba(255,82,82,0.15)';
      ctx.fillRect(x-bw/2,mt+ch-bh,bw,bh);
    }}
  }}

  // ichimoku
  if(layers.ichimoku){{
    for(let i=1;i<n;i++){{
      const sa=d.senkou_a[i],sb=d.senkou_b[i],sap=d.senkou_a[i-1],sbp=d.senkou_b[i-1];
      if(sa===null||sb===null||sap===null||sbp===null)continue;
      ctx.fillStyle=sa>=sb?'rgba(0,230,118,0.06)':'rgba(255,82,82,0.06)';
      ctx.beginPath();ctx.moveTo(xS(i-1),yS(sap));ctx.lineTo(xS(i),yS(sa));ctx.lineTo(xS(i),yS(sb));ctx.lineTo(xS(i-1),yS(sbp));ctx.closePath();ctx.fill();
    }}
    const dL=(arr,clr)=>{{
      ctx.strokeStyle=clr;ctx.lineWidth=1;ctx.beginPath();let s=false;
      for(let i=0;i<n;i++){{if(arr[i]===null){{s=false;continue;}}if(!s){{ctx.moveTo(xS(i),yS(arr[i]));s=true;}}else ctx.lineTo(xS(i),yS(arr[i]));}}
      ctx.stroke();
    }};
    dL(d.senkou_a,'rgba(0,230,118,0.35)');dL(d.senkou_b,'rgba(255,82,82,0.35)');
  }}

  // fib
  if(layers.fib){{
    const fc={{'0.236':'#ffab4066','0.382':'#ffab4088','0.5':'#ffab40aa','0.618':'#ffab40cc','0.786':'#ffab4088'}};
    Object.entries(d.fib_levels).forEach(([l,v])=>{{
      if(l.includes('High')||l.includes('Low'))return;
      const y=yS(v);if(y<mt||y>mt+ch)return;
      ctx.strokeStyle=fc[l]||'#ffab4066';ctx.lineWidth=1;ctx.setLineDash([4,4]);
      ctx.beginPath();ctx.moveTo(ml,y);ctx.lineTo(W-mr,y);ctx.stroke();ctx.setLineDash([]);
      ctx.fillStyle='#ffab40';ctx.font='9px JetBrains Mono';ctx.textAlign='right';
      ctx.fillText(l+' $'+v.toFixed(2),W-mr,y-3);
    }});
  }}

  // MAs (50 and 200)
  if(layers.ma){{
    [[d.ma50,'rgba(179,136,255,0.8)',1.5],[d.ma200,'rgba(68,138,255,0.8)',2]].forEach(([arr,clr,lw])=>{{
      ctx.strokeStyle=clr;ctx.lineWidth=lw;ctx.setLineDash([]);ctx.beginPath();let s=false;
      for(let i=0;i<n;i++){{if(arr[i]===null){{s=false;continue;}}if(!s){{ctx.moveTo(xS(i),yS(arr[i]));s=true;}}else ctx.lineTo(xS(i),yS(arr[i]));}}
      ctx.stroke();
    }});
  }}

  // candles
  const cW=Math.max(1,Math.min(6,cw/n*0.7));
  for(let i=0;i<n;i++){{
    const x=xS(i),o=d.open[i],h=d.high[i],l=d.low[i],c=d.close[i],bull=c>=o;
    ctx.strokeStyle=bull?'#00e676':'#ff5252';ctx.lineWidth=1;
    ctx.beginPath();ctx.moveTo(x,yS(h));ctx.lineTo(x,yS(l));ctx.stroke();
    const tp=yS(Math.max(o,c)),bt=yS(Math.min(o,c)),bH=Math.max(1,bt-tp);
    if(bull){{ctx.fillStyle='#0a0a0f';ctx.fillRect(x-cW/2,tp,cW,bH);ctx.strokeRect(x-cW/2,tp,cW,bH);}}
    else{{ctx.fillStyle='#ff5252';ctx.fillRect(x-cW/2,tp,cW,bH);}}
  }}

  // backtest signal markers (upward triangles below price)
  if(layers.signals && d.signals){{
    d.signals.forEach(sig=>{{
      const di = d.dates.indexOf(sig.date);
      if(di<0)return;
      const x = xS(di);
      const y = yS(sig.price) + 14;
      // color by 90d outcome
      const ret90 = sig.ret_90d;
      const col = ret90===null||ret90===undefined ? 'var(--cyan)' : ret90>=5 ? '#00e676' : ret90>=0 ? '#ffab40' : '#ff5252';
      ctx.fillStyle = col;
      ctx.strokeStyle = col;
      ctx.beginPath();
      ctx.moveTo(x, y-6);
      ctx.lineTo(x-5, y+2);
      ctx.lineTo(x+5, y+2);
      ctx.closePath();
      ctx.fill();
    }});
  }}

  // last price line
  const lp=d.close[n-1];
  ctx.strokeStyle='rgba(255,255,255,0.3)';ctx.lineWidth=1;ctx.setLineDash([2,3]);
  ctx.beginPath();ctx.moveTo(ml,yS(lp));ctx.lineTo(W-mr,yS(lp));ctx.stroke();ctx.setLineDash([]);
}}

document.addEventListener('keydown',e=>{{
  if(e.target.tagName==='INPUT')return;
  if(e.key==='ArrowDown'||e.key==='ArrowRight'){{e.preventDefault();nextTicker();}}
  if(e.key==='ArrowUp'||e.key==='ArrowLeft'){{e.preventDefault();prevTicker();}}
  if(e.key==='Enter'&&filteredData.length>0&&selectedIdx<0)selectTicker(filteredData[0].ticker,0);
}});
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
        description="Long Call / LEAPS Scanner v1 — scan for uptrends with pullbacks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
WATCHLIST FORMATS:
  .txt    one ticker per line (# for comments)
  .csv    column named 'ticker' or 'symbol' (+ optional sector, notes)
  .yaml   flat list or dict with 'tickers' key  (reuses put_scanner watchlist.yaml)

EXAMPLES:
  %(prog)s                                   # default watchlist
  %(prog)s -w watchlist.yaml                 # custom watchlist
  %(prog)s -w watchlist.yaml --backtest-years 5
  %(prog)s -w watchlist.yaml --skip-backtest --skip-iv  # fastest
  %(prog)s -w watchlist.yaml --signals-only  # only tickers firing today
        """,
    )
    parser.add_argument("--watchlist", "-w", help="Watchlist file (.txt, .csv, .yaml)")
    parser.add_argument("--period", "-p", default="2y", help="Data period if skip-backtest (default: 2y)")
    parser.add_argument("--backtest-years", type=int, default=3, help="Years of history for backtest (default: 3)")
    parser.add_argument("--output", "-o", default="long_call_dashboard.html")
    parser.add_argument("--skip-iv", action="store_true", help="Skip IV fetch (faster)")
    parser.add_argument("--skip-backtest", action="store_true", help="Skip backtest (much faster)")
    parser.add_argument("--skip-earnings", action="store_true", help="Skip earnings-date fetch (faster)")
    parser.add_argument("--signals-only", action="store_true", help="Only include tickers with signal firing today")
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
        items, period=args.period,
        skip_iv=args.skip_iv,
        skip_backtest=args.skip_backtest,
        skip_earnings=args.skip_earnings,
        min_price=args.min_price, max_price=args.max_price,
        signals_only=args.signals_only,
        backtest_years=args.backtest_years,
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
    print(f"{'='*70}\n")

    signals = [r for r in results if r["signal_fires"]]
    print(f"  {len(signals)} / {len(results)} tickers firing a signal today\n")

    # Top candidates
    top = [r for r in results if r["signal_fires"]][:10] or results[:10]
    print(f"  TOP CANDIDATES:")
    print(f"  {'#':<3} {'Ticker':<7} {'Score':<6} {'Price':<9} {'DD20h':<8} {'RSI':<5} {'1Y':<8} {'ERN':<7} {'BT Win 90d':<11} {'BT Avg 90d':<11}")
    print(f"  {'-'*90}")
    for i, r in enumerate(top):
        ret_s = f"{r['ret_1y']:+.0f}%" if r['ret_1y'] is not None else "—"
        bt_w = f"{r['bt_stats']['win_rate_90d']:.0f}% (n={r['bt_stats']['n_signals']})" if r['bt_stats'] and r['bt_stats'].get('n_signals',0)>0 else "—"
        bt_a = f"{r['bt_stats']['avg_ret_90d']:+.1f}%" if r['bt_stats'] and r['bt_stats'].get('n_signals',0)>0 else "—"
        ern_s = f"{r['earnings_dte']}d⚠" if r.get('earnings_dte') is not None and r['earnings_dte'] <= 30 else (f"{r['earnings_dte']}d" if r.get('earnings_dte') is not None else "—")
        flag = "⚑" if r["signal_fires"] else " "
        print(f"  {i+1:<3}{flag}{r['ticker']:<6} {r['score']:<6} ${r['price']:<8.2f} {r['dd_from_20h']:>+6.1f}% {r['rsi']:<5.0f} {ret_s:<8} {ern_s:<7} {bt_w:<11} {bt_a:<11}")

    # Earnings warning footer
    imminent = [r for r in results if r.get("earnings_dte") is not None and r["earnings_dte"] <= 14 and r["signal_fires"]]
    if imminent:
        print(f"\n  ⚠  EARNINGS WARNING: {len(imminent)} signal(s) with earnings in ≤14 days:")
        for r in imminent:
            print(f"     {r['ticker']:<6}  earnings in {r['earnings_dte']:>2}d ({r['earnings_date']}) — IV crush + gap risk on LEAPS")


if __name__ == "__main__":
    main()
