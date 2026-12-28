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
from scanner_v3_ui import build_lwc_data, render_long_call_html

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
        root = data.get("options_bag") if isinstance(data.get("options_bag"), dict) else data
        entries = root.get("tickers") or root.get("watchlist") or root.get("symbols") or []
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
                note = entry.get("notes") or entry.get("note")
                if note:
                    item["notes"] = str(note).strip()
                if entry.get("risk_bucket"):
                    item["risk_bucket"] = str(entry["risk_bucket"]).strip().lower()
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

            close_s = df["Close"].dropna()
            day_change_pct = (
                round(((price / float(close_s.iloc[-2])) - 1.0) * 100.0, 2)
                if len(close_s) >= 2 and float(close_s.iloc[-2]) > 0
                else None
            )
            row = {
                "ticker": ticker, "sector": sector, "notes": notes,
                "risk_bucket": (item.get("risk_bucket") or "blue_chip").strip().lower(),
                "bucket_label": "Medium Risk" if (item.get("risk_bucket") or "").strip().lower() == "medium_risk" else "Blue Chip",
                "day_change_pct": day_change_pct,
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

            # Chart data (Lightweight Charts v3) — last 260 bars + historical signal markers
            df_chart = df.copy()
            df_chart["MA_20"] = df_chart["Close"].rolling(20).mean()
            df_chart["MA_50"] = df_chart["Close"].rolling(50).mean()
            df_chart["MA_200"] = df_chart["Close"].rolling(200).mean()
            lwc_markers = []
            if bt and bt["events"]:
                for ev in bt["events"]:
                    r90 = ev["returns"].get("90")
                    col = (
                        "#34d399" if (r90 is not None and r90 >= 5)
                        else "#f59e0b" if (r90 is not None and r90 >= 0)
                        else "#ef5350" if r90 is not None
                        else "#2dd4bf"
                    )
                    lwc_markers.append({
                        "time": ev["date"],
                        "position": "belowBar",
                        "color": col,
                        "shape": "arrowUp",
                        "text": f"{r90:+.0f}%" if r90 is not None else "SIG",
                    })
            chart_data[ticker] = build_lwc_data(
                df_chart,
                max_bars=260,
                line_cols={"ma20": "MA_20", "ma50": "MA_50", "ma200": "MA_200"},
                markers=lwc_markers,
            )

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
    return render_long_call_html(results, chart_data, ndx_snapshot)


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
