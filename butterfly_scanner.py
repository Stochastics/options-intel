#!/usr/bin/env python3
"""
BUTTERFLY SPREAD SCANNER v1
----------------------------
Finds stocks stuck in tight ranges — ideal for butterfly spreads that
profit when price stays near a center strike at expiration.

WHAT "GOOD" LOOKS LIKE FOR BUTTERFLIES:
  - Low ADX (<25, ideally <20) — no directional trend
  - ADX falling (negative 1st derivative) — trend weakening further
  - ADX acceleration negative — trend losing steam at an increasing rate
  - Tight Bollinger Band width — price compressed, low realized vol
  - Narrow high-low range over 10/20/30 days
  - RSI near 50 (not trending, mean-reverting)
  - IV elevated relative to realized vol (sell rich vol via butterfly)
  - Price pinned near a round number or heavy open interest strike

INSTALL:
    pip install yfinance pandas numpy pyyaml

USAGE:
    python butterfly_scanner.py                          # default watchlist
    python butterfly_scanner.py -w my_tickers.yaml       # YAML watchlist
    python butterfly_scanner.py --min-price 20 --max-price 500
    python butterfly_scanner.py --skip-iv                # skip options chain (faster)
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
#  TECHNICAL INDICATORS — FLATNESS / RANGE-BOUND METRICS
# ═══════════════════════════════════════════════════════════════════════════

def compute_adx(df, period=14):
    """
    Average Directional Index — THE core metric for trend strength.
    ADX < 20 = no trend (range-bound), 20-25 = weak, 25+ = trending.
    Returns ADX series, +DI series, -DI series.
    """
    high, low, close = df["High"], df["Low"], df["Close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/period, min_periods=period).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr)

    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    dx = dx.replace([np.inf, -np.inf], 0).fillna(0)
    adx = dx.ewm(alpha=1/period, min_periods=period).mean()

    return adx, plus_di, minus_di


def compute_bollinger_width(close, period=20, num_std=2):
    """
    Bollinger Band Width = (Upper - Lower) / Middle * 100
    Lower width = tighter range = better for butterflies.
    Also returns the squeeze percentile (how tight vs recent history).
    """
    ma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = ma + num_std * std
    lower = ma - num_std * std
    width = ((upper - lower) / ma) * 100
    return width, ma, upper, lower


def compute_range_pct(df, window):
    """
    (High - Low) / Close over a rolling window, as a percentage.
    Measures how tight the trading range has been.
    """
    roll_high = df["High"].rolling(window).max()
    roll_low = df["Low"].rolling(window).min()
    return ((roll_high - roll_low) / df["Close"]) * 100


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_realized_vol(close, window=20):
    """Annualized realized volatility from log returns."""
    ret = np.log(close / close.shift(1))
    return ret.rolling(window).std() * np.sqrt(252) * 100


def compute_roc(series, period=10):
    return ((series - series.shift(period)) / series.shift(period)) * 100


def compute_ichimoku(df):
    high, low, close = df["High"], df["Low"], df["Close"]
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    return tenkan, kijun, senkou_a, senkou_b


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


def compute_atr(df, period=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


# ═══════════════════════════════════════════════════════════════════════════
#  IV FETCHING
# ═══════════════════════════════════════════════════════════════════════════

def fetch_iv(ticker_str, cache_dir=None):
    """ATM call IV — target ~30-day expiry for butterfly-relevant IV."""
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
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
            days = (exp_date - today).days
            if days < 7:
                continue
            if abs(days - 30) < best_diff:
                best_diff = abs(days - 30)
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
        if iv < 5:
            return None
        return round(iv, 1)
    except Exception:
        return None


def fetch_butterfly_trade(ticker_str, iv_pct, target_dte=30, cache_dir=None):
    """
    Find ATM butterfly strikes on the ~30-day expiry.
    Butterfly = buy 1 lower, sell 2 ATM, buy 1 upper (all calls or all puts).
    Wing width is typically $5 or $2.50 depending on stock price.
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

        today = datetime.now().date()
        target_exp, best_diff = None, 9999
        for exp_str in expirations:
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
            days = (exp_date - today).days
            if days < 7:
                continue
            if abs(days - target_dte) < best_diff:
                best_diff = abs(days - target_dte)
                target_exp = exp_str
        if target_exp is None:
            return None

        exp_date = datetime.strptime(target_exp, "%Y-%m-%d").date()
        dte = (exp_date - today).days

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

        # Find ATM strike (center of butterfly)
        atm_idx = calls["dist"].idxmin()
        center_strike = float(calls.loc[atm_idx, "strike"])

        # Wing width: pick sensible width based on price
        if spot < 25:
            wing = 1.0
        elif spot < 50:
            wing = 2.5
        elif spot < 200:
            wing = 5.0
        elif spot < 500:
            wing = 10.0
        else:
            wing = 20.0

        lower_strike = center_strike - wing
        upper_strike = center_strike + wing

        # Find the actual strikes closest to our targets
        def find_strike(target):
            calls_copy = calls.copy()
            calls_copy["sdist"] = abs(calls_copy["strike"] - target)
            idx = calls_copy["sdist"].idxmin()
            return calls_copy.loc[idx]

        lower = find_strike(lower_strike)
        center = calls.loc[atm_idx]
        upper = find_strike(upper_strike)

        lower_ask = float(lower.get("ask", 0)) or float(lower.get("lastPrice", 0))
        center_bid = float(center.get("bid", 0)) or float(center.get("lastPrice", 0))
        upper_ask = float(upper.get("ask", 0)) or float(upper.get("lastPrice", 0))

        # Butterfly cost = buy lower + buy upper - 2 * sell center
        debit = lower_ask + upper_ask - 2 * center_bid
        if debit <= 0:
            debit = 0.01

        actual_wing = float(center["strike"]) - float(lower["strike"])
        max_profit = actual_wing - debit if actual_wing > 0 else 0
        risk_reward = round(max_profit / debit, 1) if debit > 0 else 0

        return {
            "lower_strike": round(float(lower["strike"]), 2),
            "center_strike": round(float(center["strike"]), 2),
            "upper_strike": round(float(upper["strike"]), 2),
            "debit": round(debit, 2),
            "max_profit": round(max_profit, 2),
            "risk_reward": risk_reward,
            "dte": dte,
            "expiry": target_exp,
            "wing_width": round(actual_wing, 2),
        }

    except Exception:
        return None


def fetch_earnings_dte(ticker_str, cache_dir=None):
    """Fetch days-to-next-earnings. Earnings = vol event = bad for butterflies."""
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
#  SCORING — optimized for FLATNESS / range-bound candidates
# ═══════════════════════════════════════════════════════════════════════════

def butterfly_score(row):
    """
    Score 0-100. Higher = better butterfly candidate (flatter, tighter range).

    Weights (max swing):
      ADX level:        +25/-10  (35pt) — THE dominant signal for no-trend
      ADX derivative:   +10/-5   (15pt) — trend weakening = even better
      BB width:         +15/-5   (20pt) — tight Bollinger = compressed range
      Range tightness:  +12/-3   (15pt) — narrow high-low channel
      RSI neutrality:   +8/-5    (13pt) — RSI near 50 = balanced
      IV vs RV:         +10/-3   (13pt) — sell rich IV, buy cheap RV
      Earnings:         0/-20    (20pt) — earnings kill butterflies
    """
    score = 45  # baseline

    # ── ADX LEVEL (strongest signal — low ADX = no trend) ──
    adx = row.get("adx", 25)
    if adx < 15:
        score += 25
    elif adx < 20:
        score += 18
    elif adx < 25:
        score += 10
    elif adx < 30:
        score += 0
    elif adx < 40:
        score -= 5
    else:
        score -= 10

    # ── ADX DERIVATIVE (falling ADX = trend weakening) ──
    adx_slope = row.get("adx_slope", 0)
    if adx_slope < -2:
        score += 10
    elif adx_slope < -0.5:
        score += 6
    elif adx_slope < 0:
        score += 3
    elif adx_slope > 2:
        score -= 5
    elif adx_slope > 0.5:
        score -= 2

    # ── BOLLINGER BAND WIDTH (tighter = better) ──
    bbw = row.get("bb_width", 10)
    bbw_pctile = row.get("bb_width_pctile", 50)
    if bbw_pctile < 10:
        score += 15
    elif bbw_pctile < 25:
        score += 10
    elif bbw_pctile < 40:
        score += 5
    elif bbw_pctile > 80:
        score -= 5

    # ── RANGE TIGHTNESS (20-day high-low range as % of price) ──
    range_20 = row.get("range_20d_pct", 10)
    if range_20 < 5:
        score += 12
    elif range_20 < 8:
        score += 8
    elif range_20 < 12:
        score += 4
    elif range_20 > 20:
        score -= 3

    # ── RSI NEUTRALITY (near 50 = perfectly balanced) ──
    rsi = row.get("RSI_14", 50)
    rsi_dist = abs(rsi - 50)
    if rsi_dist < 5:
        score += 8
    elif rsi_dist < 10:
        score += 5
    elif rsi_dist < 15:
        score += 2
    elif rsi_dist > 25:
        score -= 5

    # ── IV vs REALIZED VOL (sell rich IV via butterfly) ──
    iv = row.get("iv")
    rv = row.get("realized_vol_20")
    if iv is not None and rv is not None and rv > 0:
        iv_rv_ratio = iv / rv
        if iv_rv_ratio > 1.5:
            score += 10
        elif iv_rv_ratio > 1.2:
            score += 6
        elif iv_rv_ratio > 1.0:
            score += 3
        elif iv_rv_ratio < 0.8:
            score -= 3

    # ── EARNINGS PROXIMITY (vol event = butterfly killer) ──
    earnings_dte = row.get("earnings_dte")
    if earnings_dte is not None:
        if earnings_dte <= 5:
            score -= 20
        elif earnings_dte <= 10:
            score -= 15
        elif earnings_dte <= 21:
            score -= 8
        elif earnings_dte <= 30:
            score -= 3

    return max(0, min(100, score))


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def fetch_and_analyze(watchlist_items, period="9mo", skip_iv=False,
                      skip_earnings=False,
                      min_price=None, max_price=None, cache_dir=None):
    source = "cache" if cache_dir else "yfinance"
    print(f"Fetching data for {len(watchlist_items)} tickers (source: {source})...")

    results = []
    chart_data = {}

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

            # ── ADX + DI ──
            adx_series, plus_di, minus_di = compute_adx(df)
            adx_val = float(adx_series.iloc[-1]) if not np.isnan(adx_series.iloc[-1]) else 25.0
            plus_di_val = float(plus_di.iloc[-1]) if not np.isnan(plus_di.iloc[-1]) else 0
            minus_di_val = float(minus_di.iloc[-1]) if not np.isnan(minus_di.iloc[-1]) else 0

            # ADX derivative (slope over 5 days)
            adx_5d_ago = float(adx_series.iloc[-6]) if len(adx_series) > 6 and not np.isnan(adx_series.iloc[-6]) else adx_val
            adx_slope = adx_val - adx_5d_ago

            # ADX acceleration (change in slope)
            adx_10d_ago = float(adx_series.iloc[-11]) if len(adx_series) > 11 and not np.isnan(adx_series.iloc[-11]) else adx_5d_ago
            adx_slope_prev = adx_5d_ago - adx_10d_ago
            adx_accel = adx_slope - adx_slope_prev

            # ── Bollinger Band Width ──
            bb_width, bb_ma, bb_upper, bb_lower = compute_bollinger_width(close)
            bbw_val = float(bb_width.iloc[-1]) if not np.isnan(bb_width.iloc[-1]) else 10.0
            bbw_series = bb_width.dropna()
            bbw_pctile = float((bbw_series < bbw_val).sum() / len(bbw_series) * 100) if len(bbw_series) > 20 else 50.0

            # ── Range tightness ──
            range_10 = compute_range_pct(df, 10)
            range_20 = compute_range_pct(df, 20)
            range_30 = compute_range_pct(df, 30)
            range_10_val = float(range_10.iloc[-1]) if not np.isnan(range_10.iloc[-1]) else 10.0
            range_20_val = float(range_20.iloc[-1]) if not np.isnan(range_20.iloc[-1]) else 15.0
            range_30_val = float(range_30.iloc[-1]) if not np.isnan(range_30.iloc[-1]) else 20.0

            # ── RSI ──
            df["RSI_14"] = compute_rsi(close)
            rsi_val = float(df["RSI_14"].iloc[-1])

            # ── Realized Vol ──
            rv_20 = compute_realized_vol(close, 20)
            rv_20_val = float(rv_20.iloc[-1]) if not np.isnan(rv_20.iloc[-1]) else None

            # ── MAs ──
            df["MA_20"] = close.rolling(20).mean()
            df["MA_50"] = close.rolling(50).mean()
            ma20_val = float(df["MA_20"].iloc[-1]) if not np.isnan(df["MA_20"].iloc[-1]) else price
            ma50_val = float(df["MA_50"].iloc[-1]) if not np.isnan(df["MA_50"].iloc[-1]) else price
            dist_50ma = ((price - ma50_val) / ma50_val) * 100

            # ── ATR ──
            atr_series = compute_atr(df)
            atr_val = float(atr_series.iloc[-1]) if not np.isnan(atr_series.iloc[-1]) else price * 0.02
            atr_pct = (atr_val / price) * 100

            # ── Ichimoku (for chart) ──
            tenkan, kijun, senkou_a, senkou_b = compute_ichimoku(df)
            df["tenkan"], df["kijun"] = tenkan, kijun
            df["senkou_a"], df["senkou_b"] = senkou_a, senkou_b
            sa = float(senkou_a.iloc[-1]) if not np.isnan(senkou_a.iloc[-1]) else price
            sb = float(senkou_b.iloc[-1]) if not np.isnan(senkou_b.iloc[-1]) else price

            # ── Fibonacci ──
            fib_levels = compute_fibonacci_levels(df)

            # ── IV + butterfly trade ──
            iv = fetch_iv(ticker, cache_dir=cache_dir) if not skip_iv else None
            trade = fetch_butterfly_trade(ticker, iv, cache_dir=cache_dir) if not skip_iv else None

            # IV vs RV ratio
            iv_rv_ratio = None
            if iv is not None and rv_20_val is not None and rv_20_val > 0:
                iv_rv_ratio = round(iv / rv_20_val, 2)

            # ── Earnings ──
            earnings_dte, earnings_date = fetch_earnings_dte(ticker, cache_dir=cache_dir) if not skip_earnings else (None, None)

            # ── ADX series for chart ──
            df["ADX"] = adx_series
            df["BB_upper"] = bb_upper
            df["BB_lower"] = bb_lower
            df["BB_ma"] = bb_ma

            row = {
                "ticker": ticker, "sector": sector, "notes": notes,
                "price": price, "RSI_14": rsi_val,
                "adx": round(adx_val, 1),
                "adx_slope": round(adx_slope, 2),
                "adx_accel": round(adx_accel, 2),
                "plus_di": round(plus_di_val, 1),
                "minus_di": round(minus_di_val, 1),
                "bb_width": round(bbw_val, 2),
                "bb_width_pctile": round(bbw_pctile, 1),
                "range_10d_pct": round(range_10_val, 1),
                "range_20d_pct": round(range_20_val, 1),
                "range_30d_pct": round(range_30_val, 1),
                "realized_vol_20": round(rv_20_val, 1) if rv_20_val else None,
                "atr_pct": round(atr_pct, 2),
                "dist_50ma_pct": round(dist_50ma, 1),
                "iv": iv,
                "iv_rv_ratio": iv_rv_ratio,
                "trade": trade,
                "earnings_dte": earnings_dte,
                "earnings_date": earnings_date,
                "fib_levels": fib_levels,
            }
            row["score"] = butterfly_score(row)
            results.append(row)

            # ── Chart data ──
            cdf = df.tail(150).copy()
            chart_data[ticker] = {
                "dates": [d.strftime("%Y-%m-%d") for d in cdf.index],
                "open": [round(float(x), 2) for x in cdf["Open"]],
                "high": [round(float(x), 2) for x in cdf["High"]],
                "low": [round(float(x), 2) for x in cdf["Low"]],
                "close": [round(float(x), 2) for x in cdf["Close"]],
                "volume": [int(x) for x in cdf["Volume"]],
                "rsi": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["RSI_14"]],
                "adx": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["ADX"]],
                "bb_upper": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["BB_upper"]],
                "bb_lower": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["BB_lower"]],
                "bb_ma": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["BB_ma"]],
                "tenkan": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["tenkan"]],
                "kijun": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["kijun"]],
                "senkou_a": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["senkou_a"]],
                "senkou_b": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["senkou_b"]],
                "ma20": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["MA_20"]],
                "ma50": [round(float(x), 2) if not np.isnan(x) else None for x in cdf["MA_50"]],
                "fib_levels": {k: round(v, 2) for k, v in fib_levels.items()},
                "score": row["score"], "iv": iv,
                "trade": trade,
                "earnings_dte": earnings_dte,
                "earnings_date": earnings_date,
            }

            iv_s = f"IV:{iv:.0f}%" if iv else "IV:—"
            adx_s = f"ADX:{adx_val:.1f}"
            rng_s = f"Rng20:{range_20_val:.1f}%"
            ern_s = f"ERN:{earnings_dte}d" if earnings_dte is not None and earnings_dte <= 14 else ""
            print(f"OK (score:{row['score']}  {adx_s}  {iv_s}  {rng_s}  {ern_s})")

        except Exception as e:
            print(f"ERROR: {e}")

    results.sort(key=lambda x: x["score"], reverse=True)
    return results, chart_data


# ═══════════════════════════════════════════════════════════════════════════
#  HTML DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════

def generate_html(results, chart_data):
    table_json = json.dumps([{
        "ticker": r["ticker"], "sector": r.get("sector", ""),
        "notes": r.get("notes", ""),
        "price": round(r["price"], 2), "score": r["score"],
        "adx": r["adx"],
        "adxSlope": r["adx_slope"],
        "adxAccel": r["adx_accel"],
        "plusDi": r["plus_di"], "minusDi": r["minus_di"],
        "bbWidth": r["bb_width"],
        "bbPctile": r["bb_width_pctile"],
        "range10": r["range_10d_pct"],
        "range20": r["range_20d_pct"],
        "range30": r["range_30d_pct"],
        "rsi": round(r["RSI_14"], 1),
        "rv20": r["realized_vol_20"],
        "atrPct": r["atr_pct"],
        "iv": r["iv"],
        "ivRvRatio": r["iv_rv_ratio"],
        "trade": r.get("trade"),
        "earningsDte": r.get("earnings_dte"),
        "earningsDate": r.get("earnings_date"),
    } for r in results])

    charts_json = json.dumps(chart_data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Butterfly Spread Scanner v1</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
  :root {{
    --bg: #0a0a0f; --surface: #12121a; --surface2: #1a1a26;
    --border: #2a2a3a; --text: #e0e0e8; --text-dim: #7a7a8e;
    --green: #00e676; --green-dim: #00e67633;
    --red: #ff5252; --red-dim: #ff525233;
    --amber: #ffab40; --amber-dim: #ffab4033;
    --blue: #448aff; --purple: #b388ff; --cyan: #18ffff;
    --teal: #64ffda; --teal-dim: #64ffda33;
  }}
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:var(--bg); color:var(--text); font-family:'JetBrains Mono',monospace; font-size:13px; overflow-x:hidden; }}

  .header {{ padding:12px 20px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:var(--surface); flex-wrap:wrap; gap:8px; }}
  .header h1 {{ font-family:'Space Grotesk',sans-serif; font-size:18px; font-weight:700; color:var(--teal); letter-spacing:-0.5px; }}
  .header .subtitle {{ font-size:11px; color:var(--text-dim); margin-left:10px; }}
  .header .meta {{ color:var(--text-dim); font-size:11px; }}

  .layout {{ display:grid; grid-template-columns:720px 1fr; height:calc(100vh - 60px); }}

  .table-panel {{ border-right:1px solid var(--border); overflow-y:auto; display:flex; flex-direction:column; }}
  .table-panel::-webkit-scrollbar {{ width:4px; }}
  .table-panel::-webkit-scrollbar-thumb {{ background:var(--border); border-radius:2px; }}

  .filter-bar {{ position:sticky; top:0; z-index:10; background:var(--surface); padding:7px 10px; border-bottom:1px solid var(--border); display:flex; gap:5px; align-items:center; flex-wrap:wrap; }}
  .filter-bar input[type="text"] {{ width:110px; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:4px 7px; border-radius:4px; font-family:inherit; font-size:11px; outline:none; }}
  .filter-bar input[type="text"]:focus {{ border-color:var(--teal); }}
  .range-filter {{ display:flex; align-items:center; gap:2px; font-size:10px; color:var(--text-dim); }}
  .range-filter input[type="number"] {{ width:52px; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:4px 4px; border-radius:3px; font-family:inherit; font-size:11px; outline:none; -moz-appearance:textfield; }}
  .range-filter input[type="number"]::-webkit-outer-spin-button,
  .range-filter input[type="number"]::-webkit-inner-spin-button {{ -webkit-appearance:none; }}
  .range-filter input:focus {{ border-color:var(--teal); }}
  .filter-btn {{ background:var(--surface2); border:1px solid var(--border); color:var(--text-dim); padding:4px 7px; border-radius:4px; cursor:pointer; font-family:inherit; font-size:10px; white-space:nowrap; }}
  .filter-btn:hover {{ color:var(--text); border-color:var(--text-dim); }}
  .filter-btn.active {{ color:var(--teal); border-color:var(--teal); }}
  .filter-sep {{ width:1px; height:18px; background:var(--border); }}

  table {{ width:100%; border-collapse:collapse; }}
  thead th {{ position:sticky; top:38px; background:var(--surface); padding:5px 5px; text-align:left; font-size:9px; font-weight:600; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; border-bottom:1px solid var(--border); cursor:pointer; user-select:none; white-space:nowrap; }}
  thead th:hover {{ color:var(--text); }}
  thead th.sorted {{ color:var(--teal); }}
  tbody tr {{ border-bottom:1px solid var(--border); cursor:pointer; transition:background 0.15s; }}
  tbody tr:hover {{ background:var(--surface2); }}
  tbody tr.selected {{ background:var(--teal-dim); }}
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
  .pill-teal {{ background:var(--teal-dim); color:var(--teal); }}

  .chart-panel {{ display:flex; flex-direction:column; overflow:hidden; }}
  .chart-header {{ padding:10px 20px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; background:var(--surface); }}
  .chart-ticker {{ font-family:'Space Grotesk',sans-serif; font-size:22px; font-weight:700; }}
  .chart-price {{ font-size:18px; margin-left:12px; color:var(--text-dim); }}
  .chart-nav {{ display:flex; gap:8px; }}
  .chart-nav button {{ background:var(--surface2); border:1px solid var(--border); color:var(--text); padding:6px 14px; border-radius:4px; cursor:pointer; font-family:inherit; font-size:12px; font-weight:500; }}
  .chart-nav button:hover {{ border-color:var(--teal); color:var(--teal); }}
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
    <h1>BUTTERFLY SPREAD SCANNER</h1>
    <span class="subtitle">Range-bound stocks for butterfly spreads</span>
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
        <span>ADX&lt;</span>
        <input type="number" id="adxMax" placeholder="Max" value="">
      </div>
      <div class="filter-sep"></div>
      <button class="filter-btn" id="topBtn" onclick="toggleFilter('top10')">Top 10</button>
      <button class="filter-btn" id="flatBtn" onclick="toggleFilter('flat')" title="ADX < 20">Very Flat</button>
      <button class="filter-btn" id="squeezeBtn" onclick="toggleFilter('squeeze')" title="BB width bottom 25%">BB Squeeze</button>
      <button class="filter-btn" id="richIvBtn" onclick="toggleFilter('richiv')" title="IV/RV > 1.2">Rich IV</button>
      <button class="filter-btn" id="noErnBtn" onclick="toggleFilter('noern')" title="No earnings within 14 days">No Earnings</button>
    </div>
    <table>
      <thead><tr>
        <th onclick="sortTable('ticker')">Ticker</th>
        <th onclick="sortTable('score')" class="sorted">Score</th>
        <th onclick="sortTable('price')">Price</th>
        <th onclick="sortTable('adx')" title="Average Directional Index">ADX</th>
        <th onclick="sortTable('adxSlope')" title="ADX 5-day change">ADX&prime;</th>
        <th onclick="sortTable('bbWidth')" title="Bollinger Band Width">BBW</th>
        <th onclick="sortTable('range20')" title="20-day high-low range %">Rng20</th>
        <th onclick="sortTable('rsi')">RSI</th>
        <th onclick="sortTable('iv')">IV%</th>
        <th onclick="sortTable('ivRvRatio')" title="IV / Realized Vol ratio">IV/RV</th>
        <th onclick="sortTable('earningsDte')" title="Days until earnings">ERN</th>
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
      <div class="legend-item" data-layer="bb" onclick="toggleLayer('bb')"><div class="legend-dot" style="background:var(--teal);"></div>Bollinger Bands</div>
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

let sortCol='score', sortDir=-1, selectedTicker=null, selectedIdx=-1;
let activeFilters=new Set(), filteredData=[...tableData];
let layers={{bb:true,ichimoku:false,fib:true,ma:true,volume:true}};

document.getElementById('tickerCount').textContent = tableData.length;

function getFilters() {{
  return {{
    search: document.getElementById('searchInput').value.toUpperCase(),
    priceMin: parseFloat(document.getElementById('priceMin').value) || null,
    priceMax: parseFloat(document.getElementById('priceMax').value) || null,
    adxMax: parseFloat(document.getElementById('adxMax').value) || null,
  }};
}}

function applyFilters(data) {{
  const f = getFilters();
  if (f.search) data = data.filter(r => r.ticker.includes(f.search) || (r.sector||'').toUpperCase().includes(f.search));
  if (f.priceMin !== null) data = data.filter(r => r.price >= f.priceMin);
  if (f.priceMax !== null) data = data.filter(r => r.price <= f.priceMax);
  if (f.adxMax !== null) data = data.filter(r => r.adx <= f.adxMax);
  if (activeFilters.has('flat')) data = data.filter(r => r.adx < 20);
  if (activeFilters.has('squeeze')) data = data.filter(r => r.bbPctile < 25);
  if (activeFilters.has('richiv')) data = data.filter(r => r.ivRvRatio !== null && r.ivRvRatio > 1.2);
  if (activeFilters.has('noern')) data = data.filter(r => r.earningsDte === null || r.earningsDte === undefined || r.earningsDte > 14);
  data.sort((a,b) => {{ let av=a[sortCol]??-9999, bv=b[sortCol]??-9999; return (av>bv?1:av<bv?-1:0)*sortDir; }});
  if (activeFilters.has('top10')) data = data.slice(0,10);
  return data;
}}

function adxColor(v) {{ return v < 20 ? 'var(--green)' : v < 25 ? 'var(--teal)' : v < 30 ? 'var(--amber)' : 'var(--red)'; }}
function rsiNeutralColor(v) {{ const d = Math.abs(v-50); return d < 10 ? 'var(--green)' : d < 20 ? 'var(--amber)' : 'var(--red)'; }}

function renderTable() {{
  filteredData = applyFilters([...tableData]);
  document.getElementById('tableBody').innerHTML = filteredData.map((r,i) => {{
    const ernCol = r.earningsDte===null||r.earningsDte===undefined?'var(--text-dim)':r.earningsDte<=7?'var(--red)':r.earningsDte<=14?'var(--amber)':'var(--green)';
    const ernTxt = r.earningsDte===null||r.earningsDte===undefined?'—':(r.earningsDte<=7?'⚠':'')+r.earningsDte+'d';
    const ernTitle = r.earningsDate?'Next earnings: '+r.earningsDate:'No earnings date';
    const ivrvCol = r.ivRvRatio===null?'var(--text-dim)':r.ivRvRatio>1.3?'var(--green)':r.ivRvRatio>1.0?'var(--teal)':'var(--amber)';
    return `
    <tr class="${{r.ticker===selectedTicker?'selected':''}}" onclick="selectTicker('${{r.ticker}}',${{i}})" id="row-${{r.ticker}}">
      <td class="ticker-cell">${{r.ticker}}${{r.sector?'<br><span style="font-size:8px;color:var(--text-dim);font-weight:400">'+r.sector+'</span>':''}}</td>
      <td class="num"><div class="score-bar"><span>${{r.score}}</span><div class="bar"><div class="fill" style="width:${{r.score}}%;background:${{r.score>=70?'var(--green)':r.score>=50?'var(--amber)':'var(--red)'}}"></div></div></div></td>
      <td class="num">${{r.price.toFixed(2)}}</td>
      <td class="num" style="color:${{adxColor(r.adx)}}">${{r.adx.toFixed(1)}}</td>
      <td class="num" style="color:${{r.adxSlope<0?'var(--green)':'var(--red)'}}">${{r.adxSlope>0?'+':''}}​${{r.adxSlope.toFixed(1)}}</td>
      <td class="num" title="BB width percentile: ${{r.bbPctile.toFixed(0)}}%">${{r.bbWidth.toFixed(1)}}</td>
      <td class="num" style="color:${{r.range20<8?'var(--green)':r.range20<15?'var(--amber)':'var(--red)'}}">${{r.range20.toFixed(1)}}%</td>
      <td class="num" style="color:${{rsiNeutralColor(r.rsi)}}">${{r.rsi.toFixed(0)}}</td>
      <td class="num" style="color:${{r.iv===null?'var(--text-dim)':r.iv>=50?'var(--green)':r.iv>=30?'var(--amber)':'var(--text)'}}">${{r.iv!==null?r.iv.toFixed(0)+'%':'—'}}</td>
      <td class="num" style="color:${{ivrvCol}}">${{r.ivRvRatio!==null?r.ivRvRatio.toFixed(2)+'x':'—'}}</td>
      <td class="num" style="color:${{ernCol}}" title="${{ernTitle}}">${{ernTxt}}</td>
    </tr>
  `;}}).join('');
}}

function sortTable(col) {{
  if (sortCol===col) sortDir*=-1; else {{ sortCol=col; sortDir=col==='ticker'?1:(col==='adx'||col==='bbWidth'||col==='range20'?1:-1); }}
  document.querySelectorAll('th').forEach(t=>t.classList.remove('sorted'));
  event.target.classList.add('sorted');
  renderTable();
}}

function toggleFilter(name) {{
  activeFilters.has(name)?activeFilters.delete(name):activeFilters.add(name);
  document.getElementById('topBtn').classList.toggle('active',activeFilters.has('top10'));
  document.getElementById('flatBtn').classList.toggle('active',activeFilters.has('flat'));
  document.getElementById('squeezeBtn').classList.toggle('active',activeFilters.has('squeeze'));
  document.getElementById('richIvBtn').classList.toggle('active',activeFilters.has('richiv'));
  document.getElementById('noErnBtn').classList.toggle('active',activeFilters.has('noern'));
  renderTable();
}}

['searchInput','priceMin','priceMax','adxMax'].forEach(id=>document.getElementById(id).addEventListener('input',renderTable));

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
  const ivrvS=info.ivRvRatio!==null?info.ivRvRatio.toFixed(2)+'x':'—';
  const ivrvC=info.ivRvRatio===null?'var(--text-dim)':info.ivRvRatio>1.3?'var(--green)':info.ivRvRatio>1.0?'var(--teal)':'var(--amber)';
  const tradeStr=info.trade?'$'+info.trade.lower_strike+' / $'+info.trade.center_strike+' / $'+info.trade.upper_strike+' ('+info.trade.dte+'d)':'—';
  const tradeDebit=info.trade?'$'+info.trade.debit.toFixed(2):'—';
  const tradeRR=info.trade?info.trade.risk_reward.toFixed(1)+'x':'—';
  const ernC=info.earningsDte===null||info.earningsDte===undefined?'var(--text-dim)':info.earningsDte<=7?'var(--red)':info.earningsDte<=14?'var(--amber)':'var(--green)';
  const ernS=info.earningsDte===null||info.earningsDte===undefined?'—':(info.earningsDte<=7?'⚠ ':'')+info.earningsDte+'d';
  const ernTitle=info.earningsDate?'Next earnings: '+info.earningsDate:'no earnings date';
  const ernWarnBlock=(info.earningsDte!==null&&info.earningsDte!==undefined&&info.earningsDte<=14)
    ? `<div style="padding:6px 20px;background:var(--red-dim);border-bottom:1px solid var(--red);color:var(--red);font-size:11px;font-weight:600;">⚠  EARNINGS IN ${{info.earningsDte}}d (${{info.earningsDate}}) — vol event destroys butterfly thesis. Avoid or wait until post-print.</div>`
    : '';
  document.getElementById('chartStats').innerHTML = ernWarnBlock + `
    <div style="display:flex;gap:12px;padding:7px 20px;flex-wrap:wrap;">
    <div class="stat-item"><span class="stat-label">Score</span><span class="stat-value" style="color:${{info.score>=70?'var(--green)':info.score>=50?'var(--amber)':'var(--red)'}}">${{info.score}}</span></div>
    <div class="stat-item"><span class="stat-label">ADX</span><span class="stat-value" style="color:${{adxColor(info.adx)}}">${{info.adx.toFixed(1)}}</span></div>
    <div class="stat-item"><span class="stat-label">ADX′</span><span class="stat-value" style="color:${{info.adxSlope<0?'var(--green)':'var(--red)'}}">${{info.adxSlope>0?'+':''}}​${{info.adxSlope.toFixed(2)}}</span></div>
    <div class="stat-item"><span class="stat-label">ADX″</span><span class="stat-value" style="color:${{info.adxAccel<0?'var(--green)':'var(--red)'}}">${{info.adxAccel>0?'+':''}}​${{info.adxAccel.toFixed(2)}}</span></div>
    <div class="stat-item"><span class="stat-label">BB Width</span><span class="stat-value">${{info.bbWidth.toFixed(1)}} <span style="font-size:9px;color:var(--text-dim)">(${{info.bbPctile.toFixed(0)}}%ile)</span></span></div>
    <div class="stat-item"><span class="stat-label">20d Range</span><span class="stat-value" style="color:${{info.range20<8?'var(--green)':info.range20<15?'var(--amber)':'var(--red)'}}">${{info.range20.toFixed(1)}}%</span></div>
    <div class="stat-item"><span class="stat-label">RSI</span><span class="stat-value" style="color:${{rsiNeutralColor(info.rsi)}}">${{info.rsi.toFixed(0)}}</span></div>
    <div class="stat-item"><span class="stat-label">IV</span><span class="stat-value" style="color:${{ivC}}">${{ivS}}</span></div>
    <div class="stat-item"><span class="stat-label">IV/RV</span><span class="stat-value" style="color:${{ivrvC}}">${{ivrvS}}</span></div>
    <div class="stat-item"><span class="stat-label">Butterfly</span><span class="stat-value" style="font-size:11px;color:var(--cyan)">${{tradeStr}}</span></div>
    <div class="stat-item"><span class="stat-label">Debit</span><span class="stat-value" style="color:var(--amber)">${{tradeDebit}}</span></div>
    <div class="stat-item"><span class="stat-label">R:R</span><span class="stat-value" style="color:var(--green)">${{tradeRR}}</span></div>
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
  if(layers.bb){{ d.bb_upper.forEach(v=>{{if(v!==null)ap.push(v);}}); d.bb_lower.forEach(v=>{{if(v!==null)ap.push(v);}}); }}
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

  // Bollinger Bands — teal fill
  if(layers.bb){{
    for(let i=1;i<n;i++){{ const bu=d.bb_upper[i],bl=d.bb_lower[i],bup=d.bb_upper[i-1],blp=d.bb_lower[i-1]; if(bu===null||bl===null||bup===null||blp===null)continue; ctx.fillStyle='rgba(100,255,218,0.06)'; ctx.beginPath();ctx.moveTo(xS(i-1),yS(bup));ctx.lineTo(xS(i),yS(bu));ctx.lineTo(xS(i),yS(bl));ctx.lineTo(xS(i-1),yS(blp));ctx.closePath();ctx.fill(); }}
    const dL=(arr,clr,w)=>{{ ctx.strokeStyle=clr;ctx.lineWidth=w||1;ctx.beginPath();let s=false;for(let i=0;i<n;i++){{if(arr[i]===null){{s=false;continue;}}if(!s){{ctx.moveTo(xS(i),yS(arr[i]));s=true;}}else ctx.lineTo(xS(i),yS(arr[i]));}}ctx.stroke(); }};
    dL(d.bb_upper,'rgba(100,255,218,0.5)',1);
    dL(d.bb_lower,'rgba(100,255,218,0.5)',1);
    dL(d.bb_ma,'rgba(100,255,218,0.3)',1);
  }}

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

  // Butterfly strike lines (if trade exists)
  if(d.trade){{
    const strikes=[d.trade.lower_strike, d.trade.center_strike, d.trade.upper_strike];
    const colors=['rgba(100,255,218,0.4)','rgba(100,255,218,0.8)','rgba(100,255,218,0.4)'];
    const labels=['Lower','Center','Upper'];
    strikes.forEach((s,idx)=>{{
      const y=yS(s); if(y<mt||y>mt+ch)return;
      ctx.strokeStyle=colors[idx];ctx.lineWidth=idx===1?2:1;ctx.setLineDash([6,4]);ctx.beginPath();ctx.moveTo(ml,y);ctx.lineTo(W-mr,y);ctx.stroke();ctx.setLineDash([]);
      ctx.fillStyle='rgba(100,255,218,0.8)';ctx.font=(idx===1?'bold ':'')+' 10px JetBrains Mono';ctx.textAlign='left';ctx.fillText(labels[idx]+' $'+s.toFixed(2),ml+5,y-4);
    }});
  }}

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
        description="Butterfly Spread Scanner v1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
WHAT THIS SCANNER FINDS:
  Stocks stuck in tight ranges — low ADX, narrow Bollinger Bands,
  compressed price channels — ideal for butterfly spreads that profit
  when price stays near a center strike at expiration.

WATCHLIST FORMATS:
  .txt    one ticker per line (# for comments)
  .csv    column named 'ticker' or 'symbol' (+ optional sector, notes)
  .yaml   flat list or dict with 'tickers' key

EXAMPLES:
  %(prog)s                                 # default watchlist
  %(prog)s -w my_tickers.yaml              # custom YAML
  %(prog)s -w universe.yaml --skip-iv      # skip IV (faster)
  %(prog)s --min-price 20 --max-price 500  # price filter
        """,
    )
    parser.add_argument("--watchlist", "-w", help="Watchlist file (.txt, .csv, .yaml)")
    parser.add_argument("--period", "-p", default="9mo", help="Data period (default: 9mo)")
    parser.add_argument("--output", "-o", default="butterfly_dashboard.html")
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

    results, chart_data = fetch_and_analyze(
        items, args.period, skip_iv=args.skip_iv,
        skip_earnings=args.skip_earnings,
        min_price=args.min_price, max_price=args.max_price,
        cache_dir=cache_d,
    )

    if not results:
        print("No results. Check your internet connection or watchlist.")
        sys.exit(1)

    html = generate_html(results, chart_data)
    with open(args.output, "w") as f:
        f.write(html)

    print(f"\n{'='*70}")
    print(f"  Dashboard: {args.output}")
    print(f"{'='*70}")

    print(f"\n  TOP 10 BUTTERFLY CANDIDATES:")
    print(f"  {'#':<3} {'Ticker':<7} {'Score':<6} {'Price':<9} {'ADX':<6} {'ADX′':<7} {'BBW':<7} {'Rng20':<7} {'RSI':<5} {'IV/RV':<7} {'ERN':<7}")
    print(f"  {'-'*80}")
    for i, r in enumerate(results[:10]):
        ivrv_s = f"{r['iv_rv_ratio']:.2f}x" if r.get("iv_rv_ratio") else "—"
        ern_s = f"{r.get('earnings_dte')}d⚠" if r.get('earnings_dte') is not None and r['earnings_dte'] <= 14 else (f"{r['earnings_dte']}d" if r.get('earnings_dte') is not None else "—")
        print(f"  {i+1:<3} {r['ticker']:<7} {r['score']:<6} ${r['price']:<8.2f} {r['adx']:<6.1f} {r['adx_slope']:<+6.1f} {r['bb_width']:<7.1f} {r['range_20d_pct']:<6.1f}% {r['RSI_14']:<5.0f} {ivrv_s:<7} {ern_s:<7}")

    # Earnings warning
    imminent = [r for r in results[:20] if r.get("earnings_dte") is not None and r["earnings_dte"] <= 14]
    if imminent:
        print(f"\n  ⚠  EARNINGS WARNING: {len(imminent)} top-20 ticker(s) with earnings in ≤14 days:")
        for r in imminent:
            print(f"     {r['ticker']:<6}  earnings in {r['earnings_dte']:>2}d ({r['earnings_date']}) — vol event kills butterfly thesis")


if __name__ == "__main__":
    main()
