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
from scanner_v3_ui import build_lwc_data, render_butterfly_html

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
            if len(df) < 20:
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
            rsi_val = float(df["RSI_14"].iloc[-1]) if np.isfinite(df["RSI_14"].iloc[-1]) else 50.0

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
                "risk_bucket": (item.get("risk_bucket") or "blue_chip").strip().lower(),
                "bucket_label": "Medium Risk" if (item.get("risk_bucket") or "").strip().lower() == "medium_risk" else "Blue Chip",
                "day_change_pct": round(((price / float(close.iloc[-2])) - 1.0) * 100.0, 2) if len(close) >= 2 and float(close.iloc[-2]) > 0 else None,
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

            # ── Chart data (Lightweight Charts v3) ──
            chart_data[ticker] = build_lwc_data(
                df,
                max_bars=260,
                line_cols={
                    "ma20": "MA_20",
                    "ma50": "MA_50",
                    "bb_upper": "BB_upper",
                    "bb_mid": "BB_ma",
                    "bb_lower": "BB_lower",
                },
            )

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
    return render_butterfly_html(results, chart_data)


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
