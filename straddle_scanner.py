#!/usr/bin/env python3
"""
LONG STRADDLE / LONG VOL SCANNER v1
-------------------------------------
Finds stocks with LOW implied volatility relative to history — the ideal
setup for buying ATM straddles that profit from an IV spike or a big
directional move.

THESIS:
  Buy ATM straddle when IV is in the bottom quartile of its range.
  If IV reverts to its mean OR the stock makes a large move in either
  direction, the straddle profits.  This is the opposite of the butterfly
  scanner (which sells vol).

WHAT "GOOD" LOOKS LIKE:
  - IV Rank low (<25):  options are cheap vs recent history
  - IV Percentile low:  IV near its 1-year floor
  - IV < Realized Vol:  market is under-pricing actual movement
  - BB Squeeze:         price compressed, breakout imminent
  - Pre-earnings sweet spot (7-21 days): IV hasn't expanded yet but will
  - Stock historically makes big 20-day moves

INSTALL:
    pip install yfinance pandas numpy pyyaml

USAGE:
    python straddle_scanner.py                           # default watchlist
    python straddle_scanner.py -w my_tickers.yaml        # YAML watchlist
    python straddle_scanner.py --min-price 20 --max-price 500
    python straddle_scanner.py --skip-iv                 # skip options chain (faster)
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

def compute_adx(df, period=14):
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
    ma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = ma + num_std * std
    lower = ma - num_std * std
    width = ((upper - lower) / ma) * 100
    return width, ma, upper, lower


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_realized_vol(close, window=20):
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


def compute_avg_abs_move(close, window=20):
    """Average absolute % move over rolling window — how much the stock typically moves."""
    abs_ret = (close / close.shift(window) - 1).abs() * 100
    return abs_ret


def compute_volume_surge(volume, short=5, long=20):
    """Ratio of short-term to long-term average volume. > 1.5 = surge."""
    short_avg = volume.rolling(short).mean()
    long_avg = volume.rolling(long).mean()
    ratio = short_avg / long_avg
    return ratio.replace([np.inf, -np.inf], 1.0).fillna(1.0)


# ═══════════════════════════════════════════════════════════════════════════
#  IV FETCHING — MULTI-EXPIRY FOR TERM STRUCTURE
# ═══════════════════════════════════════════════════════════════════════════

def _find_expiry(expirations, target_days, min_days=3):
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


def _fetch_atm_iv_for_expiry(calls, puts, spot):
    """Get ATM IV from calls and puts, return average."""
    ivs = []
    for chain in (calls, puts):
        if chain.empty:
            continue
        c = chain.copy()
        c["dist"] = abs(c["strike"] - spot)
        atm = c.loc[c["dist"].idxmin()]
        iv = float(atm["impliedVolatility"]) * 100
        if 5 < iv < 500:
            ivs.append(iv)
    return round(sum(ivs) / len(ivs), 1) if ivs else None


def fetch_iv_multi(ticker_str, cache_dir=None):
    """
    Fetch IV at two expiries (~14d near-term, ~45d far-term) for term structure.
    Returns dict with iv_near, iv_far, iv_term_ratio, or partial results.
    """
    try:
        if cache_dir:
            opts = load_options(cache_dir, ticker_str)
            if not opts or not opts["expirations"]:
                return {"iv_near": None, "iv_far": None, "iv_term_ratio": None}
            spot = opts["spot"]
            expirations = opts["expirations"]
        else:
            t = yf.Ticker(ticker_str)
            expirations = t.options
            if not expirations:
                return {"iv_near": None, "iv_far": None, "iv_term_ratio": None}
            spot = t.fast_info.get("lastPrice") or t.info.get("regularMarketPrice")

        if spot is None:
            return {"iv_near": None, "iv_far": None, "iv_term_ratio": None}
        spot = float(spot)

        near_exp = _find_expiry(expirations, target_days=14, min_days=7)
        far_exp = _find_expiry(expirations, target_days=45, min_days=20)

        iv_near = iv_far = None
        if near_exp:
            if cache_dir:
                chain_data = opts["chains"].get(near_exp)
                if chain_data:
                    iv_near = _fetch_atm_iv_for_expiry(chain_data["calls"], chain_data["puts"], spot)
            else:
                chain = t.option_chain(near_exp)
                iv_near = _fetch_atm_iv_for_expiry(chain.calls, chain.puts, spot)

        if far_exp:
            if cache_dir:
                chain_data = opts["chains"].get(far_exp)
                if chain_data:
                    iv_far = _fetch_atm_iv_for_expiry(chain_data["calls"], chain_data["puts"], spot)
            else:
                chain = t.option_chain(far_exp)
                iv_far = _fetch_atm_iv_for_expiry(chain.calls, chain.puts, spot)

        iv_term_ratio = None
        if iv_near and iv_far and iv_far > 0:
            iv_term_ratio = round(iv_near / iv_far, 2)

        return {"iv_near": iv_near, "iv_far": iv_far, "iv_term_ratio": iv_term_ratio}
    except Exception:
        return {"iv_near": None, "iv_far": None, "iv_term_ratio": None}


def fetch_iv(ticker_str, cache_dir=None):
    """ATM IV — target ~30-45 day expiry for straddle-relevant IV."""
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
            if abs(days - 38) < best_diff:
                best_diff = abs(days - 38)
                target_exp = exp_str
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


def iv_rank(ticker_str, current_iv, lookback_days=252, cache_dir=None):
    """
    IV rank: percentile of current IV vs trailing realized vol distribution.
    Returns 0-100. Lower = IV is cheap relative to history.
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
        rank = float((rv < current_iv).sum()) / len(rv) * 100
        return round(rank, 1)
    except Exception:
        return None


def iv_percentile(ticker_str, current_iv, cache_dir=None):
    """
    IV percentile: where current IV sits in its 1-year min/max range.
    (current - min) / (max - min) * 100.
    Returns 0-100. Lower = IV near its annual floor.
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
        rv_min = float(rv.min())
        rv_max = float(rv.max())
        if rv_max - rv_min < 1:
            return 50.0
        pctile = (current_iv - rv_min) / (rv_max - rv_min) * 100
        return round(max(0.0, min(100.0, pctile)), 1)
    except Exception:
        return None


def fetch_straddle_trade(ticker_str, iv_pct, target_dte=38, cache_dir=None):
    """
    Find ATM straddle on ~30-45 day expiry.
    Buy 1 ATM call + 1 ATM put.
    Returns strike, debit, breakevens, implied move.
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
            puts = chain_data["puts"]
        else:
            chain = t.option_chain(target_exp)
            calls = chain.calls
            puts = chain.puts

        if calls.empty or puts.empty:
            return None

        calls = calls.copy()
        puts = puts.copy()
        calls["dist"] = abs(calls["strike"] - spot)
        puts["dist"] = abs(puts["strike"] - spot)

        call_atm_idx = calls["dist"].idxmin()
        atm_strike = float(calls.loc[call_atm_idx, "strike"])

        put_match = puts.copy()
        put_match["sdist"] = abs(put_match["strike"] - atm_strike)
        put_atm_idx = put_match["sdist"].idxmin()

        call_row = calls.loc[call_atm_idx]
        put_row = puts.loc[put_atm_idx]

        call_ask = float(call_row.get("ask", 0))
        if call_ask <= 0:
            call_ask = float(call_row.get("lastPrice", 0))
        put_ask = float(put_row.get("ask", 0))
        if put_ask <= 0:
            put_ask = float(put_row.get("lastPrice", 0))

        total_debit = call_ask + put_ask
        if total_debit <= 0:
            return None

        be_upper = atm_strike + total_debit
        be_lower = atm_strike - total_debit
        be_pct = round((total_debit / spot) * 100, 2)
        implied_move_pct = round((total_debit / spot) * 100, 2)

        return {
            "strike": round(atm_strike, 2),
            "call_ask": round(call_ask, 2),
            "put_ask": round(put_ask, 2),
            "debit": round(total_debit, 2),
            "be_upper": round(be_upper, 2),
            "be_lower": round(be_lower, 2),
            "be_pct": be_pct,
            "implied_move_pct": implied_move_pct,
            "dte": dte,
            "expiry": target_exp,
        }

    except Exception:
        return None


def fetch_earnings_dte(ticker_str, cache_dir=None):
    """Fetch days-to-next-earnings. Earnings = catalyst for straddles."""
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
#  SCORING — optimized for LONG VOL / cheap straddle candidates
# ═══════════════════════════════════════════════════════════════════════════

def straddle_score(row):
    """
    Score 0-100. Higher = better long straddle candidate (cheap vol, catalysts).

    Weights (max swing):
      IV Rank:          +25/-15  (40pt) — THE dominant signal (low = cheap)
      IV Percentile:    +10/-8   (18pt) — confirms IV near annual floor
      IV/RV Ratio:      +12/-10  (22pt) — options cheap vs actual movement
      BB Squeeze:       +12/-3   (15pt) — price compressed, breakout imminent
      ADX:              +8/+3    (11pt) — low (coiled) or high (trending) both ok
      Avg Abs Move:     +8/-5    (13pt) — stock actually moves enough
      Earnings:         +15/-3   (18pt) — BONUS (unlike other scanners)
      Breakeven %:      +5/-5    (10pt) — practical: can the stock reach BE?
    """
    score = 40

    # ── IV RANK (most important — low IV rank = cheap options) ──
    ivr = row.get("iv_rank")
    if ivr is not None:
        if ivr < 15:
            score += 25
        elif ivr < 25:
            score += 18
        elif ivr < 35:
            score += 10
        elif ivr < 50:
            score += 3
        elif ivr > 85:
            score -= 15
        elif ivr > 75:
            score -= 10

    # ── IV PERCENTILE (where in 1-year range) ──
    ivp = row.get("iv_pctile")
    if ivp is not None:
        if ivp < 15:
            score += 10
        elif ivp < 25:
            score += 7
        elif ivp < 40:
            score += 3
        elif ivp > 80:
            score -= 8

    # ── IV/RV RATIO (we WANT IV < RV = options cheap vs movement) ──
    iv_rv = row.get("iv_rv_ratio")
    if iv_rv is not None:
        if iv_rv < 0.75:
            score += 12
        elif iv_rv < 0.9:
            score += 8
        elif iv_rv < 1.0:
            score += 4
        elif iv_rv > 1.5:
            score -= 10
        elif iv_rv > 1.3:
            score -= 5

    # ── BOLLINGER BAND SQUEEZE (tight = breakout imminent) ──
    bbp = row.get("bb_width_pctile")
    if bbp is not None:
        if bbp < 10:
            score += 12
        elif bbp < 20:
            score += 8
        elif bbp < 35:
            score += 4
        elif bbp > 80:
            score -= 3

    # ── ADX (low = coiled spring; high = strong trend — both can work) ──
    adx = row.get("adx", 25)
    if adx < 15:
        score += 8
    elif adx < 20:
        score += 5
    elif adx < 25:
        score += 2
    elif adx > 40:
        score += 3

    # ── AVERAGE ABSOLUTE MOVE (stock needs to actually move) ──
    avg_move = row.get("avg_abs_move_20d")
    if avg_move is not None:
        if avg_move > 8:
            score += 8
        elif avg_move > 5:
            score += 5
        elif avg_move > 3:
            score += 2
        elif avg_move < 1.5:
            score -= 5

    # ── EARNINGS PROXIMITY (BONUS for straddles — the catalyst) ──
    earnings_dte = row.get("earnings_dte")
    if earnings_dte is not None:
        if 7 <= earnings_dte <= 21:
            score += 15
        elif 3 <= earnings_dte < 7:
            score += 8
        elif 21 < earnings_dte <= 30:
            score += 5
        elif earnings_dte <= 2:
            score -= 3

    # ── BREAKEVEN % (practical: can the stock realistically reach BE?) ──
    be_pct = row.get("be_pct")
    if be_pct is not None:
        if be_pct < 3:
            score += 5
        elif be_pct < 5:
            score += 3
        elif be_pct > 10:
            score -= 5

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
            adx_5d_ago = float(adx_series.iloc[-6]) if len(adx_series) > 6 and not np.isnan(adx_series.iloc[-6]) else adx_val
            adx_slope = adx_val - adx_5d_ago

            # ── Bollinger Band Width ──
            bb_width, bb_ma, bb_upper, bb_lower = compute_bollinger_width(close)
            bbw_val = float(bb_width.iloc[-1]) if not np.isnan(bb_width.iloc[-1]) else 10.0
            bbw_series = bb_width.dropna()
            bbw_pctile = float((bbw_series < bbw_val).sum() / len(bbw_series) * 100) if len(bbw_series) > 20 else 50.0

            # ── RSI ──
            df["RSI_14"] = compute_rsi(close)
            rsi_val = float(df["RSI_14"].iloc[-1])

            # ── Realized Vol ──
            rv_20 = compute_realized_vol(close, 20)
            rv_20_val = float(rv_20.iloc[-1]) if not np.isnan(rv_20.iloc[-1]) else None

            # ── Average Absolute Move (20d) ──
            avg_move_series = compute_avg_abs_move(close, 20)
            avg_move_val = float(avg_move_series.iloc[-1]) if len(avg_move_series) > 20 and not np.isnan(avg_move_series.iloc[-1]) else None

            # ── Volume Surge ──
            vol_surge = compute_volume_surge(df["Volume"])
            vol_surge_val = float(vol_surge.iloc[-1]) if not np.isnan(vol_surge.iloc[-1]) else 1.0

            # ── MAs ──
            df["MA_20"] = close.rolling(20).mean()
            df["MA_50"] = close.rolling(50).mean()
            ma20_val = float(df["MA_20"].iloc[-1]) if not np.isnan(df["MA_20"].iloc[-1]) else price
            ma50_val = float(df["MA_50"].iloc[-1]) if not np.isnan(df["MA_50"].iloc[-1]) else price

            # ── ATR ──
            atr_series = compute_atr(df)
            atr_val = float(atr_series.iloc[-1]) if not np.isnan(atr_series.iloc[-1]) else price * 0.02
            atr_pct = (atr_val / price) * 100

            # ── Ichimoku (for chart) ──
            tenkan, kijun, senkou_a, senkou_b = compute_ichimoku(df)
            df["tenkan"], df["kijun"] = tenkan, kijun
            df["senkou_a"], df["senkou_b"] = senkou_a, senkou_b

            # ── Fibonacci ──
            fib_levels = compute_fibonacci_levels(df)

            # ── IV + straddle trade + term structure ──
            iv = fetch_iv(ticker, cache_dir=cache_dir) if not skip_iv else None
            ivr_val = iv_rank(ticker, iv, cache_dir=cache_dir) if iv else None
            ivp_val = iv_percentile(ticker, iv, cache_dir=cache_dir) if iv else None
            trade = fetch_straddle_trade(ticker, iv, cache_dir=cache_dir) if not skip_iv else None
            iv_multi = fetch_iv_multi(ticker, cache_dir=cache_dir) if not skip_iv else {"iv_near": None, "iv_far": None, "iv_term_ratio": None}

            # IV/RV ratio (inverted logic from butterfly — we want low ratio)
            iv_rv_ratio = None
            if iv is not None and rv_20_val is not None and rv_20_val > 0:
                iv_rv_ratio = round(iv / rv_20_val, 2)

            # Breakeven %
            be_pct = trade["be_pct"] if trade else None

            # Historical avg move vs implied move
            hist_vs_implied = None
            if avg_move_val is not None and trade is not None and trade["implied_move_pct"] > 0:
                hist_vs_implied = round(avg_move_val / trade["implied_move_pct"], 2)

            # ── Earnings ──
            earnings_dte, earnings_date = fetch_earnings_dte(ticker, cache_dir=cache_dir) if not skip_earnings else (None, None)

            # ── ADX + BB for chart ──
            df["ADX"] = adx_series
            df["BB_upper"] = bb_upper
            df["BB_lower"] = bb_lower
            df["BB_ma"] = bb_ma

            row = {
                "ticker": ticker, "sector": sector, "notes": notes,
                "price": price, "RSI_14": rsi_val,
                "adx": round(adx_val, 1),
                "adx_slope": round(adx_slope, 2),
                "bb_width": round(bbw_val, 2),
                "bb_width_pctile": round(bbw_pctile, 1),
                "realized_vol_20": round(rv_20_val, 1) if rv_20_val else None,
                "avg_abs_move_20d": round(avg_move_val, 1) if avg_move_val else None,
                "vol_surge": round(vol_surge_val, 2),
                "atr_pct": round(atr_pct, 2),
                "iv": iv,
                "iv_rank": ivr_val,
                "iv_pctile": ivp_val,
                "iv_rv_ratio": iv_rv_ratio,
                "iv_near": iv_multi["iv_near"],
                "iv_far": iv_multi["iv_far"],
                "iv_term_ratio": iv_multi["iv_term_ratio"],
                "trade": trade,
                "be_pct": be_pct,
                "hist_vs_implied": hist_vs_implied,
                "earnings_dte": earnings_dte,
                "earnings_date": earnings_date,
                "fib_levels": fib_levels,
            }
            row["score"] = straddle_score(row)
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
            ivr_s = f"IVR:{ivr_val:.0f}" if ivr_val is not None else "IVR:—"
            ern_s = f"ERN:{earnings_dte}d" if earnings_dte is not None and earnings_dte <= 30 else ""
            print(f"OK (score:{row['score']}  {iv_s}  {ivr_s}  {ern_s})")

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
        "bbWidth": r["bb_width"],
        "bbPctile": r["bb_width_pctile"],
        "rsi": round(r["RSI_14"], 1),
        "rv20": r["realized_vol_20"],
        "avgMove": r["avg_abs_move_20d"],
        "volSurge": r["vol_surge"],
        "atrPct": r["atr_pct"],
        "iv": r["iv"],
        "ivRank": r["iv_rank"],
        "ivPctile": r["iv_pctile"],
        "ivRvRatio": r["iv_rv_ratio"],
        "ivNear": r.get("iv_near"),
        "ivFar": r.get("iv_far"),
        "ivTermRatio": r.get("iv_term_ratio"),
        "trade": r.get("trade"),
        "bePct": r.get("be_pct"),
        "histVsImplied": r.get("hist_vs_implied"),
        "earningsDte": r.get("earnings_dte"),
        "earningsDate": r.get("earnings_date"),
    } for r in results])

    charts_json = json.dumps(chart_data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Long Straddle Scanner v1</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
  :root {{
    --bg: #0a0a0f; --surface: #12121a; --surface2: #1a1a26;
    --border: #2a2a3a; --text: #e0e0e8; --text-dim: #7a7a8e;
    --green: #00e676; --green-dim: #00e67633;
    --red: #ff5252; --red-dim: #ff525233;
    --amber: #ffab40; --amber-dim: #ffab4033;
    --blue: #448aff; --purple: #b388ff; --cyan: #18ffff;
    --orange: #ff6d00; --orange-dim: #ff6d0033;
  }}
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:var(--bg); color:var(--text); font-family:'JetBrains Mono',monospace; font-size:13px; overflow-x:hidden; }}

  .header {{ padding:12px 20px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:var(--surface); flex-wrap:wrap; gap:8px; }}
  .header h1 {{ font-family:'Space Grotesk',sans-serif; font-size:18px; font-weight:700; color:var(--orange); letter-spacing:-0.5px; }}
  .header .subtitle {{ font-size:11px; color:var(--text-dim); margin-left:10px; }}
  .header .meta {{ color:var(--text-dim); font-size:11px; }}

  .layout {{ display:grid; grid-template-columns:780px 1fr; height:calc(100vh - 60px); }}

  .table-panel {{ border-right:1px solid var(--border); overflow-y:auto; display:flex; flex-direction:column; }}
  .table-panel::-webkit-scrollbar {{ width:4px; }}
  .table-panel::-webkit-scrollbar-thumb {{ background:var(--border); border-radius:2px; }}

  .filter-bar {{ position:sticky; top:0; z-index:10; background:var(--surface); padding:7px 10px; border-bottom:1px solid var(--border); display:flex; gap:5px; align-items:center; flex-wrap:wrap; }}
  .filter-bar input[type="text"] {{ width:110px; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:4px 7px; border-radius:4px; font-family:inherit; font-size:11px; outline:none; }}
  .filter-bar input[type="text"]:focus {{ border-color:var(--orange); }}
  .range-filter {{ display:flex; align-items:center; gap:2px; font-size:10px; color:var(--text-dim); }}
  .range-filter input[type="number"] {{ width:52px; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:4px 4px; border-radius:3px; font-family:inherit; font-size:11px; outline:none; -moz-appearance:textfield; }}
  .range-filter input[type="number"]::-webkit-outer-spin-button,
  .range-filter input[type="number"]::-webkit-inner-spin-button {{ -webkit-appearance:none; }}
  .range-filter input:focus {{ border-color:var(--orange); }}
  .filter-btn {{ background:var(--surface2); border:1px solid var(--border); color:var(--text-dim); padding:4px 7px; border-radius:4px; cursor:pointer; font-family:inherit; font-size:10px; white-space:nowrap; }}
  .filter-btn:hover {{ color:var(--text); border-color:var(--text-dim); }}
  .filter-btn.active {{ color:var(--orange); border-color:var(--orange); }}
  .filter-sep {{ width:1px; height:18px; background:var(--border); }}

  table {{ width:100%; border-collapse:collapse; }}
  thead th {{ position:sticky; top:38px; background:var(--surface); padding:5px 5px; text-align:left; font-size:9px; font-weight:600; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; border-bottom:1px solid var(--border); cursor:pointer; user-select:none; white-space:nowrap; }}
  thead th:hover {{ color:var(--text); }}
  thead th.sorted {{ color:var(--orange); }}
  tbody tr {{ border-bottom:1px solid var(--border); cursor:pointer; transition:background 0.15s; }}
  tbody tr:hover {{ background:var(--surface2); }}
  tbody tr.selected {{ background:var(--orange-dim); }}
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
  .pill-orange {{ background:var(--orange-dim); color:var(--orange); }}

  .chart-panel {{ display:flex; flex-direction:column; overflow:hidden; }}
  .chart-header {{ padding:10px 20px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; background:var(--surface); }}
  .chart-ticker {{ font-family:'Space Grotesk',sans-serif; font-size:22px; font-weight:700; }}
  .chart-price {{ font-size:18px; margin-left:12px; color:var(--text-dim); }}
  .chart-nav {{ display:flex; gap:8px; }}
  .chart-nav button {{ background:var(--surface2); border:1px solid var(--border); color:var(--text); padding:6px 14px; border-radius:4px; cursor:pointer; font-family:inherit; font-size:12px; font-weight:500; }}
  .chart-nav button:hover {{ border-color:var(--orange); color:var(--orange); }}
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
    <h1>LONG STRADDLE SCANNER</h1>
    <span class="subtitle">Buy cheap vol &mdash; profit from IV spike or big move</span>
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
      <button class="filter-btn" id="topBtn" onclick="toggleFilter('top10')">Top 10</button>
      <button class="filter-btn" id="lowIvrBtn" onclick="toggleFilter('lowivr')" title="IV Rank < 25">Low IVR</button>
      <button class="filter-btn" id="squeezeBtn" onclick="toggleFilter('squeeze')" title="BB width bottom 20%">BB Squeeze</button>
      <button class="filter-btn" id="ernBtn" onclick="toggleFilter('preern')" title="Earnings in 7-30 days">Pre-Earnings</button>
      <button class="filter-btn" id="richBtn" onclick="toggleFilter('rich')" title="Score >= 70">Rich Setup</button>
    </div>
    <table>
      <thead><tr>
        <th onclick="sortTable('ticker')">Ticker</th>
        <th onclick="sortTable('score')" class="sorted">Score</th>
        <th onclick="sortTable('price')">Price</th>
        <th onclick="sortTable('iv')" title="Implied Volatility %">IV%</th>
        <th onclick="sortTable('ivRank')" title="IV Rank (lower = cheaper)">IVR</th>
        <th onclick="sortTable('ivPctile')" title="IV Percentile in 1yr range">IV%ile</th>
        <th onclick="sortTable('ivRvRatio')" title="IV / Realized Vol (lower = cheap)">IV/RV</th>
        <th onclick="sortTable('bbWidth')" title="Bollinger Band Width">BBW</th>
        <th onclick="sortTable('adx')" title="Average Directional Index">ADX</th>
        <th onclick="sortTable('avgMove')" title="Avg 20d absolute move">Move</th>
        <th onclick="sortTable('bePct')" title="Straddle breakeven %">BE%</th>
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
      <div class="legend-item" data-layer="bb" onclick="toggleLayer('bb')"><div class="legend-dot" style="background:var(--orange);"></div>Bollinger Bands</div>
      <div class="legend-item" data-layer="ichimoku" onclick="toggleLayer('ichimoku')"><div class="legend-dot" style="background:var(--cyan);"></div>Ichimoku</div>
      <div class="legend-item" data-layer="fib" onclick="toggleLayer('fib')"><div class="legend-dot" style="background:var(--amber);"></div>Fibs</div>
      <div class="legend-item" data-layer="ma" onclick="toggleLayer('ma')"><div class="legend-dot" style="background:var(--purple);"></div>MAs</div>
      <div class="legend-item" data-layer="volume" onclick="toggleLayer('volume')"><div class="legend-dot" style="background:var(--blue);opacity:0.5;"></div>Vol</div>
      <div class="legend-item" data-layer="straddle" onclick="toggleLayer('straddle')"><div class="legend-dot" style="background:var(--orange);"></div>Straddle BEs</div>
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
let layers={{bb:true,ichimoku:false,fib:true,ma:true,volume:true,straddle:true}};

document.getElementById('tickerCount').textContent = tableData.length;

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
  if (activeFilters.has('lowivr')) data = data.filter(r => r.ivRank !== null && r.ivRank < 25);
  if (activeFilters.has('squeeze')) data = data.filter(r => r.bbPctile < 20);
  if (activeFilters.has('preern')) data = data.filter(r => r.earningsDte !== null && r.earningsDte !== undefined && r.earningsDte >= 7 && r.earningsDte <= 30);
  if (activeFilters.has('rich')) data = data.filter(r => r.score >= 70);
  data.sort((a,b) => {{ let av=a[sortCol]??-9999, bv=b[sortCol]??-9999; return (av>bv?1:av<bv?-1:0)*sortDir; }});
  if (activeFilters.has('top10')) data = data.slice(0,10);
  return data;
}}

function ivrColor(v) {{ if(v===null) return 'var(--text-dim)'; return v < 20 ? 'var(--green)' : v < 35 ? 'var(--orange)' : v < 50 ? 'var(--amber)' : 'var(--red)'; }}
function ivrvColor(v) {{ if(v===null) return 'var(--text-dim)'; return v < 0.85 ? 'var(--green)' : v < 1.0 ? 'var(--orange)' : v < 1.2 ? 'var(--amber)' : 'var(--red)'; }}

function renderTable() {{
  filteredData = applyFilters([...tableData]);
  document.getElementById('tableBody').innerHTML = filteredData.map((r,i) => {{
    const ernCol = r.earningsDte===null||r.earningsDte===undefined?'var(--text-dim)':r.earningsDte<=7?'var(--amber)':r.earningsDte<=21?'var(--green)':r.earningsDte<=30?'var(--orange)':'var(--text-dim)';
    const ernTxt = r.earningsDte===null||r.earningsDte===undefined?'—':(r.earningsDte<=21&&r.earningsDte>=7?'★ ':'')+r.earningsDte+'d';
    const ernTitle = r.earningsDate?'Next earnings: '+r.earningsDate:'No earnings date';
    return `
    <tr class="${{r.ticker===selectedTicker?'selected':''}}" onclick="selectTicker('${{r.ticker}}',${{i}})" id="row-${{r.ticker}}">
      <td class="ticker-cell">${{r.ticker}}${{r.sector?'<br><span style="font-size:8px;color:var(--text-dim);font-weight:400">'+r.sector+'</span>':''}}</td>
      <td class="num"><div class="score-bar"><span>${{r.score}}</span><div class="bar"><div class="fill" style="width:${{r.score}}%;background:${{r.score>=70?'var(--green)':r.score>=50?'var(--amber)':'var(--red)'}}"></div></div></div></td>
      <td class="num">${{r.price.toFixed(2)}}</td>
      <td class="num" style="color:${{r.iv===null?'var(--text-dim)':'var(--text)'}}">${{r.iv!==null?r.iv.toFixed(0)+'%':'—'}}</td>
      <td class="num" style="color:${{ivrColor(r.ivRank)}}">${{r.ivRank!==null?r.ivRank.toFixed(0):'—'}}</td>
      <td class="num" style="color:${{ivrColor(r.ivPctile)}}">${{r.ivPctile!==null?r.ivPctile.toFixed(0):'—'}}</td>
      <td class="num" style="color:${{ivrvColor(r.ivRvRatio)}}">${{r.ivRvRatio!==null?r.ivRvRatio.toFixed(2)+'x':'—'}}</td>
      <td class="num" title="BB width percentile: ${{r.bbPctile!==null?r.bbPctile.toFixed(0):'?'}}%">${{r.bbWidth.toFixed(1)}}</td>
      <td class="num" style="color:${{r.adx<20?'var(--green)':r.adx<30?'var(--amber)':'var(--orange)'}}">${{r.adx.toFixed(1)}}</td>
      <td class="num" style="color:${{r.avgMove===null?'var(--text-dim)':r.avgMove>5?'var(--green)':r.avgMove>3?'var(--amber)':'var(--text-dim)'}}">${{r.avgMove!==null?r.avgMove.toFixed(1)+'%':'—'}}</td>
      <td class="num" style="color:${{r.bePct===null?'var(--text-dim)':r.bePct<5?'var(--green)':r.bePct<8?'var(--amber)':'var(--red)'}}">${{r.bePct!==null?r.bePct.toFixed(1)+'%':'—'}}</td>
      <td class="num" style="color:${{ernCol}}" title="${{ernTitle}}">${{ernTxt}}</td>
    </tr>
  `;}}).join('');
}}

function sortTable(col) {{
  if (sortCol===col) sortDir*=-1; else {{ sortCol=col; sortDir=col==='ticker'?1:(col==='ivRank'||col==='ivPctile'||col==='ivRvRatio'||col==='bePct'||col==='adx'||col==='bbWidth'?1:-1); }}
  document.querySelectorAll('th').forEach(t=>t.classList.remove('sorted'));
  event.target.classList.add('sorted');
  renderTable();
}}

function toggleFilter(name) {{
  activeFilters.has(name)?activeFilters.delete(name):activeFilters.add(name);
  document.getElementById('topBtn').classList.toggle('active',activeFilters.has('top10'));
  document.getElementById('lowIvrBtn').classList.toggle('active',activeFilters.has('lowivr'));
  document.getElementById('squeezeBtn').classList.toggle('active',activeFilters.has('squeeze'));
  document.getElementById('ernBtn').classList.toggle('active',activeFilters.has('preern'));
  document.getElementById('richBtn').classList.toggle('active',activeFilters.has('rich'));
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
  document.getElementById('chartLegend').style.display='flex';
  document.getElementById('emptyState').style.display='none';
  const canvas=document.getElementById('mainChart'); canvas.style.display='block';
  document.getElementById('chartTicker').textContent=ticker;
  document.getElementById('chartTicker').style.color=info.score>=70?'var(--green)':info.score>=50?'var(--amber)':'var(--red)';
  document.getElementById('chartPrice').textContent='$'+d.close[d.close.length-1].toFixed(2);

  const ivS=info.iv!==null?info.iv.toFixed(0)+'%':'n/a';
  const ivC=info.iv===null?'var(--text-dim)':'var(--text)';
  const ivrS=info.ivRank!==null?info.ivRank.toFixed(0):'—';
  const ivrC=ivrColor(info.ivRank);
  const ivpS=info.ivPctile!==null?info.ivPctile.toFixed(0):'—';
  const ivpC=ivrColor(info.ivPctile);
  const ivrvS=info.ivRvRatio!==null?info.ivRvRatio.toFixed(2)+'x':'—';
  const ivrvC=ivrvColor(info.ivRvRatio);
  const tradeStr=info.trade?'$'+info.trade.strike+' ATM ('+info.trade.dte+'d)':'—';
  const tradeDebit=info.trade?'$'+info.trade.debit.toFixed(2):'—';
  const tradeBE=info.trade?'$'+info.trade.be_lower.toFixed(2)+' / $'+info.trade.be_upper.toFixed(2):'—';
  const beS=info.bePct!==null?info.bePct.toFixed(1)+'%':'—';
  const beC=info.bePct===null?'var(--text-dim)':info.bePct<5?'var(--green)':info.bePct<8?'var(--amber)':'var(--red)';
  const moveS=info.avgMove!==null?info.avgMove.toFixed(1)+'%':'—';
  const histVsS=info.histVsImplied!==null?info.histVsImplied.toFixed(2)+'x':'—';
  const histVsC=info.histVsImplied===null?'var(--text-dim)':info.histVsImplied>1.2?'var(--green)':info.histVsImplied>0.9?'var(--amber)':'var(--red)';
  const termS=info.ivTermRatio!==null?info.ivTermRatio.toFixed(2)+'x':'—';
  const termC=info.ivTermRatio===null?'var(--text-dim)':info.ivTermRatio<0.9?'var(--green)':info.ivTermRatio<1.1?'var(--text)':'var(--amber)';
  const ernC=info.earningsDte===null||info.earningsDte===undefined?'var(--text-dim)':info.earningsDte<=7?'var(--amber)':(info.earningsDte<=21?'var(--green)':info.earningsDte<=30?'var(--orange)':'var(--text-dim)');
  const ernS=info.earningsDte===null||info.earningsDte===undefined?'—':(info.earningsDte>=7&&info.earningsDte<=21?'★ ':'')+info.earningsDte+'d';
  const ernTitle=info.earningsDate?'Next earnings: '+info.earningsDate:'no earnings date';

  const ernCatalystBlock=(info.earningsDte!==null&&info.earningsDte!==undefined&&info.earningsDte>=7&&info.earningsDte<=21)
    ? `<div style="padding:6px 20px;background:var(--green-dim);border-bottom:1px solid var(--green);color:var(--green);font-size:11px;font-weight:600;">★  EARNINGS CATALYST in ${{info.earningsDte}}d (${{info.earningsDate}}) — sweet spot for straddle entry (IV expansion ahead)</div>`
    : (info.earningsDte!==null&&info.earningsDte!==undefined&&info.earningsDte<=2)
      ? `<div style="padding:6px 20px;background:var(--amber-dim);border-bottom:1px solid var(--amber);color:var(--amber);font-size:11px;font-weight:600;">⚠  EARNINGS IMMINENT (${{info.earningsDte}}d) — IV already expanded, theta risk if move < implied</div>`
      : '';

  document.getElementById('chartStats').innerHTML = ernCatalystBlock + `
    <div style="display:flex;gap:12px;padding:7px 20px;flex-wrap:wrap;">
    <div class="stat-item"><span class="stat-label">Score</span><span class="stat-value" style="color:${{info.score>=70?'var(--green)':info.score>=50?'var(--amber)':'var(--red)'}}">${{info.score}}</span></div>
    <div class="stat-item"><span class="stat-label">IV</span><span class="stat-value" style="color:${{ivC}}">${{ivS}}</span></div>
    <div class="stat-item"><span class="stat-label">IV Rank</span><span class="stat-value" style="color:${{ivrC}}">${{ivrS}}</span></div>
    <div class="stat-item"><span class="stat-label">IV %ile</span><span class="stat-value" style="color:${{ivpC}}">${{ivpS}}</span></div>
    <div class="stat-item"><span class="stat-label">IV/RV</span><span class="stat-value" style="color:${{ivrvC}}">${{ivrvS}}</span></div>
    <div class="stat-item"><span class="stat-label">Term Struct</span><span class="stat-value" style="color:${{termC}}">${{termS}}</span></div>
    <div class="stat-item"><span class="stat-label">BB Width</span><span class="stat-value">${{info.bbWidth.toFixed(1)}} <span style="font-size:9px;color:var(--text-dim)">(${{info.bbPctile.toFixed(0)}}%ile)</span></span></div>
    <div class="stat-item"><span class="stat-label">ADX</span><span class="stat-value" style="color:${{info.adx<20?'var(--green)':info.adx<30?'var(--amber)':'var(--orange)'}}">${{info.adx.toFixed(1)}}</span></div>
    <div class="stat-item"><span class="stat-label">Avg Move</span><span class="stat-value">${{moveS}}</span></div>
    <div class="stat-item"><span class="stat-label">Hist/Impl</span><span class="stat-value" style="color:${{histVsC}}">${{histVsS}}</span></div>
    <div class="stat-item"><span class="stat-label">Straddle</span><span class="stat-value" style="font-size:11px;color:var(--orange)">${{tradeStr}}</span></div>
    <div class="stat-item"><span class="stat-label">Debit</span><span class="stat-value" style="color:var(--amber)">${{tradeDebit}}</span></div>
    <div class="stat-item"><span class="stat-label">Break-Evens</span><span class="stat-value" style="font-size:10px;color:var(--orange)">${{tradeBE}}</span></div>
    <div class="stat-item"><span class="stat-label">BE %</span><span class="stat-value" style="color:${{beC}}">${{beS}}</span></div>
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
  if(layers.straddle && d.trade){{ ap.push(d.trade.be_upper); ap.push(d.trade.be_lower); }}
  ap=ap.filter(v=>v!==null&&!isNaN(v));
  let pMin=Math.min(...ap)*0.98, pMax=Math.max(...ap)*1.02;
  const xS=i=>ml+(i/(n-1))*cw, yS=v=>mt+ch-((v-pMin)/(pMax-pMin))*ch;

  ctx.strokeStyle='#1a1a26'; ctx.lineWidth=1;
  for(let i=0;i<=5;i++){{ const y=mt+(ch/5)*i; ctx.beginPath();ctx.moveTo(ml,y);ctx.lineTo(W-mr,y);ctx.stroke(); ctx.fillStyle='#4a4a5e';ctx.font='10px JetBrains Mono';ctx.textAlign='right';ctx.fillText('$'+(pMax-(pMax-pMin)*(i/5)).toFixed(2),ml-8,y+3); }}
  ctx.fillStyle='#4a4a5e';ctx.textAlign='center';
  const ds=Math.floor(n/6); for(let i=0;i<n;i+=ds)ctx.fillText(d.dates[i].slice(5),xS(i),H-8);

  if(layers.volume){{ const mx=Math.max(...d.volume),vh=ch*0.15; for(let i=0;i<n;i++){{ const x=xS(i),bw=Math.max(1,cw/n*0.6),bh=(d.volume[i]/mx)*vh; ctx.fillStyle=d.close[i]>=d.open[i]?'rgba(0,230,118,0.15)':'rgba(255,82,82,0.15)'; ctx.fillRect(x-bw/2,mt+ch-bh,bw,bh); }} }}

  if(layers.bb){{
    for(let i=1;i<n;i++){{ const bu=d.bb_upper[i],bl=d.bb_lower[i],bup=d.bb_upper[i-1],blp=d.bb_lower[i-1]; if(bu===null||bl===null||bup===null||blp===null)continue; ctx.fillStyle='rgba(255,109,0,0.06)'; ctx.beginPath();ctx.moveTo(xS(i-1),yS(bup));ctx.lineTo(xS(i),yS(bu));ctx.lineTo(xS(i),yS(bl));ctx.lineTo(xS(i-1),yS(blp));ctx.closePath();ctx.fill(); }}
    const dL=(arr,clr,w)=>{{ ctx.strokeStyle=clr;ctx.lineWidth=w||1;ctx.beginPath();let s=false;for(let i=0;i<n;i++){{if(arr[i]===null){{s=false;continue;}}if(!s){{ctx.moveTo(xS(i),yS(arr[i]));s=true;}}else ctx.lineTo(xS(i),yS(arr[i]));}}ctx.stroke(); }};
    dL(d.bb_upper,'rgba(255,109,0,0.5)',1);
    dL(d.bb_lower,'rgba(255,109,0,0.5)',1);
    dL(d.bb_ma,'rgba(255,109,0,0.3)',1);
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

  // Straddle breakeven lines + strike
  if(layers.straddle && d.trade){{
    const strike=d.trade.strike, beU=d.trade.be_upper, beL=d.trade.be_lower;
    // ATM strike
    let y=yS(strike); if(y>=mt&&y<=mt+ch){{
      ctx.strokeStyle='rgba(255,109,0,0.8)';ctx.lineWidth=2;ctx.setLineDash([]);ctx.beginPath();ctx.moveTo(ml,y);ctx.lineTo(W-mr,y);ctx.stroke();
      ctx.fillStyle='rgba(255,109,0,0.9)';ctx.font='bold 10px JetBrains Mono';ctx.textAlign='left';ctx.fillText('ATM $'+strike.toFixed(2),ml+5,y-5);
    }}
    // Upper breakeven
    y=yS(beU); if(y>=mt&&y<=mt+ch){{
      ctx.strokeStyle='rgba(0,230,118,0.6)';ctx.lineWidth=1.5;ctx.setLineDash([6,4]);ctx.beginPath();ctx.moveTo(ml,y);ctx.lineTo(W-mr,y);ctx.stroke();ctx.setLineDash([]);
      ctx.fillStyle='rgba(0,230,118,0.8)';ctx.font='10px JetBrains Mono';ctx.textAlign='left';ctx.fillText('BE↑ $'+beU.toFixed(2),ml+5,y-4);
    }}
    // Lower breakeven
    y=yS(beL); if(y>=mt&&y<=mt+ch){{
      ctx.strokeStyle='rgba(255,82,82,0.6)';ctx.lineWidth=1.5;ctx.setLineDash([6,4]);ctx.beginPath();ctx.moveTo(ml,y);ctx.lineTo(W-mr,y);ctx.stroke();ctx.setLineDash([]);
      ctx.fillStyle='rgba(255,82,82,0.8)';ctx.font='10px JetBrains Mono';ctx.textAlign='left';ctx.fillText('BE↓ $'+beL.toFixed(2),ml+5,y+12);
    }}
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
        description="Long Straddle / Long Vol Scanner v1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
WHAT THIS SCANNER FINDS:
  Stocks with LOW implied volatility relative to history — the ideal
  setup for buying ATM straddles.  When IV is in the bottom quartile
  and a catalyst (earnings, breakout) is approaching, the straddle
  profits from either an IV spike or a large directional move.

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
    parser.add_argument("--output", "-o", default="straddle_dashboard.html")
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

    print(f"\n  TOP 10 STRADDLE CANDIDATES (cheap vol + catalysts):")
    print(f"  {'#':<3} {'Ticker':<7} {'Score':<6} {'Price':<9} {'IV%':<6} {'IVR':<5} {'IV%ile':<7} {'IV/RV':<7} {'BBW':<6} {'Move':<6} {'BE%':<6} {'ERN':<7}")
    print(f"  {'-'*85}")
    for i, r in enumerate(results[:10]):
        iv_s = f"{r['iv']:.0f}%" if r.get('iv') else "—"
        ivr_s = f"{r['iv_rank']:.0f}" if r.get('iv_rank') is not None else "—"
        ivp_s = f"{r['iv_pctile']:.0f}" if r.get('iv_pctile') is not None else "—"
        ivrv_s = f"{r['iv_rv_ratio']:.2f}x" if r.get("iv_rv_ratio") else "—"
        move_s = f"{r['avg_abs_move_20d']:.1f}%" if r.get("avg_abs_move_20d") else "—"
        be_s = f"{r['be_pct']:.1f}%" if r.get("be_pct") else "—"
        ern_s = f"{r.get('earnings_dte')}d★" if r.get('earnings_dte') is not None and 7 <= r['earnings_dte'] <= 21 else (f"{r['earnings_dte']}d" if r.get('earnings_dte') is not None else "—")
        print(f"  {i+1:<3} {r['ticker']:<7} {r['score']:<6} ${r['price']:<8.2f} {iv_s:<6} {ivr_s:<5} {ivp_s:<7} {ivrv_s:<7} {r['bb_width']:<6.1f} {move_s:<6} {be_s:<6} {ern_s:<7}")

    # Earnings catalyst highlight
    catalysts = [r for r in results[:20] if r.get("earnings_dte") is not None and 7 <= r["earnings_dte"] <= 21]
    if catalysts:
        print(f"\n  ★  EARNINGS CATALYST: {len(catalysts)} top-20 ticker(s) in sweet spot (7-21d):")
        for r in catalysts:
            print(f"     {r['ticker']:<6}  earnings in {r['earnings_dte']:>2}d ({r['earnings_date']}) — IV expansion ahead, straddle sweet spot")

    # Low IVR highlight
    cheap = [r for r in results[:20] if r.get("iv_rank") is not None and r["iv_rank"] < 20]
    if cheap:
        print(f"\n  🔻  CHEAPEST VOL: {len(cheap)} top-20 ticker(s) with IV Rank < 20:")
        for r in cheap:
            print(f"     {r['ticker']:<6}  IVR:{r['iv_rank']:.0f}  IV:{r['iv']:.0f}%  — vol is historically cheap")


if __name__ == "__main__":
    main()
