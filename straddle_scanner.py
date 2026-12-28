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
from scanner_v3_ui import build_lwc_data, render_straddle_html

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
            adx_5d_ago = float(adx_series.iloc[-6]) if len(adx_series) > 6 and not np.isnan(adx_series.iloc[-6]) else adx_val
            adx_slope = adx_val - adx_5d_ago

            # ── Bollinger Band Width ──
            bb_width, bb_ma, bb_upper, bb_lower = compute_bollinger_width(close)
            bbw_val = float(bb_width.iloc[-1]) if not np.isnan(bb_width.iloc[-1]) else 10.0
            bbw_series = bb_width.dropna()
            bbw_pctile = float((bbw_series < bbw_val).sum() / len(bbw_series) * 100) if len(bbw_series) > 20 else 50.0

            # ── RSI ──
            df["RSI_14"] = compute_rsi(close)
            rsi_val = float(df["RSI_14"].iloc[-1]) if np.isfinite(df["RSI_14"].iloc[-1]) else 50.0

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
                "risk_bucket": (item.get("risk_bucket") or "blue_chip").strip().lower(),
                "bucket_label": "Medium Risk" if (item.get("risk_bucket") or "").strip().lower() == "medium_risk" else "Blue Chip",
                "day_change_pct": round(((price / float(close.iloc[-2])) - 1.0) * 100.0, 2) if len(close) >= 2 and float(close.iloc[-2]) > 0 else None,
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
    return render_straddle_html(results, chart_data)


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
