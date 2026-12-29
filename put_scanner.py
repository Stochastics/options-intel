#!/usr/bin/env python3
"""
PUT SELLING SCANNER v3 — Cash-Secured Puts / Wheel
--------------------------------------------------
Focused scanner for a clean CSP / wheel universe:
  - Bucket-aware 30-45 DTE put selection (blue chip 0.20-0.30Δ down to very high risk 0.05-0.10Δ)
  - Transparent 0-100 score: Trend (Up/Flat) + Red-Day Entry + Ticker-Relative IV + Yield
  - Explicit Risk Factor (LOW / MED / HIGH) combining bucket, realized vol, earnings, trend
  - Clean dark dashboard with TradingView Lightweight Charts + target put strike overlay

USAGE:
    python3 put_scanner.py -w watchlist.yaml --cache
    python3 put_scanner.py -w watchlist.yaml
    python3 put_scanner.py -w watchlist.yaml --skip-iv
"""

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime
from math import erf, log, sqrt

import numpy as np
import pandas as pd
import yfinance as yf

from cache_utils import CACHE_ROOT, load_earnings, load_options, load_price, latest_cache_dir
from scanner_v3_ui import (
    BUCKET_JS, TA_CSS, TA_JS, TA_PILLS, bucket_chips, bucket_label, compute_overlays,
)

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


# ── DEFAULT STRATEGY BUCKETS ────────────────────────────────────────────────
# Riskier buckets get a smaller share of the bag and strikes further from the price.
DEFAULT_BUCKETS = {
    key: {"label": bucket_label(key), "target_allocation_pct": share,
          "delta_min": low, "delta_max": high, "dte_min": 30, "dte_max": 45}
    for key, share, low, high in (
        ("blue_chip", "75-80", 0.20, 0.30),
        ("medium_risk", "12-15", 0.15, 0.20),
        ("high_risk", "5-7", 0.10, 0.15),
        ("very_high_risk", "0-3", 0.05, 0.10),
    )
}

DEFAULT_WATCHLIST = [
    {"symbol": "AMZN", "risk_bucket": "blue_chip", "sector": "Consumer / Cloud"},
    {"symbol": "GOOG", "risk_bucket": "blue_chip", "sector": "Tech / Search"},
    {"symbol": "AAPL", "risk_bucket": "blue_chip", "sector": "Tech Hardware"},
    {"symbol": "META", "risk_bucket": "blue_chip", "sector": "Tech / Social"},
    {"symbol": "NVDA", "risk_bucket": "blue_chip", "sector": "Semiconductors"},
    {"symbol": "MSFT", "risk_bucket": "blue_chip", "sector": "Enterprise Software / Cloud"},
    {"symbol": "TSLA", "risk_bucket": "blue_chip", "sector": "Auto / Energy", "notes": "Lower delta (0.15-0.20)"},
    {"symbol": "QQQ",  "risk_bucket": "blue_chip", "sector": "Index ETF (Nasdaq-100)"},
    {"symbol": "IWM",  "risk_bucket": "blue_chip", "sector": "Index ETF (Small Caps)"},
    {"symbol": "GLD",  "risk_bucket": "blue_chip", "sector": "Commodities (Gold)"},
    {"symbol": "XLF",  "risk_bucket": "blue_chip", "sector": "Sector ETF (Financials)"},
    {"symbol": "XLE",  "risk_bucket": "blue_chip", "sector": "Sector ETF (Energy)"},
    {"symbol": "TLT",  "risk_bucket": "blue_chip", "sector": "Fixed Income (20+ Yr Treasuries)"},
    {"symbol": "IBIT", "risk_bucket": "medium_risk", "sector": "Crypto ETF (Bitcoin)"},
    {"symbol": "HOOD", "risk_bucket": "medium_risk", "sector": "Fintech / Brokerage"},
    {"symbol": "SOFI", "risk_bucket": "medium_risk", "sector": "Fintech / Banking"},
    {"symbol": "SPCX", "risk_bucket": "medium_risk", "sector": "Aerospace & Defense"},
    {"symbol": "SHOP", "risk_bucket": "medium_risk", "sector": "E-Commerce"},
    {"symbol": "OKTA", "risk_bucket": "medium_risk", "sector": "Cybersecurity / Identity"},
    {"symbol": "DDOG", "risk_bucket": "medium_risk", "sector": "Cloud Software / Observability"},
]


# ═══════════════════════════════════════════════════════════════════════════
#  WATCHLIST LOADERS
# ═══════════════════════════════════════════════════════════════════════════

def _parse_range(val, default_min, default_max):
    """Parse '0.20-0.30' or '30-45' or [min, max] into (float, float)."""
    if val is None:
        return default_min, default_max
    if isinstance(val, (int, float)):
        return float(val), float(val)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return float(val[0]), float(val[1])
    if isinstance(val, str):
        m = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", val)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            return (min(lo, hi), max(lo, hi))
    return default_min, default_max


def _enrich_item_with_bucket(item, buckets):
    bucket_key = (item.get("risk_bucket") or "blue_chip").strip().lower()
    bcfg = buckets.get(bucket_key, DEFAULT_BUCKETS["blue_chip"])

    d_min, d_max = bcfg["delta_min"], bcfg["delta_max"]
    dte_min, dte_max = bcfg["dte_min"], bcfg["dte_max"]

    # Explicit ticker overrides
    if item.get("target_delta") is not None:
        d_min, d_max = _parse_range(item["target_delta"], d_min, d_max)
    elif item.get("notes"):
        # Support note overrides like "Lower delta (0.15-0.20)"
        m = re.search(r"delta[^\d]*(\d\.\d+)\s*[-–]\s*(\d\.\d+)", item["notes"], re.IGNORECASE)
        if m:
            d_min, d_max = float(m.group(1)), float(m.group(2))

    if item.get("dte") is not None:
        dte_min, dte_max = _parse_range(item["dte"], dte_min, dte_max)

    item["risk_bucket"] = bucket_key
    item["bucket_label"] = bcfg.get("label", bucket_key.replace("_", " ").title())
    item["target_allocation_pct"] = str(bcfg.get("target_allocation_pct", ""))
    item["delta_min"] = d_min
    item["delta_max"] = d_max
    item["target_delta"] = round((d_min + d_max) / 2.0, 3)
    item["dte_min"] = int(dte_min)
    item["dte_max"] = int(dte_max)
    item["target_dte"] = int(round((dte_min + dte_max) / 2.0))
    return item


def load_watchlist(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".yaml", ".yml"):
        return _load_yaml(path)
    elif ext == ".csv":
        return _load_csv(path)
    return _load_txt(path)


def _load_txt(path):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            items.append(_enrich_item_with_bucket({"symbol": line.split()[0].upper()}, DEFAULT_BUCKETS))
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

        def find_col(*names):
            for c in names:
                if c in headers:
                    return reader.fieldnames[headers.index(c)]
            return None

        sector_col = find_col("sector", "group", "category")
        notes_col = find_col("notes", "note", "comment")
        bucket_col = find_col("risk_bucket", "bucket", "risk")

        for row in reader:
            sym = (row.get(ticker_col) or "").strip().upper()
            if not sym:
                continue
            item = {"symbol": sym}
            if sector_col and row.get(sector_col):
                item["sector"] = row[sector_col].strip()
            if notes_col and row.get(notes_col):
                item["notes"] = row[notes_col].strip()
            if bucket_col and row.get(bucket_col):
                item["risk_bucket"] = row[bucket_col].strip()
            items.append(_enrich_item_with_bucket(item, DEFAULT_BUCKETS))
    return items


def _load_yaml(path):
    if not HAS_YAML:
        print("ERROR: pyyaml not installed. Run: pip install pyyaml")
        sys.exit(1)
    with open(path) as f:
        data = yaml.safe_load(f)

    buckets = {k: dict(v) for k, v in DEFAULT_BUCKETS.items()}

    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        root = data.get("options_bag") if isinstance(data.get("options_bag"), dict) else data
        raw_buckets = root.get("buckets")
        if isinstance(raw_buckets, dict):
            for bname, bval in raw_buckets.items():
                if not isinstance(bval, dict):
                    continue
                key = bname.strip().lower()
                base = DEFAULT_BUCKETS.get(key, DEFAULT_BUCKETS["blue_chip"])
                d_min, d_max = _parse_range(bval.get("target_delta"), base["delta_min"], base["delta_max"])
                dte_min, dte_max = _parse_range(bval.get("dte"), base["dte_min"], base["dte_max"])
                buckets[key] = {
                    "label": bucket_label(key),
                    "target_allocation_pct": str(bval.get("target_allocation_pct", base.get("target_allocation_pct", ""))),
                    "delta_min": d_min,
                    "delta_max": d_max,
                    "dte_min": int(dte_min),
                    "dte_max": int(dte_max),
                }
        entries = root.get("tickers") or root.get("watchlist") or root.get("symbols") or []
    else:
        print(f"ERROR: Unrecognized YAML structure in {path}")
        sys.exit(1)

    items = []
    for entry in entries:
        if isinstance(entry, str):
            items.append(_enrich_item_with_bucket({"symbol": entry.upper()}, buckets))
        elif isinstance(entry, dict):
            sym = (entry.get("symbol") or entry.get("ticker") or "").strip().upper()
            if not sym:
                continue
            item = {"symbol": sym}
            if entry.get("sector"):
                item["sector"] = str(entry["sector"]).strip()
            note = entry.get("notes") or entry.get("note")
            if note:
                item["notes"] = str(note).strip()
            if entry.get("risk_bucket"):
                item["risk_bucket"] = str(entry["risk_bucket"]).strip()
            if entry.get("target_delta") is not None:
                item["target_delta"] = entry["target_delta"]
            if entry.get("dte") is not None:
                item["dte"] = entry["dte"]
            items.append(_enrich_item_with_bucket(item, buckets))
    return items


# ═══════════════════════════════════════════════════════════════════════════
#  TECHNICALS, TREND & VOLATILITY
# ═══════════════════════════════════════════════════════════════════════════

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_realized_vol_series(close, window=20):
    """Rolling annualized realized volatility (%) series from daily log returns."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window).std() * sqrt(252) * 100.0


def compute_realized_vol(close, window=20):
    """Annualized realized volatility (%) from daily log returns."""
    vol = compute_realized_vol_series(close, window)
    val = vol.iloc[-1] if len(vol) else np.nan
    return round(float(val), 1) if np.isfinite(val) else None


def _extract_chain_atm_iv(opts, target_dte=37):
    """Extract ~30-45 DTE ATM put IV (%) from a cached options dict."""
    if not opts or not opts.get("expirations") or not opts.get("spot"):
        return None
    spot = float(opts["spot"])
    if spot <= 0:
        return None
    expirations = opts["expirations"]
    # Use the earliest expiry date as reference if snapshot date is unknown
    chains = opts.get("chains") or {}
    if not chains:
        return None
    # Pick expiry closest to target_dte from the first available expiry
    try:
        dates = [(e, datetime.strptime(e, "%Y-%m-%d").date()) for e in expirations if e in chains]
    except ValueError:
        return None
    if not dates:
        return None
    dates.sort(key=lambda x: x[1])
    base_date = dates[0][1]
    best_exp = min(dates, key=lambda x: abs((x[1] - base_date).days - target_dte))[0]
    puts = chains[best_exp].get("puts")
    if puts is None or puts.empty:
        return None
    puts = puts.copy()
    puts["strike"] = pd.to_numeric(puts["strike"], errors="coerce")
    puts["iv_dec"] = pd.to_numeric(puts["impliedVolatility"], errors="coerce")
    puts = puts.dropna(subset=["strike", "iv_dec"])
    if puts.empty:
        return None
    atm = puts.loc[(puts["strike"] - spot).abs().idxmin()]
    iv = float(atm["iv_dec"]) * 100.0
    return round(iv, 1) if 5.0 <= iv <= 400.0 else None


def _load_or_update_iv_history(tickers):
    """Maintain a lightweight cache/iv_history.json of daily ATM IV snapshots
    extracted from cache/YYYY-MM-DD/options/*.pkl for fast true IV Rank."""
    hist_path = os.path.join(CACHE_ROOT, "iv_history.json")
    history = {}
    if os.path.exists(hist_path):
        try:
            with open(hist_path) as f:
                history = json.load(f)
        except Exception:
            history = {}

    if not os.path.isdir(CACHE_ROOT):
        return history

    date_dirs = sorted(
        d for d in os.listdir(CACHE_ROOT)
        if re.match(r"^\d{4}-\d{2}-\d{2}$", d)
        and os.path.isdir(os.path.join(CACHE_ROOT, d, "options"))
    )[-260:]

    updated = False
    for d in date_dirs:
        opt_dir = os.path.join(CACHE_ROOT, d, "options")
        for sym in tickers:
            sym_hist = history.setdefault(sym, {})
            if d in sym_hist:
                continue
            pkl_path = os.path.join(opt_dir, f"{sym}.pkl")
            if not os.path.exists(pkl_path):
                continue
            opts = load_options(os.path.join(CACHE_ROOT, d), sym)
            iv_val = _extract_chain_atm_iv(opts)
            if iv_val is not None:
                sym_hist[d] = iv_val
                updated = True

    if updated:
        try:
            with open(hist_path, "w") as f:
                json.dump(history, f)
        except Exception:
            pass
    return history


def compute_iv_rank(current_iv, close_series, cached_iv_values=None):
    """Compute 0-100 IV Rank.

    Uses true cached IV history when >= 15 historical observations exist;
    otherwise falls back to 52-week rolling 20-day realized vol range as proxy.
    Returns (iv_rank, iv_low, iv_high, source_label).
    """
    if current_iv is None:
        return None, None, None, "N/A"

    samples = [float(v) for v in (cached_iv_values or []) if v is not None and 5.0 <= float(v) <= 400.0]
    if len(samples) >= 15:
        lo = min(min(samples), current_iv)
        hi = max(max(samples), current_iv)
        if hi > lo:
            ivr = round(max(0.0, min(100.0, ((current_iv - lo) / (hi - lo)) * 100.0)))
        else:
            ivr = 50
        return ivr, round(lo, 1), round(hi, 1), f"cache {len(samples)}d ({lo:.0f}-{hi:.0f}%)"

    # Fallback: 52-week rolling 20d realized vol range
    hv_series = compute_realized_vol_series(close_series, 20).dropna().tail(252)
    if len(hv_series) >= 30:
        lo = float(hv_series.quantile(0.02))
        hi = float(hv_series.quantile(0.98))
        if hi > lo:
            ivr = round(max(0.0, min(100.0, ((current_iv - lo) / (hi - lo)) * 100.0)))
        else:
            ivr = 50
        return ivr, round(lo, 1), round(hi, 1), f"52w HV proxy ({lo:.0f}-{hi:.0f}%)"

    return None, None, None, "N/A"


def compute_trend(df):
    """Classify medium-term trend as UP, FLAT, or DOWN.

    UP   : Price holding near/above a rising 50MA (and not broken below 200MA).
    FLAT : Sideways/consolidating near 50MA with a gently flat slope.
    DOWN : Broken below 50MA or falling 50MA with price underneath.
    """
    close = df["Close"]
    price = float(close.iloc[-1])
    ma20_s = close.rolling(20).mean()
    ma50_s = close.rolling(50).mean()
    ma200_s = close.rolling(200).mean()

    ma20 = float(ma20_s.iloc[-1]) if np.isfinite(ma20_s.iloc[-1]) else price
    has_ma50 = len(ma50_s) >= 50 and np.isfinite(ma50_s.iloc[-1])
    ma50 = float(ma50_s.iloc[-1]) if has_ma50 else None
    ma200 = float(ma200_s.iloc[-1]) if len(ma200_s) >= 200 and np.isfinite(ma200_s.iloc[-1]) else None

    dist_20ma = ((price - ma20) / ma20) * 100.0 if ma20 > 0 else 0.0
    dist_50ma = ((price - ma50) / ma50) * 100.0 if ma50 and ma50 > 0 else None
    dist_200ma = ((price - ma200) / ma200) * 100.0 if ma200 and ma200 > 0 else None

    if has_ma50:
        # 20-day slope of 50MA (more stable than 5-day)
        if len(ma50_s) >= 70 and np.isfinite(ma50_s.iloc[-21]) and ma50_s.iloc[-21] > 0:
            ma50_slope_pct = ((ma50 / float(ma50_s.iloc[-21])) - 1.0) * 100.0
        elif len(ma50_s) >= 56 and np.isfinite(ma50_s.iloc[-6]) and ma50_s.iloc[-6] > 0:
            ma50_slope_pct = ((ma50 / float(ma50_s.iloc[-6])) - 1.0) * 100.0 * 4.0
        else:
            ma50_slope_pct = 0.0

        above_200_ok = (ma200 is None) or (price >= ma200 * 0.97) or (ma50 >= ma200 * 0.98)

        if price >= ma50 * 0.98 and ma50_slope_pct > 0.5 and above_200_ok:
            state = "UP"
        elif price >= ma50 * 0.95 and ma50_slope_pct >= -1.5:
            state = "FLAT"
        else:
            state = "DOWN"
    else:
        # Recent IPO (<50 bars): anchor trend on 20MA instead of faking a 50MA
        if len(ma20_s) >= 25 and np.isfinite(ma20_s.iloc[-6]) and ma20_s.iloc[-6] > 0:
            short_slope = ((ma20 / float(ma20_s.iloc[-6])) - 1.0) * 100.0 * 2.0
        elif len(close) >= 2 and float(close.iloc[0]) > 0:
            short_slope = ((price / float(close.iloc[0])) - 1.0) * 100.0
        else:
            short_slope = 0.0
        ma50_slope_pct = 0.0
        if price >= ma20 * 0.98 and short_slope > 0.5:
            state = "UP"
        elif price >= ma20 * 0.95 and short_slope >= -1.5:
            state = "FLAT"
        else:
            state = "DOWN"

    return {
        "trend_state": state,
        "ma20": round(ma20, 2),
        "ma50": round(ma50, 2) if ma50 is not None else None,
        "ma200": round(ma200, 2) if ma200 is not None else None,
        "ma50_slope_pct": round(ma50_slope_pct, 2),
        "dist_20ma_pct": round(dist_20ma, 2),
        "dist_50ma_pct": round(dist_50ma, 2) if dist_50ma is not None else None,
        "dist_200ma_pct": round(dist_200ma, 2) if dist_200ma is not None else None,
    }


def compute_entry_timing(df, trend_state):
    """Evaluate red-day / pullback entry quality conditional on UP or FLAT trend.

    Uses close-to-close change vs prior 14-day ATR (excluding today's range)
    plus 5-day return context.
    """
    close = df["Close"]
    price = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) >= 2 else np.nan
    prev5 = float(close.iloc[-6]) if len(close) >= 6 else np.nan

    previous_close = close.shift(1)
    true_range = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    prior_atr = float(true_range.rolling(14).mean().shift(1).iloc[-1]) if len(df) >= 16 else np.nan

    day_change = ((price / prev) - 1.0) * 100.0 if np.isfinite(prev) and prev > 0 else None
    ret_5d = ((price / prev5) - 1.0) * 100.0 if np.isfinite(prev5) and prev5 > 0 else None
    move_atr = (
        round((price - prev) / prior_atr, 6)
        if day_change is not None and np.isfinite(prior_atr) and prior_atr > 0
        else None
    )

    is_red = day_change is not None and day_change < 0

    if move_atr is None:
        setup, pts = "Insufficient data", 0
    elif trend_state == "DOWN":
        setup, pts = "Downtrend", 0
    elif move_atr < -2.0:
        setup, pts = "Knife / Crash", 8
    elif move_atr < -1.25:
        setup, pts = "Deep Red", 23
    elif move_atr <= -0.25:
        setup, pts = "Sweet-Spot Red", 30
    elif move_atr < 0:
        setup, pts = "Mild Red", 20
    elif move_atr <= 0.35 and ret_5d is not None and ret_5d <= -2.0:
        setup, pts = "Multi-Day Dip", 14
    else:
        setup, pts = "Green / Wait", 4

    return {
        "price_as_of": df.index[-1].strftime("%Y-%m-%d"),
        "day_change_pct": round(day_change, 2) if day_change is not None else None,
        "ret_5d_pct": round(ret_5d, 2) if ret_5d is not None else None,
        "day_move_atr": round(move_atr, 2) if move_atr is not None else None,
        "is_red_day": is_red,
        "entry_setup": setup,
        "entry_points": pts,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  OPTIONS & EARNINGS FETCHERS
# ═══════════════════════════════════════════════════════════════════════════

def _norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _bs_put_delta(S, K, T, r, sigma):
    """Black-Scholes put delta (negative, e.g. -0.24) used for strike selection."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = (log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    return _norm_cdf(d1) - 1.0


def _find_wheel_expiry(expirations, dte_min=30, dte_max=45, min_days=14):
    """Find the expiry closest to the midpoint of [dte_min, dte_max],
    preferring expiries strictly inside the window."""
    today = datetime.now().date()
    target = (dte_min + dte_max) / 2.0
    in_window = []
    fallback = []
    for exp_str in expirations:
        try:
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        dte = (exp_date - today).days
        if dte < min_days:
            continue
        diff = abs(dte - target)
        if dte_min <= dte <= dte_max:
            in_window.append((diff, exp_str, dte))
        else:
            fallback.append((diff, exp_str, dte))
    if in_window:
        in_window.sort(key=lambda x: x[0])
        return in_window[0][1], in_window[0][2]
    if fallback:
        fallback.sort(key=lambda x: x[0])
        return fallback[0][1], fallback[0][2]
    return None, None


def _wheel_expiries(expirations, dte_min, dte_max):
    """Expiries to try, best first: inside the window, then up to 20 days either side."""
    today = datetime.now().date()
    target = (dte_min + dte_max) / 2.0
    ranked = []
    for exp_str in expirations:
        try:
            dte = (datetime.strptime(exp_str, "%Y-%m-%d").date() - today).days
        except ValueError:
            continue
        if max(14, dte_min - 20) <= dte <= dte_max + 20:
            ranked.append((not dte_min <= dte <= dte_max, abs(dte - target), exp_str, dte))
    return [(exp_str, dte) for _, _, exp_str, dte in sorted(ranked)]


def _pick_put_contract(puts, spot, dte, delta_min, delta_max, atm_iv=None, strict=False):
    """Select the OTM put closest to midpoint of [delta_min, delta_max] and compute yields.

    With strict, return None unless a put inside the delta band has a live bid.
    """
    if puts is None or puts.empty or dte <= 0 or spot <= 0:
        return None
    df = puts.copy()
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["iv_dec"] = pd.to_numeric(df["impliedVolatility"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["strike"])
    if df.empty:
        return None

    T = dte / 365.0
    r = 0.045
    fallback_sigma = (atm_iv / 100.0) if atm_iv else 0.30
    df["delta"] = df.apply(
        lambda row: _bs_put_delta(
            spot,
            float(row["strike"]),
            T,
            r,
            float(row["iv_dec"]) if float(row["iv_dec"]) > 0.03 else fallback_sigma,
        ),
        axis=1,
    )

    otm = df[df["strike"] < spot].copy()
    if otm.empty:
        otm = df.copy()

    target_delta = (delta_min + delta_max) / 2.0
    in_band = otm[(otm["delta"].abs() >= delta_min) & (otm["delta"].abs() <= delta_max)].copy()
    if strict:
        in_band = in_band[(in_band["strike"] < spot)
                          & (pd.to_numeric(in_band["bid"], errors="coerce") > 0)].copy()
        if in_band.empty:
            return None
    if not in_band.empty:
        pool = in_band
    else:
        capped = otm[otm["delta"].abs() <= delta_max].copy()
        pool = capped if not capped.empty else otm

    pool["delta_dist"] = (pool["delta"].abs() - target_delta).abs()
    best = pool.loc[pool["delta_dist"].idxmin()]

    def _safe_float(v, default=0.0):
        num = pd.to_numeric(v, errors="coerce")
        return float(num) if np.isfinite(num) else default

    strike = float(best["strike"])
    delta_actual = round(float(best["delta"]), 3)
    bid = _safe_float(best.get("bid", 0))
    ask = _safe_float(best.get("ask", 0))
    last = _safe_float(best.get("lastPrice", 0))
    oi = int(_safe_float(best.get("openInterest", 0)))
    vol = int(_safe_float(best.get("volume", 0)))

    if bid > 0 and ask > 0:
        mid = (bid + ask) / 2.0
    elif bid > 0:
        mid = bid
    elif last > 0:
        mid = last
    elif ask > 0:
        mid = ask / 2.0
    else:
        mid = 0.0

    otm_pct = round(((spot - strike) / spot) * 100.0, 1) if spot > 0 else 0.0
    yield_pct = round((mid / strike) * 100.0, 2) if strike > 0 and mid > 0 else None
    yield_month = round(yield_pct * (30.0 / dte), 2) if yield_pct is not None and dte > 0 else None
    yield_annual = round(yield_pct * (365.0 / dte), 1) if yield_pct is not None and dte > 0 else None

    return {
        "strike": round(strike, 2),
        "mid": round(mid, 2) if mid > 0 else None,
        "bid": round(bid, 2),
        "ask": round(ask, 2),
        "delta": delta_actual,
        "dte": dte,
        "otm_pct": otm_pct,
        "yield_pct": yield_pct,
        "yield_month": yield_month,
        "yield_annual": yield_annual,
        "oi": oi,
        "volume": vol,
    }


def fetch_wheel_options(ticker_str, delta_min=0.20, delta_max=0.30,
                        dte_min=30, dte_max=45, cache_dir=None):
    """Fetch 30-45 DTE ATM IV, the bucket-target wheel put, and the standardized
    30-day 30-delta put monthly ROC benchmark in one pass."""
    try:
        if cache_dir:
            opts = load_options(cache_dir, ticker_str)
            if not opts or not opts.get("expirations"):
                return None
            spot = opts.get("spot")
            expirations = opts["expirations"]
        else:
            t = yf.Ticker(ticker_str)
            expirations = t.options
            if not expirations:
                return None
            spot = t.fast_info.get("lastPrice") or t.info.get("regularMarketPrice")

        if spot is None or float(spot) <= 0:
            return None
        spot = float(spot)

        def load_puts(expiry):
            """(cleaned puts, at-the-money IV) for one expiry."""
            if cache_dir:
                puts = (opts["chains"].get(expiry) or {}).get("puts")
            else:
                puts = t.option_chain(expiry).puts
            if puts is None or puts.empty:
                return None, None
            puts = puts.copy()
            puts["strike"] = pd.to_numeric(puts["strike"], errors="coerce")
            puts["iv_dec"] = pd.to_numeric(puts["impliedVolatility"], errors="coerce").fillna(0.0)
            puts = puts.dropna(subset=["strike"])
            if puts.empty:
                return None, None
            atm = float(puts.loc[(puts["strike"] - spot).abs().idxmin(), "iv_dec"]) * 100.0
            return puts, round(atm, 1) if atm >= 5.0 else None

        # Move to a neighbouring expiry rather than sell a riskier strike.
        first = None
        for trade_exp, dte in _wheel_expiries(expirations, dte_min, dte_max):
            puts_clean, atm_iv = load_puts(trade_exp)
            if puts_clean is None:
                continue
            first = first or (trade_exp, dte, puts_clean, atm_iv)
            wheel_put = _pick_put_contract(
                puts_clean, spot, dte, delta_min, delta_max, atm_iv=atm_iv, strict=True)
            if wheel_put:
                break
        else:
            if first is None:
                return None
            # No live bid in the band (for example, market closed): keep the
            # nearest expiry, but never a put above the bucket's delta limit.
            trade_exp, dte, puts_clean, atm_iv = first
            wheel_put = _pick_put_contract(puts_clean, spot, dte, delta_min, delta_max, atm_iv=atm_iv)
            if wheel_put is None or wheel_put["strike"] >= spot or abs(wheel_put["delta"]) > delta_max:
                wheel_put = dict.fromkeys(
                    ("strike", "mid", "bid", "ask", "delta", "otm_pct",
                     "yield_pct", "yield_month", "yield_annual", "oi", "volume"))
                wheel_put["dte"] = dte
        wheel_put["atm_iv"] = atm_iv
        wheel_put["expiry"] = trade_exp

        # Standardized 30-day 30-delta benchmark put (preferring expiry closest to 30 DTE)
        exp30, dte30 = _find_wheel_expiry(expirations, dte_min=25, dte_max=35, min_days=14)
        if exp30 is None:
            exp30, dte30 = trade_exp, dte
        if exp30 == trade_exp:
            puts30 = puts_clean
        elif cache_dir:
            c30 = opts["chains"].get(exp30)
            puts30 = c30["puts"] if c30 else puts_clean
        else:
            puts30 = t.option_chain(exp30).puts

        p30 = _pick_put_contract(puts30, spot, dte30, 0.27, 0.33, atm_iv=atm_iv)
        if p30 is not None:
            p30["expiry"] = exp30
        wheel_put["put30"] = p30
        return wheel_put
    except Exception:
        return None


def fetch_earnings_dte(ticker_str, cache_dir=None):
    """Fetch days-to-next-earnings. Returns (dte_int, date_str) or (None, None)."""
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
            ed = datetime.strptime(str(earnings_date)[:10], "%Y-%m-%d").date()
        dte = (ed - datetime.now().date()).days
        if dte < -1:
            return None, None
        return max(dte, 0), ed.strftime("%Y-%m-%d")
    except Exception:
        return None, None


# ═══════════════════════════════════════════════════════════════════════════
#  SCORING & RISK FACTOR
# ═══════════════════════════════════════════════════════════════════════════

def classify_iv_elevation(iv, hv_base):
    """Ticker-relative IV elevation via IV / realized-vol ratio."""
    if iv is None or hv_base is None or hv_base <= 0:
        return None, "N/A"
    ratio = round(iv / hv_base, 2)
    if ratio >= 1.25:
        status = "HIGH"
    elif ratio >= 1.05:
        status = "ELEVATED"
    elif ratio >= 0.85:
        status = "NORMAL"
    else:
        status = "CHEAP"
    return ratio, status


def put_sell_score(row):
    """Transparent 0-100 CSP score built from 4 pillars (minus earnings penalty).

      1. Trend (0-25):         UP=25, FLAT=20, DOWN=4
      2. Red-Day Entry (0-30): Sweet-spot red=30, deep red=23, mild red=20,
                               multi-day dip=14, crash=8, green=4, downtrend=0
      3. IV / IV Rank (0-25):  IV Rank (0-15) + Ticker-relative IV/HV (0-10)
      4. 30-45d Yield (0-20):  Monthly cash-secured put ROC at target delta
      - Earnings Penalty:      -20 if <=7d, -10 if earnings fall before expiry

    Returns (total_score, breakdown_dict).
    """
    trend_state = row.get("trend_state", "FLAT")
    if trend_state == "UP":
        trend_pts = 25
    elif trend_state == "FLAT":
        trend_pts = 20
    else:
        trend_pts = 4

    entry_pts = int(row.get("entry_points", 0))

    # IV Elevation (0-25): blend IV Rank (0-15) + IV/HV ratio (0-10)
    iv_rank = row.get("iv_rank")
    iv_hv = row.get("iv_hv_ratio")
    if iv_rank is None and iv_hv is None:
        iv_pts = 12
    else:
        if iv_rank is None:
            ivr_pts = 8
        elif iv_rank >= 70:
            ivr_pts = 15
        elif iv_rank >= 50:
            ivr_pts = 12
        elif iv_rank >= 30:
            ivr_pts = 8
        elif iv_rank >= 15:
            ivr_pts = 5
        else:
            ivr_pts = 2

        if iv_hv is None:
            ratio_pts = 5
        elif iv_hv >= 1.25:
            ratio_pts = 10
        elif iv_hv >= 1.10:
            ratio_pts = 8
        elif iv_hv >= 0.95:
            ratio_pts = 5
        else:
            ratio_pts = 2

        iv_pts = ivr_pts + ratio_pts

    y_ann = row.get("opt_yield_annual")
    if y_ann is None:
        yield_pts = 10
    elif y_ann >= 25.0:
        yield_pts = 20
    elif y_ann >= 18.0:
        yield_pts = 16
    elif y_ann >= 12.0:
        yield_pts = 12
    elif y_ann >= 8.0:
        yield_pts = 8
    else:
        yield_pts = 4

    earnings_dte = row.get("earnings_dte")
    opt_dte = row.get("opt_dte") or 38
    ern_pen = 0
    if earnings_dte is not None:
        if earnings_dte <= 7:
            ern_pen = -20
        elif earnings_dte <= opt_dte:
            ern_pen = -10

    total = max(0, min(100, trend_pts + entry_pts + iv_pts + yield_pts + ern_pen))
    breakdown = {
        "trend": trend_pts,
        "entry": entry_pts,
        "iv": iv_pts,
        "yield": yield_pts,
        "earnings": ern_pen,
    }
    return total, breakdown


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def fetch_and_analyze(watchlist_items, period="1y", skip_iv=False,
                      skip_earnings=False, min_price=None, max_price=None,
                      cache_dir=None):
    source = "cache" if cache_dir else "yfinance"
    print(f"Scanning {len(watchlist_items)} tickers (source: {source})...")

    results = []
    chart_data = {}
    iv_history = _load_or_update_iv_history([x["symbol"] for x in watchlist_items]) if not skip_iv else {}

    for i, raw_item in enumerate(watchlist_items):
        item = _enrich_item_with_bucket(dict(raw_item), DEFAULT_BUCKETS) if "delta_min" not in raw_item else raw_item
        ticker = item["symbol"]
        sector = item.get("sector", "")
        notes = item.get("notes", "")
        try:
            print(f"  [{i+1}/{len(watchlist_items)}] {ticker:<5}", end=" ", flush=True)
            if cache_dir:
                df = load_price(cache_dir, ticker)
                if df is None:
                    print("SKIP (not in cache)")
                    continue
            else:
                df = yf.download(ticker, period=period, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if df is None or len(df) < 20:
                print("SKIP (insufficient data)")
                continue

            close = df["Close"].dropna()
            price = float(close.iloc[-1])
            if not np.isfinite(price) or price <= 0:
                print("SKIP (bad price)")
                continue
            if min_price and price < min_price:
                print(f"SKIP (${price:.2f} < ${min_price})")
                continue
            if max_price and price > max_price:
                print(f"SKIP (${price:.2f} > ${max_price})")
                continue

            df = df.copy()
            df["MA_20"] = df["Close"].rolling(20).mean()
            df["MA_50"] = df["Close"].rolling(50).mean()
            df["MA_200"] = df["Close"].rolling(200).mean()
            df["RSI_14"] = compute_rsi(df["Close"])

            trend = compute_trend(df)
            entry = compute_entry_timing(df, trend["trend_state"])
            rsi_val = float(df["RSI_14"].iloc[-1]) if np.isfinite(df["RSI_14"].iloc[-1]) else 50.0

            hv_20 = compute_realized_vol(df["Close"], 20)
            hv_60 = compute_realized_vol(df["Close"], 60)
            if hv_20 is not None and hv_60 is not None:
                hv_base = round(0.6 * hv_20 + 0.4 * hv_60, 1)
            else:
                hv_base = hv_20 or hv_60

            opt = (
                fetch_wheel_options(
                    ticker,
                    delta_min=item["delta_min"],
                    delta_max=item["delta_max"],
                    dte_min=item["dte_min"],
                    dte_max=item["dte_max"],
                    cache_dir=cache_dir,
                )
                if not skip_iv
                else None
            )

            iv = opt["atm_iv"] if opt else None
            iv_hv_ratio, iv_status = classify_iv_elevation(iv, hv_base)
            cached_ivs = list((iv_history.get(ticker) or {}).values())
            iv_rank, iv_low, iv_high, iv_rank_src = compute_iv_rank(iv, df["Close"], cached_ivs)
            p30 = opt.get("put30") if opt else None

            earnings_dte, earnings_date = (
                fetch_earnings_dte(ticker, cache_dir=cache_dir)
                if not skip_earnings
                else (None, None)
            )
            opt_dte = opt["dte"] if opt else None
            earnings_before_exp = bool(
                earnings_dte is not None and opt_dte is not None and earnings_dte <= opt_dte
            )

            row = {
                "ticker": ticker,
                "risk_bucket": item["risk_bucket"],
                "bucket_label": item["bucket_label"],
                "target_allocation_pct": item.get("target_allocation_pct", ""),
                "sector": sector,
                "notes": notes,
                "delta_band": f"{item['delta_min']:.2f}-{item['delta_max']:.2f}",
                "dte_band": f"{item['dte_min']}-{item['dte_max']}",
                "price": round(price, 2),
                "rsi": round(rsi_val, 1),
                "hv_20": hv_20,
                "hv_60": hv_60,
                "hv_base": hv_base,
                "iv": iv,
                "iv_hv_ratio": iv_hv_ratio,
                "iv_status": iv_status,
                "iv_rank": iv_rank,
                "iv_low": iv_low,
                "iv_high": iv_high,
                "iv_rank_src": iv_rank_src,
                "opt_strike": opt["strike"] if opt else None,
                "opt_mid": opt["mid"] if opt else None,
                "opt_bid": opt["bid"] if opt else None,
                "opt_ask": opt["ask"] if opt else None,
                "opt_delta": opt["delta"] if opt else None,
                "opt_dte": opt_dte,
                "opt_expiry": opt["expiry"] if opt else None,
                "opt_otm_pct": opt["otm_pct"] if opt else None,
                "opt_yield_pct": opt["yield_pct"] if opt else None,
                "opt_yield_month": opt["yield_month"] if opt else None,
                "opt_yield_annual": opt["yield_annual"] if opt else None,
                "opt_oi": opt["oi"] if opt else None,
                "p30_strike": p30["strike"] if p30 else None,
                "p30_mid": p30["mid"] if p30 else None,
                "p30_delta": p30["delta"] if p30 else None,
                "p30_dte": p30["dte"] if p30 else None,
                "p30_expiry": p30["expiry"] if p30 else None,
                "p30_roc_pct": p30["yield_pct"] if p30 else None,
                "p30_roc_month": p30["yield_month"] if p30 else None,
                "earnings_dte": earnings_dte,
                "earnings_date": earnings_date,
                "earnings_before_exp": earnings_before_exp,
            }
            row.update(trend)
            row.update(entry)
            score, breakdown = put_sell_score(row)
            row["score"] = score
            row["score_breakdown"] = breakdown
            results.append(row)

            # Up to 260 trading days (~1Y) for Lightweight Charts
            cdf = df.tail(260).copy()
            candles = []
            volumes = []
            ma20_pts, ma50_pts, ma200_pts = [], [], []
            for dt, r_bar in cdf.iterrows():
                t_str = dt.strftime("%Y-%m-%d")
                o, h, l, c = float(r_bar["Open"]), float(r_bar["High"]), float(r_bar["Low"]), float(r_bar["Close"])
                if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
                    continue
                candles.append({"time": t_str, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
                v_val = int(r_bar["Volume"]) if np.isfinite(r_bar["Volume"]) else 0
                volumes.append({
                    "time": t_str,
                    "value": v_val,
                    "color": "rgba(38, 166, 154, 0.28)" if c >= o else "rgba(239, 83, 80, 0.28)",
                })
                if np.isfinite(r_bar["MA_20"]):
                    ma20_pts.append({"time": t_str, "value": round(float(r_bar["MA_20"]), 2)})
                if np.isfinite(r_bar["MA_50"]):
                    ma50_pts.append({"time": t_str, "value": round(float(r_bar["MA_50"]), 2)})
                if np.isfinite(r_bar["MA_200"]):
                    ma200_pts.append({"time": t_str, "value": round(float(r_bar["MA_200"]), 2)})

            chart_data[ticker] = {
                "candles": candles,
                "volumes": volumes,
                "ma20": ma20_pts,
                "ma50": ma50_pts,
                "ma200": ma200_pts,
                **compute_overlays(df),
            }

            iv_s = f"IV:{iv:.0f}%(IVR:{iv_rank})" if iv is not None and iv_rank is not None else "IV:—"
            y_s = f"30dΔ30:{p30['yield_month']:.1f}%/mo" if p30 and p30.get("yield_month") is not None else ""
            b_short = bucket_label(item["risk_bucket"])
            print(f"OK  score:{score:2d}  {b_short}  {trend['trend_state']:<4}  {entry['entry_setup']:<14}  {iv_s:<16} {y_s}")

        except Exception as e:
            print(f"ERROR: {e}")

    results.sort(key=lambda x: (x["score"], x["risk_bucket"] == "blue_chip"), reverse=True)
    return results, chart_data


# ═══════════════════════════════════════════════════════════════════════════
#  HTML DASHBOARD (TradingView Lightweight Charts)
# ═══════════════════════════════════════════════════════════════════════════

def generate_html(results, chart_data):
    table_json = json.dumps(results)
    charts_json = json.dumps(chart_data)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    n_total = len(results)
    n_actionable = sum(1 for r in results if r["score"] >= 70 and r["is_red_day"] and r["trend_state"] in ("UP", "FLAT"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CSP Wheel Scanner</title>
<script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
  :root {{
    --bg: #0b0e14;
    --surface: #111621;
    --surface2: #171d2b;
    --border: #232b3d;
    --text: #e6ecf5;
    --text-dim: #7f8ca3;
    --green: #26a69a;
    --green-bright: #34d399;
    --green-bg: rgba(52, 211, 153, 0.12);
    --red: #ef5350;
    --red-bright: #f87171;
    --red-bg: rgba(248, 113, 113, 0.12);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.13);
    --blue: #60a5fa;
    --blue-bg: rgba(96, 165, 250, 0.13);
    --purple: #a78bfa;
    --purple-bg: rgba(167, 139, 250, 0.13);
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 13px;
    overflow: hidden;
  }}
  .mono {{ font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }}

  /* Header */
  .header {{
    height: 54px;
    padding: 0 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }}
  .header-left {{ display: flex; align-items: center; gap: 14px; }}
  .brand {{ font-size: 16px; font-weight: 700; letter-spacing: -0.3px; color: var(--text); }}
  .brand span {{ color: var(--green-bright); }}
  .strategy-tag {{
    font-size: 11px; color: var(--text-dim); background: var(--surface2);
    border: 1px solid var(--border); padding: 3px 9px; border-radius: 99px;
  }}
  .summary-pills {{ display: flex; gap: 8px; align-items: center; }}
  .sum-pill {{
    font-size: 11px; padding: 3px 10px; border-radius: 6px;
    background: var(--surface2); border: 1px solid var(--border); color: var(--text-dim);
  }}
  .sum-pill strong {{ color: var(--text); font-weight: 600; }}
  .sum-pill.hot {{ background: var(--green-bg); border-color: rgba(52,211,153,0.3); color: var(--green-bright); }}
  .sum-pill.hot strong {{ color: var(--green-bright); }}
  .header-meta {{ font-size: 11px; color: var(--text-dim); }}

  /* Main Split */
  .layout {{
    display: grid;
    grid-template-columns: 680px 1fr;
    height: calc(100vh - 54px);
  }}

  /* Left Table Panel */
  .table-panel {{
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background: var(--bg);
  }}
  .filter-bar {{
    padding: 10px 12px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }}
  .search-input {{
    width: 112px;
    background: var(--bg);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 5px 9px;
    border-radius: 6px;
    font-size: 12px;
    outline: none;
  }}
  .search-input:focus {{ border-color: var(--blue); }}
  .sep {{ width: 1px; height: 20px; background: var(--border); margin: 0 2px; }}
  .chip {{
    background: var(--surface2);
    border: 1px solid var(--border);
    color: var(--text-dim);
    padding: 4px 9px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.12s;
  }}
  .chip:hover {{ color: var(--text); border-color: #3a4661; }}
  .chip.active {{ background: var(--blue-bg); border-color: var(--blue); color: var(--blue); }}
  .chip.active-green {{ background: var(--green-bg); border-color: var(--green-bright); color: var(--green-bright); }}

  .table-wrap {{ flex: 1; overflow-y: auto; }}
  .table-wrap::-webkit-scrollbar {{ width: 6px; }}
  .table-wrap::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 3px; }}

  table {{ width: 100%; border-collapse: collapse; }}
  thead th {{
    position: sticky; top: 0; z-index: 5;
    background: var(--surface);
    padding: 8px 8px;
    text-align: left;
    font-size: 10px;
    font-weight: 600;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
  }}
  thead th.num {{ text-align: right; }}
  thead th:hover {{ color: var(--text); }}
  thead th.sorted {{ color: var(--green-bright); }}

  tbody tr {{
    border-bottom: 1px solid rgba(35, 43, 61, 0.65);
    cursor: pointer;
    transition: background 0.1s;
  }}
  tbody tr:hover {{ background: var(--surface2); }}
  tbody tr.selected {{ background: rgba(52, 211, 153, 0.09); }}
  td {{ padding: 8px 8px; white-space: nowrap; font-size: 12px; vertical-align: middle; }}
  td.num {{ text-align: right; }}

  .tk-wrap {{ display: flex; align-items: center; gap: 7px; }}
  .bucket-dot {{ width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }}
  .dot-blue {{ background: var(--blue); }}
  .dot-med {{ background: var(--purple); }}
  .tk-sym {{ font-weight: 700; font-size: 13px; color: var(--text); }}
  .tk-sub {{ font-size: 10px; color: var(--text-dim); max-width: 115px; overflow: hidden; text-overflow: ellipsis; }}

  .score-cell {{ display: inline-flex; align-items: center; gap: 6px; }}
  .score-num {{ font-weight: 700; width: 22px; text-align: right; }}
  .score-track {{ width: 34px; height: 5px; background: var(--surface2); border-radius: 3px; overflow: hidden; }}
  .score-fill {{ height: 100%; border-radius: 3px; }}

  .badge {{
    display: inline-block;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.3px;
  }}
  .b-green {{ background: var(--green-bg); color: var(--green-bright); }}
  .b-amber {{ background: var(--amber-bg); color: var(--amber); }}
  .b-red   {{ background: var(--red-bg); color: var(--red-bright); }}
  .b-blue  {{ background: var(--blue-bg); color: var(--blue); }}
  .b-purple {{ background: var(--purple-bg); color: var(--purple); }}
  .b-dim   {{ background: var(--surface2); color: var(--text-dim); }}

  .sub-val {{ display: block; font-size: 10px; color: var(--text-dim); margin-top: 1px; }}

  /* Right Detail & Chart Panel */
  .detail-panel {{
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background: var(--bg);
  }}
  .detail-top {{
    padding: 14px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  .detail-title {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .detail-ticker {{ font-size: 22px; font-weight: 700; letter-spacing: -0.5px; }}
  .detail-price {{ font-size: 18px; font-weight: 600; color: var(--text); }}
  .detail-chg {{ font-size: 13px; font-weight: 600; }}
  .detail-note {{
    font-size: 11px; color: var(--amber); background: var(--amber-bg);
    padding: 2px 8px; border-radius: 4px;
  }}
  .nav-btns {{ display: flex; gap: 6px; }}
  .nav-btn {{
    background: var(--surface2); border: 1px solid var(--border); color: var(--text);
    padding: 5px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 500;
  }}
  .nav-btn:hover {{ border-color: var(--blue); color: var(--blue); }}

  .ern-banner {{
    padding: 7px 20px;
    background: var(--red-bg);
    border-bottom: 1px solid rgba(248, 113, 113, 0.35);
    color: var(--red-bright);
    font-size: 12px;
    font-weight: 500;
    display: none;
  }}

  /* Cards Strip */
  .cards-strip {{
    display: grid;
    grid-template-columns: 1.35fr 1.25fr 1fr;
    gap: 12px;
    padding: 12px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }}
  .card {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .card-title {{
    font-size: 10px; text-transform: uppercase; letter-spacing: 0.6px;
    color: var(--text-dim); margin-bottom: 7px; display: flex; justify-content: space-between;
  }}
  .put-main {{ font-size: 15px; font-weight: 700; color: var(--text); margin-bottom: 4px; }}
  .put-grid {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 11px; color: var(--text-dim); }}
  .put-grid strong {{ color: var(--text); font-weight: 600; }}

  .breakdown-rows {{ display: flex; flex-direction: column; gap: 4px; }}
  .bk-row {{ display: grid; grid-template-columns: 78px 1fr 34px; align-items: center; gap: 8px; font-size: 11px; }}
  .bk-label {{ color: var(--text-dim); }}
  .bk-track {{ height: 5px; background: var(--surface2); border-radius: 3px; overflow: hidden; }}
  .bk-fill {{ height: 100%; border-radius: 3px; }}
  .bk-val {{ text-align: right; color: var(--text); font-weight: 600; }}

  .risk-header {{ display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }}
  .risk-score-big {{ font-size: 16px; font-weight: 700; }}
  .risk-reasons {{ list-style: none; display: flex; flex-direction: column; gap: 2px; font-size: 11px; color: var(--text-dim); }}
  .risk-reasons li::before {{ content: "• "; color: var(--border); }}

  /* Chart Controls + Container */
  .chart-toolbar {{
    padding: 8px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border);
    background: var(--bg);
  }}
  .tf-group, .layer-group {{ display: flex; gap: 6px; align-items: center; }}
  .tf-btn {{
    background: transparent; border: 1px solid transparent; color: var(--text-dim);
    padding: 3px 8px; border-radius: 5px; font-size: 11px; font-weight: 600; cursor: pointer;
  }}
  .tf-btn:hover {{ color: var(--text); }}
  .tf-btn.active {{ background: var(--surface2); border-color: var(--border); color: var(--text); }}

  .layer-pill {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 8px; border-radius: 5px; font-size: 11px;
    background: var(--surface); border: 1px solid var(--border); color: var(--text);
    cursor: pointer; user-select: none;
  }}
  .layer-pill.off {{ opacity: 0.35; }}
  .swatch {{ width: 8px; height: 3px; border-radius: 2px; }}

  .chart-wrap {{ flex: 1; position: relative; min-height: 260px; }}
  #tvChart {{ width: 100%; height: 100%; }}
  .ohlc-overlay {{
    position: absolute; top: 10px; left: 16px; z-index: 10;
    pointer-events: none; font-size: 11px; color: var(--text-dim);
    background: rgba(11, 14, 20, 0.72); padding: 4px 8px; border-radius: 5px;
    display: flex; gap: 10px;
  }}
  .ohlc-overlay strong {{ color: var(--text); }}

  .empty-state {{
    display: flex; align-items: center; justify-content: center;
    height: 100%; color: var(--text-dim); font-size: 14px;
  }}

  @media (max-width: 1180px) {{
    .layout {{ grid-template-columns: 500px 1fr; }}
    .cards-strip {{ grid-template-columns: 1fr 1fr; }}
  }}
{TA_CSS}</style>
</head>
<body>

<div class="header">
  <div class="header-left">
    <div class="brand">CSP <span>WHEEL</span> SCANNER</div>
    <div class="strategy-tag">30–45 DTE &middot; Lower &Delta; for riskier buckets</div>
    <div class="summary-pills">
      <div class="sum-pill hot">Actionable Red: <strong>{n_actionable}</strong></div>
    </div>
  </div>
  <div class="header-meta mono">{generated_at} &middot; {n_total} tickers</div>
</div>

<div class="layout">
  <!-- LEFT: CLEAN TABLE -->
  <div class="table-panel">
    <div class="filter-bar">
      <input class="search-input" type="text" id="searchInput" placeholder="Search...">
      <div class="sep"></div>
      {bucket_chips(results)}
      <div class="sep"></div>
      <button class="chip" id="fRed" onclick="toggleFilter('red')" title="Red day (close < prior close)">Red Day</button>
      <button class="chip" id="fTrend" onclick="toggleFilter('upflat')" title="UP or FLAT trend">Up / Flat</button>
      <button class="chip" id="fIv" onclick="toggleFilter('eleviv')" title="IV Rank >= 50 or IV/HV >= 1.10x">High IVR</button>
      <button class="chip" id="fErn" onclick="toggleFilter('noern')" title="No earnings before option expiry">No Ern Risk</button>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th onclick="sortBy('ticker')">Ticker</th>
            <th class="num sorted" onclick="sortBy('score')">Score</th>
            <th onclick="sortBy('risk_bucket')">Bucket</th>
            <th class="num" onclick="sortBy('day_change_pct')">Price / Day</th>
            <th onclick="sortBy('trend_state')">Trend</th>
            <th class="num" onclick="sortBy('iv_rank')" title="30-45d ATM IV and IV Rank (0-100)">IV / IVR</th>
            <th class="num" onclick="sortBy('opt_yield_month')" title="Bucket target 30-45d put strike, delta & monthly ROC">Wheel Put</th>
            <th class="num" onclick="sortBy('p30_roc_month')" title="Standardized 30-day 30-delta put monthly return on cash">30d &Delta;30</th>
            <th class="num" onclick="sortBy('earnings_dte')">ERN</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>
  </div>

  <!-- RIGHT: DETAIL & LIGHTWEIGHT CHART -->
  <div class="detail-panel">
    <div class="detail-top" id="detailTop" style="display:none;">
      <div class="detail-title">
        <span class="detail-ticker" id="dTicker"></span>
        <span class="badge" id="dBucket"></span>
        <span class="detail-price mono" id="dPrice"></span>
        <span class="detail-chg mono" id="dChg"></span>
        <span class="detail-note" id="dNote" style="display:none;"></span>
      </div>
      <div class="nav-btns">
        <button class="nav-btn" onclick="stepTicker(-1)">&larr; Prev</button>
        <button class="nav-btn" onclick="stepTicker(1)">Next &rarr;</button>
      </div>
    </div>

    <div class="ern-banner" id="ernBanner"></div>

    <div class="cards-strip" id="cardsStrip" style="display:none;">
      <div class="card" id="putCard"></div>
      <div class="card" id="scoreCard"></div>
      <div class="card" id="riskCard"></div>
    </div>

    <div class="chart-toolbar" id="chartToolbar" style="display:none;">
      <div class="tf-group">
        <button class="tf-btn" data-tf="65" onclick="setRange(65)">3M</button>
        <button class="tf-btn active" data-tf="130" onclick="setRange(130)">6M</button>
        <button class="tf-btn" data-tf="260" onclick="setRange(260)">1Y</button>
      </div>
      <div class="layer-group">
{TA_PILLS}        <div class="layer-pill" data-l="ma20" onclick="toggleLayer('ma20')"><span class="swatch" style="background:#60a5fa;"></span>20 MA</div>
        <div class="layer-pill" data-l="ma50" onclick="toggleLayer('ma50')"><span class="swatch" style="background:#f59e0b;"></span>50 MA</div>
        <div class="layer-pill" data-l="ma200" onclick="toggleLayer('ma200')"><span class="swatch" style="background:#a78bfa;"></span>200 MA</div>
        <div class="layer-pill" data-l="strike" onclick="toggleLayer('strike')"><span class="swatch" style="background:#34d399;"></span>Put Strike</div>
      </div>
    </div>

    <div class="chart-wrap" id="chartWrap">
      <div class="empty-state" id="emptyState">Select a ticker to inspect the setup</div>
      <div class="ohlc-overlay mono" id="ohlcOverlay" style="display:none;"></div>
      <div id="tvChart"></div>
    </div>
  </div>
</div>

<script>
const tableData = {table_json};
const chartData = {charts_json};

let sortCol = 'score', sortDir = -1;
let bucketFilter = 'all';
let activeFilters = new Set();
let filteredData = [...tableData];
let selectedTicker = null;
let selectedIdx = -1;
let currentRangeBars = 130;
let layers = {{ ma20: true, ma50: true, ma200: true, strike: true, ichimoku: true, fib: true, rsi: true }};

let tvChart = null;
let candleSeries = null, volSeries = null;
let ma20Series = null, ma50Series = null, ma200Series = null;
let strikeLine = null;

{BUCKET_JS}
function toggleFilter(name) {{
  activeFilters.has(name) ? activeFilters.delete(name) : activeFilters.add(name);
  document.getElementById('fRed').classList.toggle('active-green', activeFilters.has('red'));
  document.getElementById('fTrend').classList.toggle('active-green', activeFilters.has('upflat'));
  document.getElementById('fIv').classList.toggle('active-green', activeFilters.has('eleviv'));
  document.getElementById('fErn').classList.toggle('active-green', activeFilters.has('noern'));
  renderTable();
}}

function sortBy(col) {{
  if (sortCol === col) sortDir *= -1;
  else {{ sortCol = col; sortDir = (col === 'ticker' || col === 'risk_bucket') ? 1 : -1; }}
  document.querySelectorAll('thead th').forEach(th => th.classList.remove('sorted'));
  if (event && event.target) event.target.classList.add('sorted');
  renderTable();
}}

function getFiltered() {{
  const q = document.getElementById('searchInput').value.trim().toUpperCase();
  let data = [...tableData];
  if (q) data = data.filter(r => r.ticker.includes(q) || (r.sector || '').toUpperCase().includes(q));
  if (bucketFilter !== 'all') data = data.filter(r => r.risk_bucket === bucketFilter);
  if (activeFilters.has('red')) data = data.filter(r => r.is_red_day);
  if (activeFilters.has('upflat')) data = data.filter(r => r.trend_state === 'UP' || r.trend_state === 'FLAT');
  if (activeFilters.has('eleviv')) data = data.filter(r => (r.iv_rank !== null && r.iv_rank >= 50) || (r.iv_hv_ratio !== null && r.iv_hv_ratio >= 1.10));
  if (activeFilters.has('noern')) data = data.filter(r => !r.earnings_before_exp);

  const trendRank = {{ UP: 3, FLAT: 2, DOWN: 1 }};
  data.sort((a, b) => {{
    let av = sortCol === 'trend_state' ? (trendRank[a.trend_state] || 0) : a[sortCol];
    let bv = sortCol === 'trend_state' ? (trendRank[b.trend_state] || 0) : b[sortCol];
    if (sortCol === 'risk_bucket') {{ av = bucketRank(a); bv = bucketRank(b); }}
    if (av === null || av === undefined) av = sortDir > 0 ? 999999 : -999999;
    if (bv === null || bv === undefined) bv = sortDir > 0 ? 999999 : -999999;
    return (av > bv ? 1 : av < bv ? -1 : 0) * sortDir;
  }});
  return data;
}}

function scoreColor(s) {{
  return s >= 75 ? 'var(--green-bright)' : s >= 55 ? 'var(--amber)' : 'var(--red-bright)';
}}

function renderTable() {{
  filteredData = getFiltered();
  const tbody = document.getElementById('tableBody');
  tbody.innerHTML = filteredData.map((r, i) => {{
    const sc = scoreColor(r.score);
    const bCls = bucketClass(r);
    const bTxt = bucketShort(r);
    const tCls = r.trend_state === 'UP' ? 'b-green' : r.trend_state === 'FLAT' ? 'b-blue' : 'b-red';
    const chgColor = r.day_change_pct === null ? 'var(--text-dim)' : r.day_change_pct < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
    const chgTxt = r.day_change_pct === null ? '—' : (r.day_change_pct > 0 ? '+' : '') + r.day_change_pct.toFixed(2) + '%';

    const ivTxt = r.iv !== null ? r.iv.toFixed(0) + '%' : '—';
    const ivrColor = r.iv_rank === null ? 'var(--text-dim)' : r.iv_rank >= 60 ? 'var(--green-bright)' : r.iv_rank >= 35 ? 'var(--amber)' : 'var(--text-dim)';
    const ivrTxt = r.iv_rank !== null ? 'IVR ' + r.iv_rank : (r.iv_hv_ratio !== null ? r.iv_hv_ratio.toFixed(2) + 'x HV' : '—');
    const ivrTitle = `IV/HV: ${{r.iv_hv_ratio !== null ? r.iv_hv_ratio.toFixed(2) + 'x' : 'n/a'}} · ${{r.iv_rank_src || ''}}`;

    const putMain = r.opt_strike ? '$' + r.opt_strike + ' <span style="color:var(--text-dim);font-weight:400">&Delta;' + Math.abs(r.opt_delta).toFixed(2) + '</span>' : '—';
    const putSub = r.opt_yield_month !== null ? r.opt_yield_month.toFixed(1) + '%/mo · ' + r.opt_dte + 'd' : 'no chain';

    const p30Col = r.p30_roc_month === null ? 'var(--text-dim)' : r.p30_roc_month >= 3.0 ? 'var(--green-bright)' : r.p30_roc_month >= 1.5 ? 'var(--amber)' : 'var(--text)';
    const p30Main = r.p30_roc_month !== null ? r.p30_roc_month.toFixed(1) + '%/mo' : '—';
    const p30Sub = r.p30_strike ? '$' + r.p30_strike + ' · ' + r.p30_dte + 'd' : '';
    const p30Title = r.p30_strike ? `30d Δ30 benchmark: $${{r.p30_strike}} put @ $${{r.p30_mid}} (Δ${{r.p30_delta}}, ${{r.p30_dte}}d) → ${{r.p30_roc_pct}}% cycle` : '';

    let ernHtml = '<span style="color:var(--text-dim)">—</span>';
    if (r.earnings_dte !== null && r.earnings_dte !== undefined) {{
      const eCol = r.earnings_dte <= 7 ? 'var(--red-bright)' : r.earnings_before_exp ? 'var(--amber)' : 'var(--text-dim)';
      const warn = r.earnings_before_exp ? '⚠ ' : '';
      ernHtml = `<span style="color:${{eCol}}" title="Next earnings: ${{r.earnings_date || ''}}">${{warn}}${{r.earnings_dte}}d</span>`;
    }}

    return `
      <tr class="${{r.ticker === selectedTicker ? 'selected' : ''}}" id="row-${{r.ticker}}" onclick="selectTicker('${{r.ticker}}', ${{i}})">
        <td>
          <div>
            <div class="tk-sym">${{r.ticker}}</div>
            <div class="tk-sub">${{r.sector || r.bucket_label}}</div>
          </div>
        </td>
        <td class="num mono">
          <div class="score-cell">
            <span class="score-num" style="color:${{sc}}">${{r.score}}</span>
            <div class="score-track"><div class="score-fill" style="width:${{r.score}}%;background:${{sc}}"></div></div>
          </div>
        </td>
        <td><span class="badge ${{bCls}}">${{bTxt}}</span></td>
        <td class="num mono">
          <div>$${{r.price.toFixed(2)}}</div>
          <span class="sub-val" style="color:${{chgColor}}">${{chgTxt}}</span>
        </td>
        <td>
          <span class="badge ${{tCls}}">${{r.trend_state}}</span>
          <span class="sub-val">${{r.entry_setup}}</span>
        </td>
        <td class="num mono" title="${{ivrTitle}}">
          <div>${{ivTxt}}</div>
          <span class="sub-val" style="color:${{ivrColor}}">${{ivrTxt}}</span>
        </td>
        <td class="num mono">
          <div>${{putMain}}</div>
          <span class="sub-val">${{putSub}}</span>
        </td>
        <td class="num mono" title="${{p30Title}}">
          <div style="color:${{p30Col}};font-weight:600;">${{p30Main}}</div>
          <span class="sub-val">${{p30Sub}}</span>
        </td>
        <td class="num mono">${{ernHtml}}</td>
      </tr>
    `;
  }}).join('');
}}

function selectTicker(ticker, idx) {{
  selectedTicker = ticker;
  selectedIdx = idx;
  renderTable();
  renderDetail(ticker);
}}

function stepTicker(delta) {{
  if (!filteredData.length) return;
  const cur = filteredData.findIndex(r => r.ticker === selectedTicker);
  const next = cur < 0 ? 0 : (cur + delta + filteredData.length) % filteredData.length;
  selectTicker(filteredData[next].ticker, next);
  document.getElementById('row-' + filteredData[next].ticker)?.scrollIntoView({{ block: 'nearest' }});
}}

{TA_JS}
function initChart() {{
  if (tvChart || typeof LightweightCharts === 'undefined') return;
  const el = document.getElementById('tvChart');
  tvChart = LightweightCharts.createChart(el, {{
    layout: {{ background: {{ color: '#0b0e14' }}, textColor: '#7f8ca3', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 }},
    grid: {{ vertLines: {{ color: '#151b26' }}, horzLines: {{ color: '#151b26' }} }},
    crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
    rightPriceScale: {{ borderColor: '#232b3d' }},
    timeScale: {{ borderColor: '#232b3d', timeVisible: false }},
  }});

  volSeries = tvChart.addHistogramSeries({{
    priceFormat: {{ type: 'volume' }},
    priceScaleId: '',
  }});
  volSeries.priceScale().applyOptions({{ scaleMargins: {{ top: 0.82, bottom: 0 }} }});

  candleSeries = tvChart.addCandlestickSeries({{
    upColor: '#26a69a', downColor: '#ef5350',
    borderUpColor: '#26a69a', borderDownColor: '#ef5350',
    wickUpColor: '#26a69a', wickDownColor: '#ef5350',
  }});

  ma20Series = tvChart.addLineSeries({{ color: '#60a5fa', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
  ma50Series = tvChart.addLineSeries({{ color: '#f59e0b', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
  ma200Series = tvChart.addLineSeries({{ color: '#a78bfa', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});

  tvChart.subscribeCrosshairMove(param => {{
    const ov = document.getElementById('ohlcOverlay');
    if (!param || !param.time || !param.seriesData) return;
    const bar = param.seriesData.get(candleSeries);
    if (!bar) return;
    const cls = bar.close >= bar.open ? 'var(--green-bright)' : 'var(--red-bright)';
    ov.innerHTML = `
      <span>${{param.time}}</span>
      <span>O <strong>${{bar.open.toFixed(2)}}</strong></span>
      <span>H <strong>${{bar.high.toFixed(2)}}</strong></span>
      <span>L <strong>${{bar.low.toFixed(2)}}</strong></span>
      <span>C <strong style="color:${{cls}}">${{bar.close.toFixed(2)}}</strong></span>
    `;
  }});

  new ResizeObserver(() => {{
    if (tvChart) tvChart.applyOptions({{ width: el.clientWidth, height: el.clientHeight }});
  }}).observe(el);
}}

function renderDetail(ticker) {{
  const r = tableData.find(x => x.ticker === ticker);
  const cd = chartData[ticker];
  if (!r || !cd) return;

  document.getElementById('emptyState').style.display = 'none';
  document.getElementById('detailTop').style.display = 'flex';
  document.getElementById('cardsStrip').style.display = 'grid';
  document.getElementById('chartToolbar').style.display = 'flex';
  document.getElementById('ohlcOverlay').style.display = 'flex';

  document.getElementById('dTicker').textContent = r.ticker;
  const bEl = document.getElementById('dBucket');
  bEl.textContent = r.bucket_label + ' · ' + (r.sector || '');
  bEl.className = 'badge ' + bucketClass(r);

  document.getElementById('dPrice').textContent = '$' + r.price.toFixed(2);
  const chgEl = document.getElementById('dChg');
  if (r.day_change_pct !== null) {{
    chgEl.textContent = (r.day_change_pct > 0 ? '+' : '') + r.day_change_pct.toFixed(2) + '% (' + (r.day_move_atr !== null ? r.day_move_atr.toFixed(2) + ' ATR' : '') + ')';
    chgEl.style.color = r.day_change_pct < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
  }} else {{
    chgEl.textContent = '';
  }}

  const noteEl = document.getElementById('dNote');
  if (r.notes) {{ noteEl.textContent = r.notes; noteEl.style.display = 'inline-block'; }}
  else {{ noteEl.style.display = 'none'; }}

  const ernBanner = document.getElementById('ernBanner');
  if (r.earnings_before_exp) {{
    ernBanner.style.display = 'block';
    ernBanner.textContent = `⚠ Earnings in ${{r.earnings_dte}}d (${{r.earnings_date}}) — falls before the ${{r.opt_expiry}} put expiration. Consider waiting or sizing down.`;
  }} else {{
    ernBanner.style.display = 'none';
  }}

  // Card 1: Target 30-45d Wheel Put + 30d Δ30 Benchmark
  const p30Line = r.p30_strike ? `
    <div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--border);font-size:11px;color:var(--text-dim);" class="mono">
      30d &Delta;30 Bench: <strong style="color:var(--green-bright);">${{r.p30_roc_month !== null ? r.p30_roc_month.toFixed(2) + '%/mo' : '—'}}</strong>
      &nbsp;($${{r.p30_strike}} @ $${{r.p30_mid !== null ? r.p30_mid.toFixed(2) : '—'}}, &Delta;${{r.p30_delta}}, ${{r.p30_dte}}d)
    </div>
  ` : '';
  const putHtml = r.opt_strike ? `
    <div class="card-title"><span>Wheel Put (${{r.dte_band}}d · &Delta;${{r.delta_band}})</span><span class="mono">${{r.opt_expiry}}</span></div>
    <div class="put-main mono">$${{r.opt_strike}} Put @ $${{r.opt_mid !== null ? r.opt_mid.toFixed(2) : '—'}} <span style="font-size:12px;color:var(--green-bright);font-weight:600;">${{r.opt_yield_month !== null ? r.opt_yield_month.toFixed(2) + '%/mo' : ''}}</span> <span style="font-size:11px;color:var(--text-dim);font-weight:400;">(${{r.opt_yield_annual !== null ? r.opt_yield_annual.toFixed(0) + '%/yr' : ''}})</span></div>
    <div class="put-grid mono">
      <span>&Delta; <strong>${{r.opt_delta}}</strong></span>
      <span>DTE <strong>${{r.opt_dte}}d</strong></span>
      <span>OTM <strong>${{r.opt_otm_pct}}%</strong></span>
      <span>IV <strong>${{r.iv !== null ? r.iv.toFixed(0) + '%' : '—'}}</strong></span>
      <span title="${{r.iv_rank_src || ''}}">IVR <strong>${{r.iv_rank !== null ? r.iv_rank : '—'}}</strong> (${{r.iv_hv_ratio !== null ? r.iv_hv_ratio.toFixed(2) + 'x HV' : 'n/a'}})</span>
    </div>
    ${{p30Line}}
  ` : `
    <div class="card-title"><span>Wheel Put (${{r.dte_band}}d · &Delta;${{r.delta_band}})</span></div>
    <div class="put-main" style="color:var(--text-dim);">No option chain available</div>
    <div class="put-grid mono"><span>HV20 <strong>${{r.hv_20 !== null ? r.hv_20 + '%' : '—'}}</strong></span><span>HV60 <strong>${{r.hv_60 !== null ? r.hv_60 + '%' : '—'}}</strong></span></div>
  `;
  document.getElementById('putCard').innerHTML = putHtml;

  // Card 2: Transparent 4-Pillar Score Breakdown
  const bk = r.score_breakdown || {{ trend: 0, entry: 0, iv: 0, yield: 0, earnings: 0 }};
  const barRow = (label, val, max, color) => `
    <div class="bk-row">
      <span class="bk-label">${{label}}</span>
      <div class="bk-track"><div class="bk-fill" style="width:${{Math.max(0, Math.min(100, (val / max) * 100))}}%;background:${{color}}"></div></div>
      <span class="bk-val mono">${{val}}/${{max}}</span>
    </div>
  `;
  document.getElementById('scoreCard').innerHTML = `
    <div class="card-title"><span>Score Breakdown</span><span class="mono" style="color:${{scoreColor(r.score)}};font-weight:700;">${{r.score}} / 100</span></div>
    <div class="breakdown-rows">
      ${{barRow('Trend (' + r.trend_state + ')', bk.trend, 25, '#60a5fa')}}
      ${{barRow('Red Entry', bk.entry, 30, '#34d399')}}
      ${{barRow('IV / IVR', bk.iv, 25, '#f59e0b')}}
      ${{barRow('Put Yield', bk.yield, 20, '#a78bfa')}}
      ${{bk.earnings < 0 ? `<div class="bk-row"><span class="bk-label" style="color:var(--red-bright);">Earnings Pen</span><div></div><span class="bk-val mono" style="color:var(--red-bright);">${{bk.earnings}}</span></div>` : ''}}
    </div>
  `;

  // Card 3: Bucket & Volatility Profile
  const bCls = bucketClass(r);
  const allocTxt = r.target_allocation_pct ? r.target_allocation_pct + '% bag' : '';
  document.getElementById('riskCard').innerHTML = `
    <div class="card-title"><span>Bucket &amp; Vol</span><span class="badge ${{bCls}}">${{r.bucket_label}}</span></div>
    <div class="put-grid mono" style="margin-bottom:6px;">
      <span>Alloc <strong>${{allocTxt || '—'}}</strong></span>
      <span>Target <strong>&Delta;${{r.delta_band}}</strong></span>
    </div>
    <div class="put-grid mono">
      <span>HV20 <strong>${{r.hv_20 !== null ? r.hv_20 + '%' : '—'}}</strong></span>
      <span>HV60 <strong>${{r.hv_60 !== null ? r.hv_60 + '%' : '—'}}</strong></span>
      <span>${{r.dist_50ma_pct !== null ? `vs 50MA <strong>${{r.dist_50ma_pct > 0 ? '+' : ''}}${{r.dist_50ma_pct}}%</strong>` : `vs 20MA <strong>${{r.dist_20ma_pct > 0 ? '+' : ''}}${{r.dist_20ma_pct}}%</strong> (IPO)`}}</span>
      <span>RSI <strong>${{r.rsi}}</strong></span>
    </div>
  `;

  // Chart render
  initChart();
  if (!tvChart) return;
  candleSeries.setData(cd.candles);
  volSeries.setData(cd.volumes);
  taRender(tvChart, candleSeries, volSeries, cd, layers);
  ma20Series.setData(layers.ma20 ? cd.ma20 : []);
  ma50Series.setData(layers.ma50 ? cd.ma50 : []);
  ma200Series.setData(layers.ma200 ? cd.ma200 : []);

  if (strikeLine) {{
    candleSeries.removePriceLine(strikeLine);
    strikeLine = null;
  }}
  if (layers.strike && r.opt_strike) {{
    strikeLine = candleSeries.createPriceLine({{
      price: r.opt_strike,
      color: '#34d399',
      lineWidth: 2,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: `PUT $${{r.opt_strike}} (Δ${{Math.abs(r.opt_delta).toFixed(2)}} · ${{r.opt_dte}}d)`,
    }});
  }}

  const last = cd.candles[cd.candles.length - 1];
  if (last) {{
    const cls = last.close >= last.open ? 'var(--green-bright)' : 'var(--red-bright)';
    document.getElementById('ohlcOverlay').innerHTML = `
      <span>${{last.time}}</span>
      <span>O <strong>${{last.open.toFixed(2)}}</strong></span>
      <span>H <strong>${{last.high.toFixed(2)}}</strong></span>
      <span>L <strong>${{last.low.toFixed(2)}}</strong></span>
      <span>C <strong style="color:${{cls}}">${{last.close.toFixed(2)}}</strong></span>
    `;
  }}

  applyVisibleRange(cd.candles);
}}

function applyVisibleRange(candles) {{
  if (!tvChart || !candles || !candles.length) return;
  const total = candles.length;
  const fromIdx = Math.max(0, total - currentRangeBars);
  tvChart.timeScale().setVisibleLogicalRange({{ from: fromIdx, to: total + 4 }});
}}

function setRange(bars) {{
  currentRangeBars = bars;
  document.querySelectorAll('.tf-btn').forEach(b => b.classList.toggle('active', parseInt(b.dataset.tf) === bars));
  if (selectedTicker && chartData[selectedTicker]) applyVisibleRange(chartData[selectedTicker].candles);
}}

function toggleLayer(name) {{
  layers[name] = !layers[name];
  document.querySelector(`[data-l="${{name}}"]`).classList.toggle('off', !layers[name]);
  if (selectedTicker) renderDetail(selectedTicker);
}}

document.getElementById('searchInput').addEventListener('input', renderTable);
document.addEventListener('keydown', e => {{
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowDown' || e.key === 'j') {{ e.preventDefault(); stepTicker(1); }}
  if (e.key === 'ArrowUp' || e.key === 'k') {{ e.preventDefault(); stepTicker(-1); }}
}});

renderTable();
if (filteredData.length > 0) selectTicker(filteredData[0].ticker, 0);
</script>
</body>
</html>"""
    return html


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Put Selling Scanner v3 (CSP Wheel)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--watchlist", "-w", help="Watchlist file (.yaml, .csv, .txt)")
    parser.add_argument("--period", "-p", default="1y", help="Price history period (default: 1y)")
    parser.add_argument("--output", "-o", default="put_scanner_dashboard.html")
    parser.add_argument("--skip-iv", action="store_true", help="Skip options chain fetch")
    parser.add_argument("--skip-earnings", action="store_true", help="Skip earnings fetch")
    parser.add_argument("--min-price", type=float, default=None)
    parser.add_argument("--max-price", type=float, default=None)
    parser.add_argument("--cache", action="store_true", help="Use cached data from data_pull.py")
    parser.add_argument("--cache-dir", default=None, help="Specific cache directory")
    args = parser.parse_args()

    if args.watchlist:
        items = load_watchlist(args.watchlist)
        print(f"Loaded {len(items)} tickers from {args.watchlist}")
    else:
        items = [_enrich_item_with_bucket(dict(x), DEFAULT_BUCKETS) for x in DEFAULT_WATCHLIST]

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
        items,
        period=args.period,
        skip_iv=args.skip_iv,
        skip_earnings=args.skip_earnings,
        min_price=args.min_price,
        max_price=args.max_price,
        cache_dir=cache_d,
    )

    if not results:
        print("No results. Check your internet connection or watchlist.")
        sys.exit(1)

    html = generate_html(results, chart_data)
    with open(args.output, "w") as f:
        f.write(html)

    print(f"\n{'='*72}")
    print(f"  Dashboard: {args.output}  ({len(results)} tickers)")
    print(f"{'='*72}")
    print(f"  {'TICKER':<7} {'BUCKET':<14} {'SCORE':>5} {'TREND':<5} {'DAY%':>7} {'IVR':>5} {'30dΔ30/mo':>10} {'WHEEL PUT':>14}")
    print(f"  {'-'*70}")
    for r in results[:10]:
        chg = f"{r['day_change_pct']:+.1f}%" if r['day_change_pct'] is not None else "—"
        ivr = f"{r['iv_rank']}" if r['iv_rank'] is not None else "—"
        p30 = f"{r['p30_roc_month']:.2f}%/mo" if r['p30_roc_month'] is not None else "—"
        put = f"${r['opt_strike']:.0f} ({r['opt_yield_month']:.1f}%/m)" if r['opt_strike'] and r['opt_yield_month'] is not None else "—"
        print(f"  {r['ticker']:<7} {r['bucket_label']:<14} {r['score']:>5} {r['trend_state']:<5} {chg:>7} {ivr:>5} {p30:>10} {put:>14}")
    print()


if __name__ == "__main__":
    main()
