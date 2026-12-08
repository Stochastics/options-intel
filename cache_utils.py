"""
Shared cache utilities for OPTIONS_INTEL scanners.

Cache layout:
    cache/YYYY-MM-DD/
        prices/AAPL.pkl          # OHLCV DataFrame
        prices/_IXIC.pkl         # NDX index data
        options/AAPL.pkl         # {expirations, chains, spot}
        earnings/AAPL.json       # {dte, date}
        meta.json                # pull timestamp, ticker list
"""

import json
import os
import pickle
from datetime import datetime

CACHE_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


def get_cache_dir(date=None):
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(CACHE_ROOT, date)


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ── PRICE DATA ─────────────────────────────────────────────────────────────

def save_price(cache_dir, ticker, df):
    d = os.path.join(cache_dir, "prices")
    _ensure_dir(d)
    path = os.path.join(d, f"{ticker.replace('^', '_')}.pkl")
    with open(path, "wb") as f:
        pickle.dump(df, f)


def load_price(cache_dir, ticker):
    path = os.path.join(cache_dir, "prices", f"{ticker.replace('^', '_')}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ── OPTIONS DATA ───────────────────────────────────────────────────────────

def save_options(cache_dir, ticker, data):
    """
    data = {
        "expirations": ["2025-01-17", ...],
        "spot": 150.25,
        "chains": {
            "2025-01-17": {"calls": calls_df, "puts": puts_df},
            ...
        }
    }
    """
    d = os.path.join(cache_dir, "options")
    _ensure_dir(d)
    path = os.path.join(d, f"{ticker}.pkl")
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_options(cache_dir, ticker):
    path = os.path.join(cache_dir, "options", f"{ticker}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ── EARNINGS DATA ──────────────────────────────────────────────────────────

def save_earnings(cache_dir, ticker, dte, date_str):
    d = os.path.join(cache_dir, "earnings")
    _ensure_dir(d)
    path = os.path.join(d, f"{ticker}.json")
    with open(path, "w") as f:
        json.dump({"dte": dte, "date": date_str}, f)


def load_earnings(cache_dir, ticker):
    path = os.path.join(cache_dir, "earnings", f"{ticker}.json")
    if not os.path.exists(path):
        return None, None
    with open(path) as f:
        data = json.load(f)
    return data.get("dte"), data.get("date")


# ── META ───────────────────────────────────────────────────────────────────

def save_meta(cache_dir, tickers, period):
    _ensure_dir(cache_dir)
    path = os.path.join(cache_dir, "meta.json")
    with open(path, "w") as f:
        json.dump({
            "pulled_at": datetime.now().isoformat(),
            "period": period,
            "tickers": tickers,
            "n_tickers": len(tickers),
        }, f, indent=2)


def load_meta(cache_dir):
    path = os.path.join(cache_dir, "meta.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def latest_cache_dir():
    """Find the most recent cache directory."""
    if not os.path.exists(CACHE_ROOT):
        return None
    dirs = sorted([d for d in os.listdir(CACHE_ROOT)
                   if os.path.isdir(os.path.join(CACHE_ROOT, d))], reverse=True)
    return os.path.join(CACHE_ROOT, dirs[0]) if dirs else None
