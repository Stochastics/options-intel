#!/usr/bin/env python3
"""
MORNING DATA PULL
-----------------
Fetches all market data once (price history, options chains, earnings)
and caches it locally. Then run any scanner with --cache to use the
cached data instead of hitting yfinance again.

USAGE:
    python data_pull.py                           # default watchlist, 9mo
    python data_pull.py -w watchlist.yaml          # custom watchlist
    python data_pull.py -w watchlist.yaml -p 2y    # 2 years of history
    python data_pull.py --skip-options             # price + earnings only (fast)

Then run scanners against the cache:
    python put_scanner.py -w watchlist.yaml --cache
    python long_call_scanner.py -w watchlist.yaml --cache
    python butterfly_scanner.py -w watchlist.yaml --cache
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

from cache_utils import (
    get_cache_dir, save_price, save_options, save_earnings, save_meta,
    load_meta, latest_cache_dir,
)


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
#  WATCHLIST LOADERS (same as scanners)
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
        for row in reader:
            sym = (row.get(ticker_col) or "").strip().upper()
            if sym:
                items.append({"symbol": sym})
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
        entries = []
    for entry in entries:
        if isinstance(entry, str):
            items.append({"symbol": entry.upper()})
        elif isinstance(entry, dict):
            sym = (entry.get("symbol") or entry.get("ticker") or "").upper()
            if sym:
                items.append({"symbol": sym})
    return items


# ═══════════════════════════════════════════════════════════════════════════
#  DATA FETCHERS
# ═══════════════════════════════════════════════════════════════════════════

def pull_price(ticker, period, cache_dir):
    """Download OHLCV price history and save to cache."""
    df = yf.download(ticker, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    if len(df) > 0:
        save_price(cache_dir, ticker, df)
    return len(df)


def pull_options(ticker, cache_dir, max_expiries=12):
    """
    Download options chains for expiries 7-200 days out.
    Caches expirations list, spot price, and calls/puts DataFrames.
    """
    try:
        t = yf.Ticker(ticker)
        expirations = t.options
        if not expirations:
            return 0

        spot = t.fast_info.get("lastPrice") or t.info.get("regularMarketPrice")
        if spot is None:
            return 0
        spot = float(spot)

        today = datetime.now().date()
        chains = {}
        count = 0
        for exp_str in expirations:
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
            days = (exp_date - today).days
            if days < 7:
                continue
            if days > 200:
                break
            if count >= max_expiries:
                break
            try:
                chain = t.option_chain(exp_str)
                chains[exp_str] = {
                    "calls": chain.calls,
                    "puts": chain.puts,
                }
                count += 1
            except Exception:
                continue

        data = {
            "expirations": list(chains.keys()),
            "spot": spot,
            "chains": chains,
        }
        save_options(cache_dir, ticker, data)
        return count

    except Exception:
        return 0


def pull_earnings(ticker, cache_dir):
    """Fetch next earnings date and save to cache."""
    try:
        t = yf.Ticker(ticker)
        cal = t.calendar
        if cal is None:
            save_earnings(cache_dir, ticker, None, None)
            return False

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
            save_earnings(cache_dir, ticker, None, None)
            return False

        if hasattr(earnings_date, "date"):
            ed = earnings_date.date() if hasattr(earnings_date, "to_pydatetime") else earnings_date
            if hasattr(ed, "date"):
                ed = ed.date()
        else:
            try:
                ed = datetime.strptime(str(earnings_date)[:10], "%Y-%m-%d").date()
            except Exception:
                save_earnings(cache_dir, ticker, None, None)
                return False

        today = datetime.now().date()
        dte = (ed - today).days
        if dte < -1:
            save_earnings(cache_dir, ticker, None, None)
            return False

        dte = max(dte, 0)
        save_earnings(cache_dir, ticker, dte, ed.strftime("%Y-%m-%d"))
        return True

    except Exception:
        save_earnings(cache_dir, ticker, None, None)
        return False


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Morning data pull — fetch once, run all scanners from cache",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES:
  %(prog)s                                  # default watchlist
  %(prog)s -w watchlist.yaml                # custom watchlist
  %(prog)s -w watchlist.yaml -p 2y          # 2 years history (for long call backtest)
  %(prog)s --skip-options                   # price + earnings only (fast)

THEN RUN SCANNERS:
  python put_scanner.py -w watchlist.yaml --cache
  python long_call_scanner.py -w watchlist.yaml --cache
  python butterfly_scanner.py -w watchlist.yaml --cache
        """,
    )
    parser.add_argument("--watchlist", "-w", help="Watchlist file (.txt, .csv, .yaml)")
    parser.add_argument("--period", "-p", default="2y",
                        help="Price history period (default: 2y — covers all scanners)")
    parser.add_argument("--skip-options", action="store_true",
                        help="Skip options chain fetch (much faster)")
    parser.add_argument("--skip-earnings", action="store_true",
                        help="Skip earnings date fetch")
    parser.add_argument("--max-expiries", type=int, default=12,
                        help="Max option expiries to cache per ticker (default: 12)")
    args = parser.parse_args()

    if args.watchlist:
        items = load_watchlist(args.watchlist)
        print(f"Loaded {len(items)} tickers from {args.watchlist}")
    else:
        items = [{"symbol": t} for t in DEFAULT_WATCHLIST]

    tickers = [item["symbol"] for item in items]
    cache_dir = get_cache_dir()

    print(f"╔{'═'*60}╗")
    print(f"║  MORNING DATA PULL                                         ║")
    print(f"║  {len(tickers)} tickers · period={args.period} · {datetime.now().strftime('%Y-%m-%d %H:%M')}        ║")
    print(f"║  Cache: {cache_dir:<51}║")
    print(f"╚{'═'*60}╝\n")

    t0 = time.time()

    # ── NDX (used by put scanner + long call scanner) ──
    print("Fetching NDX (^IXIC)...", end=" ", flush=True)
    n = pull_price("^IXIC", args.period, cache_dir)
    print(f"OK ({n} bars)")

    # ── Price data ──
    print(f"\n── PRICE HISTORY ({args.period}) ──")
    price_ok, price_fail = 0, 0
    for i, ticker in enumerate(tickers):
        print(f"  [{i+1}/{len(tickers)}] {ticker}...", end=" ", flush=True)
        try:
            n = pull_price(ticker, args.period, cache_dir)
            if n > 0:
                print(f"OK ({n} bars)")
                price_ok += 1
            else:
                print("SKIP (no data)")
                price_fail += 1
        except Exception as e:
            print(f"ERROR: {e}")
            price_fail += 1

    # ── Options chains ──
    opt_ok, opt_fail = 0, 0
    if not args.skip_options:
        print(f"\n── OPTIONS CHAINS (up to {args.max_expiries} expiries each) ──")
        for i, ticker in enumerate(tickers):
            print(f"  [{i+1}/{len(tickers)}] {ticker}...", end=" ", flush=True)
            try:
                n = pull_options(ticker, cache_dir, args.max_expiries)
                if n > 0:
                    print(f"OK ({n} expiries)")
                    opt_ok += 1
                else:
                    print("SKIP (no options)")
                    opt_fail += 1
            except Exception as e:
                print(f"ERROR: {e}")
                opt_fail += 1

    # ── Earnings ──
    ern_ok, ern_fail = 0, 0
    if not args.skip_earnings:
        print(f"\n── EARNINGS DATES ──")
        for i, ticker in enumerate(tickers):
            print(f"  [{i+1}/{len(tickers)}] {ticker}...", end=" ", flush=True)
            try:
                found = pull_earnings(ticker, cache_dir)
                if found:
                    from cache_utils import load_earnings
                    dte, dt = load_earnings(cache_dir, ticker)
                    print(f"OK (earnings in {dte}d — {dt})")
                else:
                    print("OK (no upcoming earnings)")
                ern_ok += 1
            except Exception as e:
                print(f"ERROR: {e}")
                ern_fail += 1

    # ── Save meta ──
    save_meta(cache_dir, tickers, args.period)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  DONE in {elapsed:.0f}s")
    print(f"  Cache: {cache_dir}")
    print(f"  Prices:   {price_ok} OK / {price_fail} failed")
    if not args.skip_options:
        print(f"  Options:  {opt_ok} OK / {opt_fail} failed")
    if not args.skip_earnings:
        print(f"  Earnings: {ern_ok} OK / {ern_fail} failed")
    print(f"{'='*60}")
    print(f"\n  Now run scanners with --cache:")
    print(f"    python put_scanner.py -w watchlist.yaml --cache")
    print(f"    python long_call_scanner.py -w watchlist.yaml --cache")
    print(f"    python butterfly_scanner.py -w watchlist.yaml --cache")


if __name__ == "__main__":
    main()
