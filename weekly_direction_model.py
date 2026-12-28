#!/usr/bin/env python3
"""
WEEKLY DIRECTION MODEL
----------------------
A three-class classifier that predicts whether each watchlist ticker will be
DOWN, FLAT, or UP over the following week (t+1), given a feature matrix built
from price action, momentum derivatives, trend/volatility indicators, and
cross-sectional / market-regime context at week t.

This is deliberately different from the option scanners in this repo: it makes
no use of option chains and produces no trade recommendation. It is a research
harness for directional edge, validated strictly walk-forward in time.

DESIGN NOTES (read before trusting any number this prints)
==========================================================
1. Labels are volatility-scaled, not fixed-percent. "FLAT" means the forward
   week's return was small RELATIVE TO THAT TICKER'S OWN recent weekly vol.
   A 2% week in SPY and a 2% week in MSTR are not the same event. The band is
   +/- (flat_band * trailing weekly sigma), default 0.5 sigma, which puts
   roughly a third of observations in each class for most names.

2. Validation is walk-forward with an expanding window and a purge gap. The
   model is fit only on weeks strictly before the test week, with `--purge`
   weeks (default 1) dropped in between so the label horizon of the last
   training row cannot overlap the test week. Random k-fold on time series
   leaks the future into the past and manufactures accuracy that does not
   survive contact with a live market. We do not do that here.

3. The model is POOLED across tickers, not one model per ticker. Ten years of
   weekly bars is ~520 rows per ticker, which is far too little to fit anything
   nonlinear per name. Pooling across ~68 tickers gives ~29,000 rows. To make
   pooling legitimate, every feature is expressed in ticker-relative units
   (z-scores, percentiles, sigma multiples) rather than raw dollars.

4. All features at row t use only data available at the close of week t. The
   label uses week t+1. There is one shift() between them and it is asserted.

WHAT THIS ACTUALLY ACHIEVES
===========================
Averaged over five random seeds, each a full walk-forward over the same
24,727 out-of-sample predictions:

    UP-vs-rest AUC      0.5274  (sd 0.0025)   ~11 sd above chance
    one-vs-rest macro   0.5298  (sd 0.0011)
    balanced accuracy   0.3569  (sd 0.0029)   ~8 sd above 0.3333
    directional AUC     0.5067  (sd 0.0034)   only ~2 sd above chance
    3-class accuracy    0.3992  (sd 0.0026)   BELOW the 0.4208 majority rate

The signal is in UP-vs-rest, NOT in direction. Separating up weeks from
everything else is ~11 standard deviations above chance and stable on every
seed. Calling direction once the market has decided to move (UP vs DOWN with
FLAT excluded) is barely 2 sd above chance. Do not build a long/short strategy
on the directional number.

WHICH METRIC TO JUDGE A CHANGE ON: use UP-vs-rest AUC, not directional AUC.
Directional AUC has produced 0.5030, 0.5109, 0.5117 and 0.5176 at nominally
identical settings; that ~0.015 spread is twice the edge above 0.5000, so the
metric cannot tell a real improvement from a rerun. UP-vs-rest has sd 0.0025 against
an edge of 0.027, roughly a ten-to-one signal-to-noise ratio, and can. Use
--seed to check the spread on anything before believing it.

Log loss is WORSE than the prior baseline, meaning the probabilities are
overconfident in absolute terms even where their ranking has real skill.

Read the outputs as a relative sort, never as literal probabilities, and
re-run across several seeds before believing that any change you make helped.
The cumulative-edge chart in the dashboard has no costs or slippage and is a
diagnostic, not a backtest. Weekly direction from public price data alone is
close to unpredictable; that is the expected result, not a bug in this harness.

USAGE
    python3 weekly_direction_model.py -w watchlist.yaml
    python3 weekly_direction_model.py -w watchlist.yaml --years 8 --model gb
    python3 weekly_direction_model.py -w watchlist.yaml --flat-band 0.75
    python3 weekly_direction_model.py -w watchlist.yaml --no-cache   # refetch
    python3 weekly_direction_model.py --tickers NVDA,AMD,SPY --years 3

OUTPUT
    weekly_direction.html   interactive diagnostics dashboard
    data/direction/predictions_<date>.csv   next-week predictions
    data/direction/oos_predictions.csv      full walk-forward test-set record
"""

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_auc_score, log_loss,
    brier_score_loss, roc_curve, classification_report,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data", "direction")
RAW_CACHE = os.path.join(OUT_DIR, "raw_daily.parquet")

CLASSES = ["DOWN", "FLAT", "UP"]
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}

# Market / macro context symbols pulled alongside the watchlist.
MARKET_SYMBOLS = {
    "^GSPC": "spx",
    "^IXIC": "ndx",
    "^VIX": "vix",
    "^TNX": "tnx",     # 10y yield
    "HYG": "hyg",      # credit risk appetite
    "TLT": "tlt",      # duration
    "DX-Y.NYB": "dxy", # dollar
}


# ═══════════════════════════════════════════════════════════════════════════
#  WATCHLIST
# ═══════════════════════════════════════════════════════════════════════════

def load_watchlist(path):
    """Return [{'symbol':..., 'sector':...}] from the repo's YAML format."""
    if not HAS_YAML:
        sys.exit("ERROR: pyyaml not installed. Run: pip install pyyaml")
    with open(path) as f:
        data = yaml.safe_load(f)

    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        root = data.get("options_bag") if isinstance(data.get("options_bag"), dict) else data
        entries = (root.get("tickers") or root.get("watchlist")
                   or root.get("symbols") or [])
    else:
        sys.exit(f"ERROR: unrecognized YAML structure in {path}")

    items = []
    for e in entries:
        if isinstance(e, str):
            items.append({"symbol": e.upper(), "sector": "Unknown"})
        elif isinstance(e, dict):
            sym = (e.get("symbol") or e.get("ticker") or "").upper()
            if sym:
                items.append({"symbol": sym,
                              "sector": e.get("sector") or "Unknown"})
    # de-dupe, preserve order
    seen, out = set(), []
    for it in items:
        if it["symbol"] not in seen:
            seen.add(it["symbol"])
            out.append(it)
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  DATA FETCH
# ═══════════════════════════════════════════════════════════════════════════

def fetch_daily(symbols, years, use_cache=True, quiet=False):
    """
    Download daily OHLCV for all symbols. Returns a long DataFrame with columns
    [date, symbol, Open, High, Low, Close, Volume].

    Cached to parquet so repeated model runs do not re-hit yfinance. The cache
    is invalidated when the requested symbol set is not a subset of the cached
    set, or when the cache's last bar is more than 4 days stale.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    start = (datetime.now() - timedelta(days=int(years * 365.25) + 90)).strftime("%Y-%m-%d")

    if use_cache and os.path.exists(RAW_CACHE):
        try:
            cached = pd.read_parquet(RAW_CACHE)
            have = set(cached["symbol"].unique())
            last = pd.to_datetime(cached["date"]).max()
            stale_days = (pd.Timestamp.now().normalize() - last.normalize()).days
            covers_start = pd.to_datetime(cached["date"]).min() <= pd.Timestamp(start) + pd.Timedelta(days=10)
            if set(symbols).issubset(have) and stale_days <= 4 and covers_start:
                if not quiet:
                    print(f"  Using cached daily data through {last.date()} "
                          f"({len(have)} symbols)")
                return cached[cached["symbol"].isin(symbols)].copy()
            if not quiet:
                reasons = []
                if not set(symbols).issubset(have):
                    reasons.append(f"{len(set(symbols) - have)} new symbols")
                if stale_days > 4:
                    reasons.append(f"{stale_days}d stale")
                if not covers_start:
                    reasons.append("shorter history")
                print(f"  Cache miss ({', '.join(reasons)}); refetching")
        except Exception as exc:
            if not quiet:
                print(f"  Cache unreadable ({exc}); refetching")

    if not HAS_YF:
        sys.exit("ERROR: yfinance not installed and no usable cache. "
                 "Run: pip install yfinance")

    if not quiet:
        print(f"  Downloading {len(symbols)} symbols from {start} ...")

    frames = []
    batch = 25
    for i in range(0, len(symbols), batch):
        chunk = symbols[i:i + batch]
        try:
            raw = yf.download(chunk, start=start, interval="1d",
                              auto_adjust=True, progress=False,
                              group_by="ticker", threads=True)
        except Exception as exc:
            print(f"    batch {i//batch + 1} failed: {exc}")
            continue

        for sym in chunk:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if sym not in raw.columns.get_level_values(0):
                        continue
                    df = raw[sym].copy()
                else:
                    df = raw.copy()
                df = df.dropna(subset=["Close"])
                if len(df) < 120:
                    continue
                df = df.reset_index()
                df.columns = [str(c) for c in df.columns]
                datecol = "Date" if "Date" in df.columns else df.columns[0]
                df = df.rename(columns={datecol: "date"})
                keep = ["date", "Open", "High", "Low", "Close", "Volume"]
                df = df[[c for c in keep if c in df.columns]]
                df["symbol"] = sym
                frames.append(df)
            except Exception:
                continue
        if not quiet:
            print(f"    {min(i + batch, len(symbols))}/{len(symbols)}")
        time.sleep(0.4)

    if not frames:
        sys.exit("ERROR: no price data downloaded.")

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Merge into the cache per symbol, keeping the UNION of old and new bars.
    #
    # A short run (`--tickers X --years 3`) must never shorten a symbol that a
    # longer run already cached. Replacing a symbol's rows wholesale does
    # exactly that, and the damage is silent: the panel simply loses early
    # history for those names, which shifts breadth, cross-sectional ranks and
    # every fold that spans the truncated period. Concatenating and dropping
    # duplicate (symbol, date) pairs keeps the longest history seen so far.
    #
    # New rows win on conflict, so genuine adjustment revisions (splits,
    # dividends) still propagate.
    try:
        if os.path.exists(RAW_CACHE):
            old = pd.read_parquet(RAW_CACHE)
            old["date"] = pd.to_datetime(old["date"])
            merged = pd.concat([old, out], ignore_index=True)
            merged = (merged.sort_values(["symbol", "date"])
                            .drop_duplicates(["symbol", "date"], keep="last")
                            .reset_index(drop=True))
        else:
            merged = out
        merged.to_parquet(RAW_CACHE, index=False)
    except Exception as exc:
        print(f"  (cache write skipped: {exc})")

    return out


# ═══════════════════════════════════════════════════════════════════════════
#  INDICATORS  (daily series in, daily series out)
# ═══════════════════════════════════════════════════════════════════════════

def rsi(close, period=14):
    d = close.diff()
    gain = d.clip(lower=0.0)
    loss = (-d).clip(lower=0.0)
    ag = gain.ewm(com=period - 1, min_periods=period).mean()
    al = loss.ewm(com=period - 1, min_periods=period).mean()
    return 100 - 100 / (1 + ag / al.replace(0, np.nan))


def true_range(high, low, close):
    pc = close.shift(1)
    return pd.concat([(high - low).abs(),
                      (high - pc).abs(),
                      (low - pc).abs()], axis=1).max(axis=1)


def atr(high, low, close, period=14):
    return true_range(high, low, close).ewm(alpha=1 / period,
                                            min_periods=period).mean()


def adx(high, low, close, period=14):
    """Wilder ADX plus directional components. Returns (adx, +di, -di)."""
    up = high.diff()
    dn = -low.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = true_range(high, low, close)

    a = 1 / period
    atr_ = tr.ewm(alpha=a, min_periods=period).mean()
    pdi = 100 * pd.Series(plus_dm, index=high.index).ewm(alpha=a, min_periods=period).mean() / atr_
    mdi = 100 * pd.Series(minus_dm, index=high.index).ewm(alpha=a, min_periods=period).mean() / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=a, min_periods=period).mean(), pdi, mdi


def macd(close, fast=12, slow=26, signal=9):
    ef = close.ewm(span=fast, min_periods=fast).mean()
    es = close.ewm(span=slow, min_periods=slow).mean()
    line = ef - es
    sig = line.ewm(span=signal, min_periods=signal).mean()
    return line, sig, line - sig


def bollinger_pctb(close, period=20, k=2.0):
    ma = close.rolling(period).mean()
    sd = close.rolling(period).std()
    upper, lower = ma + k * sd, ma - k * sd
    width = (upper - lower) / ma.replace(0, np.nan)
    pctb = (close - lower) / (upper - lower).replace(0, np.nan)
    return pctb, width


def stochastic_k(high, low, close, period=14):
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return 100 * (close - ll) / (hh - ll).replace(0, np.nan)


def cci(high, low, close, period=20):
    tp = (high + low + close) / 3
    ma = tp.rolling(period).mean()
    md = (tp - ma).abs().rolling(period).mean()
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def money_flow_index(high, low, close, volume, period=14):
    tp = (high + low + close) / 3
    mf = tp * volume
    up = mf.where(tp > tp.shift(1), 0.0).rolling(period).sum()
    dn = mf.where(tp < tp.shift(1), 0.0).rolling(period).sum()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def on_balance_volume(close, volume):
    return (np.sign(close.diff()).fillna(0) * volume).cumsum()


def hurst_proxy(close, window=100):
    """
    Cheap variance-ratio proxy for trending vs mean-reverting behavior.
    >0 means multi-day moves are larger than a random walk implies (trending);
    <0 means they are smaller (mean-reverting / chop).
    """
    r = np.log(close).diff()
    v1 = r.rolling(window).var()
    v5 = r.rolling(5).sum().rolling(window).var()
    return np.log((v5 / (5 * v1)).replace([np.inf, -np.inf], np.nan))


# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════
#
#  Everything below is computed on DAILY bars, then sampled at the last daily
#  bar of each week. That sampled row is the feature vector for week t. The
#  label is built from week t+1's close-to-close return. No feature ever reads
#  a bar dated after the sample point.
#
#  Feature families:
#    1. Momentum / return derivatives  (1st and 2nd derivative of price)
#    2. Trend structure                (MAs, ADX, Ichimoku, position in range)
#    3. Mean reversion / oscillators   (RSI, %B, stochastic, CCI, z-score)
#    4. Volatility state               (realized vol, vol-of-vol, ATR%, regime)
#    5. Volume / flow                  (MFI, OBV slope, volume surge)
#    6. Market regime                  (VIX, breadth, credit, yields, dollar)
#    7. Cross-sectional rank           (this ticker vs the rest of the universe)
#    8. Calendar                       (month, week-of-year seasonality)
# ═══════════════════════════════════════════════════════════════════════════

def build_ticker_features(df):
    """
    df: daily OHLCV for ONE symbol, date-sorted, indexed 0..n-1.
    Returns a daily DataFrame of features with a 'date' column.
    """
    d = df.copy().reset_index(drop=True)
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    logc = np.log(c)
    r1 = logc.diff()

    f = pd.DataFrame({"date": d["date"]})
    f["close"] = c

    # ── 1. MOMENTUM: returns over multiple horizons ────────────────────────
    # These are the "derivatives of price" — each is a discrete velocity over
    # a different lookback, expressed in log terms so they compose additively.
    for n, name in [(5, "1w"), (10, "2w"), (21, "1m"), (63, "3m"), (126, "6m"), (252, "12m")]:
        f[f"ret_{name}"] = logc.diff(n)

    # Acceleration: change in velocity. Positive = momentum building.
    f["accel_1w"] = f["ret_1w"] - f["ret_1w"].shift(5)
    f["accel_1m"] = f["ret_1m"] - f["ret_1m"].shift(21)
    f["accel_3m"] = f["ret_3m"] - f["ret_3m"].shift(63)

    # Third derivative (jerk) on the weekly horizon — is acceleration itself
    # rolling over? Useful for catching exhaustion at momentum tops.
    f["jerk_1w"] = f["accel_1w"] - f["accel_1w"].shift(5)

    # 12-1 momentum: classic academic factor, skips the last month to avoid
    # the short-term reversal effect contaminating the long-term trend signal.
    f["mom_12_1"] = logc.diff(252) - logc.diff(21)

    # ── 2. TREND STRUCTURE ─────────────────────────────────────────────────
    for n in (10, 20, 50, 200):
        ma = c.rolling(n).mean()
        f[f"px_vs_sma{n}"] = c / ma - 1          # distance above/below MA
        f[f"sma{n}_slope"] = np.log(ma).diff(10)  # is the MA itself rising?

    f["sma20_vs_50"] = c.rolling(20).mean() / c.rolling(50).mean() - 1
    f["sma50_vs_200"] = c.rolling(50).mean() / c.rolling(200).mean() - 1

    adx_v, pdi, mdi = adx(h, l, c, 14)
    f["adx"] = adx_v
    f["di_spread"] = pdi - mdi                    # signed trend direction
    f["adx_slope"] = adx_v.diff(10)               # trend strengthening?

    macd_line, macd_sig, macd_hist = macd(c)
    atr14 = atr(h, l, c, 14)
    # Normalize MACD by ATR so it is comparable across a $9 stock and a $900 one.
    f["macd_norm"] = macd_line / atr14.replace(0, np.nan)
    f["macd_hist_norm"] = macd_hist / atr14.replace(0, np.nan)

    # Ichimoku cloud position: where price sits relative to forward-shifted
    # support/resistance. The shift(26) is backward-looking here (the cloud
    # plotted at today was computed from data 26 bars ago), so this is safe.
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)
    f["ichi_pos"] = np.where(c > cloud_top, 1.0,
                             np.where(c < cloud_bot, -1.0, 0.0))
    f["ichi_dist"] = (c - (cloud_top + cloud_bot) / 2) / atr14.replace(0, np.nan)
    f["tenkan_kijun"] = (tenkan - kijun) / atr14.replace(0, np.nan)

    # Position within the trailing range (a normalized Fibonacci-style read).
    for n in (20, 60, 252):
        hh, ll = h.rolling(n).max(), l.rolling(n).min()
        f[f"range_pos_{n}"] = (c - ll) / (hh - ll).replace(0, np.nan)
    f["dist_52w_high"] = c / h.rolling(252).max() - 1
    f["dist_52w_low"] = c / l.rolling(252).min() - 1

    # ── 3. MEAN REVERSION / OSCILLATORS ────────────────────────────────────
    f["rsi14"] = rsi(c, 14)
    f["rsi5"] = rsi(c, 5)
    f["rsi_slope"] = f["rsi14"].diff(5)
    pctb, bbw = bollinger_pctb(c, 20)
    f["bb_pctb"] = pctb
    f["bb_width"] = bbw
    f["bb_squeeze"] = bbw / bbw.rolling(126).mean().replace(0, np.nan)
    f["stoch_k"] = stochastic_k(h, l, c, 14)
    f["cci20"] = cci(h, l, c, 20)
    # Z-score of price against its own 60-day distribution.
    f["px_zscore_60"] = (c - c.rolling(60).mean()) / c.rolling(60).std().replace(0, np.nan)
    # Short-term reversal: last week's return, sign-flipped by convention when
    # interpreting, but left raw here so the model learns the sign itself.
    f["reversal_5d"] = -logc.diff(5)

    # ── 4. VOLATILITY STATE ────────────────────────────────────────────────
    rv20 = r1.rolling(20).std() * np.sqrt(252)
    rv60 = r1.rolling(60).std() * np.sqrt(252)
    f["rvol_20"] = rv20
    f["rvol_ratio"] = rv20 / rv60.replace(0, np.nan)   # vol expanding/contracting
    f["vol_of_vol"] = rv20.rolling(60).std() / rv20.rolling(60).mean().replace(0, np.nan)
    f["atr_pct"] = atr14 / c.replace(0, np.nan)
    f["rvol_pctile"] = rv20.rolling(252).rank(pct=True)
    f["downside_vol"] = r1.clip(upper=0).rolling(60).std() * np.sqrt(252)
    f["skew_60"] = r1.rolling(60).skew()
    f["kurt_60"] = r1.rolling(60).kurt()
    f["hurst"] = hurst_proxy(c, 100)
    # Max drawdown from the trailing 6-month peak.
    f["dd_from_peak"] = c / c.rolling(126).max() - 1

    # Gap behavior: overnight risk that a weekly close-to-close model must know.
    gap = np.log(d["Open"] / c.shift(1))
    f["gap_mean_20"] = gap.rolling(20).mean()
    f["gap_absmean_20"] = gap.abs().rolling(20).mean()

    # ── 5. VOLUME / FLOW ───────────────────────────────────────────────────
    f["mfi14"] = money_flow_index(h, l, c, v, 14)
    f["vol_surge"] = v / v.rolling(60).mean().replace(0, np.nan)
    obv = on_balance_volume(c, v)
    f["obv_slope"] = obv.diff(21) / v.rolling(60).mean().replace(0, np.nan) / 21
    f["dollar_vol_z"] = ((c * v) - (c * v).rolling(60).mean()) / (c * v).rolling(60).std().replace(0, np.nan)
    # Amihud illiquidity: return impact per dollar traded.
    f["illiq"] = (r1.abs() / (c * v).replace(0, np.nan)).rolling(21).mean() * 1e9

    return f


def build_market_features(mkt_daily):
    """
    mkt_daily: dict of {alias: daily DataFrame} for the MARKET_SYMBOLS.
    Returns one daily DataFrame of regime features, indexed by date.

    These are identical for every ticker on a given date. They carry the
    "what kind of week is the whole market having" information that a
    single-name feature set cannot see.
    """
    out = None
    for alias, df in mkt_daily.items():
        s = df.set_index("date")["Close"].sort_index()
        logs = np.log(s.replace(0, np.nan))
        cols = pd.DataFrame(index=s.index)

        if alias == "vix":
            # VIX is already a volatility level; use the level and its term
            # structure proxy rather than log returns of a return-like series.
            cols["vix_level"] = s
            cols["vix_chg_1w"] = s.diff(5)
            cols["vix_pctile"] = s.rolling(252).rank(pct=True)
            # Contango proxy: spot VIX vs its own 3-month average. Elevated
            # spot relative to average = stress; the reverse = complacency.
            cols["vix_vs_avg"] = s / s.rolling(63).mean().replace(0, np.nan) - 1
        elif alias == "tnx":
            cols["tnx_level"] = s
            cols["tnx_chg_1m"] = s.diff(21)
        else:
            cols[f"{alias}_ret_1w"] = logs.diff(5)
            cols[f"{alias}_ret_1m"] = logs.diff(21)
            cols[f"{alias}_rvol"] = logs.diff().rolling(20).std() * np.sqrt(252)
            if alias in ("spx", "ndx"):
                cols[f"{alias}_accel"] = cols[f"{alias}_ret_1m"] - cols[f"{alias}_ret_1m"].shift(21)
                cols[f"{alias}_vs_sma50"] = s / s.rolling(50).mean() - 1
                cols[f"{alias}_vs_sma200"] = s / s.rolling(200).mean() - 1
                cols[f"{alias}_dd"] = s / s.rolling(252).max() - 1

        out = cols if out is None else out.join(cols, how="outer")

    if out is None:
        return pd.DataFrame()

    out = out.sort_index().ffill(limit=5)

    # Risk-on/risk-off composite: credit spread proxy (HYG vs TLT).
    if "hyg_ret_1m" in out.columns and "tlt_ret_1m" in out.columns:
        out["credit_risk_appetite"] = out["hyg_ret_1m"] - out["tlt_ret_1m"]
    # Growth vs. broad market.
    if "ndx_ret_1m" in out.columns and "spx_ret_1m" in out.columns:
        out["ndx_minus_spx_1m"] = out["ndx_ret_1m"] - out["spx_ret_1m"]

    out.index.name = "date"
    return out.reset_index()


def build_breadth(feat_long):
    """
    Cross-sectional breadth from the universe itself: what fraction of names
    are above their 50/200-day averages on each date, and the dispersion of
    1-month returns. Computed from the ticker features we already have, so it
    costs no extra downloads and uses only same-date information.
    """
    g = feat_long.groupby("date")
    b = pd.DataFrame({
        "breadth_above_sma50": g["px_vs_sma50"].apply(lambda s: (s > 0).mean()),
        "breadth_above_sma200": g["px_vs_sma200"].apply(lambda s: (s > 0).mean()),
        "univ_ret_1m_median": g["ret_1m"].median(),
        "univ_ret_1w_median": g["ret_1w"].median(),
        "univ_dispersion_1m": g["ret_1m"].std(),
        "univ_rvol_median": g["rvol_20"].median(),
    })
    b["breadth_chg_1m"] = b["breadth_above_sma50"].diff(21)
    return b.reset_index()


def add_cross_sectional(wk):
    """
    Rank-transform selected features within each week, across the universe.

    This is what makes a pooled model coherent. 'RSI 70' means something
    different in a quiet tape than a violent one; 'RSI in the 95th percentile
    of the universe this week' means the same thing in both. Ranks are computed
    strictly within a single date, so they use no future information.
    """
    rank_cols = ["ret_1w", "ret_1m", "ret_3m", "mom_12_1", "rsi14",
                 "px_vs_sma50", "px_vs_sma200", "adx", "rvol_20",
                 "vol_surge", "dist_52w_high", "bb_pctb", "di_spread"]
    g = wk.groupby("week_end")
    for c in rank_cols:
        if c in wk.columns:
            wk[f"xs_{c}"] = g[c].rank(pct=True)
    # Relative strength vs. the universe median that same week.
    if "ret_1m" in wk.columns:
        wk["rs_1m"] = wk["ret_1m"] - g["ret_1m"].transform("median")
        wk["rs_1w"] = wk["ret_1w"] - g["ret_1w"].transform("median")
    return wk


# ═══════════════════════════════════════════════════════════════════════════
#  WEEKLY PANEL + LABELS
# ═══════════════════════════════════════════════════════════════════════════

def to_weekly(feat_daily):
    """
    Sample the daily feature frame at the LAST TRADING DAY of each week.

    We group by the week-ending Friday date rather than calling resample('W')
    on the features, because resample would average indicator values across the
    week. We want the state at Friday's close, which is when a decision would
    actually be made.
    """
    f = feat_daily.copy()
    f["week_end"] = f["date"] + pd.to_timedelta(
        (4 - f["date"].dt.dayofweek), unit="D")   # snap to that week's Friday
    last = f.groupby("week_end", as_index=False).tail(1).copy()
    last = last.rename(columns={"date": "asof_date"})
    return last.sort_values("week_end").reset_index(drop=True)


def add_labels(wk, flat_band=0.5, vol_window=26, min_band=0.005):
    """
    Build the t+1 label from the forward one-week close-to-close return.

    fwd_ret[t] = log(close[t+1] / close[t])

    The DOWN/FLAT/UP cut is at +/- (flat_band * sigma_t), where sigma_t is the
    trailing standard deviation of weekly log returns over `vol_window` weeks,
    known as of week t. Using a trailing (not full-sample) sigma is essential:
    a full-sample sigma would embed future volatility into a past label.

    `min_band` floors the band at 0.5% so that an unusually quiet stretch does
    not label pure noise as a directional move.

    Returns wk with: fwd_ret, band, label (0/1/2), label_name, fwd_ret_z.
    """
    w = wk.copy()
    w["fwd_ret"] = np.log(w["close"].shift(-1) / w["close"])

    wkly_ret = np.log(w["close"] / w["close"].shift(1))
    # shift(1) so sigma at week t uses returns strictly through week t.
    sigma = wkly_ret.rolling(vol_window, min_periods=min(12, vol_window)).std()
    w["wk_sigma"] = sigma
    w["band"] = np.maximum(flat_band * sigma, min_band)

    w["fwd_ret_z"] = w["fwd_ret"] / sigma.replace(0, np.nan)

    lab = np.where(w["fwd_ret"] > w["band"], CLASS_IDX["UP"],
                   np.where(w["fwd_ret"] < -w["band"], CLASS_IDX["DOWN"],
                            CLASS_IDX["FLAT"]))
    lab = pd.Series(lab, index=w.index, dtype="float")
    lab[w["fwd_ret"].isna() | w["band"].isna()] = np.nan
    w["label"] = lab
    w["label_name"] = w["label"].map(
        {v: k for k, v in CLASS_IDX.items()}).astype("object")
    return w


def assemble_panel(daily_long, market_feat, flat_band, vol_window, quiet=False):
    """
    Full pipeline: daily bars -> per-ticker daily features -> weekly panel
    -> labels -> market/breadth joins -> cross-sectional ranks.
    """
    per_ticker = []
    daily_feats = []
    symbols = sorted(daily_long["symbol"].unique())

    for sym in symbols:
        sub = daily_long[daily_long["symbol"] == sym].sort_values("date")
        if len(sub) < 260:
            continue
        try:
            fd = build_ticker_features(sub)
        except Exception as exc:
            if not quiet:
                print(f"    {sym}: feature build failed ({exc})")
            continue
        fd["symbol"] = sym
        daily_feats.append(fd)

    if not daily_feats:
        sys.exit("ERROR: no tickers had enough history to build features.")

    daily_feat_long = pd.concat(daily_feats, ignore_index=True)

    # Breadth is a daily cross-sectional statistic; compute before weekly sampling.
    breadth = build_breadth(daily_feat_long)

    for sym, fd in daily_feat_long.groupby("symbol"):
        wk = to_weekly(fd.drop(columns=["symbol"]))
        wk = add_labels(wk, flat_band=flat_band, vol_window=vol_window)
        wk["symbol"] = sym
        per_ticker.append(wk)

    panel = pd.concat(per_ticker, ignore_index=True)

    # Join market + breadth on the actual sampling date (asof_date), which is
    # the Friday close we sampled at, not the nominal week-end.
    if market_feat is not None and len(market_feat):
        panel = panel.merge(market_feat, left_on="asof_date",
                            right_on="date", how="left").drop(columns=["date"])
    panel = panel.merge(breadth, left_on="asof_date",
                        right_on="date", how="left").drop(columns=["date"])

    # Calendar seasonality, encoded cyclically so December and January are near.
    woy = panel["week_end"].dt.isocalendar().week.astype(float)
    panel["woy_sin"] = np.sin(2 * np.pi * woy / 52)
    panel["woy_cos"] = np.cos(2 * np.pi * woy / 52)
    panel["month"] = panel["week_end"].dt.month

    panel = add_cross_sectional(panel)
    panel = panel.sort_values(["week_end", "symbol"]).reset_index(drop=True)
    return panel


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL
# ═══════════════════════════════════════════════════════════════════════════

NON_FEATURES = {
    "symbol", "sector", "week_end", "asof_date", "close", "label",
    "label_name", "fwd_ret", "fwd_ret_z", "band", "wk_sigma", "month",
}


def feature_columns(panel):
    cols = [c for c in panel.columns
            if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(panel[c])]
    return cols


def make_model(kind, seed=42):
    """
    gb     HistGradientBoosting — the default. Handles NaNs natively, captures
           interactions (e.g. 'high RSI only matters when ADX is low'), and is
           the right first choice for tabular data of this size.
    logit  Multinomial logistic regression — the linear baseline. If gb cannot
           beat this, the nonlinearity is not earning its keep.
    rf     Random forest — a variance-reduction cross-check on gb.
    """
    if kind == "gb":
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=4,
            min_samples_leaf=60, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=25, random_state=seed)
    if kind == "logit":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=0.1)),
        ])
    if kind == "rf":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=500, max_depth=8, min_samples_leaf=40,
                max_features="sqrt", n_jobs=-1, random_state=seed)),
        ])
    sys.exit(f"ERROR: unknown model '{kind}'")


def walk_forward(panel, feat_cols, model_kind="gb", min_train_weeks=104,
                 step=4, purge=1, seed=42, quiet=False):
    """
    Expanding-window walk-forward validation.

    For each test block of `step` weeks:
        train on every week <= (block_start - purge - 1)
        predict the block
        refit and advance

    The purge gap matters. The label for training week T is realized during
    week T+1. Without a gap, the last training row's outcome window overlaps
    the first test week, and the model is being told part of the answer.

    Returns (oos_predictions_df, fitted_final_model, fold_records).
    """
    d = panel.dropna(subset=["label"]).copy()
    d["label"] = d["label"].astype(int)
    weeks = np.array(sorted(d["week_end"].unique()))

    if len(weeks) < min_train_weeks + step + purge + 4:
        sys.exit(f"ERROR: only {len(weeks)} usable weeks; need at least "
                 f"{min_train_weeks + step + purge + 4}. Use --years to pull "
                 f"more history or lower --min-train.")

    preds, folds = [], []
    start_i = min_train_weeks

    for i in range(start_i, len(weeks), step):
        test_weeks = weeks[i:i + step]
        if len(test_weeks) == 0:
            break
        cutoff = weeks[i - purge - 1] if i - purge - 1 >= 0 else weeks[0]

        tr = d[d["week_end"] <= cutoff]
        te = d[d["week_end"].isin(test_weeks)]
        if len(tr) < 500 or len(te) == 0:
            continue

        model = make_model(model_kind, seed)
        model.fit(tr[feat_cols], tr["label"])
        proba = model.predict_proba(te[feat_cols])

        # Align columns to the canonical class order; a fold missing a class
        # in training would otherwise silently shift the probability columns.
        classes = list(model.classes_) if hasattr(model, "classes_") else list(model[-1].classes_)
        P = np.zeros((len(te), 3))
        for j, cls in enumerate(classes):
            P[:, int(cls)] = proba[:, j]

        rec = te[["week_end", "asof_date", "symbol", "close", "label",
                  "fwd_ret", "fwd_ret_z", "band"]].copy()
        rec["p_down"], rec["p_flat"], rec["p_up"] = P[:, 0], P[:, 1], P[:, 2]
        rec["pred"] = P.argmax(axis=1)
        rec["fold"] = len(folds)
        preds.append(rec)

        folds.append({
            "fold": len(folds),
            "train_end": pd.Timestamp(cutoff).strftime("%Y-%m-%d"),
            "test_start": pd.Timestamp(test_weeks[0]).strftime("%Y-%m-%d"),
            "test_end": pd.Timestamp(test_weeks[-1]).strftime("%Y-%m-%d"),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "acc": float(accuracy_score(te["label"], P.argmax(axis=1))),
        })
        if not quiet and len(folds) % 10 == 0:
            print(f"    fold {len(folds)}: train<= {folds[-1]['train_end']} "
                  f"test {folds[-1]['test_start']} acc={folds[-1]['acc']:.3f}")

    if not preds:
        sys.exit("ERROR: walk-forward produced no folds.")

    oos = pd.concat(preds, ignore_index=True)

    # Final model: fit on everything labeled, for forecasting the live week.
    final = make_model(model_kind, seed)
    final.fit(d[feat_cols], d["label"])
    return oos, final, folds


# ═══════════════════════════════════════════════════════════════════════════
#  DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════════

def evaluate(oos):
    """
    Compute the out-of-sample metric set.

    Three-class metrics answer 'how often is it right'. The binary views answer
    'does the probability rank order the outcome', which is the question that
    actually matters for sizing a position. Both are reported because a model
    can have mediocre accuracy and still have real, tradeable AUC.

    Baselines are included for every metric. A 3-class accuracy of 0.40 sounds
    poor and a 0.52 binary AUC sounds fine; without the baseline neither number
    means anything.
    """
    y = oos["label"].values
    P = oos[["p_down", "p_flat", "p_up"]].values
    pred = oos["pred"].values
    m = {}

    m["n"] = int(len(oos))
    m["accuracy"] = float(accuracy_score(y, pred))
    # Majority-class baseline: what you get by always guessing the most common class.
    counts = np.bincount(y, minlength=3)
    m["baseline_majority"] = float(counts.max() / counts.sum())
    m["class_balance"] = {CLASSES[i]: float(counts[i] / counts.sum()) for i in range(3)}
    m["balanced_accuracy"] = float(np.mean([
        (pred[y == k] == k).mean() if (y == k).sum() else np.nan
        for k in range(3)]))

    try:
        m["log_loss"] = float(log_loss(y, P, labels=[0, 1, 2]))
        prior = counts / counts.sum()
        m["log_loss_baseline"] = float(log_loss(
            y, np.tile(prior, (len(y), 1)), labels=[0, 1, 2]))
    except Exception:
        m["log_loss"] = m["log_loss_baseline"] = float("nan")

    try:
        m["auc_ovr_macro"] = float(roc_auc_score(y, P, multi_class="ovr",
                                                 average="macro", labels=[0, 1, 2]))
    except Exception:
        m["auc_ovr_macro"] = float("nan")

    # ── Binary views ───────────────────────────────────────────────────────
    # UP vs NOT-UP, DOWN vs NOT-DOWN: one-vs-rest, all rows retained.
    m["binary"] = {}
    for name, k in [("UP_vs_rest", 2), ("DOWN_vs_rest", 0)]:
        yb = (y == k).astype(int)
        if 0 < yb.sum() < len(yb):
            m["binary"][name] = {
                "auc": float(roc_auc_score(yb, P[:, k])),
                "brier": float(brier_score_loss(yb, P[:, k])),
                "base_rate": float(yb.mean()),
            }

    # UP vs DOWN with FLAT excluded. This is the cleanest test of directional
    # skill: it asks whether, conditional on the market actually moving, the
    # model calls the direction. The score is p_up normalized against p_down so
    # the FLAT mass does not distort the ranking.
    mask = y != 1
    if mask.sum() > 50:
        yb = (y[mask] == 2).astype(int)
        denom = (P[mask, 2] + P[mask, 0])
        score = np.where(denom > 0, P[mask, 2] / np.where(denom > 0, denom, 1), 0.5)
        m["binary"]["UP_vs_DOWN_excl_flat"] = {
            "auc": float(roc_auc_score(yb, score)),
            "brier": float(brier_score_loss(yb, score)),
            "base_rate": float(yb.mean()),
            "n": int(mask.sum()),
        }

    # Directional score used for the confidence sweep: net up-minus-down.
    m["confusion"] = confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()

    try:
        m["report"] = classification_report(
            y, pred, labels=[0, 1, 2], target_names=CLASSES,
            output_dict=True, zero_division=0)
    except Exception:
        m["report"] = {}

    return m


def confidence_sweep(oos, thresholds=(0.34, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)):
    """
    Does the model know when it knows?

    For each probability threshold, keep only the rows where the top class
    probability exceeds it, and recompute accuracy and mean realized forward
    return in the predicted direction. A usable model shows accuracy RISING as
    coverage falls. A flat or falling line means the probabilities are noise
    with a confident face on, and you should not size on them.
    """
    rows = []
    P = oos[["p_down", "p_flat", "p_up"]].values
    top = P.max(axis=1)
    y = oos["label"].values
    pred = oos["pred"].values
    fwd = oos["fwd_ret"].values

    for t in thresholds:
        sel = top >= t
        if sel.sum() < 30:
            continue
        # Directional edge: long when UP is predicted, short when DOWN.
        # Averaged over the DIRECTIONAL rows only. Including the FLAT rows
        # would divide by a pile of guaranteed zeros and quietly shrink the
        # number toward nothing as the FLAT share grows.
        sgn = np.where(pred[sel] == 2, 1.0, np.where(pred[sel] == 0, -1.0, 0.0))
        directional = sgn != 0
        edge = (fwd[sel] * sgn)[directional]
        rows.append({
            "threshold": float(t),
            "coverage": float(sel.mean()),
            "n": int(sel.sum()),
            "accuracy": float(accuracy_score(y[sel], pred[sel])),
            "dir_hit_rate": float((np.sign(fwd[sel][directional]) ==
                                   sgn[directional]).mean()) if directional.sum() else float("nan"),
            "mean_edge_bps": float(np.nanmean(edge) * 1e4) if directional.sum()
                             else float("nan"),
            "n_directional": int(directional.sum()),
        })
    return rows


def calibration_curve_multi(oos, n_bins=10):
    """
    Reliability of the UP probability: bucket by predicted p_up, then compare
    the bucket's mean prediction to its realized UP frequency. Points on the
    diagonal mean the probabilities can be read as probabilities.
    """
    p = oos["p_up"].values
    y = (oos["label"].values == 2).astype(int)
    qs = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    qs = np.unique(qs)
    if len(qs) < 3:
        return []
    idx = np.clip(np.digitize(p, qs[1:-1]), 0, len(qs) - 2)
    rows = []
    for b in range(len(qs) - 1):
        sel = idx == b
        if sel.sum() < 20:
            continue
        rows.append({"bin": int(b), "n": int(sel.sum()),
                     "mean_pred": float(p[sel].mean()),
                     "observed": float(y[sel].mean())})
    return rows


def roc_points(oos, k=2, max_pts=180):
    """Downsampled ROC curve for the one-vs-rest binary view."""
    y = (oos["label"].values == k).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return []
    score = oos[["p_down", "p_flat", "p_up"]].values[:, k]
    fpr, tpr, _ = roc_curve(y, score)
    if len(fpr) > max_pts:
        take = np.linspace(0, len(fpr) - 1, max_pts).astype(int)
        fpr, tpr = fpr[take], tpr[take]
    return [{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr, tpr)]


def permutation_importance_fast(model, X, y, feat_cols, n_repeats=3, seed=42,
                                max_features=40):
    """
    Permutation importance on the held-out rows: shuffle one column, measure
    how much accuracy degrades. Slower than a tree's built-in gain measure but
    far more honest, because gain rewards features that were merely useful for
    splitting, not features that carry real signal.
    """
    rng = np.random.default_rng(seed)
    base = accuracy_score(y, model.predict(X))
    scores = []
    Xa = X.copy()
    for c in feat_cols:
        drops = []
        col = Xa[c].values.copy()
        for _ in range(n_repeats):
            Xa[c] = rng.permutation(col)
            drops.append(base - accuracy_score(y, model.predict(Xa)))
        Xa[c] = col
        scores.append({"feature": c, "importance": float(np.mean(drops))})
    scores.sort(key=lambda r: -r["importance"])
    return scores[:max_features], float(base)


# ═══════════════════════════════════════════════════════════════════════════
#  LIVE FORECAST
# ═══════════════════════════════════════════════════════════════════════════

def predict_next_week(panel, final_model, feat_cols, sectors):
    """
    Score the most recent COMPLETE feature week, whose label is not yet known.

    add_labels() leaves fwd_ret NaN for the final week of each symbol because
    close[t+1] does not exist yet. Those rows are exactly the live forecast
    set: their features are fully formed, only the outcome is pending.
    """
    live = panel[panel["fwd_ret"].isna()].copy()
    if live.empty:
        return pd.DataFrame()
    # Keep only each symbol's latest such week, and only the newest cohort,
    # so a delisted ticker's stale last bar does not appear as a live call.
    live = live.sort_values("week_end").groupby("symbol", as_index=False).tail(1)
    newest = live["week_end"].max()
    live = live[live["week_end"] >= newest - pd.Timedelta(days=10)]

    P = final_model.predict_proba(live[feat_cols])
    classes = (list(final_model.classes_) if hasattr(final_model, "classes_")
               else list(final_model[-1].classes_))
    M = np.zeros((len(live), 3))
    for j, cls in enumerate(classes):
        M[:, int(cls)] = P[:, j]

    out = live[["symbol", "week_end", "asof_date", "close", "wk_sigma", "band"]].copy()
    out["p_down"], out["p_flat"], out["p_up"] = M[:, 0], M[:, 1], M[:, 2]
    out["pred"] = M.argmax(axis=1)
    out["pred_name"] = [CLASSES[i] for i in out["pred"]]
    out["confidence"] = M.max(axis=1)
    # Net directional lean, the single number to sort by.
    out["directional_score"] = out["p_up"] - out["p_down"]
    out["sector"] = out["symbol"].map(sectors).fillna("Unknown")
    # Expected move implied by the label band, for context on what UP means here.
    out["band_pct"] = out["band"] * 100
    out["expected_week_pct"] = out["directional_score"] * out["wk_sigma"] * 100
    return out.sort_values("directional_score", ascending=False).reset_index(drop=True)


def per_symbol_scorecard(oos, sectors):
    """Out-of-sample accuracy and directional AUC broken out by ticker."""
    rows = []
    for sym, g in oos.groupby("symbol"):
        if len(g) < 30:
            continue
        y = g["label"].values
        pred = g["pred"].values
        rec = {"symbol": sym, "sector": sectors.get(sym, "Unknown"),
               "n": int(len(g)), "accuracy": float(accuracy_score(y, pred))}
        mask = y != 1
        if mask.sum() > 20 and 0 < (y[mask] == 2).sum() < mask.sum():
            den = g["p_up"].values[mask] + g["p_down"].values[mask]
            sc = np.where(den > 0, g["p_up"].values[mask] / np.where(den > 0, den, 1), 0.5)
            rec["auc_up_down"] = float(roc_auc_score((y[mask] == 2).astype(int), sc))
        else:
            rec["auc_up_down"] = float("nan")
        sgn = np.where(pred == 2, 1.0, np.where(pred == 0, -1.0, 0.0))
        rec["mean_edge_bps"] = float(np.nanmean(g["fwd_ret"].values * sgn) * 1e4)
        rows.append(rec)
    rows.sort(key=lambda r: -(r["auc_up_down"] if r["auc_up_down"] == r["auc_up_down"] else 0))
    return rows


def equity_by_week(oos):
    """
    Aggregate the out-of-sample calls into a weekly equity path.

    Each week: go long the predicted-UP names, short the predicted-DOWN names,
    equal weight, flat otherwise. This is NOT a backtest with costs or slippage
    and must not be read as one. It is a diagnostic that answers whether the
    classifier's errors are randomly distributed or concentrated in the moves
    that matter.
    """
    rows = []
    for wk, g in oos.groupby("week_end"):
        sgn = np.where(g["pred"] == 2, 1.0, np.where(g["pred"] == 0, -1.0, 0.0))
        n = (sgn != 0).sum()
        r = float(np.sum(g["fwd_ret"].values * sgn) / n) if n else 0.0
        rows.append({"week": pd.Timestamp(wk).strftime("%Y-%m-%d"),
                     "ret": r, "n_positions": int(n)})
    cum = 0.0
    for r in rows:
        cum += r["ret"]
        r["cum"] = cum
    return rows




# ═══════════════════════════════════════════════════════════════════════════
#  HTML DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════

CSS_BLOCK = """
:root{
  --bg:#0b0e14; --panel:#131822; --panel2:#182030; --line:#242e42;
  --fg:#e6edf7; --mut:#8296b0; --acc:#5ea9ff;
  --up:#26c281; --dn:#ff5d6c; --flat:#7c8aa0;
  --good:#26c281; --mid:#e8b339; --bad:#ff5d6c;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
  font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1500px;margin:0 auto;padding:28px 20px 80px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.4px}
h2{font-size:15px;margin:0 0 14px;letter-spacing:.4px;
  text-transform:uppercase;font-weight:600}
.sub{color:var(--mut);font-size:13px;margin-bottom:22px}
.sub b{color:var(--fg);font-weight:600}
section{background:var(--panel);border:1px solid var(--line);border-radius:12px;
  padding:20px;margin-bottom:18px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}
.card{background:var(--panel2);border:1px solid var(--line);border-radius:10px;
  padding:14px 16px;border-left:3px solid var(--mut)}
.card.good{border-left-color:var(--good)}
.card.mid{border-left-color:var(--mid)}
.card.bad{border-left-color:var(--bad)}
.ct{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.7px}
.cv{font-size:27px;font-weight:650;margin:6px 0 2px;
  font-variant-numeric:tabular-nums;letter-spacing:-.5px}
.cs{font-size:12px;color:var(--fg);opacity:.75}
.cb{font-size:11px;color:var(--mut);margin-top:3px}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;color:var(--mut);font-weight:600;font-size:11px;
  text-transform:uppercase;letter-spacing:.6px;padding:8px 10px;
  border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--panel)}
td{padding:7px 10px;border-bottom:1px solid rgba(36,46,66,.5)}
tr:hover td{background:rgba(94,169,255,.06)}
.num{text-align:right;font-variant-numeric:tabular-nums}
.sym{font-weight:650} .sec{color:var(--mut);font-size:12px}
.pos{color:var(--up)} .neg{color:var(--dn)}
.muted{color:var(--mut)}
.pill{display:inline-block;padding:2px 9px;border-radius:20px;font-size:11px;
  font-weight:700;letter-spacing:.4px}
.pill.UP{background:rgba(38,194,129,.16);color:var(--up)}
.pill.DOWN{background:rgba(255,93,108,.16);color:var(--dn)}
.pill.FLAT{background:rgba(124,138,160,.16);color:var(--flat)}
.bar{width:120px}
.bar i{display:block;height:7px;width:var(--w);background:var(--c);border-radius:4px}
.ibar{width:260px}
.ibar i{display:block;height:7px;width:var(--w);background:var(--acc);border-radius:4px}
.conf td.cm{position:relative;text-align:center;font-variant-numeric:tabular-nums;
  background:linear-gradient(rgba(94,169,255,calc(var(--a)*.75)),
             rgba(94,169,255,calc(var(--a)*.75)))}
.conf td.cm span{display:block;font-size:11px;color:var(--mut)}
.conf th{position:static;text-align:center}
.conf tr th:first-child{text-align:left}
.conf .tot{color:var(--mut);text-align:right}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:1000px){.grid2{grid-template-columns:1fr}}
canvas{width:100%;display:block}
.scroll{max-height:460px;overflow:auto}
.note{background:rgba(232,179,57,.08);border:1px solid rgba(232,179,57,.28);
  border-radius:9px;padding:13px 16px;font-size:13px;color:#f0d99a;margin-bottom:18px}
.note b{color:#ffe9b0}
.tabs{display:flex;gap:6px;margin-bottom:14px;flex-wrap:wrap}
.tab{padding:6px 14px;border-radius:7px;background:var(--panel2);
  border:1px solid var(--line);cursor:pointer;font-size:12px;color:var(--mut)}
.tab.on{background:var(--acc);color:#04101f;border-color:var(--acc);font-weight:650}
.legend{display:flex;gap:16px;font-size:12px;color:var(--mut);margin-top:8px;flex-wrap:wrap}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;
  margin-right:5px;vertical-align:-1px}
code{background:var(--panel2);padding:1px 5px;border-radius:4px;font-size:12px}
"""

JS_BLOCK = """
function setup(id){
  const c = document.getElementById(id);
  const r = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.height;
  c.width = w*r; c.height = h*r;
  const x = c.getContext('2d'); x.scale(r,r);
  return [x,w,h];
}
const CSS = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

function axes(x,w,h,pad,xl,yl){
  x.strokeStyle=CSS('--line'); x.lineWidth=1;
  x.beginPath(); x.moveTo(pad,8); x.lineTo(pad,h-pad); x.lineTo(w-8,h-pad); x.stroke();
  x.fillStyle=CSS('--mut'); x.font='11px -apple-system,sans-serif';
  x.textAlign='center'; x.fillText(xl,(w+pad)/2,h-6);
  x.save(); x.translate(12,(h-pad)/2); x.rotate(-Math.PI/2);
  x.fillText(yl,0,0); x.restore();
}

/* ROC curves */
(function(){
  const [x,w,h]=setup('roc'), pad=42;
  const X=v=>pad+v*(w-pad-14), Y=v=>(h-pad)-v*(h-pad-14);
  axes(x,w,h,pad,'false positive rate','true positive rate');
  x.setLineDash([4,4]); x.strokeStyle=CSS('--mut'); x.beginPath();
  x.moveTo(X(0),Y(0)); x.lineTo(X(1),Y(1)); x.stroke(); x.setLineDash([]);
  [['UP',CSS('--up')],['DOWN',CSS('--dn')]].forEach(function(pair){
    const p=D.roc[pair[0]]||[]; if(!p.length) return;
    x.strokeStyle=pair[1]; x.lineWidth=2; x.beginPath();
    p.forEach(function(q,i){ i?x.lineTo(X(q.fpr),Y(q.tpr)):x.moveTo(X(q.fpr),Y(q.tpr)); });
    x.stroke();
  });
  [0,.5,1].forEach(function(t){ x.fillStyle=CSS('--mut'); x.font='10px sans-serif';
    x.textAlign='right'; x.fillText(t.toFixed(1),pad-5,Y(t)+3);
    x.textAlign='center'; x.fillText(t.toFixed(1),X(t),h-pad+14); });
})();

/* Calibration */
(function(){
  const [x,w,h]=setup('calib'), pad=42, c=D.calibration||[];
  if(!c.length) return;
  const lo=0, hi=Math.max.apply(null,[0.6].concat(c.map(function(p){
      return Math.max(p.mean_pred,p.observed); })))*1.05;
  const X=v=>pad+((v-lo)/(hi-lo))*(w-pad-14), Y=v=>(h-pad)-((v-lo)/(hi-lo))*(h-pad-14);
  axes(x,w,h,pad,'predicted p(UP)','observed frequency');
  x.setLineDash([4,4]); x.strokeStyle=CSS('--mut'); x.beginPath();
  x.moveTo(X(lo),Y(lo)); x.lineTo(X(hi),Y(hi)); x.stroke(); x.setLineDash([]);
  x.strokeStyle=CSS('--acc'); x.lineWidth=2; x.beginPath();
  c.forEach(function(p,i){ i?x.lineTo(X(p.mean_pred),Y(p.observed)):x.moveTo(X(p.mean_pred),Y(p.observed)); });
  x.stroke();
  x.fillStyle=CSS('--acc');
  c.forEach(function(p){ x.beginPath(); x.arc(X(p.mean_pred),Y(p.observed),3.5,0,7); x.fill(); });
  [lo,(lo+hi)/2,hi].forEach(function(t){ x.fillStyle=CSS('--mut'); x.font='10px sans-serif';
    x.textAlign='right'; x.fillText(t.toFixed(2),pad-5,Y(t)+3);
    x.textAlign='center'; x.fillText(t.toFixed(2),X(t),h-pad+14); });
})();

/* Fold accuracy */
(function(){
  const [x,w,h]=setup('folds'), pad=42, f=D.folds||[];
  if(!f.length) return;
  const acc=f.map(function(r){return r.acc;}), n=acc.length;
  const hi=Math.max.apply(null,[0.7].concat(acc)), lo=Math.min.apply(null,[0.1].concat(acc));
  const X=i=>pad+(i/Math.max(n-1,1))*(w-pad-14), Y=v=>(h-pad)-((v-lo)/(hi-lo))*(h-pad-14);
  axes(x,w,h,pad,'walk-forward fold','test accuracy');
  const base=D.metrics.baseline_majority;
  x.setLineDash([5,4]); x.strokeStyle=CSS('--mid'); x.beginPath();
  x.moveTo(pad,Y(base)); x.lineTo(w-8,Y(base)); x.stroke(); x.setLineDash([]);
  x.fillStyle=CSS('--mid'); x.font='10px sans-serif'; x.textAlign='left';
  x.fillText('majority baseline',pad+6,Y(base)-5);
  x.fillStyle=CSS('--acc');
  acc.forEach(function(v,i){ x.globalAlpha=.7; x.beginPath(); x.arc(X(i),Y(v),2.8,0,7); x.fill(); });
  x.globalAlpha=1;
  const k=9;
  const sm=acc.map(function(_,i){
    const s=acc.slice(Math.max(0,i-k+1),i+1);
    return s.reduce(function(a,b){return a+b;},0)/s.length; });
  x.strokeStyle=CSS('--up'); x.lineWidth=2; x.beginPath();
  sm.forEach(function(v,i){ i?x.lineTo(X(i),Y(v)):x.moveTo(X(i),Y(v)); }); x.stroke();
  [lo,(lo+hi)/2,hi].forEach(function(t){ x.fillStyle=CSS('--mut'); x.textAlign='right';
    x.font='10px sans-serif'; x.fillText(t.toFixed(2),pad-5,Y(t)+3); });
})();

/* Cumulative directional edge */
(function(){
  const [x,w,h]=setup('eq'), pad=48, e=D.equity||[];
  if(!e.length) return;
  const cum=e.map(function(r){return r.cum;}), n=cum.length;
  const hi=Math.max.apply(null,[0.01].concat(cum)), lo=Math.min.apply(null,[-0.01].concat(cum));
  const X=i=>pad+(i/Math.max(n-1,1))*(w-pad-14), Y=v=>(h-pad)-((v-lo)/(hi-lo))*(h-pad-14);
  axes(x,w,h,pad,'out-of-sample week','cumulative log return');
  x.strokeStyle=CSS('--line'); x.beginPath(); x.moveTo(pad,Y(0)); x.lineTo(w-8,Y(0)); x.stroke();
  const g=x.createLinearGradient(0,0,0,h);
  g.addColorStop(0,'rgba(38,194,129,.28)'); g.addColorStop(1,'rgba(38,194,129,0)');
  x.beginPath(); x.moveTo(X(0),Y(0));
  cum.forEach(function(v,i){ x.lineTo(X(i),Y(v)); });
  x.lineTo(X(n-1),Y(0)); x.closePath(); x.fillStyle=g; x.fill();
  x.strokeStyle=CSS('--up'); x.lineWidth=2; x.beginPath();
  cum.forEach(function(v,i){ i?x.lineTo(X(i),Y(v)):x.moveTo(X(i),Y(v)); }); x.stroke();
  x.fillStyle=CSS('--mut'); x.font='10px sans-serif';
  [lo,0,hi].forEach(function(t){ x.textAlign='right'; x.fillText(t.toFixed(2),pad-5,Y(t)+3); });
  x.textAlign='left'; x.fillText(e[0].week,pad,h-pad+14);
  x.textAlign='right'; x.fillText(e[e.length-1].week,w-8,h-pad+14);
})();

/* Live table filter */
document.querySelectorAll('.tab').forEach(function(t){
  t.onclick=function(){
    document.querySelectorAll('.tab').forEach(function(o){o.classList.remove('on');});
    t.classList.add('on');
    const f=t.dataset.f;
    document.querySelectorAll('#livetbl tr').forEach(function(r){
      if(!r.className) return;
      r.style.display = (f==='all'||r.classList.contains('r-'+f))?'':'none';
    });
  };
});
"""


def _fmt(x, n=4):
    try:
        v = float(x)
        if v != v:
            return "n/a"
        return f"{v:.{n}f}"
    except Exception:
        return "n/a"


def _verdict(v, good, ok):
    try:
        v = float(v)
    except Exception:
        return "na"
    if v != v:
        return "na"
    if v >= good:
        return "good"
    if v >= ok:
        return "mid"
    return "bad"


def _metric_cards(m):
    b = m.get("binary", {})
    nan = float("nan")
    auc_ud = b.get("UP_vs_DOWN_excl_flat", {}).get("auc", nan)
    auc_up = b.get("UP_vs_rest", {}).get("auc", nan)
    auc_dn = b.get("DOWN_vs_rest", {}).get("auc", nan)
    maj = m["baseline_majority"]

    cards = [
        ("Directional AUC", _fmt(auc_ud), "UP vs DOWN, FLAT excluded",
         "0.5000 = coin flip", _verdict(auc_ud, .56, .52)),
        ("AUC &middot; UP vs rest", _fmt(auc_up), "one-vs-rest",
         "0.5000 baseline", _verdict(auc_up, .56, .52)),
        ("AUC &middot; DOWN vs rest", _fmt(auc_dn), "one-vs-rest",
         "0.5000 baseline", _verdict(auc_dn, .56, .52)),
        ("Accuracy", _fmt(m["accuracy"]), "3-class hit rate",
         f"majority baseline {_fmt(maj)}",
         _verdict(m["accuracy"], maj + .02, maj)),
        ("Balanced accuracy", _fmt(m["balanced_accuracy"]),
         "mean per-class recall", "0.3333 baseline",
         _verdict(m["balanced_accuracy"], .38, .35)),
        ("Log loss", _fmt(m["log_loss"]), "probability quality",
         f"prior baseline {_fmt(m['log_loss_baseline'])}",
         "good" if m["log_loss"] < m["log_loss_baseline"] else "bad"),
    ]
    return "".join(
        '<div class="card {cls}"><div class="ct">{t}</div>'
        '<div class="cv">{v}</div><div class="cs">{s}</div>'
        '<div class="cb">{b}</div></div>'.format(cls=c, t=t, v=v, s=s, b=bl)
        for t, v, s, bl, c in cards)


def _confusion_html(conf):
    rows = []
    for i, r in enumerate(conf):
        rs = sum(r) or 1
        tds = "".join(
            '<td class="cm" style="--a:{a:.3f}">{c}<span>{p:.0f}%</span></td>'.format(
                a=c / rs, c=c, p=100 * c / rs) for c in r)
        rows.append(f'<tr><th>{CLASSES[i]}</th>{tds}<td class="tot">{rs}</td></tr>')
    head = "".join(f"<th>{c}</th>" for c in CLASSES)
    return ('<table class="conf"><tr><th></th>' + head
            + '<th class="tot">actual</th></tr>' + "".join(rows) + "</table>")


def _live_rows(items):
    out = []
    for r in items:
        p = r["pred_name"]
        score = float(r["directional_score"])
        col = "var(--up)" if score > 0 else "var(--dn)"
        out.append(
            '<tr class="r-{p}"><td class="sym">{sym}</td>'
            '<td class="sec">{sec}</td><td><span class="pill {p}">{p}</span></td>'
            '<td class="num">{pd_:.3f}</td><td class="num">{pf:.3f}</td>'
            '<td class="num">{pu:.3f}</td><td class="num">{sc:+.3f}</td>'
            '<td class="bar"><i style="--w:{w:.1f}%;--c:{col}"></i></td>'
            '<td class="num">{band:.2f}%</td></tr>'.format(
                p=p, sym=r["symbol"], sec=r.get("sector", ""),
                pd_=float(r["p_down"]), pf=float(r["p_flat"]),
                pu=float(r["p_up"]), sc=score,
                w=min(abs(score) * 200, 100), col=col,
                band=float(r["band_pct"])))
    return "".join(out)


def generate_html(payload):
    """Self-contained diagnostics dashboard. No external JS, no CDN."""
    m = payload["metrics"]
    cfg = payload["config"]
    live = payload.get("live", [])

    rep = m.get("report", {})
    prf = "".join(
        "<tr><td>{c}</td><td class='num'>{p}</td><td class='num'>{r}</td>"
        "<td class='num'>{f}</td><td class='num'>{s}</td></tr>".format(
            c=c,
            p=_fmt(rep.get(c, {}).get("precision", float("nan")), 3),
            r=_fmt(rep.get(c, {}).get("recall", float("nan")), 3),
            f=_fmt(rep.get(c, {}).get("f1-score", float("nan")), 3),
            s=int(rep.get(c, {}).get("support", 0)))
        for c in CLASSES)

    sc_rows = "".join(
        "<tr><td class='sym'>{sym}</td><td class='sec'>{sec}</td>"
        "<td class='num'>{n}</td><td class='num'>{acc}</td>"
        "<td class='num {ac}'>{auc}</td><td class='num {ec}'>{edge:+.1f}</td></tr>".format(
            sym=r["symbol"], sec=r.get("sector", ""), n=r["n"],
            acc=_fmt(r["accuracy"], 3), auc=_fmt(r["auc_up_down"], 3),
            ac=("pos" if r["auc_up_down"] == r["auc_up_down"] and r["auc_up_down"] > .53
                else ("neg" if r["auc_up_down"] == r["auc_up_down"] and r["auc_up_down"] < .47 else "")),
            ec=("pos" if r["mean_edge_bps"] > 0 else "neg"),
            edge=r["mean_edge_bps"])
        for r in payload.get("scorecard", []))

    sweep_rows = "".join(
        "<tr><td class='num'>{t:.2f}</td><td class='num'>{cov:.1f}%</td>"
        "<td class='num'>{n:,}</td><td class='num'>{acc}</td>"
        "<td class='num'>{hit}</td><td class='num {ec}'>{edge:+.1f}</td></tr>".format(
            t=r["threshold"], cov=100 * r["coverage"], n=r["n"],
            acc=_fmt(r["accuracy"], 3),
            hit=_fmt(r.get("dir_hit_rate", float("nan")), 3),
            ec=("pos" if r["mean_edge_bps"] > 0 else "neg"),
            edge=r["mean_edge_bps"])
        for r in payload.get("sweep", []))

    imp = payload.get("importance", [])
    mx = max([abs(r["importance"]) for r in imp], default=1) or 1
    imp_rows = "".join(
        "<tr><td>{f}</td><td class='ibar'><i style='--w:{w:.1f}%'></i></td>"
        "<td class='num'>{v:+.4f}</td></tr>".format(
            f=r["feature"], w=100 * max(r["importance"], 0) / mx,
            v=r["importance"])
        for r in imp[:30])
    imp_block = (
        "<table><tr><th>feature</th><th></th><th class='num'>&Delta; accuracy</th></tr>"
        + imp_rows + "</table>") if imp else (
        "<p class='muted'>Importance was skipped for this run. Re-run without "
        "<code>--skip-importance</code> to populate it.</p>")

    asof = str(live[0]["asof_date"])[:10] if live else "n/a"
    data_json = json.dumps(payload, default=str)

    return """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weekly Direction Model</title>
<style>{css}</style></head><body>
<div class="wrap">

<h1>Weekly Direction Model</h1>
<div class="sub">
  Predicts <b>DOWN / FLAT / UP</b> for week <b>t+1</b> from features known at the
  close of week <b>t</b>. Model <b>{model}</b> &middot; <b>{ntick}</b> tickers
  &middot; <b>{nfeat}</b> features &middot; <b>{nweek}</b> weeks &middot;
  out-of-sample <b>{oos0} &rarr; {oos1}</b> &middot; {nfold} walk-forward folds
  &middot; generated {gen}
</div>

<div class="note">
  <b>How to read this.</b> Every number below is out-of-sample, produced by
  expanding-window walk-forward validation with a {purge}-week purge gap between
  training and test. Nothing here was fit on the data it is scored against. The
  FLAT class is defined per ticker as a forward move smaller than {band}&times;
  that ticker's own trailing weekly volatility, so FLAT means quiet
  <i>for that name</i>, not a fixed percentage. Compare every metric to the
  baseline printed beneath it, never to zero.
</div>

<section>
  <h2>Out-of-sample performance</h2>
  <div class="cards">{cards}</div>
</section>

<section>
  <h2>Next week's predictions</h2>
  <div class="sub" style="margin-bottom:12px">
    Scored from the most recent complete week ({asof}), whose outcome is not yet
    known. Sorted by directional score, which is p(UP) minus p(DOWN) and ignores
    the FLAT mass entirely. <b>The call and the score answer different questions
    and will sometimes disagree.</b> The call is the single most likely outcome;
    the score is the lean between the two directional outcomes. A name can hold
    the strongest UP lean here and still be called FLAT, because FLAT was
    individually most likely. The band column is how far this ticker must move
    to count as directional at all, so two names with the same score are not
    making the same claim if their bands differ.
  </div>
  <div class="tabs">
    <div class="tab on" data-f="all">All ({nlive})</div>
    <div class="tab" data-f="UP">Predicted UP</div>
    <div class="tab" data-f="DOWN">Predicted DOWN</div>
    <div class="tab" data-f="FLAT">Predicted FLAT</div>
  </div>
  <div class="scroll">
  <table id="livetbl"><tr>
    <th>ticker</th><th>sector</th><th>call</th>
    <th class="num">p(DOWN)</th><th class="num">p(FLAT)</th><th class="num">p(UP)</th>
    <th class="num">score</th><th>lean</th><th class="num">band</th></tr>
    {liverows}
  </table></div>
</section>

<div class="grid2">
  <section>
    <h2>Confusion matrix</h2>
    <div class="sub" style="margin-bottom:12px">Rows are what actually happened,
      columns are what the model said. Percentages are row-normalized.</div>
    {conf}
    <table style="margin-top:16px">
      <tr><th>class</th><th class="num">precision</th><th class="num">recall</th>
          <th class="num">F1</th><th class="num">support</th></tr>{prf}
    </table>
  </section>
  <section>
    <h2>ROC curves</h2>
    <div class="sub" style="margin-bottom:12px">One-vs-rest. The dashed diagonal
      is a coin flip. Distance above it is the model's ranking power.</div>
    <canvas id="roc" height="330"></canvas>
    <div class="legend">
      <span><i style="background:var(--up)"></i>UP vs rest</span>
      <span><i style="background:var(--dn)"></i>DOWN vs rest</span>
      <span><i style="background:var(--mut)"></i>chance</span>
    </div>
  </section>
</div>

<div class="grid2">
  <section>
    <h2>Calibration of p(UP)</h2>
    <div class="sub" style="margin-bottom:12px">Predicted probability against
      realized frequency, by decile. On the diagonal means the probabilities can
      be read literally. Above it means the model is under-confident.</div>
    <canvas id="calib" height="330"></canvas>
  </section>
  <section>
    <h2>Accuracy by fold</h2>
    <div class="sub" style="margin-bottom:12px">Each dot is one {step}-week test
      block, the green line a 9-fold average. Stability matters more than the
      mean. A model that only works in one regime is not a model.</div>
    <canvas id="folds" height="330"></canvas>
  </section>
</div>

<section>
  <h2>Cumulative directional edge</h2>
  <div class="sub" style="margin-bottom:12px">
    Sum of out-of-sample weekly log returns from going long every predicted-UP
    name and short every predicted-DOWN name, equal weight.
    <b>This is a diagnostic, not a backtest.</b> It has no costs, no slippage,
    no borrow and no position limits. It answers one question: are the model's
    errors spread randomly, or concentrated in the weeks that matter.
  </div>
  <canvas id="eq" height="300"></canvas>
</section>

<div class="grid2">
  <section>
    <h2>Does confidence mean anything?</h2>
    <div class="sub" style="margin-bottom:12px">Keep only the rows where the top
      class probability clears the threshold. Accuracy should rise as coverage
      falls. Watch the edge column separately: rising accuracy with falling edge
      means the model is only getting more confident about FLAT.</div>
    <table><tr>
      <th class="num">min p</th><th class="num">coverage</th><th class="num">n</th>
      <th class="num">accuracy</th><th class="num">dir hit</th>
      <th class="num">edge bps</th></tr>{sweep}</table>
  </section>
  <section>
    <h2>Feature importance</h2>
    <div class="sub" style="margin-bottom:12px">Permutation importance on
      held-out rows: the accuracy lost when a single feature is shuffled. Slower
      than a tree's built-in gain measure but far more honest.</div>
    <div class="scroll">{imp}</div>
  </section>
</div>

<section>
  <h2>Per-ticker scorecard</h2>
  <div class="sub" style="margin-bottom:12px">
    Sorted by directional AUC. Each name has only a few hundred observations, so
    both tails of this table are mostly sampling noise. Read it as a map of where
    to look next, not a list of what to trade.
  </div>
  <div class="scroll">
    <table><tr><th>ticker</th><th>sector</th><th class="num">n</th>
      <th class="num">accuracy</th><th class="num">AUC up/down</th>
      <th class="num">edge bps</th></tr>{scorecard}</table>
  </div>
</section>

</div>
<script>
const D = {data};
{js}
</script></body></html>
""".format(
        css=CSS_BLOCK, js=JS_BLOCK, data=data_json,
        model=cfg["model"], ntick=cfg["n_tickers"], nfeat=cfg["n_features"],
        nweek=cfg["n_weeks"], oos0=cfg["oos_start"], oos1=cfg["oos_end"],
        nfold=len(payload["folds"]), gen=payload["generated"],
        purge=cfg["purge"], band=cfg["flat_band"], step=cfg["step"],
        cards=_metric_cards(m), asof=asof, nlive=len(live),
        liverows=_live_rows(live), conf=_confusion_html(m["confusion"]),
        prf=prf, sweep=sweep_rows, imp=imp_block, scorecard=sc_rows)



# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Weekly DOWN/FLAT/UP direction classifier.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-w", "--watchlist", default="watchlist.yaml")
    ap.add_argument("--tickers", help="comma-separated override, e.g. NVDA,AMD,SPY")
    ap.add_argument("--years", type=float, default=10,
                    help="years of daily history to pull (default 10)")
    ap.add_argument("--model", default="gb", choices=["gb", "logit", "rf"])
    ap.add_argument("--flat-band", type=float, default=0.5,
                    help="FLAT half-width in trailing weekly sigmas (default 0.5)")
    ap.add_argument("--vol-window", type=int, default=26,
                    help="weeks of trailing vol used to size the band")
    ap.add_argument("--min-train", type=int, default=104,
                    help="weeks before the first walk-forward test fold")
    ap.add_argument("--step", type=int, default=4,
                    help="weeks per test block / refit cadence")
    ap.add_argument("--purge", type=int, default=1,
                    help="weeks dropped between train and test")
    ap.add_argument("--seed", type=int, default=42,
                    help="random seed. The measured edge is small enough that "
                         "results move between seeds; re-run across several "
                         "before believing an improvement (default 42)")
    ap.add_argument("--no-cache", action="store_true", help="force refetch")
    ap.add_argument("--no-market", action="store_true",
                    help="skip VIX/rates/credit regime features")
    ap.add_argument("--skip-importance", action="store_true")
    ap.add_argument("-o", "--output", default="weekly_direction.html")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    q = args.quiet
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    if not q:
        print("=" * 70)
        print("  WEEKLY DIRECTION MODEL")
        print("=" * 70)

    # ── universe ───────────────────────────────────────────────────────────
    if args.tickers:
        items = [{"symbol": s.strip().upper(), "sector": "Custom"}
                 for s in args.tickers.split(",") if s.strip()]
    else:
        if not os.path.exists(args.watchlist):
            sys.exit(f"ERROR: watchlist not found: {args.watchlist}")
        items = load_watchlist(args.watchlist)

    symbols = [i["symbol"] for i in items]
    sectors = {i["symbol"]: i.get("sector", "Unknown") for i in items}
    if not q:
        print(f"\n[1/6] Universe: {len(symbols)} tickers")

    # ── data ───────────────────────────────────────────────────────────────
    if not q:
        print(f"[2/6] Fetching {args.years:g}y daily history")
    mkt_syms = [] if args.no_market else list(MARKET_SYMBOLS.keys())
    all_syms = symbols + [s for s in mkt_syms if s not in symbols]
    daily = fetch_daily(all_syms, args.years,
                        use_cache=not args.no_cache, quiet=q)

    mkt_daily = {}
    for sym, alias in MARKET_SYMBOLS.items():
        if args.no_market:
            break
        sub = daily[daily["symbol"] == sym]
        if len(sub) > 300:
            mkt_daily[alias] = sub[["date", "Close"]].copy()
    market_feat = build_market_features(mkt_daily) if mkt_daily else None
    if not q and not args.no_market:
        print(f"      market context: {', '.join(sorted(mkt_daily)) or 'none available'}")

    ticker_daily = daily[daily["symbol"].isin(symbols)].copy()

    # ── features + labels ──────────────────────────────────────────────────
    if not q:
        print(f"[3/6] Building weekly feature panel "
              f"(flat band = {args.flat_band} sigma)")
    panel = assemble_panel(ticker_daily, market_feat, args.flat_band,
                           args.vol_window, quiet=q)
    feat_cols = feature_columns(panel)

    labeled = panel.dropna(subset=["label"])
    if not q:
        n_wk = labeled["week_end"].nunique()
        dist = labeled["label_name"].value_counts(normalize=True)
        print(f"      {len(labeled):,} labeled rows | {panel['symbol'].nunique()} tickers "
              f"| {n_wk} weeks | {len(feat_cols)} features")
        print(f"      class mix: " + "  ".join(
            f"{c} {100*dist.get(c,0):.1f}%" for c in CLASSES))

    # Leakage assertion: the label must be built from a strictly later close.
    chk = panel[panel["symbol"] == panel["symbol"].iloc[0]].sort_values("week_end")
    chk = chk.dropna(subset=["fwd_ret"]).head(50)
    if len(chk) > 5:
        recomputed = np.log(chk["close"].shift(-1) / chk["close"]).dropna()
        actual = chk["fwd_ret"].iloc[:len(recomputed)]
        assert np.allclose(recomputed.values, actual.values, atol=1e-9), \
            "LEAKAGE CHECK FAILED: fwd_ret is not the next week's return"

    # ── walk-forward ───────────────────────────────────────────────────────
    if not q:
        print(f"[4/6] Walk-forward validation "
              f"(model={args.model}, min_train={args.min_train}w, "
              f"step={args.step}w, purge={args.purge}w, seed={args.seed})")
    oos, final_model, folds = walk_forward(
        panel, feat_cols, model_kind=args.model,
        min_train_weeks=args.min_train, step=args.step,
        purge=args.purge, seed=args.seed, quiet=q)

    metrics = evaluate(oos)
    sweep = confidence_sweep(oos)
    calib = calibration_curve_multi(oos)
    rocs = {"UP": roc_points(oos, 2), "DOWN": roc_points(oos, 0)}
    scorecard = per_symbol_scorecard(oos, sectors)
    equity = equity_by_week(oos)

    if not q:
        print(f"      folds: {len(folds)}  |  OOS rows: {metrics['n']:,}")
        print(f"      accuracy      {metrics['accuracy']:.4f}   "
              f"(majority baseline {metrics['baseline_majority']:.4f})")
        print(f"      balanced acc  {metrics['balanced_accuracy']:.4f}   (baseline 0.3333)")
        print(f"      log loss      {metrics['log_loss']:.4f}   "
              f"(prior baseline {metrics['log_loss_baseline']:.4f})")
        print(f"      AUC ovr macro {metrics['auc_ovr_macro']:.4f}   (baseline 0.5000)")
        for k, vv in metrics["binary"].items():
            print(f"      AUC {k:<24} {vv['auc']:.4f}")

    # ── importance ─────────────────────────────────────────────────────────
    imps, base_acc = [], metrics["accuracy"]
    if not args.skip_importance:
        if not q:
            print("[5/6] Permutation importance on out-of-sample rows")
        try:
            samp = oos.sample(min(4000, len(oos)), random_state=0)
            key = panel.set_index(["symbol", "week_end"])
            X = key.loc[list(zip(samp["symbol"], samp["week_end"])), feat_cols]
            imps, base_acc = permutation_importance_fast(
                final_model, X.reset_index(drop=True), samp["label"].values,
                feat_cols, n_repeats=2)
            if not q:
                for r in imps[:8]:
                    print(f"      {r['feature']:<24} {r['importance']:+.4f}")
        except Exception as exc:
            print(f"      importance failed: {exc}")
    elif not q:
        print("[5/6] Importance skipped")

    # ── live forecast ──────────────────────────────────────────────────────
    if not q:
        print("[6/6] Forecasting next week")
    live = predict_next_week(panel, final_model, feat_cols, sectors)

    stamp = datetime.now().strftime("%Y-%m-%d")
    if len(live):
        pred_path = os.path.join(OUT_DIR, f"predictions_{stamp}.csv")
        live.to_csv(pred_path, index=False)
        if not q:
            asof = pd.Timestamp(live['asof_date'].max()).strftime('%Y-%m-%d')
            print(f"      {len(live)} live predictions as of {asof} -> {pred_path}")
            print()
            top = live.head(5)
            bot = live.tail(5).iloc[::-1]
            print("      Strongest UP lean:")
            for _, r in top.iterrows():
                print(f"        {r['symbol']:<6} {r['pred_name']:<5} "
                      f"p_up={r['p_up']:.3f} p_flat={r['p_flat']:.3f} "
                      f"p_down={r['p_down']:.3f}")
            print("      Strongest DOWN lean:")
            for _, r in bot.iterrows():
                print(f"        {r['symbol']:<6} {r['pred_name']:<5} "
                      f"p_up={r['p_up']:.3f} p_flat={r['p_flat']:.3f} "
                      f"p_down={r['p_down']:.3f}")

    oos_out = os.path.join(OUT_DIR, "oos_predictions.csv")
    oos.to_csv(oos_out, index=False)

    payload = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "config": {
            "model": args.model, "years": args.years,
            "flat_band": args.flat_band, "vol_window": args.vol_window,
            "min_train": args.min_train, "step": args.step, "purge": args.purge,
            "seed": args.seed,
            "n_features": len(feat_cols), "n_tickers": int(panel["symbol"].nunique()),
            "n_weeks": int(labeled["week_end"].nunique()),
            "oos_start": folds[0]["test_start"], "oos_end": folds[-1]["test_end"],
        },
        "metrics": metrics, "folds": folds, "sweep": sweep,
        "calibration": calib, "roc": rocs, "importance": imps,
        "scorecard": scorecard, "equity": equity,
        "live": live.to_dict("records") if len(live) else [],
        "feature_list": feat_cols,
    }
    with open(os.path.join(OUT_DIR, "diagnostics.json"), "w") as fh:
        json.dump(payload, fh, default=str, indent=1)

    html = generate_html(payload)
    with open(args.output, "w") as fh:
        fh.write(html)

    if not q:
        print(f"\n      Dashboard: {args.output}")
        print(f"      Elapsed:   {time.time() - t0:.1f}s")
        print("=" * 70)


if __name__ == "__main__":
    main()
