#!/usr/bin/env python3
"""
0DTE REGIME SIGNAL
==================
Decides which 0DTE credit structure to sell tomorrow:

    UPTREND   -> bull put spread   (short put spread below the market)
    DOWNTREND -> bear call spread  (short call spread above the market)
    CHOP      -> iron condor       (both sides)

and then, crucially, TESTS WHETHER THAT DECISION IS WORTH MAKING.

WHY THIS FILE EXISTS BEFORE ANY OPTION DATA IS BOUGHT
-----------------------------------------------------
A regime filter is only useful if the regimes it names behave differently on
the following day. That is a question about the INDEX, not about options, so
it can be answered with free daily bars. If UPTREND days and DOWNTREND days
have the same forward distribution, then no options backtest built on this
signal can work, and the honest move is to find that out for $0 rather than
for the price of an intraday data subscription.

The test asks three things about the day AFTER each signal:

  1. Does the close-to-close return differ by regime? (direction)
  2. Does the realized range differ by regime?        (magnitude)
  3. How often does the index breach a 1-sigma move DOWN vs UP?

Question 3 is the one that actually decides a credit spread. A bull put
spread sold at ~0.16 delta does not need the market to rise. It needs the
market NOT to fall hard. So the metric that matters is the rate of adverse
breaches on each side, per regime, not the mean return.

BASELINE DISCIPLINE
-------------------
Every regime is compared against ALWAYS SELL A CONDOR, i.e. the unconditional
distribution. Trend filters on SPX are among the most over-tested ideas in
retail options, and the usual published result is that they add little over
doing the same thing every day. If a regime does not separate from the
unconditional baseline by more than sampling noise, the signal is decoration.

USAGE
    python3 regime_signal.py                     # full study + today's call
    python3 regime_signal.py --today             # just tomorrow's structure
    python3 regime_signal.py --start 2022-05-01  # daily-expiry era only
    python3 regime_signal.py --method donchian   # try a different rule
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "direction", "raw_daily.parquet")
OUT_DIR = os.path.join(HERE, "data", "regime")

REGIMES = ["DOWNTREND", "CHOP", "UPTREND"]
STRUCTURE = {
    "UPTREND": "bull put spread",
    "DOWNTREND": "bear call spread",
    "CHOP": "iron condor",
}


# ═══════════════════════════════════════════════════════════════════════════
#  DATA
# ═══════════════════════════════════════════════════════════════════════════

def load_index(symbol: str = "^GSPC", vix: str = "^VIX",
               quiet: bool = False) -> pd.DataFrame:
    """
    Daily OHLC for the index plus the VIX close, from the local cache written
    by the other tools in this repo. Falls back to a live pull if absent.
    """
    df = None
    if os.path.exists(CACHE):
        try:
            raw = pd.read_parquet(CACHE)
            raw["date"] = pd.to_datetime(raw["date"])
            have = set(raw["symbol"].unique())
            if symbol in have:
                df = raw[raw["symbol"] == symbol].copy()
                if vix in have:
                    v = (raw[raw["symbol"] == vix][["date", "Close"]]
                         .rename(columns={"Close": "vix"}))
                    df = df.merge(v, on="date", how="left")
        except Exception as exc:
            if not quiet:
                print(f"  cache unreadable ({exc}); fetching live")

    if df is None:
        try:
            import yfinance as yf
        except ImportError:
            sys.exit("ERROR: no local cache and yfinance is not installed.")
        if not quiet:
            print(f"  downloading {symbol} and {vix} ...")
        a = yf.download(symbol, period="10y", interval="1d",
                        auto_adjust=False, progress=False)
        b = yf.download(vix, period="10y", interval="1d",
                        auto_adjust=False, progress=False)
        a = a.reset_index()
        a.columns = [c[0] if isinstance(c, tuple) else c for c in a.columns]
        b = b.reset_index()
        b.columns = [c[0] if isinstance(c, tuple) else c for c in b.columns]
        df = a.rename(columns={"Date": "date"})
        df = df.merge(b[["Date", "Close"]].rename(
            columns={"Date": "date", "Close": "vix"}), on="date", how="left")

    df = df.dropna(subset=["Close"]).sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  REGIME CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════
#
#  Every rule below uses ONLY data available at today's close, and the label
#  it produces is the instruction for TOMORROW. That one-bar offset is the
#  whole discipline: a rule that peeks at tomorrow's bar will look brilliant
#  here and lose money live.
# ═══════════════════════════════════════════════════════════════════════════

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c, h, l = d["Close"], d["High"], d["Low"]

    for n in (5, 10, 20, 50, 200):
        d[f"sma{n}"] = c.rolling(n).mean()
    d["ema8"] = c.ewm(span=8, min_periods=8).mean()
    d["ema21"] = c.ewm(span=21, min_periods=21).mean()

    # True range and ATR, the yardstick for "how big is a normal day".
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1 / 14, min_periods=14).mean()
    d["atr_pct"] = d["atr14"] / c

    # Realized vol and its own percentile, for a volatility-regime read.
    r = np.log(c).diff()
    d["ret_1d"] = r
    d["rvol20"] = r.rolling(20).std() * np.sqrt(252)
    d["rvol_pctile"] = d["rvol20"].rolling(252).rank(pct=True)

    # ADX: trend STRENGTH without direction. The key input for chop detection,
    # because a market can sit above its averages and still go nowhere.
    up, dn = h.diff(), -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr_w = tr.ewm(alpha=1 / 14, min_periods=14).mean()
    pdi = 100 * pd.Series(plus_dm, index=h.index).ewm(alpha=1/14, min_periods=14).mean() / atr_w
    mdi = 100 * pd.Series(minus_dm, index=h.index).ewm(alpha=1/14, min_periods=14).mean() / atr_w
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, min_periods=14).mean()
    d["di_spread"] = pdi - mdi

    # Distance from the 20-day mean in ATR units: how stretched are we.
    d["stretch"] = (c - d["sma20"]) / d["atr14"].replace(0, np.nan)

    # Donchian position: where in the recent range does the close sit.
    d["donch_pos"] = ((c - l.rolling(20).min())
                      / (h.rolling(20).max() - l.rolling(20).min()).replace(0, np.nan))

    if "vix" in d.columns:
        d["vix_chg"] = d["vix"].diff()
        d["vix_pctile"] = d["vix"].rolling(252).rank(pct=True)

    return d


def classify(d: pd.DataFrame, method: str = "sma_adx",
             adx_min: float = 20.0) -> pd.Series:
    """
    Label each day's CLOSE with the regime that governs the NEXT session.

    sma_adx (default)
        Direction from the 20/50 SMA relationship and price's position
        against them; strength from ADX. Requires BOTH agreement on
        direction and ADX above `adx_min` to call a trend. Everything else
        is CHOP. Demanding trend strength is what keeps the classifier from
        calling a drifting, rangebound tape an uptrend.

    ema_cross
        Faster: 8/21 EMA cross with the same ADX gate. Reacts sooner and
        whipsaws more.

    donchian
        Purely positional: top third of the 20-day range is up, bottom third
        is down, middle is chop. No ADX gate. Included as a structurally
        different rule so the study is not just one idea in three costumes.
    """
    c = d["Close"]
    if method == "sma_adx":
        up = (d["sma20"] > d["sma50"]) & (c > d["sma20"]) & (d["adx"] >= adx_min)
        dn = (d["sma20"] < d["sma50"]) & (c < d["sma20"]) & (d["adx"] >= adx_min)
    elif method == "ema_cross":
        up = (d["ema8"] > d["ema21"]) & (c > d["ema21"]) & (d["adx"] >= adx_min)
        dn = (d["ema8"] < d["ema21"]) & (c < d["ema21"]) & (d["adx"] >= adx_min)
    elif method == "donchian":
        up = d["donch_pos"] >= 0.67
        dn = d["donch_pos"] <= 0.33
    else:
        sys.exit(f"ERROR: unknown --method '{method}'")

    lab = pd.Series("CHOP", index=d.index, dtype=object)
    lab[up.fillna(False)] = "UPTREND"
    lab[dn.fillna(False)] = "DOWNTREND"
    # Undefined until the slowest input has warmed up.
    warm = d[["sma50", "adx"]].isna().any(axis=1) if method != "donchian" else d["donch_pos"].isna()
    lab[warm] = None
    return lab


def add_forward(d: pd.DataFrame) -> pd.DataFrame:
    """
    Attach TOMORROW's outcome to each row, which is what the signal is
    predicting. Every column here is shifted -1 exactly once.

    fwd_ret      close-to-close return of the next session
    fwd_range    next session's high-low range, in % of its open
    fwd_up_exc   next session's max favourable excursion above the open
    fwd_dn_exc   next session's max adverse excursion below the open
                 (the number that kills a bull put spread)
    """
    o = d.copy()
    o["fwd_ret"] = np.log(o["Close"].shift(-1) / o["Close"])
    nxt_o = o["Open"].shift(-1)
    nxt_h = o["High"].shift(-1)
    nxt_l = o["Low"].shift(-1)
    o["fwd_open_gap"] = np.log(nxt_o / o["Close"])
    o["fwd_range"] = (nxt_h - nxt_l) / nxt_o
    # Intraday excursions measured from the NEXT open, which is when a 0DTE
    # position is actually put on.
    o["fwd_up_exc"] = (nxt_h - nxt_o) / nxt_o
    o["fwd_dn_exc"] = (nxt_o - nxt_l) / nxt_o
    # Normalize the close-to-close move by today's ATR so "big" is relative
    # to the current volatility regime rather than an absolute percentage.
    o["fwd_ret_atr"] = (o["Close"].shift(-1) - o["Close"]) / o["atr14"]
    return o


# ═══════════════════════════════════════════════════════════════════════════
#  THE STUDY
# ═══════════════════════════════════════════════════════════════════════════

def breach_rates(g: pd.DataFrame, sigmas: tuple[float, ...] = (1.0, 1.5, 2.0)
                 ) -> dict[str, float]:
    """
    How often does the next session breach N sigma to the downside vs upside?

    This is the number that decides a credit spread. A short put spread placed
    at roughly 1 sigma loses when the market falls THROUGH that strike. So for
    each regime we want the DOWN breach rate (kills a bull put) and the UP
    breach rate (kills a bear call) separately. A regime is only useful if it
    lowers the breach rate on the side you intend to sell.

    Sigma is today's ATR, so the threshold scales with the current vol regime
    exactly as an option strike at fixed delta would.
    """
    out = {}
    atr_pct = (g["atr14"] / g["Close"]).values
    for s in sigmas:
        dn = (g["fwd_dn_exc"].values > s * atr_pct)
        up = (g["fwd_up_exc"].values > s * atr_pct)
        out[f"dn_breach_{s}s"] = float(np.nanmean(dn))
        out[f"up_breach_{s}s"] = float(np.nanmean(up))
    return out


def regime_table(d: pd.DataFrame) -> list[dict]:
    """Forward behaviour by regime, with the unconditional baseline first."""
    rows = []

    def stats(g: pd.DataFrame, name: str) -> dict:
        r = {"regime": name, "n": int(len(g))}
        if len(g) == 0:
            return r
        r["pct_of_days"] = float(len(g) / len(d.dropna(subset=["regime"])))
        r["mean_fwd_ret_bps"] = float(np.nanmean(g["fwd_ret"]) * 1e4)
        r["median_fwd_ret_bps"] = float(np.nanmedian(g["fwd_ret"]) * 1e4)
        r["fwd_ret_std_bps"] = float(np.nanstd(g["fwd_ret"]) * 1e4)
        r["pct_up_days"] = float(np.nanmean(g["fwd_ret"] > 0))
        r["mean_fwd_range_pct"] = float(np.nanmean(g["fwd_range"]) * 100)
        r["mean_up_exc_pct"] = float(np.nanmean(g["fwd_up_exc"]) * 100)
        r["mean_dn_exc_pct"] = float(np.nanmean(g["fwd_dn_exc"]) * 100)
        r.update(breach_rates(g))
        return r

    lab = d.dropna(subset=["regime", "fwd_ret"])
    rows.append(stats(lab, "ALL (baseline)"))
    for name in REGIMES:
        rows.append(stats(lab[lab["regime"] == name], name))
    return rows


def bootstrap_gap(a: np.ndarray, b: np.ndarray, n_boot: int = 4000,
                  seed: int = 0) -> dict:
    """
    Is the difference between two regimes' means real, or sampling noise?

    Percentile bootstrap on the difference of means. Reports the observed gap
    and a 95% interval. If that interval straddles zero, the regimes are not
    distinguishable on this metric no matter how different the point estimates
    look, and any strategy built on the distinction is fitting noise.
    """
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 30 or len(b) < 30:
        return {"observed": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "significant": False,
                "note": "too few observations"}
    rng = np.random.default_rng(seed)
    obs = float(a.mean() - b.mean())
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = (rng.choice(a, len(a), replace=True).mean()
                    - rng.choice(b, len(b), replace=True).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"observed": obs, "ci_low": float(lo), "ci_high": float(hi),
            "significant": bool(lo > 0 or hi < 0)}


def significance_tests(d: pd.DataFrame) -> dict:
    """
    The decisive checks. Each asks whether a regime distinction that the
    strategy DEPENDS ON is bigger than noise.
    """
    lab = d.dropna(subset=["regime", "fwd_ret"])
    up = lab[lab["regime"] == "UPTREND"]
    dn = lab[lab["regime"] == "DOWNTREND"]
    ch = lab[lab["regime"] == "CHOP"]
    atr_pct = lambda g: (g["atr14"] / g["Close"]).values

    tests = {}

    # 1. Does UPTREND actually have fewer downside breaches than DOWNTREND?
    #    If not, choosing a bull put in one and a bear call in the other is
    #    a coin flip dressed as analysis.
    if len(up) > 30 and len(dn) > 30:
        up_dn_breach = (up["fwd_dn_exc"].values > 1.0 * atr_pct(up)).astype(float)
        dn_dn_breach = (dn["fwd_dn_exc"].values > 1.0 * atr_pct(dn)).astype(float)
        tests["downside_breach_UP_minus_DOWN"] = bootstrap_gap(
            up_dn_breach, dn_dn_breach)
        tests["downside_breach_UP_minus_DOWN"]["reading"] = (
            "Negative and significant = UPTREND really is safer for a bull put "
            "spread. Straddling zero = the regime split does not protect you.")

    # 2. Is CHOP actually quieter? An iron condor needs a small realized range.
    if len(ch) > 30:
        rest = lab[lab["regime"] != "CHOP"]
        tests["range_CHOP_minus_TREND"] = bootstrap_gap(
            ch["fwd_range"].values, rest["fwd_range"].values)
        tests["range_CHOP_minus_TREND"]["reading"] = (
            "Negative and significant = CHOP days really are narrower, which "
            "is what makes a condor safer there. Positive = the label is "
            "pointing you at the wrong days.")

    # 3. Directional drift. Weakest requirement, listed last on purpose,
    #    because a credit spread does not need drift to work.
    if len(up) > 30 and len(dn) > 30:
        tests["fwd_ret_UP_minus_DOWN"] = bootstrap_gap(
            up["fwd_ret"].values, dn["fwd_ret"].values)
        tests["fwd_ret_UP_minus_DOWN"]["reading"] = (
            "Positive and significant = there is genuine directional drift "
            "between regimes. This is a bonus, not a requirement.")

    return tests


def naive_credit_pnl(d: pd.DataFrame, sigma: float = 1.0,
                     credit_frac: float = 0.30) -> dict:
    """
    A crude, options-free proxy for whether regime selection beats always
    selling a condor.

    Model: a short spread placed `sigma` ATRs away collects `credit_frac` of
    the spread width and loses the full width if breached. Expressed in units
    of width, so a trade returns +credit_frac when it holds and
    -(1 - credit_frac) when it breaches.

    This is NOT a backtest. It has no real premiums, no fills, no term
    structure, and it treats every breach as a maximum loss. Its only job is
    to answer one question cheaply: does conditioning on regime change the
    breach economics enough to be worth buying intraday data for? If the
    regime-selected version does not beat always-condor here, it will not
    beat it with real quotes either.
    """
    lab = d.dropna(subset=["regime", "fwd_ret"]).copy()
    atr_pct = (lab["atr14"] / lab["Close"]).values
    dn_breach = lab["fwd_dn_exc"].values > sigma * atr_pct
    up_breach = lab["fwd_up_exc"].values > sigma * atr_pct

    win, loss = credit_frac, -(1.0 - credit_frac)

    def pnl_for(structure: np.ndarray) -> np.ndarray:
        """structure: 0=bull put, 1=bear call, 2=condor."""
        out = np.empty(len(structure), dtype=float)
        for i, s in enumerate(structure):
            if s == 0:      # bull put: only a down breach hurts
                out[i] = loss if dn_breach[i] else win
            elif s == 1:    # bear call: only an up breach hurts
                out[i] = loss if up_breach[i] else win
            else:           # condor: either side hurts, but collects both
                breached = dn_breach[i] or up_breach[i]
                out[i] = (2 * loss if (dn_breach[i] and up_breach[i])
                          else (loss + win if breached else 2 * win))
        return out

    reg = lab["regime"].values
    sel = np.where(reg == "UPTREND", 0, np.where(reg == "DOWNTREND", 1, 2))
    always_condor = np.full(len(lab), 2)
    always_put = np.zeros(len(lab), dtype=int)

    def summarize(p: np.ndarray, name: str) -> dict:
        return {
            "name": name,
            "n": int(len(p)),
            "total": round(float(p.sum()), 2),
            "mean_per_trade": round(float(p.mean()), 4),
            "win_rate": round(float((p > 0).mean()), 4),
            "worst": round(float(p.min()), 2),
            "worst_20d_run": round(float(
                np.convolve(p, np.ones(20), "valid").min()) if len(p) >= 20 else float(p.sum()), 2),
            "sharpe_per_trade": round(float(p.mean() / p.std(ddof=1)), 4) if p.std(ddof=1) > 0 else None,
        }

    return {
        "assumptions": {
            "sigma_from_atr": sigma, "credit_as_frac_of_width": credit_frac,
            "note": "Toy model: breach = full width loss, no real premiums. "
                    "Comparative only; the absolute numbers mean nothing.",
        },
        "regime_selected": summarize(pnl_for(sel), "regime-selected"),
        "always_condor": summarize(pnl_for(always_condor), "always condor"),
        "always_bull_put": summarize(pnl_for(always_put), "always bull put"),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  TODAY'S CALL
# ═══════════════════════════════════════════════════════════════════════════

def todays_call(d: pd.DataFrame) -> dict:
    """The structure the rule says to sell in the next session."""
    row = d.dropna(subset=["regime"]).iloc[-1]
    reg = row["regime"]
    out = {
        "as_of_close": str(pd.Timestamp(row["date"]).date()),
        "regime": reg,
        "structure": STRUCTURE[reg],
        "spx_close": round(float(row["Close"]), 2),
        "atr14": round(float(row["atr14"]), 2),
        "atr_pct": round(float(row["atr_pct"]) * 100, 2),
        "adx": round(float(row["adx"]), 1) if np.isfinite(row["adx"]) else None,
        "sma20": round(float(row["sma20"]), 2),
        "sma50": round(float(row["sma50"]), 2),
        "stretch_atr": round(float(row["stretch"]), 2) if np.isfinite(row["stretch"]) else None,
    }
    if "vix" in d.columns and np.isfinite(row.get("vix", np.nan)):
        out["vix"] = round(float(row["vix"]), 2)
        out["vix_pctile"] = (round(float(row["vix_pctile"]), 3)
                             if np.isfinite(row.get("vix_pctile", np.nan)) else None)
    # Suggested short strike distance, at 1 ATR, which is roughly where a
    # 0.16-delta 0DTE strike sits on a normal day.
    c, a = float(row["Close"]), float(row["atr14"])
    out["suggested_short_put"] = round(c - a, 0)
    out["suggested_short_call"] = round(c + a, 0)
    out["xsp_equivalent"] = {"short_put": round((c - a) / 10, 1),
                             "short_call": round((c + a) / 10, 1)}
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main() -> int:
    ap = argparse.ArgumentParser(
        description="0DTE regime signal: which credit structure to sell, "
                    "and whether that choice is worth making.")
    ap.add_argument("--symbol", default="^GSPC")
    ap.add_argument("--method", default="sma_adx",
                    choices=["sma_adx", "ema_cross", "donchian"])
    ap.add_argument("--adx-min", type=float, default=20.0)
    ap.add_argument("--start", help="e.g. 2022-05-01 for the daily-expiry era")
    ap.add_argument("--end")
    ap.add_argument("--sigma", type=float, default=1.0,
                    help="short strike distance in ATRs for the proxy model")
    ap.add_argument("--credit-frac", type=float, default=0.30,
                    help="credit as a fraction of spread width in the proxy")
    ap.add_argument("--today", action="store_true",
                    help="print only tomorrow's structure")
    ap.add_argument("--json", help="write full results to this path")
    args = ap.parse_args()

    print("=" * 72)
    print("  0DTE REGIME SIGNAL")
    print("=" * 72)

    d = load_index(args.symbol)
    d = add_indicators(d)
    d["regime"] = classify(d, args.method, args.adx_min)
    d = add_forward(d)

    if args.start:
        d = d[d["date"] >= pd.Timestamp(args.start)]
    if args.end:
        d = d[d["date"] <= pd.Timestamp(args.end)]
    d = d.reset_index(drop=True)

    call = todays_call(d)
    if args.today:
        print(f"\n  As of {call['as_of_close']} close")
        print(f"  SPX {call['spx_close']}  ATR14 {call['atr14']} "
              f"({call['atr_pct']}%)  ADX {call['adx']}")
        print(f"\n  REGIME:    {call['regime']}")
        print(f"  STRUCTURE: {call['structure']}")
        print(f"\n  Suggested short strikes at 1 ATR:")
        print(f"    SPX  put {call['suggested_short_put']:.0f}   "
              f"call {call['suggested_short_call']:.0f}")
        print(f"    XSP  put {call['xsp_equivalent']['short_put']}   "
              f"call {call['xsp_equivalent']['short_call']}")
        print("=" * 72)
        return 0

    span = f"{d['date'].min().date()} -> {d['date'].max().date()}"
    n_lab = int(d["regime"].notna().sum())
    print(f"\n  {args.symbol}  {span}  |  {n_lab:,} classified sessions")
    print(f"  Method: {args.method} (ADX gate {args.adx_min})")

    # ── regime behaviour ───────────────────────────────────────────────────
    table = regime_table(d)
    print("\n" + "-" * 72)
    print("  FORWARD BEHAVIOUR BY REGIME (the day AFTER the signal)")
    print("-" * 72)
    print(f"  {'regime':<16}{'n':>6}{'%days':>7}{'fwd ret':>9}{'range':>8}"
          f"{'dn brch':>9}{'up brch':>9}")
    print(f"  {'':16}{'':6}{'':7}{'(bps)':>9}{'(%)':>8}{'(1σ)':>9}{'(1σ)':>9}")
    for r in table:
        if not r.get("n"):
            continue
        print(f"  {r['regime']:<16}{r['n']:>6}{100*r.get('pct_of_days',0):>6.1f}%"
              f"{r['mean_fwd_ret_bps']:>9.1f}{r['mean_fwd_range_pct']:>8.2f}"
              f"{100*r['dn_breach_1.0s']:>8.1f}%{100*r['up_breach_1.0s']:>8.1f}%")

    print("\n  'dn brch' = share of next sessions that fell more than 1 ATR")
    print("  below the open. That is what kills a bull put spread. For the")
    print("  regime split to be useful, UPTREND must show a LOWER dn brch")
    print("  than DOWNTREND, and CHOP must show a narrower range than both.")

    # ── significance ───────────────────────────────────────────────────────
    tests = significance_tests(d)
    print("\n" + "-" * 72)
    print("  IS THE DIFFERENCE REAL? (95% bootstrap intervals)")
    print("-" * 72)
    for k, t in tests.items():
        if not np.isfinite(t.get("observed", np.nan)):
            print(f"  {k}: {t.get('note','n/a')}")
            continue
        verdict = "SIGNIFICANT" if t["significant"] else "not significant"
        print(f"\n  {k}")
        print(f"    observed {t['observed']:+.5f}   "
              f"95% CI [{t['ci_low']:+.5f}, {t['ci_high']:+.5f}]   {verdict}")
        print(f"    {t['reading']}")

    # ── proxy economics ────────────────────────────────────────────────────
    proxy = naive_credit_pnl(d, args.sigma, args.credit_frac)
    print("\n" + "-" * 72)
    print("  PROXY ECONOMICS vs BASELINE  (toy model, comparative only)")
    print("-" * 72)
    print(f"  {'approach':<20}{'mean/trade':>12}{'win rate':>10}"
          f"{'worst 20d':>11}{'sharpe':>9}")
    for key in ("regime_selected", "always_condor", "always_bull_put"):
        s = proxy[key]
        sh = s["sharpe_per_trade"]
        print(f"  {s['name']:<20}{s['mean_per_trade']:>12.4f}"
              f"{100*s['win_rate']:>9.1f}%{s['worst_20d_run']:>11.2f}"
              f"{(f'{sh:.3f}' if sh is not None else 'n/a'):>9}")
    print("\n  Units are fractions of spread width. The absolute values are")
    print("  meaningless; only the comparison between rows matters. If")
    print("  'regime-selected' does not beat 'always condor', the signal is")
    print("  not worth paying for intraday option data to trade.")

    # ── today ──────────────────────────────────────────────────────────────
    print("\n" + "-" * 72)
    print("  NEXT SESSION")
    print("-" * 72)
    print(f"  As of {call['as_of_close']} close: SPX {call['spx_close']}  "
          f"ATR {call['atr14']}  ADX {call['adx']}")
    print(f"  REGIME {call['regime']}  ->  {call['structure'].upper()}")
    print(f"  1-ATR short strikes:  SPX put {call['suggested_short_put']:.0f} / "
          f"call {call['suggested_short_call']:.0f}")

    payload = {"generated": datetime.now().isoformat(timespec="seconds"),
               "config": vars(args), "span": span, "n_classified": n_lab,
               "regime_table": table, "significance": tests,
               "proxy": proxy, "today": call}
    os.makedirs(OUT_DIR, exist_ok=True)
    out = args.json or os.path.join(OUT_DIR, "regime_study.json")
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1, default=str)
    print(f"\n  Full results: {out}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
