#!/usr/bin/env python3
"""
STRATEGY SELECTOR — Weekly Strategy Panel
------------------------------------------
The scientific complement to the four strategy-specialist scanners.

Instead of running four scanners and mentally reconciling them, this asks
ONE question per stock:

    "Which options strategy is this stock actually built for RIGHT NOW —
     and what's the historical edge of that strategy ON THIS STOCK?"

For every ticker it scores ALL FOUR strategies and backtests each one:

    CSP    — cash-secured put / short put spread  (uptrend + dip)
    LEAPS  — long call                            (strong uptrend + pullback)
    CC     — covered call / short call spread      (overheated uptrend)
    CONDOR — iron condor / butterfly              (flat, low-ADX, tight range)

Each strategy gets a blended CONFIDENCE (0-100) whose components are shown,
so nothing is a black box:

    confidence = fit_score  (indicators say this is a good setup)
               + regime_fit (how cleanly the stock fits this strategy's regime)
               + backtest    (did the underlying satisfy the strategy's win
                              condition historically, on this stock)

The winning strategy for a stock is simply its highest-confidence strategy.
A stock where nothing scores well (downtrend, thin data everywhere) shows
low confidence across the board — which is itself the useful signal: avoid.

BACKTEST HONESTY
    yfinance gives no options history, so every backtest is a PROXY on the
    underlying — the same necessary-but-not-sufficient logic the LEAPS
    backtest already uses (long_call_scanner.backtest_ticker). Each strategy
    defines its own win condition on the underlying:

        CSP    — did price hold above the (spot - X%) put strike over N days?
        LEAPS  — did price rally (existing long_call backtest)?
        CC     — did upside stall / stay below the (spot + X%) short call?
        CONDOR — did price stay inside a +/-X% band over N days?

    Sample size is always surfaced (n=…) and folded into confidence, so a
    6-sample result is never dressed up as gospel.

    The backtest layer is written with a clean seam — backtest_strategy() takes
    an optional `options_history` argument (unused today) — so if you ever buy
    historical chains you can drop true P&L backtests in without touching the
    selector.

USAGE
    python3 strategy_selector.py -w watchlist.yaml
    python3 strategy_selector.py -w watchlist.yaml --cache
    python3 strategy_selector.py -w watchlist.yaml --cache --skip-iv
    python3 strategy_selector.py -w watchlist.yaml --min-conf 40   # hide weak
"""

import argparse
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False

from cache_utils import load_price, load_options, load_earnings, latest_cache_dir

# ── Reuse the existing engines. No duplication of indicator math. ──
# long_call_scanner is the richest module (indicators + backtest), so it's the base.
import long_call_scanner as lc
import butterfly_scanner as bf
from long_call_scanner import (
    load_watchlist,
    compute_rsi, compute_roc, compute_atr, compute_ichimoku,
    evaluate_signal, backtest_ticker,
)
from butterfly_scanner import (
    compute_adx, compute_bollinger_width, compute_range_pct, compute_realized_vol,
)


# ═══════════════════════════════════════════════════════════════════════════
#  STRATEGY DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════

STRATEGIES = ["CSP", "LEAPS", "CC", "CONDOR", "STRANGLE"]

STRATEGY_LABEL = {
    "CSP":      "Cash-Secured Put / Put Spread",
    "LEAPS":    "Long Call / LEAPS",
    "CC":       "Covered Call / Call Spread",
    "CONDOR":   "Iron Condor / Butterfly",
    "STRANGLE": "Long Straddle / Strangle",
}

STRATEGY_SHORT = {
    "CSP": "CSP", "LEAPS": "LEAPS", "CC": "Cov Call",
    "CONDOR": "Condor", "STRANGLE": "Strangle",
}

# Backtest proxy parameters per strategy.
#   band_pct: half-width of the "stayed in range" band (CONDOR)
#   otm_pct:  how far OTM the short strike sits (CSP put / CC call)
#   hold:     holding horizon in trading days
BT_PARAMS = {
    "CSP":      {"otm_pct": 5.0,  "hold": 30},   # sell ~5% OTM put, 30d
    "CC":       {"otm_pct": 5.0,  "hold": 30},   # sell ~5% OTM call, 30d
    "CONDOR":   {"band_pct": 7.0, "hold": 30},   # stay within +/-7%, 30d
    "STRANGLE": {"move_pct": 8.0, "hold": 30},   # need a >8% move EITHER way, 30d
    # LEAPS uses the existing backtest_ticker (45/90/180 horizons)
}


# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION — everything each strategy's fit/regime scores need.
#  Computed once per stock from the full price history, no lookahead concerns
#  (this is the "today" snapshot; backtests recompute their own history).
# ═══════════════════════════════════════════════════════════════════════════

def extract_features(df, iv=None, iv_rnk=None, earnings_dte=None):
    """Build the feature dict every strategy scorer reads. Uses last bar."""
    close = df["Close"]
    price = float(close.iloc[-1])

    # Reuse the long-call signal evaluator — gives trend/pullback/MA structure.
    sig = evaluate_signal(df, i=-1)
    if sig is None:
        return None

    # Butterfly-side indicators (trend absence / compression).
    adx_s, plus_di, minus_di = compute_adx(df)
    adx = float(adx_s.iloc[-1]) if not pd.isna(adx_s.iloc[-1]) else 25.0
    adx_slope = float((adx_s.iloc[-1] - adx_s.iloc[-6])) if len(adx_s) > 6 and not pd.isna(adx_s.iloc[-6]) else 0.0

    bb_width, bb_ma, bb_upper, bb_lower = compute_bollinger_width(close)
    bbw = float(bb_width.iloc[-1]) if not pd.isna(bb_width.iloc[-1]) else 10.0
    bbw_hist = bb_width.dropna()
    bbw_pctile = float((bbw_hist < bbw).mean() * 100) if len(bbw_hist) > 20 else 50.0

    # Position within the Bollinger band: 0 = lower band, 1 = upper band.
    bb_up = float(bb_upper.iloc[-1]); bb_lo = float(bb_lower.iloc[-1])
    bb_pos = (price - bb_lo) / (bb_up - bb_lo) if bb_up > bb_lo else 0.5
    bb_pos = max(0.0, min(1.0, bb_pos))

    range_20 = float(compute_range_pct(df, 20).iloc[-1]) if not pd.isna(compute_range_pct(df, 20).iloc[-1]) else 10.0

    rv20 = compute_realized_vol(close, 20)
    rv = float(rv20.iloc[-1]) if not pd.isna(rv20.iloc[-1]) else None
    iv_rv_ratio = (iv / rv) if (iv is not None and rv and rv > 0) else None

    return {
        "price": price,
        "sig": sig,                       # full long-call signal dict
        "rsi": sig["rsi"],
        "trend_up": sig["trend_up"],
        "pullback_present": sig["pullback_present"],
        "structure_intact": sig["structure_intact"],
        "above_200ma": sig["above_200ma"],
        "above_50ma": sig["above_50ma"],
        "dist_50ma_pct": sig["dist_50ma_pct"],
        "dist_200ma_pct": sig["dist_200ma_pct"],
        "dd_from_20h": sig["dd_from_20h"],
        "slope_200": sig["slope_200"],
        "slope_50": sig["slope_50"],
        "above_cloud": sig["above_cloud"],
        "atr_pct": sig["atr_pct"],
        "mdd_1y": sig["mdd_1y"],
        "adx": adx,
        "adx_slope": adx_slope,
        "bb_width": bbw,
        "bb_width_pctile": bbw_pctile,
        "bb_pos": bb_pos,
        "range_20d_pct": range_20,
        "realized_vol_20": rv,
        "iv": iv,
        "iv_rank": iv_rnk,
        "iv_rv_ratio": iv_rv_ratio,
        "earnings_dte": earnings_dte,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  FIT + REGIME SCORES  — one function per strategy.
#  Each returns (fit_0_40, regime_0_25, reasons[]) where reasons explain the
#  score in plain language for the expandable panel row.
# ═══════════════════════════════════════════════════════════════════════════

def _clip(v, lo, hi):
    return max(lo, min(hi, v))


def score_csp(f):
    """
    Cash-secured put. The paradox case:
      - want an UPTREND (won't get assigned into a collapse)
      - but NOT overheated at the top of the band (no premium, reversion risk)
      - ideally a DIP within the uptrend (more premium, better entry)
    """
    fit, regime, why = 0, 0, []

    # REGIME (0-25): must be a healthy uptrend with structure intact.
    if f["trend_up"] and f["above_200ma"]:
        regime += 15; why.append("uptrend + above 200MA")
        if f["slope_200"] > 0: regime += 5; why.append("200MA rising")
        if f["above_50ma"]: regime += 5; why.append("above 50MA")
    elif f["above_200ma"]:
        regime += 6; why.append("above 200MA but trend soft")
    else:
        regime -= 10; why.append("below 200MA — assignment risk")

    # FIT (0-40): the dip-not-overheated sweet spot.
    rsi = f["rsi"]
    if 35 <= rsi <= 50:
        fit += 14; why.append(f"RSI {rsi:.0f} in dip zone")
    elif 30 <= rsi < 35:
        fit += 10; why.append(f"RSI {rsi:.0f} deeper dip")
    elif 50 < rsi <= 60:
        fit += 6
    elif rsi > 68:
        fit -= 8; why.append(f"RSI {rsi:.0f} overheated — thin premium")
    elif rsi < 30:
        fit -= 4; why.append(f"RSI {rsi:.0f} falling knife")

    # Bollinger position: want a dip (lower half), penalize top of band.
    if f["bb_pos"] < 0.35:
        fit += 8; why.append("near lower band — richer put premium")
    elif f["bb_pos"] < 0.55:
        fit += 4
    elif f["bb_pos"] > 0.85:
        fit -= 8; why.append("top of band — no premium, reversion risk")

    # A genuine pullback off the 20d high is exactly the entry we want.
    if -12 <= f["dd_from_20h"] <= -3:
        fit += 8; why.append(f"{f['dd_from_20h']:.0f}% off 20d high")

    # IV context — premium richness.
    iv = f["iv"]
    if iv is not None:
        if iv >= 45: fit += 6; why.append(f"IV {iv:.0f}% — juicy")
        elif iv >= 30: fit += 3
        elif iv < 20: fit -= 3; why.append(f"IV {iv:.0f}% — thin")
    if f["iv_rank"] is not None and f["iv_rank"] > 60:
        fit += 4; why.append("IV rank high")

    # Earnings gap risk (seller hates an imminent binary print).
    e = f["earnings_dte"]
    if e is not None:
        if e <= 3: fit -= 12; why.append(f"earnings {e}d — don't sell now")
        elif e <= 7: fit -= 8; why.append(f"earnings {e}d — gap risk")
        elif e <= 14: fit -= 3

    return _clip(fit, -20, 40), _clip(regime, -10, 25), why


def score_leaps(f):
    """Long call / LEAPS — reuse the long_call scorer's structure directly."""
    s = f["sig"]
    fit, regime, why = 0, 0, []

    # REGIME (0-25): strong, smooth uptrend.
    if s["trend_up"]:
        regime += 12; why.append("strong uptrend")
        if s["slope_200"] > 5: regime += 4; why.append("200MA rising fast")
        if s["above_cloud"]: regime += 4; why.append("above Ichimoku cloud")
        if f["mdd_1y"] > -20: regime += 5; why.append("smooth trend (shallow DD)")
    else:
        regime -= 12; why.append("no uptrend — not a LEAPS setup")

    # FIT (0-40): pullback quality + momentum inflection.
    if s["pullback_present"]:
        fit += 12; why.append("pullback present")
        if -8 <= s["dd_from_20h"] <= -4: fit += 8; why.append("ideal 4-8% dip")
        elif -12 <= s["dd_from_20h"] < -8: fit += 4
        if 35 <= s["rsi"] <= 50: fit += 6; why.append(f"RSI {s['rsi']:.0f} landing zone")
        if s["near_50ma"]: fit += 4; why.append("near 50MA entry")
    else:
        fit -= 6; why.append("no pullback — chasing")

    if s["macd_turning_up"]: fit += 4; why.append("MACD turning up")
    if s["roc_21"] > 0 and s["roc_63"] > 5: fit += 4

    # IV — LEAPS want CHEAP premium (opposite of the sellers).
    iv = f["iv"]
    if iv is not None:
        if iv < 30: fit += 6; why.append(f"IV {iv:.0f}% — cheap calls")
        elif iv > 70: fit -= 6; why.append(f"IV {iv:.0f}% — fighting crush")

    # Earnings — LEAPS hate IV crush.
    e = f["earnings_dte"]
    if e is not None:
        if e <= 14: fit -= 15; why.append(f"earnings {e}d — IV crush kills calls")
        elif e <= 30: fit -= 5

    return _clip(fit, -20, 40), _clip(regime, -12, 25), why


def score_cc(f):
    """
    Covered call / short call spread — sell upside on an OVERHEATED uptrend.
    Want: still in an uptrend (you own it / it's not collapsing) BUT extended,
    top of band, RSI hot — upside likely to stall, so sell it.
    """
    fit, regime, why = 0, 0, []

    # REGIME (0-25): uptrend you'd be comfortable capping.
    if f["above_200ma"]:
        regime += 12; why.append("above 200MA — ownable")
        if f["trend_up"]: regime += 5; why.append("intact uptrend")
    else:
        regime -= 6; why.append("below 200MA — not a CC base")

    # FIT (0-40): the more overheated, the better for selling calls.
    rsi = f["rsi"]
    if rsi >= 70:
        fit += 16; why.append(f"RSI {rsi:.0f} overbought — sell the top")
    elif rsi >= 62:
        fit += 10; why.append(f"RSI {rsi:.0f} extended")
    elif rsi >= 55:
        fit += 4
    elif rsi < 45:
        fit -= 6; why.append(f"RSI {rsi:.0f} — not extended, cheap calls")

    if f["bb_pos"] > 0.85:
        fit += 12; why.append("top of band — upside stretched")
    elif f["bb_pos"] > 0.7:
        fit += 7
    elif f["bb_pos"] < 0.4:
        fit -= 6; why.append("low in band — wrong time to cap upside")

    # Parabolic recent move → mean reversion likely → good CC.
    if f["dist_50ma_pct"] > 12:
        fit += 6; why.append(f"{f['dist_50ma_pct']:.0f}% above 50MA — stretched")
    elif f["dist_50ma_pct"] > 7:
        fit += 3

    iv = f["iv"]
    if iv is not None and iv >= 40:
        fit += 5; why.append(f"IV {iv:.0f}% — rich call premium")

    # Earnings: selling a call INTO a print is a directional gamble; mild penalty.
    e = f["earnings_dte"]
    if e is not None and e <= 7:
        fit -= 5; why.append(f"earnings {e}d — capped into print")

    return _clip(fit, -20, 40), _clip(regime, -6, 25), why


def score_condor(f):
    """Iron condor / butterfly — flat, low-ADX, tight range, neutral RSI."""
    fit, regime, why = 0, 0, []

    # REGIME (0-25): absence of trend.
    adx = f["adx"]
    if adx < 15: regime += 15; why.append(f"ADX {adx:.0f} — no trend")
    elif adx < 20: regime += 11; why.append(f"ADX {adx:.0f} — weak trend")
    elif adx < 25: regime += 6
    elif adx > 35: regime -= 8; why.append(f"ADX {adx:.0f} — trending, bad for condor")
    if f["adx_slope"] < -0.5: regime += 5; why.append("ADX falling — trend fading")
    elif f["adx_slope"] > 1: regime -= 3

    # FIT (0-40): compression + neutrality + rich IV vs realized.
    if f["bb_width_pctile"] < 15:
        fit += 12; why.append("Bollinger squeeze (tight range)")
    elif f["bb_width_pctile"] < 30:
        fit += 7
    elif f["bb_width_pctile"] > 80:
        fit -= 5; why.append("bands wide — range expanding")

    if f["range_20d_pct"] < 6:
        fit += 8; why.append(f"{f['range_20d_pct']:.0f}% 20d range — pinned")
    elif f["range_20d_pct"] < 10:
        fit += 4
    elif f["range_20d_pct"] > 20:
        fit -= 4

    rsi_dist = abs(f["rsi"] - 50)
    if rsi_dist < 5: fit += 6; why.append("RSI ~50 — balanced")
    elif rsi_dist < 12: fit += 3
    elif rsi_dist > 25: fit -= 5

    # Sell rich IV, collect the vol premium.
    if f["iv_rv_ratio"] is not None:
        r = f["iv_rv_ratio"]
        if r > 1.4: fit += 8; why.append(f"IV/RV {r:.1f} — rich vol to sell")
        elif r > 1.15: fit += 5
        elif r < 0.85: fit -= 4; why.append(f"IV/RV {r:.1f} — vol too cheap")

    # Earnings destroy pinned ranges.
    e = f["earnings_dte"]
    if e is not None and e <= 21:
        fit -= 12; why.append(f"earnings {e}d — breaks the range")

    return _clip(fit, -20, 40), _clip(regime, -8, 25), why


def score_strangle(f):
    """
    Long straddle / strangle — the volatility-EXPANSION play (the mirror of the
    condor). Profits from a big move in EITHER direction, so it wants:
      - CHEAP options (low IV, IV < realized vol) so you're not overpaying
      - COMPRESSION (Bollinger squeeze) — a coiled spring about to release
      - a CATALYST — upcoming earnings is a BONUS here, not a penalty
      - a stock that actually MOVES enough to clear the premium
    Direction-neutral: trend doesn't matter, only expected range.
    """
    fit, regime, why = 0, 0, []

    # REGIME (0-25): a compressed, coiled setup — low ADX OR strong trend both
    # can break big; the enemy is a mid-ADX drift that goes nowhere.
    adx = f["adx"]
    if adx < 16:
        regime += 15; why.append(f"ADX {adx:.0f} — coiled spring")
    elif adx < 22:
        regime += 10; why.append(f"ADX {adx:.0f} — low, compression")
    elif adx > 38:
        regime += 8; why.append(f"ADX {adx:.0f} — strong trend can extend")
    else:
        regime += 2
    if f["adx_slope"] > 1:
        regime += 4; why.append("ADX rising — move building")

    # FIT (0-40): cheap vol is the whole game.
    iv = f["iv"]; ivr = f["iv_rank"]; ratio = f["iv_rv_ratio"]
    if ivr is not None:
        if ivr < 15: fit += 16; why.append(f"IV rank {ivr:.0f} — dirt cheap")
        elif ivr < 30: fit += 10; why.append(f"IV rank {ivr:.0f} — cheap")
        elif ivr < 45: fit += 3
        elif ivr > 80: fit -= 12; why.append(f"IV rank {ivr:.0f} — overpaying")
    elif iv is not None:
        # No rank available — fall back to absolute IV as a weak proxy.
        if iv < 30: fit += 6; why.append(f"IV {iv:.0f}% — modest")
        elif iv > 70: fit -= 6; why.append(f"IV {iv:.0f}% — expensive")

    if ratio is not None:
        if ratio < 0.8: fit += 12; why.append(f"IV/RV {ratio:.1f} — options cheap vs moves")
        elif ratio < 0.95: fit += 7
        elif ratio < 1.05: fit += 3
        elif ratio > 1.4: fit -= 8; why.append(f"IV/RV {ratio:.1f} — vol too rich to buy")

    # Compression → breakout imminent.
    if f["bb_width_pctile"] < 12:
        fit += 10; why.append("Bollinger squeeze — breakout imminent")
    elif f["bb_width_pctile"] < 25:
        fit += 6
    elif f["bb_width_pctile"] > 80:
        fit -= 3; why.append("bands already wide — move may be spent")

    # The stock must actually move enough to clear the premium (ATR proxy).
    atrp = f["atr_pct"]
    if atrp > 3.5: fit += 6; why.append(f"ATR {atrp:.1f}%/day — moves plenty")
    elif atrp > 2.0: fit += 3
    elif atrp < 1.2: fit -= 5; why.append(f"ATR {atrp:.1f}%/day — too sleepy")

    # Earnings = the catalyst. This is a BONUS, unlike every other strategy.
    e = f["earnings_dte"]
    if e is not None:
        if 5 <= e <= 21: fit += 12; why.append(f"earnings {e}d — vol catalyst")
        elif 2 <= e < 5: fit += 6; why.append(f"earnings {e}d — imminent catalyst")
        elif 21 < e <= 35: fit += 4

    return _clip(fit, -20, 40), _clip(regime, -8, 25), why


FIT_SCORERS = {
    "CSP": score_csp, "LEAPS": score_leaps, "CC": score_cc,
    "CONDOR": score_condor, "STRANGLE": score_strangle,
}


# ═══════════════════════════════════════════════════════════════════════════
#  BACKTEST LAYER  — proxy on the underlying, one win-condition per strategy.
#  Clean seam: `options_history` reserved for a future real-P&L upgrade.
# ═══════════════════════════════════════════════════════════════════════════

def backtest_strategy(df, strategy, options_history=None, min_gap=15):
    """
    Walk history, fire this strategy's regime signal at each valid bar, and
    check whether the UNDERLYING satisfied the strategy's win condition over
    the holding horizon. Returns {n, win_rate, avg_edge} or None.

    NOTE: proxy backtest. See module docstring. `options_history` is accepted
    but unused today — it's the seam for dropping in real chain data later.
    """
    if strategy == "LEAPS":
        # Reuse the existing, proven long-call backtest (directional rally).
        bt = backtest_ticker(df)
        if not bt or bt["stats"].get("n_signals", 0) == 0:
            return None
        st = bt["stats"]
        return {
            "n": st["n_signals"],
            "win_rate": st.get("win_rate_90d"),
            "avg_edge": st.get("avg_ret_90d"),
            "horizon": "90d rally",
        }

    p = BT_PARAMS[strategy]
    hold = p["hold"]
    if len(df) < 250 + hold:
        return None

    close = df["Close"].values
    n = len(df)

    # Pre-compute the indicators each strategy's historical trigger needs.
    ma50 = df["Close"].rolling(50).mean().values
    ma200 = df["Close"].rolling(200).mean().values
    rsi_arr = compute_rsi(df["Close"]).values
    adx_s, _, _ = compute_adx(df)
    adx_arr = adx_s.values
    bbw_s, _, bb_up_s, bb_lo_s = compute_bollinger_width(df["Close"])
    bbw_arr = bbw_s.values
    bb_up_arr = bb_up_s.values
    bb_lo_arr = bb_lo_s.values
    high20 = df["High"].rolling(20).max().values

    def bb_pos(i):
        up, lo = bb_up_arr[i], bb_lo_arr[i]
        if np.isnan(up) or np.isnan(lo) or up <= lo:
            return 0.5
        return _clip((close[i] - lo) / (up - lo), 0.0, 1.0)

    def fires(i):
        """Did this strategy's regime trigger at bar i? (historical analogue
        of the fit/regime logic — kept deliberately simple & robust)."""
        price = close[i]
        if np.isnan(ma200[i]) or np.isnan(rsi_arr[i]):
            return False
        rsi = rsi_arr[i]
        if strategy == "CSP":
            trend = price > ma200[i] and not np.isnan(ma50[i]) and ma50[i] > ma200[i]
            dip = 33 <= rsi <= 52 or bb_pos(i) < 0.4
            return trend and dip
        if strategy == "CC":
            base = price > ma200[i]
            hot = rsi >= 62 or bb_pos(i) > 0.8
            return base and hot
        if strategy == "CONDOR":
            if np.isnan(adx_arr[i]) or np.isnan(bbw_arr[i]):
                return False
            flat = adx_arr[i] < 22
            tight = bbw_arr[i] < np.nanmedian(bbw_arr[max(0, i - 120):i + 1])
            neutral = abs(rsi - 50) < 15
            return flat and tight and neutral
        if strategy == "STRANGLE":
            # Fire on compression — a tight band is when you'd buy the vol.
            if np.isnan(bbw_arr[i]):
                return False
            return bbw_arr[i] < np.nanmedian(bbw_arr[max(0, i - 120):i + 1])
        return False

    def wins(i):
        """Did the underlying satisfy the win condition over the horizon?"""
        entry = close[i]
        path = close[i + 1:i + 1 + hold]
        exit_px = close[i + hold]
        if strategy == "CSP":
            # Put expires worthless if price stays above the OTM strike.
            strike = entry * (1 - p["otm_pct"] / 100)
            return exit_px >= strike, (exit_px - strike) / entry * 100
        if strategy == "CC":
            # Short call keeps premium if price stays below the OTM strike.
            strike = entry * (1 + p["otm_pct"] / 100)
            # "edge" here = how much room was left below the cap (positive good).
            return exit_px <= strike, (strike - exit_px) / entry * 100
        if strategy == "CONDOR":
            # Wins if the WHOLE path stayed inside the band (touch = loss).
            band = p["band_pct"] / 100
            lo, hi = entry * (1 - band), entry * (1 + band)
            stayed = bool(np.all((path >= lo) & (path <= hi))) if len(path) else False
            excursion = float(np.max(np.abs(path - entry) / entry) * 100) if len(path) else 0.0
            return stayed, (p["band_pct"] - excursion)  # positive = margin to spare
        if strategy == "STRANGLE":
            # Mirror of the condor: wins if price BROKE OUT of the band in
            # either direction at any point over the hold (a big move = profit).
            excursion = float(np.max(np.abs(path - entry) / entry) * 100) if len(path) else 0.0
            broke = excursion >= p["move_pct"]
            return broke, (excursion - p["move_pct"])  # positive = move beyond breakeven
        return False, 0.0

    results = []
    last = -min_gap - 1
    start, end = 220, n - hold - 1
    for i in range(start, end):
        if i - last < min_gap:
            continue
        if not fires(i):
            continue
        w, edge = wins(i)
        results.append((w, edge))
        last = i

    if not results:
        return None
    n_sig = len(results)
    win_rate = round(sum(1 for w, _ in results if w) / n_sig * 100, 1)
    avg_edge = round(float(np.mean([e for _, e in results])), 2)
    return {"n": n_sig, "win_rate": win_rate, "avg_edge": avg_edge,
            "horizon": f"{hold}d"}


# ═══════════════════════════════════════════════════════════════════════════
#  BLENDED CONFIDENCE  — fit + regime + backtest, components kept visible.
# ═══════════════════════════════════════════════════════════════════════════

def backtest_component(bt):
    """
    Map a proxy backtest into a 0-35 confidence contribution, weighted by
    sample size so thin backtests can't dominate. Returns (points, label).
    """
    if not bt or bt["win_rate"] is None:
        return 0.0, "no backtest"
    n = bt["n"]
    wr = bt["win_rate"]

    # Sample-size trust: n<3 barely counts, saturates ~20 signals.
    trust = _clip((n - 1) / 19.0, 0.0, 1.0)

    # Win-rate above coin-flip → up to full points; below 45% → negative.
    if wr >= 50:
        raw = 35 * ((wr - 50) / 40.0)      # 50%→0, 90%→35
        raw = min(raw, 35)
    else:
        raw = -20 * ((50 - wr) / 30.0)     # 50%→0, 20%→-20
        raw = max(raw, -20)

    pts = raw * trust
    conf_tag = "HIGH" if n >= 12 else "MED" if n >= 5 else "LOW" if n >= 2 else "NONE"
    return pts, f"{wr:.0f}% win, n={n} ({conf_tag})"


def blend_confidence(fit, regime, bt):
    """
    confidence = 15 (baseline) + fit(0-40) + regime(0-25) + backtest(-20..35)
    Clipped to 0-100. Baseline keeps a decent-but-unbacktested setup visible.
    """
    bt_pts, bt_label = backtest_component(bt)
    raw = 15 + fit + regime + bt_pts
    return _clip(round(raw), 0, 100), bt_pts, bt_label


# ═══════════════════════════════════════════════════════════════════════════
#  PER-STOCK ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def analyze_ticker(df, iv=None, iv_rnk=None, earnings_dte=None, skip_backtest=False):
    """Score all four strategies for one stock. Returns the per-stock record."""
    f = extract_features(df, iv=iv, iv_rnk=iv_rnk, earnings_dte=earnings_dte)
    if f is None:
        return None

    strategies = []
    for strat in STRATEGIES:
        fit, regime, why = FIT_SCORERS[strat](f)
        bt = None if skip_backtest else backtest_strategy(df, strat)
        conf, bt_pts, bt_label = blend_confidence(fit, regime, bt)
        strategies.append({
            "strategy": strat,
            "label": STRATEGY_LABEL[strat],
            "short": STRATEGY_SHORT[strat],
            "confidence": conf,
            "fit": round(fit, 1),
            "regime": round(regime, 1),
            "bt_pts": round(bt_pts, 1),
            "bt_label": bt_label,
            "bt_win": bt["win_rate"] if bt else None,
            "bt_n": bt["n"] if bt else 0,
            "reasons": why[:5],
        })

    strategies.sort(key=lambda s: -s["confidence"])
    best = strategies[0]
    return {
        "price": round(f["price"], 2),
        "rsi": round(f["rsi"], 1),
        "adx": round(f["adx"], 1),
        "bb_pos": round(f["bb_pos"], 2),
        "iv": round(f["iv"], 1) if f["iv"] is not None else None,
        "earnings_dte": f["earnings_dte"],
        "best_strategy": best["strategy"],
        "best_short": best["short"],
        "best_confidence": best["confidence"],
        "strategies": strategies,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  IV / EARNINGS FETCH  — thin wrappers over the existing helpers.
# ═══════════════════════════════════════════════════════════════════════════

def get_iv(ticker, cache_dir, skip_iv):
    if skip_iv:
        return None, None
    try:
        iv = lc.fetch_iv(ticker, cache_dir=cache_dir)
    except Exception:
        iv = None
    iv_rnk = None
    if iv is not None:
        try:
            iv_rnk = lc.iv_rank(ticker, iv, cache_dir=cache_dir)
        except Exception:
            iv_rnk = None
    return iv, iv_rnk


def get_earnings(ticker, cache_dir, skip_earnings):
    if skip_earnings:
        return None
    try:
        dte, _ = lc.fetch_earnings_dte(ticker, cache_dir=cache_dir)
        return dte
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  DRIVER
# ═══════════════════════════════════════════════════════════════════════════

def run(items, cache_dir=None, skip_iv=False, skip_earnings=False,
        skip_backtest=False, min_price=None, max_price=None, min_conf=0):
    source = "cache" if cache_dir else "yfinance"
    print(f"Analyzing {len(items)} tickers (source: {source}) — all 4 strategies each\n")

    rows = []
    for idx, item in enumerate(items):
        ticker = item["symbol"]
        sector = item.get("sector", "")
        notes = item.get("notes", "")
        print(f"  [{idx+1}/{len(items)}] {ticker}...", end=" ", flush=True)
        try:
            if cache_dir:
                df = load_price(cache_dir, ticker)
                if df is None:
                    print("SKIP (not in cache)")
                    continue
            elif HAS_YF:
                df = yf.download(ticker, period="3y", progress=False)
            else:
                print("SKIP (no yfinance, use --cache)")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if len(df) < 250:
                print(f"SKIP (only {len(df)} bars)")
                continue

            price = float(df["Close"].iloc[-1])
            if (min_price and price < min_price) or (max_price and price > max_price):
                print(f"SKIP (price ${price:.2f})")
                continue

            iv, iv_rnk = get_iv(ticker, cache_dir, skip_iv)
            earnings_dte = get_earnings(ticker, cache_dir, skip_earnings)

            rec = analyze_ticker(df, iv=iv, iv_rnk=iv_rnk,
                                 earnings_dte=earnings_dte, skip_backtest=skip_backtest)
            if rec is None:
                print("SKIP (indicator setup failed)")
                continue

            rec.update({"ticker": ticker, "sector": sector, "notes": notes})
            rows.append(rec)

            b = rec["strategies"][0]
            print(f"OK → {rec['best_short']} conf:{rec['best_confidence']} "
                  f"(fit {b['fit']:+.0f}/regime {b['regime']:+.0f}/bt {b['bt_pts']:+.0f})")
        except Exception as e:
            print(f"ERROR: {e}")

    if min_conf > 0:
        rows = [r for r in rows if r["best_confidence"] >= min_conf]

    rows.sort(key=lambda r: -r["best_confidence"])
    return rows


# ═══════════════════════════════════════════════════════════════════════════
#  HTML DASHBOARD  — matches the existing scanner theme.
# ═══════════════════════════════════════════════════════════════════════════

def generate_html(rows):
    data_json = json.dumps(rows)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    n = len(rows)

    return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Weekly Strategy Panel</title>
<style>
  :root {{
    --bg:#0a0a0f; --surface:#12121a; --surface2:#1a1a26; --border:#2a2a3a;
    --text:#e0e0e8; --text-dim:#7a7a8e;
    --cyan:#22d3ee; --green:#34d399; --red:#f87171; --amber:#fbbf24; --purple:#a78bfa;
  }}
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:var(--bg); color:var(--text); font-family:'JetBrains Mono',ui-monospace,monospace; font-size:13px; overflow-x:hidden; }}
  .header {{ position:sticky; top:0; z-index:20; background:var(--surface); border-bottom:1px solid var(--border); padding:12px 20px; display:flex; align-items:center; gap:20px; flex-wrap:wrap; }}
  .header h1 {{ font-family:'Space Grotesk',sans-serif; font-size:18px; font-weight:700; color:var(--cyan); letter-spacing:-0.5px; }}
  .header .meta {{ color:var(--text-dim); font-size:11px; }}
  .legend-chip {{ font-size:10px; color:var(--text-dim); }}
  .legend-chip b {{ color:var(--text); }}
  .filter-bar {{ position:sticky; top:49px; z-index:19; background:var(--surface); border-bottom:1px solid var(--border); padding:7px 20px; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
  .filter-bar input[type=text] {{ width:130px; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:4px 7px; border-radius:4px; font-family:inherit; font-size:11px; outline:none; }}
  .filter-btn {{ background:var(--surface2); border:1px solid var(--border); color:var(--text-dim); padding:4px 9px; border-radius:4px; cursor:pointer; font-family:inherit; font-size:10px; }}
  .filter-btn:hover {{ color:var(--text); border-color:var(--text-dim); }}
  .filter-btn.active {{ color:var(--bg); background:var(--cyan); border-color:var(--cyan); }}
  table {{ width:100%; border-collapse:collapse; }}
  thead th {{ position:sticky; top:86px; background:var(--surface); padding:7px 8px; text-align:left; font-size:9px; font-weight:600; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px; border-bottom:1px solid var(--border); cursor:pointer; user-select:none; white-space:nowrap; z-index:18; }}
  thead th:hover {{ color:var(--text); }}
  tbody tr.main {{ border-bottom:1px solid var(--border); cursor:pointer; }}
  tbody tr.main:hover {{ background:var(--surface); }}
  td {{ padding:8px; white-space:nowrap; }}
  td.ticker-cell {{ font-weight:700; color:var(--text); font-size:13px; }}
  .sector {{ color:var(--text-dim); font-size:10px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:600; }}
  .conf-bar {{ display:inline-block; height:8px; border-radius:4px; vertical-align:middle; }}
  .expand-row td {{ padding:0; background:var(--surface); border-bottom:1px solid var(--border); }}
  .expand-inner {{ padding:12px 20px 16px 40px; display:none; }}
  .expand-inner.open {{ display:block; }}
  .strat-card {{ background:var(--surface2); border:1px solid var(--border); border-radius:6px; padding:10px 12px; margin-bottom:8px; }}
  .strat-card.winner {{ border-color:var(--cyan); box-shadow:0 0 0 1px var(--cyan) inset; }}
  .strat-head {{ display:flex; align-items:center; gap:12px; margin-bottom:6px; }}
  .strat-name {{ font-weight:700; font-size:13px; }}
  .comp {{ font-size:10px; color:var(--text-dim); }}
  .comp b {{ color:var(--text); }}
  .reasons {{ font-size:10px; color:var(--text-dim); margin-top:4px; line-height:1.6; }}
  .reasons span {{ display:inline-block; background:var(--bg); border:1px solid var(--border); border-radius:3px; padding:1px 6px; margin:1px 3px 1px 0; }}
  .bt-strong {{ color:var(--green); }} .bt-weak {{ color:var(--red); }} .bt-none {{ color:var(--text-dim); }}
  .chev {{ color:var(--text-dim); font-size:10px; display:inline-block; width:12px; }}
  .ern-warn {{ color:var(--amber); }}
  .empty {{ padding:40px; text-align:center; color:var(--text-dim); }}
</style></head>
<body>
  <div class="header">
    <h1>◇ WEEKLY STRATEGY PANEL</h1>
    <span class="meta">{n} stocks · all 4 strategies scored + backtested · {generated}</span>
    <span class="legend-chip">confidence = <b>15</b> baseline + <b>fit</b> (0-40) + <b>regime</b> (0-25) + <b>backtest</b> (-20..35, weighted by sample size)</span>
  </div>
  <div class="filter-bar">
    <input type="text" id="search" placeholder="Filter ticker/sector...">
    <button class="filter-btn" data-f="ALL">All</button>
    <button class="filter-btn" data-f="CSP">Best: CSP</button>
    <button class="filter-btn" data-f="LEAPS">Best: LEAPS</button>
    <button class="filter-btn" data-f="CC">Best: Cov Call</button>
    <button class="filter-btn" data-f="CONDOR">Best: Condor</button>
    <button class="filter-btn" data-f="STRANGLE">Best: Strangle</button>
    <button class="filter-btn" data-f="HICONF">Conf ≥ 55</button>
    <button class="filter-btn" data-f="BACKED">Backtested (n≥5)</button>
    <button class="filter-btn" data-f="NOERN">No earnings ≤14d</button>
  </div>
  <table>
    <thead><tr>
      <th data-k="ticker">Ticker</th>
      <th data-k="best_short">Best Strategy</th>
      <th data-k="best_confidence" class="num">Confidence</th>
      <th data-k="_btwin" class="num">BT Win% (n)</th>
      <th data-k="price" class="num">Price</th>
      <th data-k="rsi" class="num">RSI</th>
      <th data-k="adx" class="num">ADX</th>
      <th data-k="iv" class="num">IV</th>
      <th data-k="earnings_dte" class="num">ERN</th>
    </tr></thead>
    <tbody id="tbody"></tbody>
  </table>
  <div class="empty" id="empty" style="display:none;">No stocks match.</div>

<script>
const DATA = {data_json};
let rows = DATA.slice();
let filter = "ALL";
let search = "";
let sortKey = "best_confidence", sortDir = -1;

const stratColor = {{CSP:'var(--green)', LEAPS:'var(--cyan)', CC:'var(--amber)', CONDOR:'var(--purple)', STRANGLE:'var(--red)'}};
const confColor = c => c>=65?'var(--green)':c>=50?'var(--cyan)':c>=35?'var(--amber)':'var(--text-dim)';

function bestBt(r) {{
  const b = r.strategies[0];
  return b.bt_win===null ? -1 : b.bt_win;
}}

function render() {{
  let view = rows.filter(r => {{
    if (search) {{
      const s = search.toLowerCase();
      if (!(r.ticker.toLowerCase().includes(s) || (r.sector||'').toLowerCase().includes(s))) return false;
    }}
    if (filter==="ALL") return true;
    if (filter==="HICONF") return r.best_confidence>=55;
    if (filter==="BACKED") return r.strategies[0].bt_n>=5;
    if (filter==="NOERN") return r.earnings_dte===null || r.earnings_dte>14;
    return r.best_strategy===filter;
  }});

  view.sort((a,b) => {{
    let av, bv;
    if (sortKey==="_btwin") {{ av=bestBt(a); bv=bestBt(b); }}
    else {{ av=a[sortKey]; bv=b[sortKey]; }}
    if (typeof av==="string") return sortDir*av.localeCompare(bv);
    return sortDir*((av??-999)-(bv??-999));
  }});

  const tb = document.getElementById('tbody');
  tb.innerHTML = "";
  document.getElementById('empty').style.display = view.length? 'none':'block';

  view.forEach((r,vi) => {{
    const b = r.strategies[0];
    const btTxt = b.bt_win===null ? '<span class="bt-none">—</span>'
      : `<span class="${{b.bt_win>=55?'bt-strong':b.bt_win<45?'bt-weak':''}}">${{b.bt_win.toFixed(0)}}% (${{b.bt_n}})</span>`;
    const ern = r.earnings_dte===null ? '—'
      : `<span class="${{r.earnings_dte<=14?'ern-warn':''}}">${{r.earnings_dte}}d</span>`;
    const barW = Math.max(4, r.best_confidence*0.9);

    const tr = document.createElement('tr');
    tr.className = 'main';
    tr.innerHTML = `
      <td class="ticker-cell"><span class="chev">▸</span>${{r.ticker}} <div class="sector">${{r.sector||''}}</div></td>
      <td><span class="badge" style="background:${{stratColor[r.best_strategy]}}22;color:${{stratColor[r.best_strategy]}}">${{b.short}}</span></td>
      <td class="num"><b style="color:${{confColor(r.best_confidence)}}">${{r.best_confidence}}</b>
          <span class="conf-bar" style="width:${{barW}}px;background:${{confColor(r.best_confidence)}}"></span></td>
      <td class="num">${{btTxt}}</td>
      <td class="num">$${{r.price.toFixed(2)}}</td>
      <td class="num" style="color:${{r.rsi<40?'var(--cyan)':r.rsi>65?'var(--red)':'var(--text)'}}">${{r.rsi.toFixed(0)}}</td>
      <td class="num" style="color:${{r.adx<20?'var(--purple)':'var(--text-dim)'}}">${{r.adx.toFixed(0)}}</td>
      <td class="num">${{r.iv===null?'—':r.iv.toFixed(0)+'%'}}</td>
      <td class="num">${{ern}}</td>`;

    const exp = document.createElement('tr');
    exp.className = 'expand-row';
    const inner = document.createElement('div');
    inner.className = 'expand-inner';
    inner.innerHTML = r.strategies.map((s,i)=>`
      <div class="strat-card ${{i===0?'winner':''}}">
        <div class="strat-head">
          <span class="strat-name" style="color:${{stratColor[s.strategy]}}">${{i===0?'★ ':''}}${{s.label}}</span>
          <span class="badge" style="background:${{confColor(s.confidence)}}22;color:${{confColor(s.confidence)}}">conf ${{s.confidence}}</span>
          <span class="comp">fit <b>${{s.fit>=0?'+':''}}${{s.fit}}</b> · regime <b>${{s.regime>=0?'+':''}}${{s.regime}}</b> · backtest <b>${{s.bt_pts>=0?'+':''}}${{s.bt_pts}}</b> (${{s.bt_label}})</span>
        </div>
        <div class="reasons">${{s.reasons.map(x=>`<span>${{x}}</span>`).join('')||'<span>no strong signals</span>'}}</div>
      </div>`).join('');
    exp.querySelector ? null : null;
    const td = document.createElement('td');
    td.colSpan = 9;
    td.appendChild(inner);
    exp.appendChild(td);

    tr.addEventListener('click', () => {{
      const open = inner.classList.toggle('open');
      tr.querySelector('.chev').textContent = open ? '▾' : '▸';
    }});

    tb.appendChild(tr);
    tb.appendChild(exp);
  }});
}}

document.getElementById('search').addEventListener('input', e => {{ search=e.target.value; render(); }});
document.querySelectorAll('.filter-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.filter-btn').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    filter = btn.dataset.f; render();
  }});
}});
document.querySelectorAll('thead th').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.k;
    if (sortKey===k) sortDir*=-1; else {{ sortKey=k; sortDir = (k==='ticker')?1:-1; }}
    render();
  }});
}});
render();
</script>
</body></html>"""


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Weekly Strategy Panel — score & backtest all 4 strategies per stock",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES:
  %(prog)s -w watchlist.yaml --cache
  %(prog)s -w watchlist.yaml --cache --skip-iv
  %(prog)s -w watchlist.yaml --min-conf 40 --cache
""")
    ap.add_argument("--watchlist", "-w", required=True, help="Watchlist file (.yaml/.csv/.txt)")
    ap.add_argument("--output", "-o", default="strategy_panel.html", help="Output HTML")
    ap.add_argument("--cache", action="store_true", help="Use latest data_pull.py cache")
    ap.add_argument("--skip-iv", action="store_true", help="Skip IV fetch (faster)")
    ap.add_argument("--skip-earnings", action="store_true", help="Skip earnings fetch")
    ap.add_argument("--skip-backtest", action="store_true", help="Skip backtests (fast, fit+regime only)")
    ap.add_argument("--min-price", type=float, default=None)
    ap.add_argument("--max-price", type=float, default=None)
    ap.add_argument("--min-conf", type=int, default=0, help="Hide stocks whose best confidence < this")
    args = ap.parse_args()

    cache_dir = None
    if args.cache:
        cache_dir = latest_cache_dir()
        if cache_dir is None:
            print("ERROR: --cache set but no cache found. Run data_pull.py first.")
            sys.exit(1)
        print(f"Using cache: {cache_dir}")

    if not args.cache and not HAS_YF:
        print("ERROR: yfinance not installed and --cache not set.")
        print("  pip install yfinance   (or run data_pull.py and use --cache)")
        sys.exit(1)

    items = load_watchlist(args.watchlist)
    print(f"Loaded {len(items)} tickers from {args.watchlist}\n")

    rows = run(items, cache_dir=cache_dir, skip_iv=args.skip_iv,
               skip_earnings=args.skip_earnings, skip_backtest=args.skip_backtest,
               min_price=args.min_price, max_price=args.max_price, min_conf=args.min_conf)

    html = generate_html(rows)
    with open(args.output, "w") as fh:
        fh.write(html)

    print(f"\n{'='*64}")
    print(f"  WEEKLY STRATEGY PANEL — {len(rows)} stocks")
    print(f"  Dashboard: {args.output}")
    print(f"{'='*64}")
    # Top-line summary in the terminal.
    print(f"\n  {'TICKER':<8}{'BEST':<9}{'CONF':<6}{'BACKTEST':<18}{'RSI':<5}{'ADX'}")
    print(f"  {'-'*54}")
    for r in rows[:20]:
        b = r["strategies"][0]
        bt = f"{b['bt_win']:.0f}% n={b['bt_n']}" if b["bt_win"] is not None else "—"
        print(f"  {r['ticker']:<8}{r['best_short']:<9}{r['best_confidence']:<6}{bt:<18}{r['rsi']:<5.0f}{r['adx']:.0f}")
    if not rows:
        print("  (no stocks — check watchlist / cache / --min-conf)")


if __name__ == "__main__":
    main()
