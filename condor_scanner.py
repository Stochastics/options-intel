#!/usr/bin/env python3
"""Iron condor scanner: builds and scores one condor for every watchlist ticker.

    python3 condor_scanner.py -w watchlist.yaml --cache

Each condor sells a put and a call about 3-4 weeks out, at a delta set by the
ticker's risk bucket, and buys a wing beyond each. Prices are cached quotes.
"""

import argparse
import sys
from datetime import date, datetime
from math import log, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

from butterfly_scanner import (compute_adx, compute_bollinger_width, compute_realized_vol, compute_rsi,
                               load_watchlist)
from cache_utils import latest_cache_dir, load_earnings, load_options, load_price
from scanner_v3_ui import (BUCKET_JS, TA_JS, TA_PILLS, V3_CSS, bucket_chips, bucket_key, bucket_label,
                           build_lwc_data, safe_json)

IDEAL_DTE, ALLOWED_DTE, TARGET_DTE = (18, 35), (14, 45), 25
RATE = 0.04
# Short strike delta: riskier names get sold further away.
SHORT_DELTA = {"blue_chip": 0.20, "medium_risk": 0.16, "high_risk": 0.13, "very_high_risk": 0.10}
WING = 0.025  # wing width as a share of the stock price
N = NormalDist().cdf


# ── BUILDING THE TRADE ─────────────────────────────────────────────────────

def bs_price(spot, strike, years, vol, call):
    d1 = (log(spot / strike) + (RATE + vol * vol / 2) * years) / (vol * sqrt(years))
    d2 = d1 - vol * sqrt(years)
    k = strike * np.exp(-RATE * years)
    return spot * N(d1) - k * N(d2) if call else k * N(-d2) - spot * N(-d1)


def implied_vol(price, spot, strike, years, call):
    """Volatility that explains a quote, or None when no sensible value does."""
    low, high = 0.03, 4.0
    if not bs_price(spot, strike, years, low, call) < price < bs_price(spot, strike, years, high, call):
        return None
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if bs_price(spot, strike, years, mid, call) < price else (low, mid)
    return (low + high) / 2


def delta(spot, strike, years, vol, call):
    d1 = (log(spot / strike) + (RATE + vol * vol / 2) * years) / (vol * sqrt(years))
    return N(d1) if call else N(-d1)


def chance_below(level, spot, years, vol):
    if level <= 0:
        return 0.0
    return N((log(level / spot) - (RATE - vol * vol / 2) * years) / (vol * sqrt(years)))


def rank_expiries(expirations, today, earnings=None):
    """Best first: ends before earnings, then 18-35 days out, then closest to 25 days."""
    options = [(e, (date.fromisoformat(e) - today).days) for e in expirations]
    return sorted(((e, d) for e, d in options if ALLOWED_DTE[0] <= d <= ALLOWED_DTE[1]),
                  key=lambda o: (bool(earnings and o[0] >= earnings), not IDEAL_DTE[0] <= o[1] <= IDEAL_DTE[1],
                                 abs(o[1] - TARGET_DTE)))


def out_of_the_money(frame, spot, years, call):
    """Quoted strikes beyond the stock price, with volatility and delta."""
    rows = []
    for _, r in frame.iterrows():
        strike, bid, ask = float(r["strike"]), float(r.get("bid") or 0), float(r.get("ask") or 0)
        beyond = strike > spot if call else strike < spot
        if not beyond or not ask > 0 or not ask >= bid >= 0:
            continue
        mid = (bid + ask) / 2
        vol = implied_vol(mid, spot, strike, years, call)
        rows.append({"strike": strike, "bid": bid, "ask": ask, "mid": mid, "vol": vol,
                     "delta": delta(spot, strike, years, vol, call) if vol else None})
    return rows


def pick_side(rows, spot, target, call):
    """(short, long) legs for one side, or None."""
    shorts = [r for r in rows if r["delta"] and r["bid"] > 0 and target / 2 <= r["delta"] <= target + 0.05]
    for short in sorted(shorts, key=lambda r: abs(r["delta"] - target)):
        wings = [r for r in rows if (r["strike"] > short["strike"] if call else r["strike"] < short["strike"])
                 and r["mid"] < short["mid"]]
        if wings:
            return short, min(wings, key=lambda r: abs(abs(r["strike"] - short["strike"]) - spot * WING))
    return None


def build_condor(options, bucket, earnings=None, today=None):
    """The condor from the best expiry that has usable quotes on both sides."""
    today = today or date.today()
    spot = float(options.get("spot") or 0)
    for expiry, dte in rank_expiries(options.get("expirations") or [], today, earnings) if spot > 0 else []:
        if trade := condor_at(options, bucket, expiry, dte, earnings, today):
            return trade
    return None


def condor_at(options, bucket, expiry, dte, earnings, today):
    spot = float(options["spot"])
    years, target = dte / 365, SHORT_DELTA.get(bucket, 0.16)
    chain = options["chains"][expiry]
    puts = pick_side(out_of_the_money(chain["puts"], spot, years, False), spot, target, False)
    calls = pick_side(out_of_the_money(chain["calls"], spot, years, True), spot, target, True)
    if not puts or not calls:
        return None
    (sp, lp), (sc, lc) = puts, calls
    credit = sp["mid"] + sc["mid"] - lp["mid"] - lc["mid"]
    # Selling at the bid and buying at the ask: the worst fill you should get.
    natural = sp["bid"] + sc["bid"] - lp["ask"] - lc["ask"]
    width = max(sp["strike"] - lp["strike"], lc["strike"] - sc["strike"])
    risk = width - credit
    if credit <= 0 or risk <= 0:
        return None
    low, high = sp["strike"] - credit, sc["strike"] + credit
    pop = 1 - chance_below(low, spot, years, sp["vol"]) - (1 - chance_below(high, spot, years, sc["vol"]))
    return {"expiry": expiry, "dte": dte, "spot": round(spot, 2),
            "long_put": lp["strike"], "short_put": sp["strike"],
            "short_call": sc["strike"], "long_call": lc["strike"],
            "put_delta": round(sp["delta"], 2), "call_delta": round(sc["delta"], 2),
            "credit": round(credit, 2), "natural": round(natural, 2),
            "fill_pct": round(max(natural, 0) / credit * 100),
            "max_loss": round(risk * 100), "max_profit": round(credit * 100),
            "ror": round(credit / risk * 100, 1), "wins_per_loss": round(risk / credit, 1),
            "low_be": round(low, 2), "high_be": round(high, 2), "pop": round(pop * 100),
            "iv": round((sp["vol"] + sc["vol"]) / 2 * 100, 1),
            "earnings_inside": bool(earnings and today.isoformat() <= earnings <= expiry)}


def held_rate(closes, trade):
    """Share of past periods this long that ended between the breakevens (as % moves)."""
    days = max(1, round(trade["dte"] * 252 / 365))
    moves = (closes.shift(-days) / closes - 1).dropna()
    if len(moves) < 60:
        return None
    low, high = trade["low_be"] / trade["spot"] - 1, trade["high_be"] / trade["spot"] - 1
    return round(float(((moves > low) & (moves < high)).mean() * 100))


# ── SCORING ────────────────────────────────────────────────────────────────

def ramp(value, worst, best):
    """0 at `worst`, 1 at `best`, straight line between."""
    return 0.0 if value is None else min(1.0, max(0.0, (value - worst) / (best - worst)))


def score_parts(row):
    trade = row["trade"]
    parts = {"Ended inside": 30 * ramp(row["held"], 50, 85),
             "Calm (low ADX)": 20 * ramp(row["adx"], 40, 15),
             "Rich premium": 20 * ramp(row["iv_rv"], 0.8, 1.4),
             "Good fills": 20 * ramp(trade["fill_pct"], 30, 85),
             "Balanced (RSI)": 10 * ramp(abs(row["rsi"] - 50), 25, 5)}
    if trade["earnings_inside"]:
        parts["Earnings inside"] = -30
    return {k: round(v) for k, v in parts.items()}


def score(row):
    if not row["trade"]:
        return 0
    total = max(0, min(100, sum(row["parts"].values())))
    # No credit at real quotes means there is no trade to do.
    return min(total, 25) if row["trade"]["natural"] <= 0 else total


# ── SCAN ───────────────────────────────────────────────────────────────────

def analyze(item, cache_dir):
    ticker, bucket = item["symbol"], bucket_key(item)
    df = load_price(cache_dir, ticker)
    if df is None or len(df) < 25:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df = df.dropna(subset=["Close"]).copy()
    close = df["Close"]
    earnings_dte, earnings = load_earnings(cache_dir, ticker)
    options = load_options(cache_dir, ticker)
    trade = build_condor(options, bucket, earnings) if options else None
    realized = float(compute_realized_vol(close, 20).iloc[-1])
    df["MA_20"], df["MA_50"] = close.rolling(20).mean(), close.rolling(50).mean()
    _, df["BB_ma"], df["BB_upper"], df["BB_lower"] = compute_bollinger_width(close)
    row = {"ticker": ticker, "risk_bucket": bucket, "bucket_label": bucket_label(bucket),
           "sector": item.get("sector", ""), "notes": item.get("notes", ""),
           "price": round(float(close.iloc[-1]), 2),
           "day_change_pct": round(float(close.iloc[-1] / close.iloc[-2] - 1) * 100, 2),
           "adx": round(float(compute_adx(df)[0].iloc[-1]), 1),
           "rsi": round(float(compute_rsi(close).iloc[-1]), 1), "rv": round(realized, 1),
           "iv_rv": round(trade["iv"] / realized, 2) if trade and realized > 0 else None,
           "held": held_rate(close.astype(float), trade) if trade else None,
           "trade": trade, "earnings_dte": earnings_dte, "earnings_date": earnings}
    row["parts"] = score_parts(row) if trade else {}
    row["score"] = score(row)
    chart = build_lwc_data(df, max_bars=260, line_cols={"ma20": "MA_20", "ma50": "MA_50", "bb_upper": "BB_upper",
                                                       "bb_mid": "BB_ma", "bb_lower": "BB_lower"})
    return row, chart


def scan(items, cache_dir):
    rows, charts = [], {}
    for item in items:
        try:
            found = analyze(item, cache_dir)
        except Exception as error:
            print(f"  {item['symbol']}: ERROR {error}")
            continue
        if not found:
            print(f"  {item['symbol']}: SKIP (no price data)")
            continue
        rows.append(found[0])
        charts[item["symbol"]] = found[1]
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows, charts


# ── PAGE ───────────────────────────────────────────────────────────────────

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Iron Condor Scanner</title>
<script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
@@CSS@@
  :root { --accent: var(--teal); --sel-bg: rgba(45, 212, 191, 0.09); }
  .brand span { color: var(--teal); }
  .table-wrap th, .table-wrap td { padding-left: 5px; padding-right: 5px; }
  .tk-sub { max-width: 95px; }
</style>
</head>
<body>
<div class="header">
  <div class="header-left">
    <div class="brand">IRON <span>CONDOR</span> SCANNER</div>
    <div class="strategy-tag">3&ndash;4 weeks out &middot; Whole watchlist</div>
  </div>
  <div class="header-meta mono">@@WHEN@@ &middot; @@COUNT@@ tickers</div>
</div>
<div class="layout">
  <div class="table-panel">
    <div class="filter-bar">
      <input class="search-input" type="text" id="searchInput" placeholder="Search...">
      <div class="sep"></div>
      @@CHIPS@@
      <div class="sep"></div>
      <button class="chip" id="fNoern" onclick="toggleFilter('noern')">No earnings inside</button>
      <button class="chip" id="fFill" onclick="toggleFilter('fill')">Good fills</button>
    </div>
    <div class="table-wrap"><table>
      <thead><tr>
        <th onclick="sortBy('ticker', this)">Ticker</th>
        <th class="num sorted" onclick="sortBy('score', this)">Score</th>
        <th onclick="sortBy('risk_bucket', this)">Bucket</th>
        <th class="num" onclick="sortBy('price', this)">Price / Day</th>
        <th class="num" onclick="sortBy('dte', this)">Sell Put / Call</th>
        <th class="num" onclick="sortBy('max_loss', this)">Make / Lose</th>
        <th class="num" onclick="sortBy('held', this)" title="How often past periods this long ended between the breakevens">Ended In</th>
        <th class="num" onclick="sortBy('earnings_dte', this)">ERN</th>
      </tr></thead>
      <tbody id="tableBody"></tbody>
    </table></div>
  </div>
  <div class="detail-panel">
    <div class="detail-top" id="detailTop">
      <div class="detail-title">
        <span class="detail-ticker" id="dTicker"></span><span class="badge" id="dBucket"></span>
        <span class="detail-price mono" id="dPrice"></span><span class="detail-chg mono" id="dChg"></span>
        <span class="detail-note" id="dNote" style="display:none;"></span>
      </div>
      <div class="nav-btns"><button class="nav-btn" onclick="stepTicker(-1)">&larr; Prev</button>
        <button class="nav-btn" onclick="stepTicker(1)">Next &rarr;</button></div>
    </div>
    <div class="ern-banner" id="ernBanner"></div>
    <div class="cards-strip" id="cardsStrip" style="display:grid;">
      <div class="card" id="tradeCard"></div><div class="card" id="riskCard"></div><div class="card" id="scoreCard"></div>
    </div>
    <div class="chart-toolbar" id="chartToolbar" style="display:flex;">
      <div class="tf-group">
        <button class="tf-btn" data-tf="65" onclick="setRange(65)">3M</button>
        <button class="tf-btn active" data-tf="130" onclick="setRange(130)">6M</button>
        <button class="tf-btn" data-tf="260" onclick="setRange(260)">1Y</button>
      </div>
      <div class="layer-group">
        <div class="layer-pill" data-l="strikes" onclick="toggleLayer('strikes')"><span class="swatch" style="background:#34d399;"></span>Condor Strikes</div>
@@PILLS@@        <div class="layer-pill" data-l="bb" onclick="toggleLayer('bb')"><span class="swatch" style="background:#2dd4bf;"></span>BB Bands</div>
        <div class="layer-pill" data-l="ma20" onclick="toggleLayer('ma20')"><span class="swatch" style="background:#60a5fa;"></span>20 MA</div>
        <div class="layer-pill" data-l="ma50" onclick="toggleLayer('ma50')"><span class="swatch" style="background:#f59e0b;"></span>50 MA</div>
      </div>
    </div>
    <div class="chart-wrap"><div class="ohlc-overlay mono" id="ohlcOverlay"></div><div id="tvChart"></div></div>
  </div>
</div>
<script>
const tableData = @@ROWS@@;
const chartData = @@CHARTS@@;
let sortCol = 'score', sortDir = -1, bucketFilter = 'all', activeFilters = new Set(), filteredData = [];
let selectedTicker = null, currentRangeBars = 130, tvChart = null, candleSeries, volSeries, lines = {}, priceLines = [];
let layers = { strikes: true, bb: false, ma20: true, ma50: true, ichimoku: true, fib: true, rsi: true };
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const scoreColor = s => s >= 65 ? 'var(--teal)' : s >= 45 ? 'var(--amber)' : 'var(--red-bright)';
const usd = v => '$' + Number(v).toLocaleString();
@@BUCKETJS@@
function toggleFilter(name) {
  activeFilters.has(name) ? activeFilters.delete(name) : activeFilters.add(name);
  $('fNoern').classList.toggle('active-teal', activeFilters.has('noern'));
  $('fFill').classList.toggle('active-teal', activeFilters.has('fill'));
  renderTable();
}
function sortBy(col, th) {
  if (sortCol === col) sortDir *= -1;
  else { sortCol = col; sortDir = ['ticker', 'risk_bucket', 'max_loss', 'dte'].includes(col) ? 1 : -1; }
  document.querySelectorAll('thead th').forEach(x => x.classList.toggle('sorted', x === th));
  renderTable();
}
const cell = (r, col) => col === 'risk_bucket' ? bucketRank(r) : r[col] ?? (r.trade ? r.trade[col] : null);
function renderTable() {
  const q = $('searchInput').value.trim().toUpperCase();
  filteredData = tableData.filter(r => (!q || r.ticker.includes(q) || (r.sector || '').toUpperCase().includes(q))
    && (bucketFilter === 'all' || r.risk_bucket === bucketFilter)
    && (!activeFilters.has('noern') || (r.trade && !r.trade.earnings_inside))
    && (!activeFilters.has('fill') || (r.trade && r.trade.fill_pct >= 70)));
  filteredData.sort((a, b) => {
    const av = cell(a, sortCol), bv = cell(b, sortCol);
    if (av == null || bv == null) return (av == null) - (bv == null);
    return (av > bv ? 1 : av < bv ? -1 : 0) * sortDir;
  });
  $('tableBody').innerHTML = filteredData.map(r => {
    const t = r.trade, sc = scoreColor(r.score), chg = r.day_change_pct;
    const chgCol = chg < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
    return `<tr class="${r.ticker === selectedTicker ? 'selected' : ''}" id="row-${r.ticker}" onclick="selectTicker('${r.ticker}')">
      <td><div class="tk-sym">${r.ticker}</div><div class="tk-sub">${esc(r.sector || r.bucket_label)}</div></td>
      <td class="num mono"><div class="score-cell"><span class="score-num" style="color:${sc}">${r.score}</span><div class="score-track"><div class="score-fill" style="width:${r.score}%;background:${sc}"></div></div></div></td>
      <td><span class="badge ${bucketClass(r)}">${bucketShort(r)}</span></td>
      <td class="num mono"><div>$${r.price.toFixed(2)}</div><span class="sub-val" style="color:${chgCol}">${chg > 0 ? '+' : ''}${chg.toFixed(2)}%</span></td>
      <td class="num mono"><div>${t ? t.short_put + ' / ' + t.short_call : '—'}</div><span class="sub-val">${t ? t.dte + 'd · ' + t.expiry.slice(5) : 'no condor'}</span></td>
      <td class="num mono"><div>${t ? '<span style="color:var(--green-bright)">' + usd(t.max_profit) + '</span> / <span style="color:var(--red-bright)">' + usd(t.max_loss) + '</span>' : '—'}</div><span class="sub-val">${t ? 'fills ' + t.fill_pct + '%' : ''}</span></td>
      <td class="num mono"><div>${r.held == null ? '—' : r.held + '%'}</div><span class="sub-val">${t ? 'odds ' + t.pop + '%' : ''}</span></td>
      <td class="num mono"><span style="color:${t && t.earnings_inside ? 'var(--red-bright)' : 'var(--text-dim)'}" title="${esc(r.earnings_date)}">${r.earnings_dte == null ? '—' : (t && t.earnings_inside ? '⚠ ' : '') + r.earnings_dte + 'd'}</span></td>
    </tr>`;
  }).join('');
}
function selectTicker(ticker) { selectedTicker = ticker; renderTable(); renderDetail(ticker); }
function stepTicker(d) {
  if (!filteredData.length) return;
  const cur = filteredData.findIndex(r => r.ticker === selectedTicker);
  const next = filteredData[cur < 0 ? 0 : (cur + d + filteredData.length) % filteredData.length].ticker;
  selectTicker(next); $('row-' + next)?.scrollIntoView({ block: 'nearest' });
}
@@TAJS@@
function initChart() {
  if (tvChart || typeof LightweightCharts === 'undefined') return;
  const el = $('tvChart'), L = LightweightCharts;
  tvChart = L.createChart(el, {
    layout: { background: { color: '#0b0e14' }, textColor: '#7f8ca3', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
    grid: { vertLines: { color: '#151b26' }, horzLines: { color: '#151b26' } },
    rightPriceScale: { borderColor: '#232b3d' }, timeScale: { borderColor: '#232b3d' } });
  volSeries = tvChart.addHistogramSeries({ priceFormat: { type: 'volume' }, priceScaleId: '' });
  volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
  candleSeries = tvChart.addCandlestickSeries({ upColor: '#26a69a', downColor: '#ef5350', borderUpColor: '#26a69a',
    borderDownColor: '#ef5350', wickUpColor: '#26a69a', wickDownColor: '#ef5350' });
  for (const [key, color] of [['bb_upper', '#2dd4bf88'], ['bb_mid', '#2dd4bf44'], ['bb_lower', '#2dd4bf88'], ['ma20', '#60a5fa'], ['ma50', '#f59e0b']])
    lines[key] = tvChart.addLineSeries({ color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
  tvChart.subscribeCrosshairMove(p => { const bar = p && p.time && p.seriesData.get(candleSeries); if (bar) showBar(p.time, bar); });
  new ResizeObserver(() => tvChart.applyOptions({ width: el.clientWidth, height: el.clientHeight })).observe(el);
}
function showBar(time, b) {
  $('ohlcOverlay').innerHTML = `<span>${time}</span>` + [['O', b.open], ['H', b.high], ['L', b.low], ['C', b.close]]
    .map(([k, v]) => `<span>${k} <strong>${v.toFixed(2)}</strong></span>`).join('');
}
function renderDetail(ticker) {
  const r = tableData.find(x => x.ticker === ticker), cd = chartData[ticker], t = r.trade;
  $('dTicker').textContent = r.ticker;
  $('dBucket').textContent = r.bucket_label + (r.sector ? ' · ' + r.sector : '');
  $('dBucket').className = 'badge ' + bucketClass(r);
  $('dPrice').textContent = '$' + r.price.toFixed(2);
  $('dChg').textContent = (r.day_change_pct > 0 ? '+' : '') + r.day_change_pct.toFixed(2) + '%';
  $('dChg').style.color = r.day_change_pct < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
  $('dNote').textContent = r.notes; $('dNote').style.display = r.notes ? 'inline-block' : 'none';
  const warn = !t ? '' : t.earnings_inside ? `⚠ Earnings on ${r.earnings_date} land inside this trade. One gap can be the full loss.`
    : t.natural <= 0 ? '⚠ The bid/ask spreads eat the whole credit. Not worth trading at these quotes.' : '';
  $('ernBanner').textContent = warn; $('ernBanner').style.display = warn ? 'block' : 'none';
  $('tradeCard').innerHTML = t ? `
    <div class="card-title"><span>Iron Condor</span><span class="mono">${t.expiry} (${t.dte}d)</span></div>
    <div class="kv-grid mono">
      <span>Buy put <strong>$${t.long_put}</strong></span><span>Sell put <strong style="color:var(--teal)">$${t.short_put}</strong> (${t.put_delta}Δ)</span>
      <span>Sell call <strong style="color:var(--teal)">$${t.short_call}</strong> (${t.call_delta}Δ)</span><span>Buy call <strong>$${t.long_call}</strong></span>
      <span>Credit (mid) <strong style="color:var(--green-bright)">$${t.credit.toFixed(2)}</strong></span><span>At bid/ask <strong>$${t.natural.toFixed(2)}</strong></span>
    </div>` : `<div class="card-title"><span>Iron Condor</span></div><div style="color:var(--text-dim);">No condor with usable quotes 14–45 days out.</div>`;
  $('riskCard').innerHTML = t ? `
    <div class="card-title"><span>Max Loss, 1 Contract</span></div>
    <div class="hero-main mono" style="color:var(--red-bright)">${usd(t.max_loss)}</div>
    <div class="kv-grid mono">
      <span>Max profit <strong style="color:var(--green-bright)">${usd(t.max_profit)}</strong></span>
      <span>1 max loss = <strong>${t.wins_per_loss} full wins</strong></span>
      <span>Breakevens <strong>$${t.low_be} / $${t.high_be}</strong></span>
      <span>Odds <strong>${t.pop}%</strong></span>
    </div>` : '';
  const max = { 'Ended inside': 30, 'Balanced (RSI)': 10 };
  $('scoreCard').innerHTML = `<div class="card-title"><span>Score</span><span class="mono" style="color:${scoreColor(r.score)};font-weight:700;">${r.score} / 100</span></div>
    <div class="breakdown-rows">` + Object.entries(r.parts).map(([k, v]) => `<div class="bk-row"><span class="bk-label">${esc(k)}</span><div class="bk-track"><div class="bk-fill" style="width:${v < 0 ? 100 : v / (max[k] || 20) * 100}%;background:${v < 0 ? '#f87171' : '#2dd4bf'}"></div></div><span class="bk-val mono">${v}</span></div>`).join('') + '</div>';
  initChart();
  if (!tvChart || !cd) return;
  candleSeries.setData(cd.candles); volSeries.setData(cd.volumes);
  taRender(tvChart, candleSeries, volSeries, cd, layers);
  for (const key in lines) lines[key].setData(layers[key.startsWith('bb') ? 'bb' : key] ? cd[key] || [] : []);
  priceLines.forEach(p => candleSeries.removePriceLine(p)); priceLines = [];
  if (layers.strikes && t) for (const [price, title, color, width] of [[t.long_call, 'BUY CALL', '#2dd4bf88', 1],
    [t.short_call, 'SELL CALL', '#2dd4bf', 2], [t.short_put, 'SELL PUT', '#2dd4bf', 2], [t.long_put, 'BUY PUT', '#2dd4bf88', 1]])
    priceLines.push(candleSeries.createPriceLine({ price, title, color, lineWidth: width, lineStyle: width === 1 ? 2 : 0, axisLabelVisible: true }));
  const last = cd.candles[cd.candles.length - 1]; if (last) showBar(last.time, last);
  showRange(cd.candles);
}
const showRange = c => tvChart.timeScale().setVisibleLogicalRange({ from: Math.max(0, c.length - currentRangeBars), to: c.length + 4 });
function setRange(bars) {
  currentRangeBars = bars;
  document.querySelectorAll('.tf-btn').forEach(b => b.classList.toggle('active', +b.dataset.tf === bars));
  if (tvChart && chartData[selectedTicker]) showRange(chartData[selectedTicker].candles);
}
function toggleLayer(name) {
  layers[name] = !layers[name]; syncPills(); if (selectedTicker) renderDetail(selectedTicker);
}
const syncPills = () => document.querySelectorAll('.layer-pill').forEach(p => p.classList.toggle('off', !layers[p.dataset.l]));
$('searchInput').addEventListener('input', renderTable);
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowDown' || e.key === 'j') { e.preventDefault(); stepTicker(1); }
  if (e.key === 'ArrowUp' || e.key === 'k') { e.preventDefault(); stepTicker(-1); }
});
syncPills(); renderTable();
if (filteredData.length) selectTicker(filteredData[0].ticker);
</script>
</body>
</html>"""


def render(rows, charts):
    html = PAGE
    for key, value in {"CSS": V3_CSS, "WHEN": datetime.now().strftime("%Y-%m-%d %H:%M"), "COUNT": str(len(rows)),
                       "CHIPS": bucket_chips(rows), "PILLS": TA_PILLS, "BUCKETJS": BUCKET_JS, "TAJS": TA_JS,
                       "CHARTS": safe_json(charts), "ROWS": safe_json(rows)}.items():
        html = html.replace(f"@@{key}@@", value)
    return html


def main():
    parser = argparse.ArgumentParser(description="Score an iron condor for every watchlist ticker")
    parser.add_argument("--watchlist", "-w", required=True)
    parser.add_argument("--output", "-o", default="condor_dashboard.html")
    parser.add_argument("--cache", action="store_true", help="accepted for consistency; cached data is always used")
    args = parser.parse_args()
    cache = latest_cache_dir()
    if not cache:
        sys.exit("No cached data. Run data_pull.py first.")
    rows, charts = scan(load_watchlist(args.watchlist), cache)
    if not rows:
        sys.exit("No results.")
    with open(args.output, "w") as f:
        f.write(render(rows, charts))
    print(f"Iron condors: {args.output} ({sum(bool(r['trade']) for r in rows)} of {len(rows)} tickers have a trade)")
    for r in rows[:10]:
        t = r["trade"]
        if t:
            print(f"  {r['score']:>3} {r['ticker']:<5} {t['long_put']:g}/{t['short_put']:g}/{t['short_call']:g}/{t['long_call']:g} "
                  f"{t['expiry']} make ${t['max_profit']} lose ${t['max_loss']}")


if __name__ == "__main__":
    main()
