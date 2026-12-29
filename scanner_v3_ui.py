"""Shared v3 TradingView Lightweight Charts UI for OPTIONS_INTEL scanners.

Matches the dark slate design system, bucket badges/filters, and interactive
Lightweight Charts 4.2.1 experience introduced in put_scanner.py v3.
"""

from datetime import datetime
import json
from pathlib import Path

import numpy as np


# key: (label, short label, badge class), from lowest to highest risk
BUCKETS = {
    "blue_chip": ("Blue Chip", "Blue Chip", "b-blue"),
    "medium_risk": ("Medium Risk", "Med Risk", "b-purple"),
    "high_risk": ("High Risk", "High Risk", "b-orange"),
    "very_high_risk": ("Very High Risk", "V High Risk", "b-red"),
}

BUCKET_JS = "const BUCKETS = " + json.dumps(BUCKETS) + """;
const bucketShort = r => (BUCKETS[r.risk_bucket] || [r.bucket_label, r.bucket_label])[1];
const bucketClass = r => (BUCKETS[r.risk_bucket] || [])[2] || 'b-purple';
const bucketRank = r => Object.keys(BUCKETS).indexOf(r.risk_bucket);
function setBucket(b) {
  bucketFilter = b;
  document.querySelectorAll('[data-bucket]').forEach(c => c.classList.toggle('active', c.dataset.bucket === b));
  renderTable();
}
"""


def bucket_key(item):
    return (item.get("risk_bucket") or "blue_chip").strip().lower()


def bucket_label(key):
    return BUCKETS[key][0] if key in BUCKETS else key.replace("_", " ").title()


def bucket_chips(rows):
    """Filter buttons with a count for each risk bucket."""
    chips = ["""<button class="chip active" data-bucket="all" onclick="setBucket('all')">All</button>"""]
    for key, (_, short, _) in BUCKETS.items():
        count = sum(1 for r in rows if r["risk_bucket"] == key)
        chips.append(f"""<button class="chip" data-bucket="{key}" onclick="setBucket('{key}')">{short} {count}</button>""")
    return "\n      ".join(chips)


TA_JS = (Path(__file__).resolve().parent / "chart_ta.js").read_text()

TA_PILLS = """        <div class="layer-pill" data-l="ichimoku" onclick="toggleLayer('ichimoku')"><span class="swatch" style="background:#22d3ee;"></span>Ichimoku</div>
        <div class="layer-pill" data-l="fib" onclick="toggleLayer('fib')"><span class="swatch" style="background:#fbbf24;"></span>Fibs</div>
        <div class="layer-pill" data-l="rsi" onclick="toggleLayer('rsi')"><span class="swatch" style="background:#c084fc;"></span>RSI</div>
"""

# The chart sits directly under the ticker header and the panel scrolls, so
# the setup cards can never push it out of reach in a small window.
TA_CSS = """
  .b-orange { background: rgba(251, 146, 60, 0.14); color: #fb923c; }
  .detail-panel { overflow-y: auto; }
  .detail-panel > * { flex-shrink: 0; }
  .chart-toolbar { order: 1; flex-wrap: wrap; gap: 6px; }
  .layer-group { flex-wrap: wrap; }
  .chart-wrap { order: 2; flex: 1 0 420px; min-height: 420px; }
  .cards-strip { order: 3; }
  @media (max-width: 1000px) {
    .layout { grid-template-columns: minmax(0, 1fr); grid-template-rows: 38% 62%; }
  }
"""


def compute_overlays(df, max_bars=260):
    """Ichimoku, RSI and 60-bar Fibonacci levels for the charts."""
    df = df[~df.index.duplicated(keep="last")].sort_index()
    high, low, close = df["High"], df["Low"], df["Close"]
    mid = lambda n: (high.rolling(n).max() + low.rolling(n).min()) / 2
    tenkan, kijun = mid(9), mid(26)
    if "RSI_14" in df:
        rsi = df["RSI_14"]
    else:
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.ewm(com=13, min_periods=14).mean()
        avg_loss = loss.ewm(com=13, min_periods=14).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
    lines = {"tenkan": tenkan, "kijun": kijun, "senkou_a": ((tenkan + kijun) / 2).shift(26),
             "senkou_b": mid(52).shift(26), "rsi": rsi}
    out = {
        name: [{"time": ts.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
               for ts, v in series.tail(max_bars).items() if np.isfinite(v)]
        for name, series in lines.items()
    }
    top, bottom = float(high.tail(60).max()), float(low.tail(60).min())
    out["fibs"] = [{"label": str(r), "price": round(top - r * (top - bottom), 2)}
                   for r in (0, 0.236, 0.382, 0.5, 0.618, 0.786, 1)
                   ] if np.isfinite(top) and np.isfinite(bottom) else []
    return out


def safe_json(obj):
    return json.dumps(obj).replace("</", "<\\/")


def build_lwc_data(df, max_bars=260, line_cols=None, markers=None):
    """Convert OHLCV DataFrame + optional indicator columns into Lightweight Charts JSON."""
    cdf = df.tail(max_bars).copy()
    # Lightweight Charts requires strictly ascending unique dates
    cdf = cdf[~cdf.index.duplicated(keep="last")].sort_index()

    candles = []
    volumes = []
    lines = {name: [] for name in (line_cols or {})}

    for ts, bar in cdf.iterrows():
        t_str = ts.strftime("%Y-%m-%d")
        o = float(bar["Open"])
        h = float(bar["High"])
        l = float(bar["Low"])
        c = float(bar["Close"])
        if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
            continue
        candles.append({
            "time": t_str,
            "open": round(o, 2),
            "high": round(h, 2),
            "low": round(l, 2),
            "close": round(c, 2),
        })
        vol_raw = bar.get("Volume", 0)
        vol_val = int(vol_raw) if np.isfinite(vol_raw) else 0
        volumes.append({
            "time": t_str,
            "value": vol_val,
            "color": "rgba(38, 166, 154, 0.28)" if c >= o else "rgba(239, 83, 80, 0.28)",
        })
        for key, col in (line_cols or {}).items():
            if col in cdf.columns:
                val = bar[col]
                if np.isfinite(val):
                    lines[key].append({"time": t_str, "value": round(float(val), 2)})

    out = {"candles": candles, "volumes": volumes}
    out.update(lines)
    out.update(compute_overlays(df, max_bars))
    if markers is not None:
        candle_dates = {c["time"] for c in candles}
        seen = set()
        clean_markers = []
        for m in sorted(markers, key=lambda x: x["time"]):
            if m["time"] in candle_dates and m["time"] not in seen:
                seen.add(m["time"])
                clean_markers.append(m)
        out["markers"] = clean_markers
    return out


V3_CSS = """
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
  :root {
    --bg: #0b0e14;
    --surface: #111621;
    --surface2: #171d2b;
    --border: #232b3d;
    --text: #e6ecf5;
    --text-dim: #7f8ca3;
    --green: #26a69a;
    --green-bright: #34d399;
    --green-bg: rgba(52, 211, 153, 0.12);
    --teal: #2dd4bf;
    --teal-bg: rgba(45, 212, 191, 0.13);
    --red: #ef5350;
    --red-bright: #f87171;
    --red-bg: rgba(248, 113, 113, 0.12);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.13);
    --orange: #fb923c;
    --orange-bg: rgba(251, 146, 60, 0.14);
    --blue: #60a5fa;
    --blue-bg: rgba(96, 165, 250, 0.13);
    --purple: #a78bfa;
    --purple-bg: rgba(167, 139, 250, 0.13);
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 13px;
    overflow: hidden;
  }
  .mono { font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }

  .header {
    height: 54px;
    padding: 0 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }
  .header-left { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
  .brand { font-size: 16px; font-weight: 700; letter-spacing: -0.3px; color: var(--text); }
  .strategy-tag {
    font-size: 11px; color: var(--text-dim); background: var(--surface2);
    border: 1px solid var(--border); padding: 3px 9px; border-radius: 99px;
  }
  .summary-pills { display: flex; gap: 8px; align-items: center; }
  .sum-pill {
    font-size: 11px; padding: 3px 10px; border-radius: 6px;
    background: var(--surface2); border: 1px solid var(--border); color: var(--text-dim);
  }
  .sum-pill strong { color: var(--text); font-weight: 600; }
  .sum-pill.hot-teal { background: var(--teal-bg); border-color: rgba(45,212,191,0.35); color: var(--teal); }
  .sum-pill.hot-teal strong { color: var(--teal); }
  .sum-pill.hot-green { background: var(--green-bg); border-color: rgba(52,211,153,0.35); color: var(--green-bright); }
  .sum-pill.hot-green strong { color: var(--green-bright); }
  .sum-pill.hot-orange { background: var(--orange-bg); border-color: rgba(251,146,60,0.35); color: var(--orange); }
  .sum-pill.hot-orange strong { color: var(--orange); }
  .header-meta { font-size: 11px; color: var(--text-dim); white-space: nowrap; }

  .layout {
    display: grid;
    grid-template-columns: 700px 1fr;
    height: calc(100vh - 54px);
  }

  .table-panel {
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background: var(--bg);
  }
  .filter-bar {
    padding: 10px 12px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }
  .search-input {
    width: 112px;
    background: var(--bg);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 5px 9px;
    border-radius: 6px;
    font-size: 12px;
    outline: none;
  }
  .search-input:focus { border-color: var(--blue); }
  .sep { width: 1px; height: 20px; background: var(--border); margin: 0 2px; }
  .chip {
    background: var(--surface2);
    border: 1px solid var(--border);
    color: var(--text-dim);
    padding: 4px 9px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.12s;
  }
  .chip:hover { color: var(--text); border-color: #3a4661; }
  .chip.active { background: var(--blue-bg); border-color: var(--blue); color: var(--blue); }
  .chip.active-teal { background: var(--teal-bg); border-color: var(--teal); color: var(--teal); }
  .chip.active-green { background: var(--green-bg); border-color: var(--green-bright); color: var(--green-bright); }
  .chip.active-orange { background: var(--orange-bg); border-color: var(--orange); color: var(--orange); }

  .table-wrap { flex: 1; overflow-y: auto; }
  .table-wrap::-webkit-scrollbar { width: 6px; }
  .table-wrap::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

  table { width: 100%; border-collapse: collapse; }
  thead th {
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
  }
  thead th.num { text-align: right; }
  thead th:hover { color: var(--text); }
  thead th.sorted { color: var(--accent, var(--green-bright)); }

  tbody tr {
    border-bottom: 1px solid rgba(35, 43, 61, 0.65);
    cursor: pointer;
    transition: background 0.1s;
  }
  tbody tr:hover { background: var(--surface2); }
  tbody tr.selected { background: var(--sel-bg, rgba(52, 211, 153, 0.09)); }
  td { padding: 8px 8px; white-space: nowrap; font-size: 12px; vertical-align: middle; }
  td.num { text-align: right; }

  .tk-sym { font-weight: 700; font-size: 13px; color: var(--text); }
  .tk-sub { font-size: 10px; color: var(--text-dim); max-width: 115px; overflow: hidden; text-overflow: ellipsis; }

  .score-cell { display: inline-flex; align-items: center; gap: 6px; }
  .score-num { font-weight: 700; width: 24px; text-align: right; }
  .score-track { width: 34px; height: 5px; background: var(--surface2); border-radius: 3px; overflow: hidden; }
  .score-fill { height: 100%; border-radius: 3px; }

  .badge {
    display: inline-block;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.3px;
  }
  .b-green  { background: var(--green-bg); color: var(--green-bright); }
  .b-teal   { background: var(--teal-bg); color: var(--teal); }
  .b-amber  { background: var(--amber-bg); color: var(--amber); }
  .b-orange { background: var(--orange-bg); color: var(--orange); }
  .b-red    { background: var(--red-bg); color: var(--red-bright); }
  .b-blue   { background: var(--blue-bg); color: var(--blue); }
  .b-purple { background: var(--purple-bg); color: var(--purple); }
  .b-dim    { background: var(--surface2); color: var(--text-dim); }
  .sub-val  { display: block; font-size: 10px; color: var(--text-dim); margin-top: 1px; }

  .detail-panel {
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background: var(--bg);
  }
  .detail-top {
    padding: 14px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .detail-title { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .detail-ticker { font-size: 22px; font-weight: 700; letter-spacing: -0.5px; }
  .detail-price { font-size: 18px; font-weight: 600; color: var(--text); }
  .detail-chg { font-size: 13px; font-weight: 600; }
  .detail-note {
    font-size: 11px; color: var(--amber); background: var(--amber-bg);
    padding: 2px 8px; border-radius: 4px;
  }
  .nav-btns { display: flex; gap: 6px; }
  .nav-btn {
    background: var(--surface2); border: 1px solid var(--border); color: var(--text);
    padding: 5px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 500;
  }
  .nav-btn:hover { border-color: var(--blue); color: var(--blue); }

  .ern-banner {
    padding: 7px 20px;
    background: var(--red-bg);
    border-bottom: 1px solid rgba(248, 113, 113, 0.35);
    color: var(--red-bright);
    font-size: 12px;
    font-weight: 500;
    display: none;
  }
  .ern-banner.good {
    background: var(--green-bg);
    border-bottom-color: rgba(52, 211, 153, 0.35);
    color: var(--green-bright);
  }

  .cards-strip {
    display: grid;
    grid-template-columns: 1.35fr 1.25fr 1fr;
    gap: 12px;
    padding: 12px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }
  .card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .card-title {
    font-size: 10px; text-transform: uppercase; letter-spacing: 0.6px;
    color: var(--text-dim); margin-bottom: 7px; display: flex; justify-content: space-between; gap: 8px;
  }
  .hero-main { font-size: 15px; font-weight: 700; color: var(--text); margin-bottom: 4px; }
  .kv-grid { display: flex; gap: 12px; flex-wrap: wrap; font-size: 11px; color: var(--text-dim); }
  .kv-grid strong { color: var(--text); font-weight: 600; }

  .breakdown-rows { display: flex; flex-direction: column; gap: 4px; }
  .bk-row { display: grid; grid-template-columns: 82px 1fr 48px; align-items: center; gap: 8px; font-size: 11px; }
  .bk-label { color: var(--text-dim); }
  .bk-track { height: 5px; background: var(--surface2); border-radius: 3px; overflow: hidden; }
  .bk-fill { height: 100%; border-radius: 3px; }
  .bk-val { text-align: right; color: var(--text); font-weight: 600; }

  .bt-mini { width: 100%; border-collapse: collapse; font-size: 11px; }
  .bt-mini th { text-align: left; font-size: 9px; color: var(--text-dim); font-weight: 600; padding-bottom: 4px; text-transform: uppercase; }
  .bt-mini td { padding: 3px 4px 3px 0; border-top: 1px solid rgba(35,43,61,0.5); }
  .bt-mini th.r, .bt-mini td.r { text-align: right; }

  .chart-toolbar {
    padding: 8px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    border-bottom: 1px solid var(--border);
    background: var(--bg);
  }
  .tf-group, .layer-group { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .tf-btn {
    background: transparent; border: 1px solid transparent; color: var(--text-dim);
    padding: 3px 8px; border-radius: 5px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .tf-btn:hover { color: var(--text); }
  .tf-btn.active { background: var(--surface2); border-color: var(--border); color: var(--text); }

  .layer-pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 8px; border-radius: 5px; font-size: 11px;
    background: var(--surface); border: 1px solid var(--border); color: var(--text);
    cursor: pointer; user-select: none;
  }
  .layer-pill.off { opacity: 0.35; }
  .swatch { width: 8px; height: 3px; border-radius: 2px; }

  .chart-wrap { flex: 1; position: relative; min-height: 260px; }
  #tvChart { width: 100%; height: 100%; }
  .ohlc-overlay {
    position: absolute; top: 10px; left: 16px; z-index: 10;
    pointer-events: none; font-size: 11px; color: var(--text-dim);
    background: rgba(11, 14, 20, 0.76); padding: 4px 8px; border-radius: 5px;
    display: flex; gap: 10px;
  }
  .ohlc-overlay strong { color: var(--text); }
  .empty-state {
    display: flex; align-items: center; justify-content: center;
    height: 100%; color: var(--text-dim); font-size: 14px;
  }
  @media (max-width: 1180px) {
    .layout { grid-template-columns: 520px 1fr; }
    .cards-strip { grid-template-columns: 1fr 1fr; }
  }
"""
V3_CSS += TA_CSS


# ── BUTTERFLY v3 DASHBOARD ─────────────────────────────────────────────────

def render_butterfly_html(results, chart_data):
    table_rows = [{
        "ticker": r["ticker"],
        "risk_bucket": r.get("risk_bucket", "blue_chip"),
        "bucket_label": r.get("bucket_label", "Blue Chip"),
        "sector": r.get("sector", ""),
        "notes": r.get("notes", ""),
        "price": round(r["price"], 2),
        "day_change_pct": r.get("day_change_pct"),
        "score": r["score"],
        "adx": r["adx"],
        "adx_slope": r["adx_slope"],
        "adx_accel": r["adx_accel"],
        "bb_width": r["bb_width"],
        "bb_pctile": r["bb_width_pctile"],
        "range_10": r["range_10d_pct"],
        "range_20": r["range_20d_pct"],
        "range_30": r["range_30d_pct"],
        "rsi": round(r["RSI_14"], 1),
        "rv_20": r["realized_vol_20"],
        "atr_pct": r["atr_pct"],
        "iv": r["iv"],
        "iv_rv": r["iv_rv_ratio"],
        "trade": r.get("trade"),
        "trade_rr": r["trade"]["risk_reward"] if r.get("trade") else None,
        "earnings_dte": r.get("earnings_dte"),
        "earnings_date": r.get("earnings_date"),
    } for r in results]

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    n_total = len(table_rows)
    n_pin = sum(1 for r in table_rows if r["score"] >= 70 and (r["earnings_dte"] is None or r["earnings_dte"] > 14))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Butterfly Spread Scanner</title>
<script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
{V3_CSS}
  :root {{ --accent: var(--teal); --sel-bg: rgba(45, 212, 191, 0.09); }}
  .brand span {{ color: var(--teal); }}
</style>
</head>
<body>
<div class="header">
  <div class="header-left">
    <div class="brand">BUTTERFLY <span>PIN</span> SCANNER</div>
    <div class="strategy-tag">Range-Bound &middot; Low ADX &middot; Rich IV/RV &middot; 20–45 DTE</div>
    <div class="summary-pills">
      <div class="sum-pill hot-teal">Clean Pin Setups (&ge;70): <strong>{n_pin}</strong></div>
    </div>
  </div>
  <div class="header-meta mono">{generated_at} &middot; {n_total} tickers</div>
</div>

<div class="layout">
  <div class="table-panel">
    <div class="filter-bar">
      <input class="search-input" type="text" id="searchInput" placeholder="Search...">
      <div class="sep"></div>
      {bucket_chips(table_rows)}
      <div class="sep"></div>
      <button class="chip" id="fScore" onclick="toggleFilter('score')">Score &ge; 70</button>
      <button class="chip" id="fAdx" onclick="toggleFilter('adx')">ADX &lt; 20</button>
      <button class="chip" id="fIvrv" onclick="toggleFilter('ivrv')">IV/RV &ge; 1.1x</button>
      <button class="chip" id="fErn" onclick="toggleFilter('noern')">No Ern Risk</button>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th onclick="sortBy('ticker')">Ticker</th>
            <th class="num sorted" onclick="sortBy('score')">Score</th>
            <th onclick="sortBy('risk_bucket')">Bucket</th>
            <th class="num" onclick="sortBy('price')">Price / Day</th>
            <th class="num" onclick="sortBy('adx')">ADX / &prime;</th>
            <th class="num" onclick="sortBy('range_20')">20d Rng</th>
            <th class="num" onclick="sortBy('iv_rv')">IV / RV</th>
            <th class="num" onclick="sortBy('trade_rr')">Butterfly</th>
            <th class="num" onclick="sortBy('earnings_dte')">ERN</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>
  </div>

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
      <div class="card" id="tradeCard"></div>
      <div class="card" id="rangeCard"></div>
      <div class="card" id="volCard"></div>
    </div>

    <div class="chart-toolbar" id="chartToolbar" style="display:none;">
      <div class="tf-group">
        <button class="tf-btn" data-tf="65" onclick="setRange(65)">3M</button>
        <button class="tf-btn active" data-tf="130" onclick="setRange(130)">6M</button>
        <button class="tf-btn" data-tf="260" onclick="setRange(260)">1Y</button>
      </div>
      <div class="layer-group">
        <div class="layer-pill" data-l="bb" onclick="toggleLayer('bb')"><span class="swatch" style="background:#2dd4bf;"></span>BB Bands</div>
{TA_PILLS}        <div class="layer-pill" data-l="ma20" onclick="toggleLayer('ma20')"><span class="swatch" style="background:#60a5fa;"></span>20 MA</div>
        <div class="layer-pill" data-l="ma50" onclick="toggleLayer('ma50')"><span class="swatch" style="background:#f59e0b;"></span>50 MA</div>
        <div class="layer-pill" data-l="strikes" onclick="toggleLayer('strikes')"><span class="swatch" style="background:#34d399;"></span>Fly Strikes</div>
      </div>
    </div>

    <div class="chart-wrap">
      <div class="empty-state" id="emptyState">Select a ticker to inspect the butterfly setup</div>
      <div class="ohlc-overlay mono" id="ohlcOverlay" style="display:none;"></div>
      <div id="tvChart"></div>
    </div>
  </div>
</div>

<script>
const tableData = {safe_json(table_rows)};
const chartData = {safe_json(chart_data)};

let sortCol = 'score', sortDir = -1;
let bucketFilter = 'all';
let activeFilters = new Set();
let filteredData = [...tableData];
let selectedTicker = null;
let currentRangeBars = 130;
let layers = {{ bb: true, ma20: true, ma50: true, strikes: true, ichimoku: true, fib: true, rsi: true }};

let tvChart = null, candleSeries = null, volSeries = null;
let ma20Series = null, ma50Series = null, bbUpSeries = null, bbMidSeries = null, bbLoSeries = null;
let priceLines = [];

function esc(s) {{ return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
function scoreColor(s) {{ return s >= 75 ? 'var(--teal)' : s >= 55 ? 'var(--amber)' : 'var(--red-bright)'; }}

{BUCKET_JS}
function toggleFilter(name) {{
  activeFilters.has(name) ? activeFilters.delete(name) : activeFilters.add(name);
  document.getElementById('fScore').classList.toggle('active-teal', activeFilters.has('score'));
  document.getElementById('fAdx').classList.toggle('active-teal', activeFilters.has('adx'));
  document.getElementById('fIvrv').classList.toggle('active-teal', activeFilters.has('ivrv'));
  document.getElementById('fErn').classList.toggle('active-teal', activeFilters.has('noern'));
  renderTable();
}}

function sortBy(col) {{
  if (sortCol === col) sortDir *= -1;
  else {{ sortCol = col; sortDir = (col === 'ticker' || col === 'risk_bucket' || col === 'adx' || col === 'range_20') ? 1 : -1; }}
  document.querySelectorAll('thead th').forEach(th => th.classList.remove('sorted'));
  if (event && event.target) event.target.classList.add('sorted');
  renderTable();
}}

function getFiltered() {{
  const q = document.getElementById('searchInput').value.trim().toUpperCase();
  let data = [...tableData];
  if (q) data = data.filter(r => r.ticker.includes(q) || (r.sector || '').toUpperCase().includes(q));
  if (bucketFilter !== 'all') data = data.filter(r => r.risk_bucket === bucketFilter);
  if (activeFilters.has('score')) data = data.filter(r => r.score >= 70);
  if (activeFilters.has('adx')) data = data.filter(r => r.adx < 20);
  if (activeFilters.has('ivrv')) data = data.filter(r => r.iv_rv !== null && r.iv_rv >= 1.1);
  if (activeFilters.has('noern')) data = data.filter(r => r.earnings_dte === null || r.earnings_dte > 14);

  data.sort((a, b) => {{
    let av = a[sortCol], bv = b[sortCol];
    if (sortCol === 'risk_bucket') {{ av = bucketRank(a); bv = bucketRank(b); }}
    if (av === null || av === undefined) av = sortDir > 0 ? 999999 : -999999;
    if (bv === null || bv === undefined) bv = sortDir > 0 ? 999999 : -999999;
    return (av > bv ? 1 : av < bv ? -1 : 0) * sortDir;
  }});
  return data;
}}

function renderTable() {{
  filteredData = getFiltered();
  const tbody = document.getElementById('tableBody');
  tbody.innerHTML = filteredData.map(r => {{
    const sc = scoreColor(r.score);
    const bCls = bucketClass(r);
    const bTxt = bucketShort(r);
    const chgColor = r.day_change_pct === null ? 'var(--text-dim)' : r.day_change_pct < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
    const chgTxt = r.day_change_pct === null ? '—' : (r.day_change_pct > 0 ? '+' : '') + r.day_change_pct.toFixed(2) + '%';
    const adxCol = r.adx < 20 ? 'var(--teal)' : r.adx < 25 ? 'var(--amber)' : 'var(--red-bright)';
    const slopeCol = r.adx_slope < 0 ? 'var(--green-bright)' : 'var(--red-bright)';
    const rngCol = r.range_20 < 12 ? 'var(--teal)' : r.range_20 < 20 ? 'var(--amber)' : 'var(--text-dim)';
    const ivTxt = r.iv !== null ? r.iv.toFixed(0) + '%' : '—';
    const ivrvCol = r.iv_rv === null ? 'var(--text-dim)' : r.iv_rv >= 1.2 ? 'var(--green-bright)' : r.iv_rv >= 1.0 ? 'var(--teal)' : 'var(--amber)';
    const ivrvTxt = r.iv_rv !== null ? r.iv_rv.toFixed(2) + 'x' : '—';
    const trMain = r.trade ? '$' + r.trade.center_strike + ' ±' + r.trade.wing_width : '—';
    const trSub = r.trade ? '$' + r.trade.debit.toFixed(2) + ' · ' + r.trade.risk_reward + 'x · ' + r.trade.dte + 'd' : 'no chain';
    let ernHtml = '<span style="color:var(--text-dim)">—</span>';
    if (r.earnings_dte !== null && r.earnings_dte !== undefined) {{
      const eCol = r.earnings_dte <= 7 ? 'var(--red-bright)' : r.earnings_dte <= 14 ? 'var(--amber)' : 'var(--text-dim)';
      ernHtml = `<span style="color:${{eCol}}" title="Next earnings: ${{esc(r.earnings_date || '')}}">${{r.earnings_dte <= 14 ? '⚠ ' : ''}}${{r.earnings_dte}}d</span>`;
    }}
    return `
      <tr class="${{r.ticker === selectedTicker ? 'selected' : ''}}" id="row-${{r.ticker}}" onclick="selectTicker('${{r.ticker}}')">
        <td><div class="tk-sym">${{r.ticker}}</div><div class="tk-sub">${{esc(r.sector || r.bucket_label)}}</div></td>
        <td class="num mono"><div class="score-cell"><span class="score-num" style="color:${{sc}}">${{r.score}}</span><div class="score-track"><div class="score-fill" style="width:${{r.score}}%;background:${{sc}}"></div></div></div></td>
        <td><span class="badge ${{bCls}}">${{bTxt}}</span></td>
        <td class="num mono"><div>$${{r.price.toFixed(2)}}</div><span class="sub-val" style="color:${{chgColor}}">${{chgTxt}}</span></td>
        <td class="num mono"><div style="color:${{adxCol}};font-weight:600;">${{r.adx.toFixed(1)}}</div><span class="sub-val" style="color:${{slopeCol}}">${{r.adx_slope > 0 ? '+' : ''}}${{r.adx_slope.toFixed(1)}}</span></td>
        <td class="num mono"><div style="color:${{rngCol}}">${{r.range_20.toFixed(1)}}%</div><span class="sub-val">BB ${{r.bb_width.toFixed(1)}}</span></td>
        <td class="num mono"><div>${{ivTxt}}</div><span class="sub-val" style="color:${{ivrvCol}}">${{ivrvTxt}}</span></td>
        <td class="num mono"><div>${{trMain}}</div><span class="sub-val">${{trSub}}</span></td>
        <td class="num mono">${{ernHtml}}</td>
      </tr>`;
  }}).join('');
}}

function selectTicker(ticker) {{
  selectedTicker = ticker;
  renderTable();
  renderDetail(ticker);
}}

function stepTicker(delta) {{
  if (!filteredData.length) return;
  const cur = filteredData.findIndex(r => r.ticker === selectedTicker);
  const next = cur < 0 ? 0 : (cur + delta + filteredData.length) % filteredData.length;
  selectTicker(filteredData[next].ticker);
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
  volSeries = tvChart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: '' }});
  volSeries.priceScale().applyOptions({{ scaleMargins: {{ top: 0.82, bottom: 0 }} }});
  candleSeries = tvChart.addCandlestickSeries({{
    upColor: '#26a69a', downColor: '#ef5350',
    borderUpColor: '#26a69a', borderDownColor: '#ef5350',
    wickUpColor: '#26a69a', wickDownColor: '#ef5350',
  }});
  bbUpSeries = tvChart.addLineSeries({{ color: 'rgba(45, 212, 191, 0.55)', lineWidth: 1, priceLineVisible: false, lastValueVisible: false }});
  bbMidSeries = tvChart.addLineSeries({{ color: 'rgba(45, 212, 191, 0.28)', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, priceLineVisible: false, lastValueVisible: false }});
  bbLoSeries = tvChart.addLineSeries({{ color: 'rgba(45, 212, 191, 0.55)', lineWidth: 1, priceLineVisible: false, lastValueVisible: false }});
  ma20Series = tvChart.addLineSeries({{ color: '#60a5fa', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
  ma50Series = tvChart.addLineSeries({{ color: '#f59e0b', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});

  tvChart.subscribeCrosshairMove(param => {{
    const ov = document.getElementById('ohlcOverlay');
    if (!param || !param.time || !param.seriesData) return;
    const bar = param.seriesData.get(candleSeries);
    if (!bar) return;
    const cls = bar.close >= bar.open ? 'var(--green-bright)' : 'var(--red-bright)';
    ov.innerHTML = `<span>${{param.time}}</span><span>O <strong>${{bar.open.toFixed(2)}}</strong></span><span>H <strong>${{bar.high.toFixed(2)}}</strong></span><span>L <strong>${{bar.low.toFixed(2)}}</strong></span><span>C <strong style="color:${{cls}}">${{bar.close.toFixed(2)}}</strong></span>`;
  }});
  new ResizeObserver(() => {{ if (tvChart) tvChart.applyOptions({{ width: el.clientWidth, height: el.clientHeight }}); }}).observe(el);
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
  bEl.textContent = r.bucket_label + (r.sector ? ' · ' + r.sector : '');
  bEl.className = 'badge ' + bucketClass(r);
  document.getElementById('dPrice').textContent = '$' + r.price.toFixed(2);
  const chgEl = document.getElementById('dChg');
  if (r.day_change_pct !== null) {{
    chgEl.textContent = (r.day_change_pct > 0 ? '+' : '') + r.day_change_pct.toFixed(2) + '%';
    chgEl.style.color = r.day_change_pct < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
  }} else chgEl.textContent = '';
  const noteEl = document.getElementById('dNote');
  if (r.notes) {{ noteEl.textContent = r.notes; noteEl.style.display = 'inline-block'; }} else noteEl.style.display = 'none';

  const ernBanner = document.getElementById('ernBanner');
  if (r.earnings_dte !== null && r.earnings_dte <= 14) {{
    ernBanner.style.display = 'block';
    ernBanner.textContent = `⚠ Earnings in ${{r.earnings_dte}}d (${{r.earnings_date}}) — binary gap risk breaks the range-bound butterfly thesis.`;
  }} else ernBanner.style.display = 'none';

  const tr = r.trade;
  document.getElementById('tradeCard').innerHTML = tr ? `
    <div class="card-title"><span>Target Call Butterfly</span><span class="mono">${{tr.expiry}} (${{tr.dte}}d)</span></div>
    <div class="hero-main mono">$${{tr.lower_strike}} / <span style="color:var(--teal)">$${{tr.center_strike}}</span> / $${{tr.upper_strike}}</div>
    <div class="kv-grid mono">
      <span>Debit <strong style="color:var(--amber)">$${{tr.debit.toFixed(2)}}</strong></span>
      <span>Max Profit <strong style="color:var(--green-bright)">$${{tr.max_profit.toFixed(2)}}</strong></span>
      <span>R:R <strong style="color:var(--teal)">${{tr.risk_reward.toFixed(1)}}x</strong></span>
      <span>Wing <strong>$${{tr.wing_width}}</strong></span>
    </div>` : `
    <div class="card-title"><span>Target Call Butterfly</span></div>
    <div class="hero-main" style="color:var(--text-dim);">No butterfly chain in 20–45 DTE window</div>`;

  const barRow = (lbl, pct, val, col) => `<div class="bk-row"><span class="bk-label">${{lbl}}</span><div class="bk-track"><div class="bk-fill" style="width:${{Math.max(0,Math.min(100,pct))}}%;background:${{col}}"></div></div><span class="bk-val mono">${{val}}</span></div>`;
  document.getElementById('rangeCard').innerHTML = `
    <div class="card-title"><span>Range Compression</span><span class="mono" style="color:${{scoreColor(r.score)}};font-weight:700;">${{r.score}} / 100</span></div>
    <div class="breakdown-rows">
      ${{barRow('ADX Flat', Math.max(0, (40 - r.adx) / 30 * 100), r.adx.toFixed(1), '#2dd4bf')}}
      ${{barRow('20d Range', Math.max(0, (30 - r.range_20) / 26 * 100), r.range_20.toFixed(1) + '%', '#60a5fa')}}
      ${{barRow('BB Width', Math.max(0, 100 - r.bb_pctile), r.bb_width.toFixed(1), '#a78bfa')}}
      ${{barRow('ADX Slope', r.adx_slope < 0 ? 85 : 25, (r.adx_slope > 0 ? '+' : '') + r.adx_slope.toFixed(1), r.adx_slope < 0 ? '#34d399' : '#f87171')}}
    </div>`;

  const bCls = bucketClass(r);
  document.getElementById('volCard').innerHTML = `
    <div class="card-title"><span>Vol &amp; Pin Context</span><span class="badge ${{bCls}}">${{r.bucket_label}}</span></div>
    <div class="kv-grid mono" style="margin-bottom:6px;">
      <span>IV <strong>${{r.iv !== null ? r.iv.toFixed(0) + '%' : '—'}}</strong></span>
      <span>RV20 <strong>${{r.rv_20 !== null ? r.rv_20.toFixed(0) + '%' : '—'}}</strong></span>
      <span>IV/RV <strong style="color:${{r.iv_rv !== null && r.iv_rv >= 1.1 ? 'var(--green-bright)' : 'var(--amber)'}}">${{r.iv_rv !== null ? r.iv_rv.toFixed(2) + 'x' : '—'}}</strong></span>
    </div>
    <div class="kv-grid mono">
      <span>RSI <strong>${{r.rsi}}</strong></span>
      <span>ATR <strong>${{r.atr_pct}}%</strong></span>
      <span>10d/30d <strong>${{r.range_10}}% / ${{r.range_30}}%</strong></span>
      <span>ERN <strong>${{r.earnings_dte !== null ? r.earnings_dte + 'd' : '—'}}</strong></span>
    </div>`;

  initChart();
  if (!tvChart) return;
  candleSeries.setData(cd.candles);
  volSeries.setData(cd.volumes);
  taRender(tvChart, candleSeries, volSeries, cd, layers);
  bbUpSeries.setData(layers.bb ? (cd.bb_upper || []) : []);
  bbMidSeries.setData(layers.bb ? (cd.bb_mid || []) : []);
  bbLoSeries.setData(layers.bb ? (cd.bb_lower || []) : []);
  ma20Series.setData(layers.ma20 ? (cd.ma20 || []) : []);
  ma50Series.setData(layers.ma50 ? (cd.ma50 || []) : []);

  priceLines.forEach(pl => candleSeries.removePriceLine(pl));
  priceLines = [];
  if (layers.strikes && tr) {{
    priceLines.push(candleSeries.createPriceLine({{ price: tr.upper_strike, color: 'rgba(45,212,191,0.65)', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: `UPPER $${{tr.upper_strike}}` }}));
    priceLines.push(candleSeries.createPriceLine({{ price: tr.center_strike, color: '#2dd4bf', lineWidth: 2, lineStyle: LightweightCharts.LineStyle.Solid, axisLabelVisible: true, title: `PIN $${{tr.center_strike}} (${{tr.dte}}d)` }}));
    priceLines.push(candleSeries.createPriceLine({{ price: tr.lower_strike, color: 'rgba(45,212,191,0.65)', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: `LOWER $${{tr.lower_strike}}` }}));
  }}

  const last = cd.candles[cd.candles.length - 1];
  if (last) {{
    const cls = last.close >= last.open ? 'var(--green-bright)' : 'var(--red-bright)';
    document.getElementById('ohlcOverlay').innerHTML = `<span>${{last.time}}</span><span>O <strong>${{last.open.toFixed(2)}}</strong></span><span>H <strong>${{last.high.toFixed(2)}}</strong></span><span>L <strong>${{last.low.toFixed(2)}}</strong></span><span>C <strong style="color:${{cls}}">${{last.close.toFixed(2)}}</strong></span>`;
  }}
  applyVisibleRange(cd.candles);
}}

function applyVisibleRange(candles) {{
  if (!tvChart || !candles || !candles.length) return;
  tvChart.timeScale().setVisibleLogicalRange({{ from: Math.max(0, candles.length - currentRangeBars), to: candles.length + 4 }});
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
if (filteredData.length > 0) selectTicker(filteredData[0].ticker);
</script>
</body>
</html>"""


# ── LONG CALL / LEAPS v3 DASHBOARD ─────────────────────────────────────────

def render_long_call_html(results, chart_data, ndx_snapshot):
    table_rows = [{
        "ticker": r["ticker"],
        "risk_bucket": r.get("risk_bucket", "blue_chip"),
        "bucket_label": r.get("bucket_label", "Blue Chip"),
        "sector": r.get("sector", ""),
        "notes": r.get("notes", ""),
        "price": round(r["price"], 2),
        "day_change_pct": r.get("day_change_pct"),
        "score": r["score"],
        "signal": r["signal_fires"],
        "trend": r["trend_up"],
        "pullback": r["pullback_present"],
        "structure": r.get("structure_intact", True),
        "rsi": round(r["rsi"], 1),
        "roc21": round(r["roc_21"], 1),
        "roc63": round(r["roc_63"], 1),
        "ret1y": round(r["ret_1y"], 1) if r["ret_1y"] is not None else None,
        "mdd1y": round(r["mdd_1y"], 1),
        "dd20h": round(r["dd_from_20h"], 1),
        "dd52wh": round(r["dd_from_52wh"], 1),
        "dist50": round(r["dist_50ma_pct"], 1),
        "dist200": round(r["dist_200ma_pct"], 1),
        "cloud": r["cloud_status"],
        "macdUp": r["macd_turning_up"],
        "atrPct": round(r["atr_pct"], 2),
        "relStr": round(r["rel_strength"], 1),
        "iv": r["iv"],
        "ivRank": r["iv_rank"],
        "consStrike": r["conservative_strike"],
        "aggStrike": r["aggressive_strike"],
        "dte": r["suggested_dte"],
        "earnings_dte": r.get("earnings_dte"),
        "earnings_date": r.get("earnings_date"),
        "btN": r["bt_stats"]["n_signals"] if r["bt_stats"] else None,
        "btWin45": r["bt_stats"].get("win_rate_45d") if r["bt_stats"] else None,
        "btAvg45": r["bt_stats"].get("avg_ret_45d") if r["bt_stats"] else None,
        "btWin90": r["bt_stats"].get("win_rate_90d") if r["bt_stats"] else None,
        "btAvg90": r["bt_stats"].get("avg_ret_90d") if r["bt_stats"] else None,
        "btPf90": r["bt_stats"].get("pf_90d") if r["bt_stats"] else None,
        "btWin180": r["bt_stats"].get("win_rate_180d") if r["bt_stats"] else None,
        "btAvg180": r["bt_stats"].get("avg_ret_180d") if r["bt_stats"] else None,
    } for r in results]

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    n_total = len(table_rows)
    n_signals = sum(1 for r in table_rows if r["signal"])
    ndx_price = ndx_snapshot.get("price", 0)
    ndx_roc = ndx_snapshot.get("roc_10", 0)
    ndx_acc = ndx_snapshot.get("accel_10", 0)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Long Call / LEAPS Scanner</title>
<script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
{V3_CSS}
  :root {{ --accent: var(--blue); --sel-bg: rgba(96, 165, 250, 0.10); }}
  .brand span {{ color: var(--blue); }}
</style>
</head>
<body>
<div class="header">
  <div class="header-left">
    <div class="brand">LONG CALL <span>LEAPS</span> SCANNER</div>
    <div class="strategy-tag">200MA Uptrend &middot; Pullback Entry &middot; 3Y Walk-Forward Backtest</div>
    <div class="summary-pills">
      <div class="sum-pill hot-green">Active Signals: <strong>{n_signals}</strong></div>
      <div class="sum-pill mono">NDX <strong>{ndx_price:,.0f}</strong> &middot; {ndx_roc:+.1f}% ({ndx_acc:+.1f}pp)</div>
    </div>
  </div>
  <div class="header-meta mono">{generated_at} &middot; {n_total} tickers</div>
</div>

<div class="layout">
  <div class="table-panel">
    <div class="filter-bar">
      <input class="search-input" type="text" id="searchInput" placeholder="Search...">
      <div class="sep"></div>
      {bucket_chips(table_rows)}
      <div class="sep"></div>
      <button class="chip" id="fSig" onclick="toggleFilter('sig')">Signals Only</button>
      <button class="chip" id="fBt" onclick="toggleFilter('bt')">BT Edge (&ge;60%)</button>
      <button class="chip" id="fIv" onclick="toggleFilter('lowiv')">Low IV (&lt;40%)</button>
      <button class="chip" id="fErn" onclick="toggleFilter('noern')">No Ern (&gt;30d)</button>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th onclick="sortBy('ticker')">Ticker</th>
            <th class="num sorted" onclick="sortBy('score')">Score</th>
            <th onclick="sortBy('risk_bucket')">Bucket</th>
            <th onclick="sortBy('signal')">Status</th>
            <th class="num" onclick="sortBy('price')">Price / Day</th>
            <th class="num" onclick="sortBy('dd20h')">DD20h / RSI</th>
            <th class="num" onclick="sortBy('iv')">IV / 1Y</th>
            <th class="num" onclick="sortBy('btWin90')">90d BT</th>
            <th class="num" onclick="sortBy('earnings_dte')">ERN</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>
  </div>

  <div class="detail-panel">
    <div class="detail-top" id="detailTop" style="display:none;">
      <div class="detail-title">
        <span class="detail-ticker" id="dTicker"></span>
        <span class="badge" id="dSig"></span>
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
      <div class="card" id="setupCard"></div>
      <div class="card" id="btCard"></div>
      <div class="card" id="trendCard"></div>
    </div>

    <div class="chart-toolbar" id="chartToolbar" style="display:none;">
      <div class="tf-group">
        <button class="tf-btn" data-tf="65" onclick="setRange(65)">3M</button>
        <button class="tf-btn" data-tf="130" onclick="setRange(130)">6M</button>
        <button class="tf-btn active" data-tf="260" onclick="setRange(260)">1Y</button>
      </div>
      <div class="layer-group">
{TA_PILLS}        <div class="layer-pill" data-l="ma20" onclick="toggleLayer('ma20')"><span class="swatch" style="background:#60a5fa;"></span>20 MA</div>
        <div class="layer-pill" data-l="ma50" onclick="toggleLayer('ma50')"><span class="swatch" style="background:#f59e0b;"></span>50 MA</div>
        <div class="layer-pill" data-l="ma200" onclick="toggleLayer('ma200')"><span class="swatch" style="background:#a78bfa;"></span>200 MA</div>
        <div class="layer-pill" data-l="strikes" onclick="toggleLayer('strikes')"><span class="swatch" style="background:#34d399;"></span>LEAPS Strikes</div>
        <div class="layer-pill" data-l="markers" onclick="toggleLayer('markers')"><span class="swatch" style="background:#2dd4bf;"></span>BT Signals</div>
      </div>
    </div>

    <div class="chart-wrap">
      <div class="empty-state" id="emptyState">Select a ticker to inspect the LEAPS setup &amp; backtest</div>
      <div class="ohlc-overlay mono" id="ohlcOverlay" style="display:none;"></div>
      <div id="tvChart"></div>
    </div>
  </div>
</div>

<script>
const tableData = {safe_json(table_rows)};
const chartData = {safe_json(chart_data)};

let sortCol = 'score', sortDir = -1;
let bucketFilter = 'all';
let activeFilters = new Set();
let filteredData = [...tableData];
let selectedTicker = null;
let currentRangeBars = 260;
let layers = {{ ma20: true, ma50: true, ma200: true, strikes: true, markers: true, ichimoku: true, fib: true, rsi: true }};

let tvChart = null, candleSeries = null, volSeries = null;
let ma20Series = null, ma50Series = null, ma200Series = null;
let priceLines = [];

function esc(s) {{ return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
function scoreColor(s) {{ return s >= 75 ? 'var(--green-bright)' : s >= 55 ? 'var(--amber)' : 'var(--red-bright)'; }}

{BUCKET_JS}
function toggleFilter(name) {{
  activeFilters.has(name) ? activeFilters.delete(name) : activeFilters.add(name);
  document.getElementById('fSig').classList.toggle('active-green', activeFilters.has('sig'));
  document.getElementById('fBt').classList.toggle('active-green', activeFilters.has('bt'));
  document.getElementById('fIv').classList.toggle('active-green', activeFilters.has('lowiv'));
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
  if (activeFilters.has('sig')) data = data.filter(r => r.signal);
  if (activeFilters.has('bt')) data = data.filter(r => r.btWin90 !== null && r.btWin90 >= 60 && (r.btN || 0) >= 2);
  if (activeFilters.has('lowiv')) data = data.filter(r => r.iv !== null && r.iv < 40);
  if (activeFilters.has('noern')) data = data.filter(r => r.earnings_dte === null || r.earnings_dte > 30);

  data.sort((a, b) => {{
    if (sortCol === 'score') {{
      if (a.signal !== b.signal) return (b.signal ? 1 : 0) - (a.signal ? 1 : 0);
    }}
    let av = a[sortCol], bv = b[sortCol];
    if (sortCol === 'risk_bucket') {{ av = bucketRank(a); bv = bucketRank(b); }}
    if (typeof av === 'boolean') av = av ? 1 : 0;
    if (typeof bv === 'boolean') bv = bv ? 1 : 0;
    if (av === null || av === undefined) av = sortDir > 0 ? 999999 : -999999;
    if (bv === null || bv === undefined) bv = sortDir > 0 ? 999999 : -999999;
    return (av > bv ? 1 : av < bv ? -1 : 0) * sortDir;
  }});
  return data;
}}

function renderTable() {{
  filteredData = getFiltered();
  const tbody = document.getElementById('tableBody');
  tbody.innerHTML = filteredData.map(r => {{
    const sc = scoreColor(r.score);
    const bCls = bucketClass(r);
    const bTxt = bucketShort(r);
    const stCls = r.signal ? 'b-green' : r.trend ? 'b-blue' : r.pullback ? 'b-amber' : 'b-dim';
    const stTxt = r.signal ? 'SIGNAL' : r.trend ? 'TREND' : r.pullback ? 'PULLBACK' : 'WAIT';
    const chgColor = r.day_change_pct === null ? 'var(--text-dim)' : r.day_change_pct < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
    const chgTxt = r.day_change_pct === null ? '—' : (r.day_change_pct > 0 ? '+' : '') + r.day_change_pct.toFixed(2) + '%';
    const ivTxt = r.iv !== null ? r.iv.toFixed(0) + '%' : '—';
    const r1yCol = r.ret1y === null ? 'var(--text-dim)' : r.ret1y >= 0 ? 'var(--green-bright)' : 'var(--red-bright)';
    const r1yTxt = r.ret1y === null ? '—' : (r.ret1y >= 0 ? '+' : '') + r.ret1y.toFixed(0) + '%';
    const btMain = r.btWin90 !== null ? r.btWin90.toFixed(0) + '% (' + r.btN + ')' : '—';
    const btCol = r.btWin90 === null ? 'var(--text-dim)' : r.btWin90 >= 60 ? 'var(--green-bright)' : r.btWin90 >= 45 ? 'var(--amber)' : 'var(--red-bright)';
    const btSub = r.btAvg90 !== null ? (r.btAvg90 >= 0 ? '+' : '') + r.btAvg90.toFixed(1) + '% avg' : '';
    let ernHtml = '<span style="color:var(--text-dim)">—</span>';
    if (r.earnings_dte !== null && r.earnings_dte !== undefined) {{
      const eCol = r.earnings_dte <= 14 ? 'var(--red-bright)' : r.earnings_dte <= 30 ? 'var(--amber)' : 'var(--text-dim)';
      ernHtml = `<span style="color:${{eCol}}" title="Next earnings: ${{esc(r.earnings_date || '')}}">${{r.earnings_dte <= 30 ? '⚠ ' : ''}}${{r.earnings_dte}}d</span>`;
    }}
    return `
      <tr class="${{r.ticker === selectedTicker ? 'selected' : ''}}" id="row-${{r.ticker}}" onclick="selectTicker('${{r.ticker}}')">
        <td><div class="tk-sym">${{r.ticker}}</div><div class="tk-sub">${{esc(r.sector || r.bucket_label)}}</div></td>
        <td class="num mono"><div class="score-cell"><span class="score-num" style="color:${{sc}}">${{r.score}}</span><div class="score-track"><div class="score-fill" style="width:${{r.score}}%;background:${{sc}}"></div></div></div></td>
        <td><span class="badge ${{bCls}}">${{bTxt}}</span></td>
        <td><span class="badge ${{stCls}}">${{stTxt}}</span></td>
        <td class="num mono"><div>$${{r.price.toFixed(2)}}</div><span class="sub-val" style="color:${{chgColor}}">${{chgTxt}}</span></td>
        <td class="num mono"><div>${{r.dd20h.toFixed(1)}}%</div><span class="sub-val">RSI ${{r.rsi}}</span></td>
        <td class="num mono"><div>${{ivTxt}}</div><span class="sub-val" style="color:${{r1yCol}}">${{r1yTxt}} 1Y</span></td>
        <td class="num mono"><div style="color:${{btCol}};font-weight:600;">${{btMain}}</div><span class="sub-val">${{btSub}}</span></td>
        <td class="num mono">${{ernHtml}}</td>
      </tr>`;
  }}).join('');
}}

function selectTicker(ticker) {{
  selectedTicker = ticker;
  renderTable();
  renderDetail(ticker);
}}

function stepTicker(delta) {{
  if (!filteredData.length) return;
  const cur = filteredData.findIndex(r => r.ticker === selectedTicker);
  const next = cur < 0 ? 0 : (cur + delta + filteredData.length) % filteredData.length;
  selectTicker(filteredData[next].ticker);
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
  volSeries = tvChart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: '' }});
  volSeries.priceScale().applyOptions({{ scaleMargins: {{ top: 0.82, bottom: 0 }} }});
  candleSeries = tvChart.addCandlestickSeries({{
    upColor: '#26a69a', downColor: '#ef5350',
    borderUpColor: '#26a69a', borderDownColor: '#ef5350',
    wickUpColor: '#26a69a', wickDownColor: '#ef5350',
  }});
  ma20Series = tvChart.addLineSeries({{ color: '#60a5fa', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
  ma50Series = tvChart.addLineSeries({{ color: '#f59e0b', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
  ma200Series = tvChart.addLineSeries({{ color: '#a78bfa', lineWidth: 1.8, priceLineVisible: false, lastValueVisible: false }});

  tvChart.subscribeCrosshairMove(param => {{
    const ov = document.getElementById('ohlcOverlay');
    if (!param || !param.time || !param.seriesData) return;
    const bar = param.seriesData.get(candleSeries);
    if (!bar) return;
    const cls = bar.close >= bar.open ? 'var(--green-bright)' : 'var(--red-bright)';
    ov.innerHTML = `<span>${{param.time}}</span><span>O <strong>${{bar.open.toFixed(2)}}</strong></span><span>H <strong>${{bar.high.toFixed(2)}}</strong></span><span>L <strong>${{bar.low.toFixed(2)}}</strong></span><span>C <strong style="color:${{cls}}">${{bar.close.toFixed(2)}}</strong></span>`;
  }});
  new ResizeObserver(() => {{ if (tvChart) tvChart.applyOptions({{ width: el.clientWidth, height: el.clientHeight }}); }}).observe(el);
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
  const sEl = document.getElementById('dSig');
  sEl.textContent = r.signal ? 'ACTIVE SIGNAL' : r.trend ? 'UPTREND' : 'NO SIGNAL';
  sEl.className = 'badge ' + (r.signal ? 'b-green' : r.trend ? 'b-blue' : 'b-dim');
  const bEl = document.getElementById('dBucket');
  bEl.textContent = r.bucket_label + (r.sector ? ' · ' + r.sector : '');
  bEl.className = 'badge ' + bucketClass(r);
  document.getElementById('dPrice').textContent = '$' + r.price.toFixed(2);
  const chgEl = document.getElementById('dChg');
  if (r.day_change_pct !== null) {{
    chgEl.textContent = (r.day_change_pct > 0 ? '+' : '') + r.day_change_pct.toFixed(2) + '%';
    chgEl.style.color = r.day_change_pct < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
  }} else chgEl.textContent = '';
  const noteEl = document.getElementById('dNote');
  if (r.notes) {{ noteEl.textContent = r.notes; noteEl.style.display = 'inline-block'; }} else noteEl.style.display = 'none';

  const ernBanner = document.getElementById('ernBanner');
  if (r.earnings_dte !== null && r.earnings_dte <= 30) {{
    ernBanner.style.display = 'block';
    ernBanner.textContent = `⚠ Earnings in ${{r.earnings_dte}}d (${{r.earnings_date}}) — IV crush risk on new long calls (${{r.earnings_dte <= 14 ? '-15' : '-5'}} score penalty applied).`;
  }} else ernBanner.style.display = 'none';

  const chk = ok => ok ? '<span style="color:var(--green-bright)">✓</span>' : '<span style="color:var(--text-dim)">✕</span>';
  document.getElementById('setupCard').innerHTML = `
    <div class="card-title"><span>LEAPS Call Plan</span><span class="mono">${{r.dte}} DTE</span></div>
    <div class="hero-main mono">Cons <span style="color:var(--green-bright)">$${{r.consStrike}}C</span> &middot; Agg <span style="color:var(--blue)">$${{r.aggStrike}}C</span></div>
    <div class="kv-grid mono" style="margin-bottom:5px;">
      <span>${{chk(r.trend)}} Uptrend</span>
      <span>${{chk(r.pullback)}} Pullback</span>
      <span>${{chk(r.structure)}} >200MA</span>
      <span>${{chk(r.macdUp)}} MACD&uarr;</span>
    </div>
    <div class="kv-grid mono"><span>Cloud <strong>${{esc(r.cloud)}}</strong></span><span>DD20h <strong>${{r.dd20h}}%</strong></span><span>DD52w <strong>${{r.dd52wh}}%</strong></span></div>`;

  const fmtPct = v => v === null || v === undefined ? '—' : (v >= 0 ? '+' : '') + v.toFixed(1) + '%';
  document.getElementById('btCard').innerHTML = r.btN ? `
    <div class="card-title"><span>3Y Signal Backtest (n=${{r.btN}})</span><span class="mono">PF90: ${{r.btPf90 !== null ? r.btPf90.toFixed(1) : '—'}}</span></div>
    <table class="bt-mini mono">
      <thead><tr><th>Hold</th><th class="r">Win %</th><th class="r">Avg Ret</th></tr></thead>
      <tbody>
        <tr><td>45d</td><td class="r">${{r.btWin45 !== null ? r.btWin45.toFixed(0) + '%' : '—'}}</td><td class="r" style="color:${{(r.btAvg45||0)>=0?'var(--green-bright)':'var(--red-bright)'}}">${{fmtPct(r.btAvg45)}}</td></tr>
        <tr><td><strong>90d</strong></td><td class="r"><strong>${{r.btWin90 !== null ? r.btWin90.toFixed(0) + '%' : '—'}}</strong></td><td class="r" style="color:${{(r.btAvg90||0)>=0?'var(--green-bright)':'var(--red-bright)'}}"><strong>${{fmtPct(r.btAvg90)}}</strong></td></tr>
        <tr><td>180d</td><td class="r">${{r.btWin180 !== null ? r.btWin180.toFixed(0) + '%' : '—'}}</td><td class="r" style="color:${{(r.btAvg180||0)>=0?'var(--green-bright)':'var(--red-bright)'}}">${{fmtPct(r.btAvg180)}}</td></tr>
      </tbody>
    </table>` : `
    <div class="card-title"><span>3Y Signal Backtest</span><span class="mono" style="color:${{scoreColor(r.score)}};font-weight:700;">${{r.score}} / 100</span></div>
    <div class="kv-grid" style="margin-top:8px;">No prior signals fired in the 3-year lookback window.</div>`;

  const bCls = bucketClass(r);
  document.getElementById('trendCard').innerHTML = `
    <div class="card-title"><span>Structure &amp; Vol</span><span class="badge ${{bCls}}">${{r.bucket_label}}</span></div>
    <div class="kv-grid mono" style="margin-bottom:6px;">
      <span>IV <strong>${{r.iv !== null ? r.iv.toFixed(0) + '%' : '—'}}</strong></span>
      <span>IVR <strong>${{r.ivRank !== null ? r.ivRank.toFixed(0) : '—'}}</strong></span>
      <span>RSI <strong>${{r.rsi}}</strong></span>
      <span>RS <strong>${{r.relStr >= 0 ? '+' : ''}}${{r.relStr}}%</strong></span>
    </div>
    <div class="kv-grid mono">
      <span>vs 50MA <strong>${{r.dist50 >= 0 ? '+' : ''}}${{r.dist50}}%</strong></span>
      <span>vs 200MA <strong>${{r.dist200 >= 0 ? '+' : ''}}${{r.dist200}}%</strong></span>
      <span>1Y <strong>${{fmtPct(r.ret1y)}}</strong></span>
      <span>MDD <strong>${{r.mdd1y}}%</strong></span>
    </div>`;

  initChart();
  if (!tvChart) return;
  candleSeries.setData(cd.candles);
  volSeries.setData(cd.volumes);
  taRender(tvChart, candleSeries, volSeries, cd, layers);
  ma20Series.setData(layers.ma20 ? (cd.ma20 || []) : []);
  ma50Series.setData(layers.ma50 ? (cd.ma50 || []) : []);
  ma200Series.setData(layers.ma200 ? (cd.ma200 || []) : []);
  candleSeries.setMarkers(layers.markers ? (cd.markers || []) : []);

  priceLines.forEach(pl => candleSeries.removePriceLine(pl));
  priceLines = [];
  if (layers.strikes) {{
    if (r.consStrike) priceLines.push(candleSeries.createPriceLine({{ price: r.consStrike, color: '#34d399', lineWidth: 1.5, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: `CONS $${{r.consStrike}}C` }}));
    if (r.aggStrike) priceLines.push(candleSeries.createPriceLine({{ price: r.aggStrike, color: '#60a5fa', lineWidth: 1.5, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: `AGG $${{r.aggStrike}}C` }}));
  }}

  const last = cd.candles[cd.candles.length - 1];
  if (last) {{
    const cls = last.close >= last.open ? 'var(--green-bright)' : 'var(--red-bright)';
    document.getElementById('ohlcOverlay').innerHTML = `<span>${{last.time}}</span><span>O <strong>${{last.open.toFixed(2)}}</strong></span><span>H <strong>${{last.high.toFixed(2)}}</strong></span><span>L <strong>${{last.low.toFixed(2)}}</strong></span><span>C <strong style="color:${{cls}}">${{last.close.toFixed(2)}}</strong></span>`;
  }}
  applyVisibleRange(cd.candles);
}}

function applyVisibleRange(candles) {{
  if (!tvChart || !candles || !candles.length) return;
  tvChart.timeScale().setVisibleLogicalRange({{ from: Math.max(0, candles.length - currentRangeBars), to: candles.length + 4 }});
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
if (filteredData.length > 0) selectTicker(filteredData[0].ticker);
</script>
</body>
</html>"""


# ── LONG STRADDLE v3 DASHBOARD ─────────────────────────────────────────────

def render_straddle_html(results, chart_data):
    table_rows = [{
        "ticker": r["ticker"],
        "risk_bucket": r.get("risk_bucket", "blue_chip"),
        "bucket_label": r.get("bucket_label", "Blue Chip"),
        "sector": r.get("sector", ""),
        "notes": r.get("notes", ""),
        "price": round(r["price"], 2),
        "day_change_pct": r.get("day_change_pct"),
        "score": r["score"],
        "adx": r["adx"],
        "adx_slope": r["adx_slope"],
        "bb_width": r["bb_width"],
        "bb_pctile": r["bb_width_pctile"],
        "rsi": round(r["RSI_14"], 1),
        "rv_20": r["realized_vol_20"],
        "avg_move": r["avg_abs_move_20d"],
        "vol_surge": r["vol_surge"],
        "atr_pct": r["atr_pct"],
        "iv": r["iv"],
        "iv_rank": r["iv_rank"],
        "iv_pctile": r["iv_pctile"],
        "iv_rv": r["iv_rv_ratio"],
        "iv_near": r.get("iv_near"),
        "iv_far": r.get("iv_far"),
        "iv_term": r.get("iv_term_ratio"),
        "trade": r.get("trade"),
        "be_pct": r.get("be_pct"),
        "hist_vs_imp": r.get("hist_vs_implied"),
        "earnings_dte": r.get("earnings_dte"),
        "earnings_date": r.get("earnings_date"),
    } for r in results]

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    n_total = len(table_rows)
    n_cheap = sum(1 for r in table_rows if r["iv_rank"] is not None and r["iv_rank"] < 20)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Long Straddle / Vol Scanner</title>
<script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
{V3_CSS}
  :root {{ --accent: var(--orange); --sel-bg: rgba(251, 146, 60, 0.10); }}
  .brand span {{ color: var(--orange); }}
</style>
</head>
<body>
<div class="header">
  <div class="header-left">
    <div class="brand">LONG STRADDLE <span>VOL</span> SCANNER</div>
    <div class="strategy-tag">Cheap IV Rank &middot; IV &lt; RV &middot; BB Squeeze &middot; Breakout / Catalysts</div>
    <div class="summary-pills">
      <div class="sum-pill hot-orange">Cheapest Vol (IVR &lt; 20): <strong>{n_cheap}</strong></div>
    </div>
  </div>
  <div class="header-meta mono">{generated_at} &middot; {n_total} tickers</div>
</div>

<div class="layout">
  <div class="table-panel">
    <div class="filter-bar">
      <input class="search-input" type="text" id="searchInput" placeholder="Search...">
      <div class="sep"></div>
      {bucket_chips(table_rows)}
      <div class="sep"></div>
      <button class="chip" id="fCheap" onclick="toggleFilter('cheap')">IVR &lt; 25</button>
      <button class="chip" id="fIvrv" onclick="toggleFilter('ivrv')">IV &lt; RV</button>
      <button class="chip" id="fSqz" onclick="toggleFilter('sqz')">BB Squeeze</button>
      <button class="chip" id="fErn" onclick="toggleFilter('ern')">ERN &le; 21d</button>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th onclick="sortBy('ticker')">Ticker</th>
            <th class="num sorted" onclick="sortBy('score')">Score</th>
            <th onclick="sortBy('risk_bucket')">Bucket</th>
            <th class="num" onclick="sortBy('price')">Price / Day</th>
            <th class="num" onclick="sortBy('iv_rank')">IV / IVR</th>
            <th class="num" onclick="sortBy('iv_rv')">IV / RV</th>
            <th class="num" onclick="sortBy('avg_move')">Move / BBW</th>
            <th class="num" onclick="sortBy('be_pct')">Straddle</th>
            <th class="num" onclick="sortBy('earnings_dte')">ERN</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>
  </div>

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
      <div class="card" id="tradeCard"></div>
      <div class="card" id="volCard"></div>
      <div class="card" id="moveCard"></div>
    </div>

    <div class="chart-toolbar" id="chartToolbar" style="display:none;">
      <div class="tf-group">
        <button class="tf-btn" data-tf="65" onclick="setRange(65)">3M</button>
        <button class="tf-btn active" data-tf="130" onclick="setRange(130)">6M</button>
        <button class="tf-btn" data-tf="260" onclick="setRange(260)">1Y</button>
      </div>
      <div class="layer-group">
        <div class="layer-pill" data-l="bb" onclick="toggleLayer('bb')"><span class="swatch" style="background:#fb923c;"></span>BB Squeeze</div>
{TA_PILLS}        <div class="layer-pill" data-l="ma20" onclick="toggleLayer('ma20')"><span class="swatch" style="background:#60a5fa;"></span>20 MA</div>
        <div class="layer-pill" data-l="ma50" onclick="toggleLayer('ma50')"><span class="swatch" style="background:#a78bfa;"></span>50 MA</div>
        <div class="layer-pill" data-l="be" onclick="toggleLayer('be')"><span class="swatch" style="background:#34d399;"></span>Breakevens</div>
      </div>
    </div>

    <div class="chart-wrap">
      <div class="empty-state" id="emptyState">Select a ticker to inspect the straddle &amp; breakeven zones</div>
      <div class="ohlc-overlay mono" id="ohlcOverlay" style="display:none;"></div>
      <div id="tvChart"></div>
    </div>
  </div>
</div>

<script>
const tableData = {safe_json(table_rows)};
const chartData = {safe_json(chart_data)};

let sortCol = 'score', sortDir = -1;
let bucketFilter = 'all';
let activeFilters = new Set();
let filteredData = [...tableData];
let selectedTicker = null;
let currentRangeBars = 130;
let layers = {{ bb: true, ma20: true, ma50: true, be: true, ichimoku: true, fib: true, rsi: true }};

let tvChart = null, candleSeries = null, volSeries = null;
let ma20Series = null, ma50Series = null, bbUpSeries = null, bbMidSeries = null, bbLoSeries = null;
let priceLines = [];

function esc(s) {{ return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
function scoreColor(s) {{ return s >= 75 ? 'var(--orange)' : s >= 55 ? 'var(--amber)' : 'var(--text-dim)'; }}

{BUCKET_JS}
function toggleFilter(name) {{
  activeFilters.has(name) ? activeFilters.delete(name) : activeFilters.add(name);
  document.getElementById('fCheap').classList.toggle('active-orange', activeFilters.has('cheap'));
  document.getElementById('fIvrv').classList.toggle('active-orange', activeFilters.has('ivrv'));
  document.getElementById('fSqz').classList.toggle('active-orange', activeFilters.has('sqz'));
  document.getElementById('fErn').classList.toggle('active-orange', activeFilters.has('ern'));
  renderTable();
}}

function sortBy(col) {{
  if (sortCol === col) sortDir *= -1;
  else {{ sortCol = col; sortDir = (col === 'ticker' || col === 'risk_bucket' || col === 'iv_rank' || col === 'iv_rv' || col === 'be_pct') ? 1 : -1; }}
  document.querySelectorAll('thead th').forEach(th => th.classList.remove('sorted'));
  if (event && event.target) event.target.classList.add('sorted');
  renderTable();
}}

function getFiltered() {{
  const q = document.getElementById('searchInput').value.trim().toUpperCase();
  let data = [...tableData];
  if (q) data = data.filter(r => r.ticker.includes(q) || (r.sector || '').toUpperCase().includes(q));
  if (bucketFilter !== 'all') data = data.filter(r => r.risk_bucket === bucketFilter);
  if (activeFilters.has('cheap')) data = data.filter(r => r.iv_rank !== null && r.iv_rank < 25);
  if (activeFilters.has('ivrv')) data = data.filter(r => r.iv_rv !== null && r.iv_rv < 1.0);
  if (activeFilters.has('sqz')) data = data.filter(r => r.bb_pctile < 25);
  if (activeFilters.has('ern')) data = data.filter(r => r.earnings_dte !== null && r.earnings_dte <= 21);

  data.sort((a, b) => {{
    let av = a[sortCol], bv = b[sortCol];
    if (sortCol === 'risk_bucket') {{ av = bucketRank(a); bv = bucketRank(b); }}
    if (av === null || av === undefined) av = sortDir > 0 ? 999999 : -999999;
    if (bv === null || bv === undefined) bv = sortDir > 0 ? 999999 : -999999;
    return (av > bv ? 1 : av < bv ? -1 : 0) * sortDir;
  }});
  return data;
}}

function renderTable() {{
  filteredData = getFiltered();
  const tbody = document.getElementById('tableBody');
  tbody.innerHTML = filteredData.map(r => {{
    const sc = scoreColor(r.score);
    const bCls = bucketClass(r);
    const bTxt = bucketShort(r);
    const chgColor = r.day_change_pct === null ? 'var(--text-dim)' : r.day_change_pct < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
    const chgTxt = r.day_change_pct === null ? '—' : (r.day_change_pct > 0 ? '+' : '') + r.day_change_pct.toFixed(2) + '%';
    const ivTxt = r.iv !== null ? r.iv.toFixed(0) + '%' : '—';
    const ivrCol = r.iv_rank === null ? 'var(--text-dim)' : r.iv_rank < 20 ? 'var(--green-bright)' : r.iv_rank < 35 ? 'var(--orange)' : 'var(--text-dim)';
    const ivrTxt = r.iv_rank !== null ? 'IVR ' + r.iv_rank.toFixed(0) : '—';
    const ivrvCol = r.iv_rv === null ? 'var(--text-dim)' : r.iv_rv < 0.85 ? 'var(--green-bright)' : r.iv_rv < 1.0 ? 'var(--orange)' : 'var(--text-dim)';
    const ivrvTxt = r.iv_rv !== null ? r.iv_rv.toFixed(2) + 'x' : '—';
    const termTxt = r.iv_term !== null ? 'T ' + r.iv_term.toFixed(2) + 'x' : '';
    const mvTxt = r.avg_move !== null ? r.avg_move.toFixed(1) + '%' : '—';
    const trMain = r.trade ? '$' + r.trade.strike + ' ±' + (r.be_pct ?? r.trade.be_pct ?? 0).toFixed(1) + '%' : '—';
    const trSub = r.trade ? '$' + r.trade.debit.toFixed(2) + ' · ' + r.trade.dte + 'd' : 'no chain';
    let ernHtml = '<span style="color:var(--text-dim)">—</span>';
    if (r.earnings_dte !== null && r.earnings_dte !== undefined) {{
      const eCol = (r.earnings_dte >= 7 && r.earnings_dte <= 21) ? 'var(--green-bright)' : r.earnings_dte <= 2 ? 'var(--red-bright)' : 'var(--text-dim)';
      ernHtml = `<span style="color:${{eCol}}" title="Next earnings: ${{esc(r.earnings_date || '')}}">${{r.earnings_dte}}d</span>`;
    }}
    return `
      <tr class="${{r.ticker === selectedTicker ? 'selected' : ''}}" id="row-${{r.ticker}}" onclick="selectTicker('${{r.ticker}}')">
        <td><div class="tk-sym">${{r.ticker}}</div><div class="tk-sub">${{esc(r.sector || r.bucket_label)}}</div></td>
        <td class="num mono"><div class="score-cell"><span class="score-num" style="color:${{sc}}">${{r.score}}</span><div class="score-track"><div class="score-fill" style="width:${{r.score}}%;background:${{sc}}"></div></div></div></td>
        <td><span class="badge ${{bCls}}">${{bTxt}}</span></td>
        <td class="num mono"><div>$${{r.price.toFixed(2)}}</div><span class="sub-val" style="color:${{chgColor}}">${{chgTxt}}</span></td>
        <td class="num mono"><div>${{ivTxt}}</div><span class="sub-val" style="color:${{ivrCol}};font-weight:600;">${{ivrTxt}}</span></td>
        <td class="num mono"><div style="color:${{ivrvCol}};font-weight:600;">${{ivrvTxt}}</div><span class="sub-val">${{termTxt}}</span></td>
        <td class="num mono"><div>${{mvTxt}}</div><span class="sub-val">BB ${{r.bb_width.toFixed(1)}}</span></td>
        <td class="num mono"><div>${{trMain}}</div><span class="sub-val">${{trSub}}</span></td>
        <td class="num mono">${{ernHtml}}</td>
      </tr>`;
  }}).join('');
}}

function selectTicker(ticker) {{
  selectedTicker = ticker;
  renderTable();
  renderDetail(ticker);
}}

function stepTicker(delta) {{
  if (!filteredData.length) return;
  const cur = filteredData.findIndex(r => r.ticker === selectedTicker);
  const next = cur < 0 ? 0 : (cur + delta + filteredData.length) % filteredData.length;
  selectTicker(filteredData[next].ticker);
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
  volSeries = tvChart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: '' }});
  volSeries.priceScale().applyOptions({{ scaleMargins: {{ top: 0.82, bottom: 0 }} }});
  candleSeries = tvChart.addCandlestickSeries({{
    upColor: '#26a69a', downColor: '#ef5350',
    borderUpColor: '#26a69a', borderDownColor: '#ef5350',
    wickUpColor: '#26a69a', wickDownColor: '#ef5350',
  }});
  bbUpSeries = tvChart.addLineSeries({{ color: 'rgba(251, 146, 60, 0.55)', lineWidth: 1, priceLineVisible: false, lastValueVisible: false }});
  bbMidSeries = tvChart.addLineSeries({{ color: 'rgba(251, 146, 60, 0.28)', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, priceLineVisible: false, lastValueVisible: false }});
  bbLoSeries = tvChart.addLineSeries({{ color: 'rgba(251, 146, 60, 0.55)', lineWidth: 1, priceLineVisible: false, lastValueVisible: false }});
  ma20Series = tvChart.addLineSeries({{ color: '#60a5fa', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});
  ma50Series = tvChart.addLineSeries({{ color: '#a78bfa', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false }});

  tvChart.subscribeCrosshairMove(param => {{
    const ov = document.getElementById('ohlcOverlay');
    if (!param || !param.time || !param.seriesData) return;
    const bar = param.seriesData.get(candleSeries);
    if (!bar) return;
    const cls = bar.close >= bar.open ? 'var(--green-bright)' : 'var(--red-bright)';
    ov.innerHTML = `<span>${{param.time}}</span><span>O <strong>${{bar.open.toFixed(2)}}</strong></span><span>H <strong>${{bar.high.toFixed(2)}}</strong></span><span>L <strong>${{bar.low.toFixed(2)}}</strong></span><span>C <strong style="color:${{cls}}">${{bar.close.toFixed(2)}}</strong></span>`;
  }});
  new ResizeObserver(() => {{ if (tvChart) tvChart.applyOptions({{ width: el.clientWidth, height: el.clientHeight }}); }}).observe(el);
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
  bEl.textContent = r.bucket_label + (r.sector ? ' · ' + r.sector : '');
  bEl.className = 'badge ' + bucketClass(r);
  document.getElementById('dPrice').textContent = '$' + r.price.toFixed(2);
  const chgEl = document.getElementById('dChg');
  if (r.day_change_pct !== null) {{
    chgEl.textContent = (r.day_change_pct > 0 ? '+' : '') + r.day_change_pct.toFixed(2) + '%';
    chgEl.style.color = r.day_change_pct < 0 ? 'var(--red-bright)' : 'var(--green-bright)';
  }} else chgEl.textContent = '';
  const noteEl = document.getElementById('dNote');
  if (r.notes) {{ noteEl.textContent = r.notes; noteEl.style.display = 'inline-block'; }} else noteEl.style.display = 'none';

  const ernBanner = document.getElementById('ernBanner');
  ernBanner.classList.remove('good');
  if (r.earnings_dte !== null && r.earnings_dte >= 7 && r.earnings_dte <= 21) {{
    ernBanner.style.display = 'block';
    ernBanner.classList.add('good');
    ernBanner.textContent = `✦ Pre-earnings IV expansion window: earnings in ${{r.earnings_dte}}d (${{r.earnings_date}}) — prime long-vol catalyst.`;
  }} else if (r.earnings_dte !== null && r.earnings_dte <= 2) {{
    ernBanner.style.display = 'block';
    ernBanner.textContent = `⚠ Earnings in ${{r.earnings_dte}}d (${{r.earnings_date}}) — IV already priced in, high post-print crush risk.`;
  }} else ernBanner.style.display = 'none';

  const tr = r.trade;
  document.getElementById('tradeCard').innerHTML = tr ? `
    <div class="card-title"><span>ATM Long Straddle</span><span class="mono">${{tr.expiry}} (${{tr.dte}}d)</span></div>
    <div class="hero-main mono">$${{tr.strike}} Straddle @ <span style="color:var(--orange)">$${{tr.debit.toFixed(2)}}</span> <span style="font-size:12px;color:var(--text-dim);font-weight:500;">(±${{tr.be_pct.toFixed(1)}}%)</span></div>
    <div class="kv-grid mono">
      <span>Call <strong>$${{tr.call_ask.toFixed(2)}}</strong></span>
      <span>Put <strong>$${{tr.put_ask.toFixed(2)}}</strong></span>
      <span>BEs <strong style="color:var(--green-bright)">$${{tr.be_lower.toFixed(2)}} / $${{tr.be_upper.toFixed(2)}}</strong></span>
    </div>` : `
    <div class="card-title"><span>ATM Long Straddle</span></div>
    <div class="hero-main" style="color:var(--text-dim);">No straddle chain in target DTE window</div>`;

  const barRow = (lbl, pct, val, col) => `<div class="bk-row"><span class="bk-label">${{lbl}}</span><div class="bk-track"><div class="bk-fill" style="width:${{Math.max(0,Math.min(100,pct))}}%;background:${{col}}"></div></div><span class="bk-val mono">${{val}}</span></div>`;
  document.getElementById('volCard').innerHTML = `
    <div class="card-title"><span>Vol Cheapness</span><span class="mono" style="color:${{scoreColor(r.score)}};font-weight:700;">${{r.score}} / 100</span></div>
    <div class="breakdown-rows">
      ${{barRow('IV Rank', r.iv_rank !== null ? (100 - r.iv_rank) : 50, r.iv_rank !== null ? r.iv_rank.toFixed(0) : '—', '#34d399')}}
      ${{barRow('IV %ile', r.iv_pctile !== null ? (100 - r.iv_pctile) : 50, r.iv_pctile !== null ? r.iv_pctile.toFixed(0) + '%' : '—', '#fb923c')}}
      ${{barRow('IV / RV', r.iv_rv !== null ? Math.max(0, (1.4 - r.iv_rv) / 0.8 * 100) : 50, r.iv_rv !== null ? r.iv_rv.toFixed(2) + 'x' : '—', '#60a5fa')}}
      ${{barRow('Term Str.', r.iv_term !== null ? Math.max(0, (1.3 - r.iv_term) / 0.6 * 100) : 50, r.iv_term !== null ? r.iv_term.toFixed(2) + 'x' : '—', '#a78bfa')}}
    </div>`;

  const bCls = bucketClass(r);
  document.getElementById('moveCard').innerHTML = `
    <div class="card-title"><span>Breakout &amp; Squeeze</span><span class="badge ${{bCls}}">${{r.bucket_label}}</span></div>
    <div class="kv-grid mono" style="margin-bottom:6px;">
      <span>20d Move <strong>${{r.avg_move !== null ? r.avg_move.toFixed(1) + '%' : '—'}}</strong></span>
      <span>Hist/Imp <strong style="color:${{(r.hist_vs_imp||0)>=1.2?'var(--green-bright)':'var(--text)'}}">${{r.hist_vs_imp !== null ? r.hist_vs_imp.toFixed(2) + 'x' : '—'}}</strong></span>
    </div>
    <div class="kv-grid mono">
      <span>BBW <strong>${{r.bb_width}}</strong> (${{r.bb_pctile !== null ? r.bb_pctile.toFixed(0) : '—'}}%ile)</span>
      <span>ADX <strong>${{r.adx}}</strong></span>
      <span>Vol <strong>${{r.vol_surge}}x</strong></span>
      <span>ERN <strong>${{r.earnings_dte !== null ? r.earnings_dte + 'd' : '—'}}</strong></span>
    </div>`;

  initChart();
  if (!tvChart) return;
  candleSeries.setData(cd.candles);
  volSeries.setData(cd.volumes);
  taRender(tvChart, candleSeries, volSeries, cd, layers);
  bbUpSeries.setData(layers.bb ? (cd.bb_upper || []) : []);
  bbMidSeries.setData(layers.bb ? (cd.bb_mid || []) : []);
  bbLoSeries.setData(layers.bb ? (cd.bb_lower || []) : []);
  ma20Series.setData(layers.ma20 ? (cd.ma20 || []) : []);
  ma50Series.setData(layers.ma50 ? (cd.ma50 || []) : []);

  priceLines.forEach(pl => candleSeries.removePriceLine(pl));
  priceLines = [];
  if (layers.be && tr) {{
    priceLines.push(candleSeries.createPriceLine({{ price: tr.be_upper, color: '#34d399', lineWidth: 1.5, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: `UPPER BE $${{tr.be_upper.toFixed(2)}}` }}));
    priceLines.push(candleSeries.createPriceLine({{ price: tr.strike, color: '#fb923c', lineWidth: 1.5, lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: `ATM $${{tr.strike}} (${{tr.dte}}d)` }}));
    priceLines.push(candleSeries.createPriceLine({{ price: tr.be_lower, color: '#34d399', lineWidth: 1.5, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: `LOWER BE $${{tr.be_lower.toFixed(2)}}` }}));
  }}

  const last = cd.candles[cd.candles.length - 1];
  if (last) {{
    const cls = last.close >= last.open ? 'var(--green-bright)' : 'var(--red-bright)';
    document.getElementById('ohlcOverlay').innerHTML = `<span>${{last.time}}</span><span>O <strong>${{last.open.toFixed(2)}}</strong></span><span>H <strong>${{last.high.toFixed(2)}}</strong></span><span>L <strong>${{last.low.toFixed(2)}}</strong></span><span>C <strong style="color:${{cls}}">${{last.close.toFixed(2)}}</strong></span>`;
  }}
  applyVisibleRange(cd.candles);
}}

function applyVisibleRange(candles) {{
  if (!tvChart || !candles || !candles.length) return;
  tvChart.timeScale().setVisibleLogicalRange({{ from: Math.max(0, candles.length - currentRangeBars), to: candles.length + 4 }});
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
if (filteredData.length > 0) selectTicker(filteredData[0].ticker);
</script>
</body>
</html>"""
