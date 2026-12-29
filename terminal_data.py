"""Data layer for the Strike Desk: reads scanner output and the cache."""

import csv
import json
import math
import re
import shutil
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from cache_utils import latest_cache_dir, load_earnings, load_meta, load_options
from morning_briefing import _trade_days
from scanner_v3_ui import BUCKETS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "terminal"
HISTORY = OUT / "history"
POSITIONS = OUT / "positions.json"
WATCHLIST = ROOT / "watchlist.yaml"
TRADE_LOG = ROOT / "positions.csv"

SCREENS = {"wheel": "wheel.html", "long_calls": "long_calls.html",
           "butterflies": "butterflies.html", "straddles": "straddles.html"}
# type: (chain side, +1 if bought / -1 if sold)
TYPES = {"short_put": ("puts", -1), "short_call": ("calls", -1),
         "long_put": ("puts", 1), "long_call": ("calls", 1)}
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,6}$")


def clean(value):
    """Replace NaN/Infinity, which browsers cannot parse as JSON."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def num(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def embedded(html, name):
    """Read a `const name = <json>` literal out of a generated dashboard."""
    match = re.search(rf"\bconst\s+{name}\s*=\s*(?=[\[{{])", html)
    if not match:
        return None
    return json.JSONDecoder().raw_decode(html, match.end())[0]


_pages = {}


def page_data(screen):
    path = OUT / SCREENS[screen]
    if not path.exists():
        return [], {}
    stamp = path.stat().st_mtime
    if _pages.get(screen, (None,))[0] != stamp:
        html = path.read_text()
        _pages[screen] = (stamp, embedded(html, "tableData") or [], embedded(html, "chartData") or {})
    return _pages[screen][1], _pages[screen][2]


def rows(screen):
    return {r["ticker"]: r for r in page_data(screen)[0]}


# ── HISTORY ────────────────────────────────────────────────────────────────

def snapshot(day=None):
    """Keep one record per day of what each screen said (last run wins)."""
    keep = ("score", "price", "signal", "opt_strike", "opt_mid", "opt_expiry", "opt_delta")
    record = {screen: {t: {k: r.get(k) for k in keep if k in r} for t, r in rows(screen).items()}
              for screen in SCREENS}
    HISTORY.mkdir(parents=True, exist_ok=True)
    day = day or date.today().isoformat()
    (HISTORY / f"{day}.json").write_text(json.dumps(clean(record)))


def changes():
    files = sorted(HISTORY.glob("*.json"))
    if len(files) < 2:
        return {"since": None, "items": []}
    old, new = (json.loads(f.read_text()) for f in files[-2:])
    items = []
    for screen in SCREENS:
        before, after = old.get(screen, {}), new.get(screen, {})
        top = lambda d: set(sorted(d, key=lambda t: d[t].get("score") or 0, reverse=True)[:10])
        for ticker, row in after.items():
            prior = before.get(ticker, {}).get("score")
            score = row.get("score")
            entered = ticker in top(after) and ticker not in top(before)
            if score is None or not (entered or (prior is not None and abs(score - prior) >= 15)):
                continue
            items.append({"screen": screen, "ticker": ticker, "score": score,
                          "was": prior, "entered": entered})
    items.sort(key=lambda i: abs(i["score"] - (i["was"] or 0)), reverse=True)
    return {"since": files[-2].stem, "items": items[:30]}


# ── POSITIONS ──────────────────────────────────────────────────────────────

def read_positions():
    return json.loads(POSITIONS.read_text()) if POSITIONS.exists() else []


def write_positions(items):
    OUT.mkdir(parents=True, exist_ok=True)
    temp = POSITIONS.with_suffix(".tmp")
    temp.write_text(json.dumps(items, indent=2))
    temp.replace(POSITIONS)


def add_position(body):
    ticker = str(body.get("ticker", "")).strip().upper()
    kind = body.get("type")
    strike, price, qty = num(body.get("strike")), num(body.get("price")), num(body.get("qty"))
    expiry = date.fromisoformat(str(body.get("expiry", ""))).isoformat()
    if not TICKER_RE.match(ticker) or kind not in TYPES:
        raise ValueError("Check the ticker and trade type.")
    if not (strike and strike > 0 and price is not None and price >= 0
            and qty and qty > 0 and qty == int(qty)):
        raise ValueError("Strike, price and contracts must be positive numbers.")
    items = read_positions()
    items.append({"id": max((p["id"] for p in items), default=0) + 1, "ticker": ticker,
                  "type": kind, "strike": strike, "expiry": expiry, "qty": int(qty), "price": price})
    write_positions(items)


def delete_position(ident):
    write_positions([p for p in read_positions() if p["id"] != ident])


def quote(chain_data, expiry, side, strike):
    """(price, quoted) for one contract; quoted is False for a last-trade fallback."""
    frame = ((chain_data or {}).get("chains", {}).get(expiry) or {}).get(side)
    if frame is None:
        return None, False
    match = frame[(frame["strike"] - strike).abs() < 0.001]
    if match.empty:
        return None, False
    row = match.iloc[0]
    bid, ask = num(row.get("bid")), num(row.get("ask"))
    if bid and ask:
        return (bid + ask) / 2, True
    return num(row.get("lastPrice")), False


def mark(position, chain_data, earnings_date, today=None):
    today = today or date.today()
    side, sign = TYPES[position["type"]]
    strike, expiry = position["strike"], position["expiry"]
    spot = num((chain_data or {}).get("spot"))
    price, quoted = quote(chain_data, expiry, side, strike)
    dte = (date.fromisoformat(expiry) - today).days
    out = {**position, "spot": spot, "mark": price, "quoted": quoted, "dte": dte,
           "pnl": None, "captured": None, "cushion": None, "flags": []}
    if price is not None:
        out["pnl"] = round((price - position["price"]) * sign * 100 * position["qty"], 2)
        if sign < 0 and position["price"] > 0:
            out["captured"] = round((position["price"] - price) / position["price"] * 100, 1)
    if spot:
        # Positive means out of the money by that percent.
        out["cushion"] = round((spot - strike if side == "puts" else strike - spot) / spot * 100, 1)
    if dte < 0:
        out["flags"].append("Expired: record the result and remove it")
        return out
    if sign < 0:
        if out["cushion"] is not None and out["cushion"] < 0:
            out["flags"].append("In the money")
        elif out["cushion"] is not None and out["cushion"] < 3:
            out["flags"].append("Within 3% of strike")
        if out["captured"] is not None and out["captured"] >= 50:
            out["flags"].append(f"{out['captured']:.0f}% of premium captured")
    if dte <= 21:
        out["flags"].append(f"{dte} days to expiry")
    if earnings_date and today.isoformat() <= earnings_date <= expiry:
        out["flags"].append(f"Earnings {earnings_date} before expiry")
    return out


def positions():
    cache = latest_cache_dir()
    out = []
    for p in read_positions():
        chain_data = load_options(cache, p["ticker"]) if cache else None
        earnings = load_earnings(cache, p["ticker"])[1] if cache else None
        out.append(mark(p, chain_data, earnings))
    return out


def trade_log():
    """Summary of closed trades in positions.csv."""
    if not TRADE_LOG.exists():
        return None
    with open(TRADE_LOG, newline="") as handle:
        trades = [(r, num(r.get("P/L"))) for r in csv.DictReader(handle)]
    trades = [(r, p) for r, p in trades if p is not None and r.get("Closed")]
    if not trades:
        return None
    wins = [p for _, p in trades if p > 0]
    losses = [p for _, p in trades if p <= 0]
    return {
        "trades": len(trades), "total": sum(wins) + sum(losses),
        "win_rate": len(wins) / len(trades) * 100,
        "avg_win": sum(wins) / len(wins) if wins else None,
        "avg_loss": sum(losses) / len(losses) if losses else None,
        "profit_factor": sum(wins) / -sum(losses) if sum(losses) < 0 else None,
        "recent": [{"symbol": r["Symbol"], "type": r["Type"], "closed": r["Closed"], "pnl": p}
                   for r, p in trades[::-1][:10]],
    }


# ── WATCHLIST ──────────────────────────────────────────────────────────────

ENTRY_RE = re.compile(r"^(\s*)-\s*ticker:\s*['\"]?([A-Za-z0-9.\-]+)['\"]?\s*(#.*)?$")


def watchlist():
    if not WATCHLIST.exists():
        return []
    return [m.group(2).upper() for line in WATCHLIST.read_text().splitlines()
            if (m := ENTRY_RE.match(line))]


def watchlist_buckets():
    """Risk bucket for each ticker, as written in the watchlist file."""
    out, current = {}, None
    for line in WATCHLIST.read_text().splitlines() if WATCHLIST.exists() else []:
        if m := ENTRY_RE.match(line):
            current = m.group(2).upper()
            out[current] = "blue_chip"
        elif current and (m := re.match(r"\s*risk_bucket:\s*(\w+)", line)):
            out[current] = m.group(1).lower()
    return out


def edit_watchlist(action, ticker, bucket="medium_risk", sector=""):
    """Add, remove or re-bucket one entry, leaving the rest of the file (and comments) as is."""
    ticker = ticker.strip().upper()
    if not TICKER_RE.match(ticker) or action not in ("add", "remove", "bucket"):
        raise ValueError("Enter a valid ticker.")
    lines = WATCHLIST.read_text().splitlines()
    starts = [(i, m) for i, line in enumerate(lines) if (m := ENTRY_RE.match(line))]
    found = [(i, m) for i, m in starts if m.group(2).upper() == ticker]

    def end_of(i, indent):
        j = i + 1
        while j < len(lines) and lines[j].strip() and len(lines[j]) - len(lines[j].lstrip()) > indent:
            j += 1
        return j

    if action != "remove" and bucket not in BUCKETS:
        raise ValueError("Unknown risk bucket.")
    if action == "add":
        if found:
            raise ValueError(f"{ticker} is already on the watchlist.")
        if not starts:
            raise ValueError("Cannot add to this watchlist.")
        sector = re.sub(r"[^A-Za-z0-9 /&().\-]", "", sector).strip() or "Other"
        i, m = starts[-1]
        pad = m.group(1)
        lines[end_of(i, len(pad)):end_of(i, len(pad))] = [
            f"{pad}- ticker: {ticker}", f"{pad}  risk_bucket: {bucket}", f"{pad}  sector: {sector}"]
    else:
        if not found:
            raise ValueError(f"{ticker} is not on the watchlist.")
        i, m = found[0]
        end = end_of(i, len(m.group(1)))
        if action == "remove":
            del lines[i:end]
        else:
            rest = [x for x in lines[i + 1:end] if not x.strip().startswith("risk_bucket:")]
            lines[i + 1:end] = [f"{m.group(1)}  risk_bucket: {bucket}", *rest]
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(WATCHLIST, OUT / "watchlist.backup.yaml")
    WATCHLIST.write_text("\n".join(lines) + "\n")


# ── VIEWS ──────────────────────────────────────────────────────────────────

def overview():
    cache = latest_cache_dir()
    meta = (load_meta(cache) or {}) if cache else {}
    open_positions = positions()
    alerts = [{"level": "bad", "ticker": p["ticker"],
               "text": f"{p['type'].replace('_', ' ')} {p['strike']:g}: {flag}"}
              for p in open_positions for flag in p["flags"]]
    pulled = meta.get("pulled_at")
    if pulled and pulled[:10] < date.today().isoformat():
        alerts.insert(0, {"level": "bad", "ticker": None,
                          "text": f"Data is from {pulled[:10]}. Press Refresh data."})
    alerts += [{"level": "good", "ticker": t, "text": "Long call signal"}
               for t, r in rows("long_calls").items() if r.get("signal")]
    picks = {s: sorted(page_data(s)[0], key=lambda r: r.get("score") or 0, reverse=True)[:5]
             for s in SCREENS}
    return clean({"pulled_at": pulled, "alerts": alerts, "picks": picks, "changes": changes(),
                  "tickers": sorted(set(watchlist()) | set(rows("wheel")))})


def ticker_view(ticker):
    ticker = ticker.strip().upper()
    if not TICKER_RE.match(ticker):
        raise ValueError("Enter a valid ticker.")
    cache = latest_cache_dir()
    found = {s: rows(s).get(ticker) for s in SCREENS}
    chart = next((page_data(s)[1][ticker] for s in SCREENS if ticker in page_data(s)[1]), None)
    chain_data = load_options(cache, ticker) if cache else None
    puts, flow = [], None
    if chain_data:
        spot = num(chain_data.get("spot"))
        chains = chain_data.get("chains", {})
        expiry = (found["wheel"] or {}).get("opt_expiry")
        if expiry in chains and spot:
            frame = chains[expiry]["puts"]
            floor = min(spot * 0.8, (found["wheel"] or {}).get("opt_strike") or spot)
            near = frame[(frame["strike"] >= floor) & (frame["strike"] <= spot * 1.02)]
            for _, r in near.iterrows():
                puts.append({"expiry": expiry, "strike": num(r["strike"]), "bid": num(r.get("bid")),
                             "ask": num(r.get("ask")), "oi": num(r.get("openInterest")),
                             "iv": (num(r.get("impliedVolatility")) or 0) * 100})
        frames = [(side, df) for c in chains.values() for side, df in c.items() if len(df)]
        session = max((d for _, df in frames if pd.notna(d := _trade_days(df).max())), default=None)
        if session is not None:
            total = {"calls": 0, "puts": 0}
            for side, df in frames:
                volume = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
                total[side] += int(volume.where(_trade_days(df) == session, 0).sum())
            flow = {**total, "session": session.date().isoformat()}
    earnings = load_earnings(cache, ticker) if cache else (None, None)
    return clean({"ticker": ticker, "screens": found, "chart": chart, "puts": puts,
                  "flow": flow, "earnings_date": earnings[1], "on_watchlist": ticker in watchlist(),
                  "positions": [p for p in positions() if p["ticker"] == ticker]})


def portfolio():
    open_positions = positions()
    sectors = {t: r.get("sector") or "Other" for t, r in rows("wheel").items()}
    exposure = {}
    for p in open_positions:
        if p["type"] == "short_put" and p["dte"] >= 0:
            key = (p["ticker"], sectors.get(p["ticker"], "Other"))
            exposure[key] = exposure.get(key, 0) + p["strike"] * 100 * p["qty"]
    return clean({"open": open_positions, "log": trade_log(),
                  "exposure": [{"ticker": t, "sector": s, "cash": c} for (t, s), c in exposure.items()]})
