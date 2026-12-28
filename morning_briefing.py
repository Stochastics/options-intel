#!/usr/bin/env python3
"""Build the OPTIONS INTEL Morning Briefing command center."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import glob
import json
import math
import os
import re
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import yfinance as yf

from cache_utils import latest_cache_dir, load_earnings, load_meta, load_options, load_price

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}
HTTP_TIMEOUT = 8

INSTRUMENTS = [
    ("S&P 500", "^GSPC", "SPX"),
    ("Nasdaq 100", "^NDX", "NDX"),
    ("Dow Jones", "^DJI", "DJI"),
    ("Russell 2000", "^RUT", "RUT"),
    ("VIX", "^VIX", "VIX"),
    ("US 10-Year", "^TNX", "TNX"),
    ("Crude Oil", "CL=F", "WTI"),
    ("Gold", "GC=F", "XAU"),
    ("Bitcoin", "BTC-USD", "BTC"),
]

SECTOR_ETFS = [
    ("XLK", "Technology"),
    ("XLF", "Financials"),
    ("XLV", "Health Care"),
    ("XLE", "Energy"),
    ("XLY", "Cons. Disc."),
    ("XLP", "Cons. Staples"),
    ("XLI", "Industrials"),
    ("XLU", "Utilities"),
    ("XLB", "Materials"),
    ("XLRE", "Real Estate"),
    ("XLC", "Comm. Svcs"),
]

BREADTH_PROXIES = ["SPY", "RSP", "IWM", "QQQ", "HYG", "TLT"]

ECON_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

FED_FEEDS = [
    ("FOMC", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ("SPEECH", "https://www.federalreserve.gov/feeds/speeches.xml"),
]

HEADLINE_FEEDS = [
    ("MW", "MARKETS", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    ("CNBC", "MARKETS", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839135"),
    ("CNBC", "MACRO", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258"),
    ("CNBC", "TOP", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
]

FED_EVENT_KEYWORDS = (
    "fomc", "fed ", "federal funds", "powell", "beige book",
    "monetary policy", "treasury sec", "central bank", "rate statement",
)

KEY_LOW_ECON_KEYWORDS = (
    "gdp", "pce", "cpi", "ppi", "payroll", "unemployment", "jobless claims",
    "durable goods", "retail sales", "consumer confidence", "new home sales",
    "existing home sales", "personal income", "personal spending", "ism ",
    "jolts", "adp", "holiday", "early close",
)

TICKER_ALIASES = {
    "AMZN": ("amazon",),
    "GOOG": ("alphabet", "google"),
    "AAPL": ("apple",),
    "META": ("meta platforms", "facebook", "instagram"),
    "NVDA": ("nvidia",),
    "MSFT": ("microsoft",),
    "TSLA": ("tesla",),
    "IBIT": ("bitcoin", "btc", "crypto"),
    "HOOD": ("robinhood",),
    "SOFI": ("sofi",),
    "SPCX": ("spacex",),
    "SHOP": ("shopify",),
    "OKTA": ("okta",),
    "DDOG": ("datadog",),
    "GLD": ("gold",),
    "TLT": ("treasury", "10-year", "bond yield"),
    "XLE": ("crude", "oil", "brent", "wti", "opec", "hormuz"),
    "XLF": ("bank", "jpmorgan", "goldman", "financials"),
    "ANT": ("anthropic",),
    "ANET": ("arista",),
    "NOW": ("servicenow",),
    "NFLX": ("netflix",),
    "SBUX": ("starbucks",),
    "DASH": ("doordash",),
    "RDDT": ("reddit",),
    "XYZ": ("block inc", "cash app"),
    "VST": ("vistra",),
    "CEG": ("constellation energy",),
    "WMT": ("walmart",),
    "XOM": ("exxon", "exxonmobil"),
    "PLTR": ("palantir",),
    "RKLB": ("rocket lab",),
    "CAVA": ("cava",),
    "ELF": ("e.l.f.", "elf beauty"),
    "CELH": ("celsius",),
}


# ── HELPERS ────────────────────────────────────────────────────────────────

def _safe_float(val):
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _http_get_bytes(url, timeout=HTTP_TIMEOUT):
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.content


def _parse_rss_xml(raw_bytes):
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    root = ET.fromstring(text)
    items = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        desc = (item.findtext("description") or "").strip()
        pub_dt = _parse_rss_date(pub_raw)
        if title:
            items.append({
                "title": re.sub(r"\s+", " ", title),
                "link": link if link.startswith(("http://", "https://")) else "",
                "pub_raw": pub_raw,
                "pub_dt": pub_dt,
                "desc": re.sub(r"<[^>]+>", "", desc).strip()[:220],
            })
    return items


def _parse_rss_date(raw):
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _relative_age(dt, now_utc=None):
    if dt is None:
        return ""
    now_utc = now_utc or datetime.now(timezone.utc)
    delta = now_utc - dt
    secs = int(delta.total_seconds())
    if secs < 0:
        return dt.strftime("%b %d")
    if secs < 3600:
        return f"{max(1, secs // 60)}m ago"
    if secs < 86400:
        return f"{secs // 3600}h ago"
    if secs < 7 * 86400:
        return f"{secs // 86400}d ago"
    return dt.strftime("%b %d")


def clean(df):
    if df is None or len(df) < 2:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if "Close" not in df.columns:
        return None
    return df.dropna(subset=["Close"])


def _extract_ticker_close(batch_df, ticker):
    if batch_df is None or len(batch_df) == 0:
        return None
    try:
        if isinstance(batch_df.columns, pd.MultiIndex):
            if "Close" in batch_df.columns.get_level_values(0):
                closes = batch_df["Close"]
                if isinstance(closes, pd.DataFrame) and ticker in closes.columns:
                    return closes[ticker].dropna()
            elif ticker in batch_df.columns.get_level_values(0):
                sub = batch_df[ticker]
                if isinstance(sub, pd.DataFrame) and "Close" in sub.columns:
                    return sub["Close"].dropna()
        elif "Close" in batch_df.columns:
            return batch_df["Close"].dropna()
    except Exception:
        return None
    return None


def _batch_download_closes(tickers, period="2mo"):
    if not tickers:
        return {}
    try:
        raw = yf.download(tickers, period=period, progress=False, auto_adjust=False)
    except Exception:
        return {}
    out = {}
    for t in tickers:
        s = _extract_ticker_close(raw, t)
        if s is not None and len(s) >= 2:
            out[t] = s.astype(float)
    return out


# ── CORE MACRO STRIP ───────────────────────────────────────────────────────

def pull(cache_dir, offline, preloaded_closes=None):
    rows = []
    missing = []
    cached_series = {}
    has_preload = preloaded_closes is not None
    preloaded_map = preloaded_closes or {}
    for _, ticker, _ in INSTRUMENTS:
        df = load_price(cache_dir, ticker) if cache_dir else None
        df = clean(df)
        if df is not None:
            cached_series[ticker] = df["Close"].astype(float)
        elif ticker in preloaded_map:
            cached_series[ticker] = preloaded_map[ticker]
        else:
            missing.append(ticker)

    live_series = {}
    if missing and not offline:
        if not has_preload:
            live_series = _batch_download_closes(missing, period="2mo")
        # Only fall back per-ticker if batch network succeeded for other symbols
        if preloaded_map or live_series:
            for ticker in missing:
                if ticker not in live_series:
                    try:
                        df = clean(yf.download(ticker, period="2mo", progress=False, auto_adjust=False))
                        if df is not None:
                            live_series[ticker] = df["Close"].astype(float)
                    except Exception:
                        pass

    for name, ticker, code in INSTRUMENTS:
        closes = cached_series.get(ticker)
        if closes is None:
            closes = live_series.get(ticker)
        if closes is None or len(closes) < 2:
            rows.append(dict(name=name, code=code, price=None, change=None, series=[]))
            continue
        last = float(closes.iloc[-1])
        prev = float(closes.iloc[-2])
        chg = ((last / prev) - 1) * 100 if prev else 0.0
        rows.append(dict(
            name=name,
            code=code,
            price=round(last, 3),
            change=round(chg, 2),
            series=[round(float(x), 3) for x in closes.tail(30)],
        ))
    return rows


# ── MODULE 1: ECONOMIC CALENDAR ────────────────────────────────────────────

def parse_econ_calendar(raw_events, now_local=None):
    now_local = now_local or datetime.now().astimezone()
    today_date = now_local.date()
    parsed = []
    for ev in raw_events or []:
        if (ev.get("country") or "").upper() != "USD":
            continue
        title = (ev.get("title") or "").strip()
        if not title:
            continue
        impact = (ev.get("impact") or "Low").strip()
        date_raw = (ev.get("date") or "").strip()
        dt = None
        day_label = ""
        time_label = ""
        is_today = False
        is_past = False
        sort_key = date_raw
        if date_raw:
            try:
                dt = datetime.fromisoformat(date_raw)
                sort_key = dt.isoformat()
                day_label = dt.strftime("%a %b %d")
                time_label = "ALL DAY" if impact.lower() == "holiday" else dt.strftime("%H:%M ET")
                dt_local = dt.astimezone(now_local.tzinfo)
                is_today = dt_local.date() == today_date
                is_past = dt_local < now_local - timedelta(minutes=15)
            except Exception:
                day_label = date_raw[:10]
        lower_t = title.lower()
        is_fed = any(k in lower_t for k in FED_EVENT_KEYWORDS)
        is_key = (
            impact in ("High", "Medium", "Holiday")
            or is_fed
            or any(k in lower_t for k in KEY_LOW_ECON_KEYWORDS)
        )
        parsed.append({
            "title": title,
            "impact": impact,
            "date_iso": sort_key,
            "day": day_label,
            "time": time_label,
            "forecast": (ev.get("forecast") or "").strip(),
            "previous": (ev.get("previous") or "").strip(),
            "is_today": is_today,
            "is_past": is_past,
            "is_fed": is_fed,
            "is_key": is_key,
        })
    parsed.sort(key=lambda x: x["date_iso"])
    return parsed


def pull_econ_calendar(offline):
    if offline:
        return {"status": "offline", "source": "Offline", "events": []}
    try:
        raw = json.loads(_http_get_bytes(ECON_CALENDAR_URL).decode("utf-8-sig"))
        events = parse_econ_calendar(raw)
        return {"status": "ok", "source": "ForexFactory USD", "events": events}
    except Exception:
        pass
    # Fallback to yfinance economic calendar
    try:
        cal = yf.Calendars()
        df = cal.get_economic_events_calendar(limit=50)
        if df is not None and not df.empty:
            us = df[df["Region"].astype(str).str.upper() == "US"]
            events = []
            for ev_name, row in us.iterrows():
                et = row.get("Event Time")
                dt_str = str(et)[:16] if pd.notna(et) else ""
                events.append({
                    "title": str(ev_name),
                    "impact": "Medium",
                    "date_iso": dt_str,
                    "day": dt_str[:10],
                    "time": dt_str[11:16] + " UTC" if len(dt_str) >= 16 else "",
                    "forecast": "" if pd.isna(row.get("Expected")) else str(row.get("Expected")),
                    "previous": "" if pd.isna(row.get("Last")) else str(row.get("Last")),
                    "is_today": False,
                    "is_past": False,
                    "is_fed": any(k in str(ev_name).lower() for k in FED_EVENT_KEYWORDS),
                    "is_key": True,
                })
            return {"status": "ok", "source": "Yahoo Econ Calendar", "events": events}
    except Exception:
        pass
    return {"status": "error", "source": "Unavailable", "events": []}


# ── MODULE 2: FED WATCH & SPEAKERS ─────────────────────────────────────────

def pull_fed_watch(offline, econ_events=None):
    scheduled = [e for e in (econ_events or []) if e.get("is_fed")]
    if offline:
        return {"status": "offline", "scheduled": scheduled, "releases": []}

    releases = []
    now_utc = datetime.now(timezone.utc)
    for kind, url in FED_FEEDS:
        try:
            items = _parse_rss_xml(_http_get_bytes(url))
            for it in items[:8]:
                releases.append({
                    "kind": kind,
                    "title": it["title"],
                    "link": it["link"],
                    "date": it["pub_dt"].strftime("%b %d") if it["pub_dt"] else "",
                    "age": _relative_age(it["pub_dt"], now_utc),
                    "sort_ts": it["pub_dt"].timestamp() if it["pub_dt"] else 0.0,
                })
        except Exception:
            continue

    releases.sort(key=lambda x: x["sort_ts"], reverse=True)
    # Trim sort_ts before JSON serialization
    clean_releases = [{k: v for k, v in r.items() if k != "sort_ts"} for r in releases[:8]]
    return {
        "status": "ok" if (clean_releases or scheduled) else "empty",
        "scheduled": scheduled,
        "releases": clean_releases,
    }


# ── MODULE 3 & 4: SECTOR HEATMAP + MARKET BREADTH ──────────────────────────

def pull_sectors_and_breadth(cache_dir, offline, preloaded_closes=None):
    sector_tickers = [t for t, _ in SECTOR_ETFS]
    all_etfs = sector_tickers + [t for t in BREADTH_PROXIES if t not in sector_tickers]

    etf_closes = {}
    if preloaded_closes:
        for t in all_etfs:
            if t in preloaded_closes:
                etf_closes[t] = preloaded_closes[t]
    elif not offline:
        etf_closes = _batch_download_closes(all_etfs, period="1mo")
    if cache_dir:
        for t in all_etfs:
            if t not in etf_closes:
                df = clean(load_price(cache_dir, t))
                if df is not None:
                    etf_closes[t] = df["Close"].astype(float)

    sectors = []
    for sym, label in SECTOR_ETFS:
        s = etf_closes.get(sym)
        if s is None or len(s) < 2:
            continue
        last = float(s.iloc[-1])
        prev = float(s.iloc[-2])
        chg_1d = ((last / prev) - 1) * 100 if prev else 0.0
        base_5d = float(s.iloc[-6]) if len(s) >= 6 else float(s.iloc[0])
        chg_5d = ((last / base_5d) - 1) * 100 if base_5d else 0.0
        sectors.append({
            "symbol": sym,
            "name": label,
            "price": round(last, 2),
            "chg_1d": round(chg_1d, 2),
            "chg_5d": round(chg_5d, 2),
        })
    sectors.sort(key=lambda x: x["chg_1d"], reverse=True)

    # Broad market internal spreads
    def _pair_spread(num, den):
        sn, sd = etf_closes.get(num), etf_closes.get(den)
        if sn is None or sd is None or len(sn) < 2 or len(sd) < 2:
            return None
        d1 = ((float(sn.iloc[-1]) / float(sn.iloc[-2]) - 1) - (float(sd.iloc[-1]) / float(sd.iloc[-2]) - 1)) * 100
        n5 = float(sn.iloc[-6]) if len(sn) >= 6 else float(sn.iloc[0])
        d5_base = float(sd.iloc[-6]) if len(sd) >= 6 else float(sd.iloc[0])
        d5 = ((float(sn.iloc[-1]) / n5 - 1) - (float(sd.iloc[-1]) / d5_base - 1)) * 100
        return {"pair": f"{num} / {den}", "chg_1d": round(d1, 2), "chg_5d": round(d5, 2)}

    spreads = []
    for num, den, label in [
        ("RSP", "SPY", "Equal vs Cap Weight"),
        ("IWM", "QQQ", "Small vs Mega Cap"),
        ("HYG", "TLT", "Credit vs Duration"),
    ]:
        sp = _pair_spread(num, den)
        if sp:
            sp["label"] = label
            spreads.append(sp)

    sectors_up = sum(1 for s in sectors if s["chg_1d"] > 0)
    watchlist_breadth = compute_watchlist_breadth(cache_dir)

    return {
        "sectors": sectors,
        "breadth": {
            "sectors_up": sectors_up,
            "sectors_total": len(sectors),
            "spreads": spreads,
            "watchlist": watchlist_breadth,
        },
    }


def compute_watchlist_breadth(cache_dir):
    if not cache_dir:
        return None
    prices_dir = os.path.join(cache_dir, "prices")
    if not os.path.isdir(prices_dir):
        return None
    meta = load_meta(cache_dir) or {}
    tickers = meta.get("tickers") or [
        os.path.basename(p)[:-4]
        for p in sorted(glob.glob(os.path.join(prices_dir, "*.pkl")))
        if not os.path.basename(p).startswith("_")
    ]

    adv = dec = flat = 0
    above_20 = total_20 = 0
    above_50 = total_50 = 0
    above_200 = total_200 = 0

    for t in tickers:
        df = clean(load_price(cache_dir, t))
        if df is None or len(df) < 2:
            continue
        closes = df["Close"].astype(float)
        last = float(closes.iloc[-1])
        prev = float(closes.iloc[-2])
        if last > prev:
            adv += 1
        elif last < prev:
            dec += 1
        else:
            flat += 1

        if len(closes) >= 20:
            total_20 += 1
            if last > float(closes.tail(20).mean()):
                above_20 += 1
        if len(closes) >= 50:
            total_50 += 1
            if last > float(closes.tail(50).mean()):
                above_50 += 1
        if len(closes) >= 200:
            total_200 += 1
            if last > float(closes.tail(200).mean()):
                above_200 += 1

    total = adv + dec + flat
    if total == 0:
        return None

    return {
        "total": total,
        "adv": adv,
        "dec": dec,
        "flat": flat,
        "pct_above_20": round(above_20 / total_20 * 100) if total_20 else None,
        "above_20": above_20,
        "total_20": total_20,
        "pct_above_50": round(above_50 / total_50 * 100) if total_50 else None,
        "above_50": above_50,
        "total_50": total_50,
        "pct_above_200": round(above_200 / total_200 * 100) if total_200 else None,
        "above_200": above_200,
        "total_200": total_200,
    }


# ── MODULE 5: OPTIONS FLOW (FROM LOCAL CACHE) ──────────────────────────────

def _trade_days(df):
    """Exchange-local date of each contract's last trade (NaT if unknown)."""
    if "lastTradeDate" not in df:
        return pd.Series(pd.NaT, index=df.index)
    stamps = pd.to_datetime(df["lastTradeDate"], errors="coerce", utc=True)
    return stamps.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def compute_options_flow(cache_dir):
    if not cache_dir:
        return {"status": "empty", "agg": None, "unusual": [], "notional": [], "by_ticker": []}
    opt_dir = os.path.join(cache_dir, "options")
    if not os.path.isdir(opt_dir):
        return {"status": "empty", "agg": None, "unusual": [], "notional": [], "by_ticker": []}

    meta = load_meta(cache_dir) or {}
    tickers = meta.get("tickers") or [
        os.path.basename(p)[:-4]
        for p in sorted(glob.glob(os.path.join(opt_dir, "*.pkl")))
    ]

    total_call_vol = 0
    total_put_vol = 0
    total_call_oi = 0
    total_put_oi = 0
    unusual_rows = []
    notional_rows = []
    by_ticker = []

    loaded = {sym: load_options(cache_dir, sym) for sym in tickers}
    # Yahoo's volume belongs to the day a contract last traded, which can be
    # months ago. Only the newest session in the snapshot counts as flow.
    days = [
        _trade_days(df).max()
        for data in loaded.values() if data
        for sides in (data.get("chains") or {}).values()
        for df in (sides.get("calls"), sides.get("puts"))
        if df is not None and len(df)
    ]
    session = max((d for d in days if pd.notna(d)), default=None)

    for sym in tickers:
        data = loaded[sym]
        if not data or not data.get("chains"):
            continue
        spot = _safe_float(data.get("spot"))
        t_cvol = t_pvol = t_coi = t_poi = 0
        for exp, sides in data["chains"].items():
            for side_key, side_label in (("calls", "CALL"), ("puts", "PUT")):
                df = sides.get(side_key)
                if df is None or len(df) == 0:
                    continue
                vols = pd.to_numeric(df.get("volume"), errors="coerce").fillna(0.0)
                if session is not None:
                    vols = vols.where(_trade_days(df) == session, 0.0)
                ois = pd.to_numeric(df.get("openInterest"), errors="coerce").fillna(0.0)
                bids = pd.to_numeric(df.get("bid"), errors="coerce").fillna(0.0)
                asks = pd.to_numeric(df.get("ask"), errors="coerce").fillna(0.0)
                lasts = pd.to_numeric(df.get("lastPrice"), errors="coerce").fillna(0.0)
                strikes = pd.to_numeric(df.get("strike"), errors="coerce").fillna(0.0)
                ivs = pd.to_numeric(df.get("impliedVolatility"), errors="coerce").fillna(0.0)

                s_vol = int(vols.sum())
                s_oi = int(ois.sum())
                if side_label == "CALL":
                    t_cvol += s_vol
                    t_coi += s_oi
                else:
                    t_pvol += s_vol
                    t_poi += s_oi

                mids = ((bids + asks) / 2.0).where((bids > 0) & (asks > 0), lasts)
                # Filter rows with meaningful volume for contract-level flow
                active_idx = vols[vols >= 100].index
                for idx in active_idx:
                    v = int(vols.at[idx])
                    oi = int(ois.at[idx])
                    mid = float(mids.at[idx])
                    strike = float(strikes.at[idx])
                    iv = float(ivs.at[idx]) * 100.0
                    if mid < 0.15 or strike <= 0:
                        continue
                    notional = v * mid * 100.0
                    ratio = v / oi if oi >= 25 else None
                    row = {
                        "ticker": sym,
                        "side": side_label,
                        "strike": round(strike, 2),
                        "exp": exp,
                        "vol": v,
                        "oi": oi,
                        "vol_oi": round(ratio, 2) if ratio is not None else None,
                        "mid": round(mid, 2),
                        "notional": round(notional),
                        "iv": round(iv, 1) if 1.0 <= iv <= 500.0 else None,
                    }
                    notional_rows.append(row)
                    if v >= 200 and ratio is not None and ratio >= 1.25:
                        unusual_rows.append(row)

        total_call_vol += t_cvol
        total_put_vol += t_pvol
        total_call_oi += t_coi
        total_put_oi += t_poi
        tot_v = t_cvol + t_pvol
        if tot_v > 0:
            by_ticker.append({
                "ticker": sym,
                "spot": round(spot, 2) if spot else None,
                "call_vol": t_cvol,
                "put_vol": t_pvol,
                "total_vol": tot_v,
                "pc_vol": round(t_pvol / t_cvol, 2) if t_cvol > 0 else None,
                "pc_oi": round(t_poi / t_coi, 2) if t_coi > 0 else None,
            })

    unusual_rows.sort(key=lambda r: (r["vol_oi"] or 0, r["notional"]), reverse=True)
    notional_rows.sort(key=lambda r: r["notional"], reverse=True)
    by_ticker.sort(key=lambda r: r["total_vol"], reverse=True)

    tot_vol = total_call_vol + total_put_vol
    agg = {
        "call_vol": total_call_vol,
        "put_vol": total_put_vol,
        "total_vol": tot_vol,
        "pc_vol": round(total_put_vol / total_call_vol, 2) if total_call_vol > 0 else None,
        "pc_oi": round(total_put_oi / total_call_oi, 2) if total_call_oi > 0 else None,
        "call_pct": round(total_call_vol / tot_vol * 100, 1) if tot_vol > 0 else 50.0,
        "tickers_scanned": len(by_ticker),
    } if tot_vol > 0 else None

    return {
        "status": "ok" if agg else "empty",
        "agg": agg,
        "unusual": unusual_rows[:12],
        "notional": notional_rows[:12],
        "by_ticker": by_ticker[:12],
    }


# ── MODULE 6: EARNINGS RADAR ───────────────────────────────────────────────

def pull_earnings_radar(cache_dir, offline):
    watchlist_rows = []
    etf_count = 0
    if cache_dir:
        ern_dir = os.path.join(cache_dir, "earnings")
        meta = load_meta(cache_dir) or {}
        tickers = meta.get("tickers") or (
            [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(ern_dir, "*.json")))]
            if os.path.isdir(ern_dir) else []
        )
        for sym in tickers:
            dte, dt = load_earnings(cache_dir, sym)
            if dte is not None and dt:
                if dte <= 7:
                    risk = "IMMINENT"
                elif dte <= 14:
                    risk = "CAUTION"
                elif dte <= 35:
                    risk = "WINDOW"
                else:
                    risk = "CLEAN"
                watchlist_rows.append({
                    "ticker": sym,
                    "dte": int(dte),
                    "date": dt,
                    "risk": risk,
                })
            else:
                etf_count += 1
        watchlist_rows.sort(key=lambda r: (r["dte"], r["ticker"]))

    market_rows = []
    market_status = "offline" if offline else "ok"
    if not offline:
        try:
            today = datetime.now().date()
            end = today + timedelta(days=7)
            cal = yf.Calendars(start=today.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
            df = cal.get_earnings_calendar(filter_most_active=False, market_cap=500_000_000, limit=25)
            if df is not None and not df.empty:
                for sym, row in df.iterrows():
                    sym_str = str(sym).strip().upper()
                    # Skip 5-letter OTC foreign ordinaries/ADRs (e.g. CYTOF, OCLCF)
                    if len(sym_str) == 5 and sym_str.endswith(("F", "Y")):
                        continue
                    ev_dt = row.get("Event Start Date")
                    dt_str = str(ev_dt)[:10] if pd.notna(ev_dt) else ""
                    mcap = _safe_float(row.get("Marketcap") if "Marketcap" in df.columns else row.get("Market Cap (Intraday)"))
                    eps = _safe_float(row.get("EPS Estimate"))
                    comp = row.get("Company") if "Company" in df.columns else row.get("Company Name")
                    timing = str(row.get("Timing") or "").strip()
                    if timing.lower() == "nan":
                        timing = ""
                    market_rows.append({
                        "ticker": sym_str,
                        "company": "" if pd.isna(comp) else str(comp)[:34],
                        "date": dt_str,
                        "timing": timing,
                        "mcap_b": round(mcap / 1e9, 1) if mcap else None,
                        "eps_est": round(eps, 2) if eps is not None else None,
                    })
                market_rows.sort(key=lambda r: (r["date"], -(r["mcap_b"] or 0)))
        except Exception:
            market_status = "error"

    nearest_dte = watchlist_rows[0]["dte"] if watchlist_rows else None
    return {
        "watchlist": watchlist_rows,
        "etf_or_none": etf_count,
        "nearest_dte": nearest_dte,
        "market": market_rows[:14],
        "market_status": market_status,
    }


# ── MODULE 7: HEADLINE TAPE ────────────────────────────────────────────────

def classify_headline(title, default_cat, watchlist_tickers):
    low = title.lower()
    matched_tickers = []
    for sym in watchlist_tickers:
        if re.search(rf"\b{re.escape(sym)}\b", title):
            matched_tickers.append(sym)
            continue
        for alias in TICKER_ALIASES.get(sym, ()):
            if re.search(rf"\b{re.escape(alias)}\b", low):
                matched_tickers.append(sym)
                break

    if any(k in low for k in ("fed ", "federal reserve", "fomc", "powell", "rate hike", "rate cut", "central bank", "pce", "cpi", "inflation", "gdp", "treasury", "yield", "jobs", "payroll")):
        cat = "MACRO/FED"
    elif any(k in low for k in ("earnings", "revenue", "guidance", "quarterly", "beats", "misses")):
        cat = "EARNINGS"
    elif any(k in low for k in ("oil", "crude", "brent", "iran", "hormuz", "war", "tariff", "sanction", "china", "geopolit")):
        cat = "GEO/ENERGY"
    elif any(k in low for k in ("ai ", "chip", "nvidia", "anthropic", "openai", "semiconductor", "cloud", "nasdaq-100")):
        cat = "AI/TECH"
    else:
        cat = "MACRO/FED" if default_cat == "MACRO" else "MARKETS"

    return cat, matched_tickers[:3]


def pull_headline_tape(offline, watchlist_tickers=None):
    if offline:
        return {"status": "offline", "items": []}
    watchlist_tickers = list(watchlist_tickers or [])
    now_utc = datetime.now(timezone.utc)
    raw_items = []
    for source, default_cat, url in HEADLINE_FEEDS:
        try:
            for it in _parse_rss_xml(_http_get_bytes(url))[:14]:
                raw_items.append((source, default_cat, it))
        except Exception:
            continue

    seen = set()
    merged = []
    for source, default_cat, it in raw_items:
        norm = re.sub(r"[^a-z0-9]+", "", it["title"].lower())[:64]
        if not norm or norm in seen:
            continue
        seen.add(norm)
        cat, tickers = classify_headline(it["title"], default_cat, watchlist_tickers)
        ts = it["pub_dt"].timestamp() if it["pub_dt"] else 0.0
        merged.append({
            "source": source,
            "category": cat,
            "tickers": tickers,
            "title": it["title"],
            "link": it["link"],
            "age": _relative_age(it["pub_dt"], now_utc),
            "sort_ts": ts,
        })

    merged.sort(key=lambda x: x["sort_ts"], reverse=True)
    clean_items = [{k: v for k, v in m.items() if k != "sort_ts"} for m in merged[:24]]
    return {"status": "ok" if clean_items else "error", "items": clean_items}


# ── ORCHESTRATION ──────────────────────────────────────────────────────────

def collect_intel(macro_cache_dir, local_cache_dir, offline):
    meta = load_meta(local_cache_dir) if local_cache_dir else None
    watchlist_tickers = (meta or {}).get("tickers") or []

    # Single thread-safe yfinance batch for macro + sector + breadth ETFs,
    # run concurrently alongside independent requests/local jobs.
    all_yf_tickers = list(dict.fromkeys(
        [t for _, t, _ in INSTRUMENTS]
        + [t for t, _ in SECTOR_ETFS]
        + BREADTH_PROXIES
    ))

    with ThreadPoolExecutor(max_workers=6) as pool:
        f_yf = pool.submit(_batch_download_closes, all_yf_tickers, "2mo") if not offline else None
        f_econ = pool.submit(pull_econ_calendar, offline)
        f_fed = pool.submit(pull_fed_watch, offline, None)
        f_flow = pool.submit(compute_options_flow, local_cache_dir)
        f_ern = pool.submit(pull_earnings_radar, local_cache_dir, offline)
        f_news = pool.submit(pull_headline_tape, offline, watchlist_tickers)

        preloaded = f_yf.result() if f_yf else {}
        econ = f_econ.result()
        fed = f_fed.result()
        flow = f_flow.result()
        earnings = f_ern.result()
        headlines = f_news.result()

    fed["scheduled"] = [e for e in (econ.get("events") or []) if e.get("is_fed")]
    if fed["scheduled"] and fed["status"] == "empty":
        fed["status"] = "ok"

    macro_rows = pull(macro_cache_dir, offline, preloaded_closes=preloaded)
    sec_breadth = pull_sectors_and_breadth(local_cache_dir, offline, preloaded_closes=preloaded)

    return {
        "macro": macro_rows,
        "econ": econ,
        "fed": fed,
        "sectors": sec_breadth["sectors"],
        "breadth": sec_breadth["breadth"],
        "flow": flow,
        "earnings": earnings,
        "headlines": headlines,
        "cache_date": os.path.basename(local_cache_dir) if local_cache_dir else None,
        "cache_tickers": len(watchlist_tickers),
    }


# ── HTML / CSS / JS TEMPLATE ───────────────────────────────────────────────

def _safe_json(obj):
    return json.dumps(obj).replace("</", "<\\/")


def _base_page(intel, timestamp, source):
    template = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Morning Briefing</title><style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Michroma&family=Space+Grotesk:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
:root{--ink:#05060d;--panel:rgba(10,14,28,.83);--line:rgba(83,224,255,.22);--cyan:#63e7ff;--violet:#aa7dff;--hot:#ff4dba;--lime:#b7ff64;--amber:#f4c96b;--muted:#74819f;--white:#edf6ff}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--ink);color:var(--white);font-family:'DM Mono',monospace;min-height:100vh}
body:before{content:'';position:fixed;inset:0;pointer-events:none;background:linear-gradient(rgba(99,231,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(99,231,255,.025) 1px,transparent 1px),radial-gradient(ellipse at 77% -10%,#302061 0%,transparent 42%),radial-gradient(ellipse at 8% 100%,#082e45 0%,transparent 43%);background-size:42px 42px,42px 42px,auto,auto}
body:after{content:'';position:fixed;inset:0;pointer-events:none;opacity:.13;background:repeating-linear-gradient(0deg,transparent 0 3px,rgba(255,255,255,.035) 4px)}
.wrap{position:relative;max-width:1500px;margin:auto;padding:22px 26px 38px}
header{display:flex;justify-content:space-between;align-items:flex-start;border-bottom:1px solid var(--line);padding-bottom:20px;margin-bottom:18px;gap:20px}
.eyebrow{color:var(--cyan);font-size:10px;letter-spacing:2.2px;margin-bottom:8px}
h1{font:400 clamp(25px,4vw,44px) 'Michroma',sans-serif;letter-spacing:-2px;margin:0;text-shadow:0 0 24px rgba(99,231,255,.38)}
h1 span{color:var(--hot)}
.meta{text-align:right;color:var(--muted);font-size:10px;line-height:1.9}
.pulse{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--lime);box-shadow:0 0 12px var(--lime);margin-right:6px}
.status{display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:rgba(99,231,255,.06);border:1px solid var(--line);padding:8px 10px;margin-bottom:18px;font-size:10px;color:#a4b6d6}
.status b,h2{color:var(--cyan)}
.nav{display:flex;flex-wrap:wrap;gap:6px;margin-left:8px}
.nav a{color:#9fd7dc;text-decoration:none;border:1px solid rgba(0,190,201,.32);padding:4px 8px;font-size:9px;letter-spacing:1px;text-transform:uppercase;background:rgba(0,112,139,.12);transition:.15s}
.nav a:hover{border-color:rgba(114,230,237,.8);color:#e2ffff;background:rgba(0,166,184,.24)}
button{font:inherit;letter-spacing:1px;color:var(--cyan);background:rgba(99,231,255,.06);border:1px solid var(--line);padding:8px 10px;cursor:pointer;transition:.15s}
button:hover{border-color:rgba(114,230,237,.85);background:rgba(0,166,184,.24)}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:12px}
.card{grid-column:span 3;position:relative;min-height:170px;overflow:hidden;padding:16px;background:linear-gradient(135deg,rgba(20,27,49,.86),rgba(5,8,19,.88));border:1px solid var(--line);box-shadow:inset 0 1px rgba(255,255,255,.04),0 18px 40px rgba(0,0,0,.24);transition:.18s}
.card:hover{transform:translateY(-3px);border-color:rgba(99,231,255,.55)}
.card:before{content:attr(data-code);position:absolute;right:-4px;top:2px;font:48px 'Michroma';color:rgba(99,231,255,.045);letter-spacing:-5px}
.label{font-size:10px;color:var(--muted);letter-spacing:1.2px;text-transform:uppercase;position:relative}
.ticker{color:var(--cyan);margin-left:5px;font-size:9px}
.price{font:500 28px 'Space Grotesk',sans-serif;letter-spacing:-1px;margin-top:22px;position:relative}
.change{font-size:12px;margin-top:2px;position:relative}
.up{color:var(--lime)}.down{color:var(--hot)}.flat{color:var(--muted)}.warn{color:var(--amber)}
canvas{position:absolute;left:12px;bottom:12px;width:calc(100% - 24px);height:42px}
.dock{display:grid;grid-template-columns:1fr;gap:10px;margin-top:12px}
.bay-row{display:grid;grid-template-columns:1.35fr 1fr;gap:10px;margin-top:10px}
.bay-row.full{grid-template-columns:1fr}
.module{min-height:140px;padding:18px 20px;background:var(--panel);border:1px solid var(--line);position:relative}
.mod-head{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap}
h2{font:500 11px 'Michroma';letter-spacing:1px;margin:0}
.mod-sub{font-size:9px;color:var(--muted);letter-spacing:1.2px;text-transform:uppercase}
.tabs{display:flex;gap:5px;flex-wrap:wrap}
.tab{font:10px 'DM Mono',monospace;padding:4px 9px;border:1px solid rgba(0,190,201,.34);background:rgba(0,95,118,.15);color:#98cad0;cursor:pointer;letter-spacing:.7px;text-transform:uppercase}
.tab.active,.tab:hover{border-color:#6de5eb;background:rgba(0,178,196,.28);color:#e4ffff}
.readout{font:15px/1.6 'Space Grotesk',sans-serif;color:#c7d7ee;margin:0}
.readout b{color:var(--white)}
.alert-strip{margin-top:11px;display:flex;flex-wrap:wrap;gap:8px}
.pill{display:inline-flex;align-items:center;gap:6px;padding:4px 9px;font-size:10px;border:1px solid rgba(0,190,201,.38);background:rgba(0,125,146,.16);color:#c7eef0}
.pill.high{border-color:rgba(225,128,114,.65);background:rgba(225,128,114,.14);color:#ffd5ce}
.pill.amber{border-color:rgba(244,201,107,.6);background:rgba(244,201,107,.12);color:#fce3a4}
.pill.good{border-color:rgba(137,216,201,.6);background:rgba(137,216,201,.13);color:#c8f4eb}
.tbl{width:100%;border-collapse:collapse;font-size:11px}
.tbl th{text-align:left;font-size:9px;letter-spacing:1.3px;text-transform:uppercase;color:var(--muted);padding:0 6px 7px 0;border-bottom:1px solid rgba(0,181,202,.25);font-weight:500}
.tbl th.r,.tbl td.r{text-align:right}
.tbl td{padding:7px 6px 7px 0;border-bottom:1px solid rgba(0,181,202,.1);vertical-align:middle}
.tbl tr:last-child td{border-bottom:0}
.tbl tr.past{opacity:.48}
.tbl tr.today td:first-child{color:#73e7e8;font-weight:500}
.badge{display:inline-block;padding:2px 6px;font-size:9px;letter-spacing:.9px;text-transform:uppercase;border:1px solid rgba(114,230,237,.35);color:#9de3e8;background:rgba(0,126,146,.18)}
.badge.high,.badge.put,.badge.imminent{border-color:rgba(225,128,114,.7);color:#ffcdc5;background:rgba(225,128,114,.18)}
.badge.med,.badge.caution{border-color:rgba(244,201,107,.65);color:#ffe4a3;background:rgba(244,201,107,.15)}
.badge.holiday,.badge.window{border-color:rgba(114,230,237,.6);color:#bff7fa;background:rgba(0,162,182,.2)}
.badge.low,.badge.clean{border-color:rgba(100,140,161,.45);color:#9ab9c8;background:rgba(100,140,161,.12)}
.badge.call{border-color:rgba(137,216,201,.7);color:#c2f7ec;background:rgba(137,216,201,.17)}
.heat-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:7px}
.tile{padding:10px 11px;border:1px solid rgba(0,190,201,.28);position:relative;overflow:hidden;min-height:76px;display:flex;flex-direction:column;justify-content:space-between}
.tile-top{display:flex;justify-content:space-between;align-items:baseline;gap:4px}
.tile-sym{font:600 14px 'Space Grotesk',sans-serif;color:#eefeff;letter-spacing:.3px}
.tile-name{font-size:9px;color:#9cc2cc;letter-spacing:.6px;text-transform:uppercase}
.tile-chg{font:600 17px 'Space Grotesk',sans-serif;margin-top:4px}
.tile-sub{font-size:9px;color:#8cb2be;display:flex;justify-content:space-between}
.meter-list{display:flex;flex-direction:column;gap:10px}
.meter-row{display:flex;flex-direction:column;gap:4px}
.meter-lbl{display:flex;justify-content:space-between;font-size:10px;color:#b2d7de}
.bar{height:7px;background:rgba(2,18,32,.9);border:1px solid rgba(0,181,202,.25);position:relative;overflow:hidden}
.bar > i{display:block;height:100%;background:linear-gradient(90deg,#259cb0,#89d8c9)}
.bar.split{display:flex}
.bar.split .c{background:#89d8c9}.bar.split .p{background:#e18072}
.spread-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:7px;margin-top:12px}
.sp-box{padding:9px 10px;border:1px solid rgba(0,181,202,.24);background:rgba(2,16,29,.65)}
.sp-pair{font-size:10px;color:#72e6ed;letter-spacing:.8px}
.sp-lbl{font-size:9px;color:var(--muted);margin-top:2px}
.sp-val{font:600 16px 'Space Grotesk',sans-serif;margin-top:5px}
.feed-list{display:flex;flex-direction:column;gap:8px;max-height:335px;overflow-y:auto;padding-right:4px}
.feed-item{display:flex;gap:10px;align-items:flex-start;padding:8px 10px;border:1px solid rgba(0,181,202,.16);background:rgba(2,16,28,.55);transition:.15s}
.feed-item:hover{border-color:rgba(114,230,237,.5);background:rgba(5,31,48,.75)}
.feed-meta{flex:0 0 112px;display:flex;flex-direction:column;gap:4px}
.feed-age{font-size:9px;color:var(--muted)}
.feed-body{flex:1;min-width:0}
.feed-link{color:#dcf6f6;text-decoration:none;font:500 13px/1.38 'Space Grotesk',sans-serif;display:block}
.feed-link:hover{color:#73e7e8}
.tag-row{display:flex;flex-wrap:wrap;gap:4px;margin-top:5px}
.tchip{font-size:9px;padding:1px 5px;border:1px solid rgba(114,230,237,.45);color:#73e7e8;background:rgba(0,165,185,.15)}
.subhead{font-size:9px;letter-spacing:1.6px;text-transform:uppercase;color:#67d2d7;margin:10px 0 6px}
.subhead:first-child{margin-top:0}
.empty{font-size:11px;color:var(--muted);padding:10px 0}
.flow-summary{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:10px;flex-wrap:wrap;font-size:11px;color:#b2d7de}
.scroll-box{max-height:310px;overflow-y:auto;padding-right:3px}
footer{color:#56617c;font-size:9px;letter-spacing:.5px;margin-top:16px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
@media(max-width:980px){.bay-row{grid-template-columns:1fr}.heat-grid{grid-template-columns:repeat(3,1fr)}.spread-grid{grid-template-columns:1fr}}
@media(max-width:800px){.wrap{padding:16px}header{display:block}.meta{text-align:left;margin-top:16px}.card{grid-column:span 6}.heat-grid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:440px){.card{grid-column:span 12}}
</style></head><body><main class="wrap">
<header>
  <div><div class="eyebrow">OPTIONS INTEL // PRE-MARKET CONSOLE</div><h1>MORNING <span>BRIEFING</span></h1></div>
  <div class="meta"><span class="pulse"></span>SYSTEM READY<br>__TIME__<br>__SOURCE__</div>
</header>
<div class="status">
  <b>MARKET FIELD</b>
  <span>Live snapshot + 7 intel modules online.</span>
  <nav class="nav">
    <a href="#sec-econ">Calendar</a>
    <a href="#sec-fed">Fed</a>
    <a href="#sec-sectors">Sectors</a>
    <a href="#sec-breadth">Breadth</a>
    <a href="#sec-flow">Options Flow</a>
    <a href="#sec-earnings">Earnings</a>
    <a href="#sec-headlines">Headlines</a>
  </nav>
  <div style="margin-left:auto;display:flex;align-items:center;gap:8px">
    <span id="chord-readout" class="pill" style="display:none"></span>
    <button id="music">▶ START JUNO ARP</button>
  </div>
</div>
<section id="cards" class="grid"></section>
<section class="dock">
  <article class="module">
    <div class="mod-head"><h2>01 // OPENING POSTURE</h2><span class="mod-sub" id="posture-meta"></span></div>
    <p class="readout" id="posture">Calibrating the overnight field…</p>
    <div class="alert-strip" id="posture-pills"></div>
  </article>
</section>

<section class="bay-row">
  <article class="module" id="sec-econ">
    <div class="mod-head">
      <div><h2>02 // ECONOMIC CALENDAR</h2><div class="mod-sub" id="econ-sub"></div></div>
      <div class="tabs"><button class="tab active" data-econ="key">Key USD</button><button class="tab" data-econ="all">All USD</button></div>
    </div>
    <div class="scroll-box" id="econ-body"></div>
  </article>
  <article class="module" id="sec-fed">
    <div class="mod-head">
      <div><h2>03 // FED WATCH &amp; SPEAKERS</h2><div class="mod-sub">FEDERALRESERVE.GOV // FOMC &amp; SPEECHES</div></div>
    </div>
    <div class="scroll-box" id="fed-body"></div>
  </article>
</section>

<section class="bay-row">
  <article class="module" id="sec-sectors">
    <div class="mod-head">
      <div><h2>04 // SECTOR HEATMAP</h2><div class="mod-sub">11 S&amp;P 500 SPDR SECTORS</div></div>
      <div class="tabs"><button class="tab active" data-sec="1d">1D %</button><button class="tab" data-sec="5d">5D %</button></div>
    </div>
    <div class="heat-grid" id="sector-body"></div>
  </article>
  <article class="module" id="sec-breadth">
    <div class="mod-head">
      <div><h2>05 // MARKET BREADTH</h2><div class="mod-sub" id="breadth-sub">INTERNALS &amp; WATCHLIST TREND</div></div>
    </div>
    <div id="breadth-body"></div>
  </article>
</section>

<section class="bay-row">
  <article class="module" id="sec-flow">
    <div class="mod-head">
      <div><h2>06 // OPTIONS FLOW</h2><div class="mod-sub" id="flow-sub">CACHED WATCHLIST CHAINS</div></div>
      <div class="tabs">
        <button class="tab active" data-flow="unusual">Unusual Vol/OI</button>
        <button class="tab" data-flow="notional">Top Notional $</button>
        <button class="tab" data-flow="ticker">By Ticker P/C</button>
      </div>
    </div>
    <div id="flow-summary"></div>
    <div class="scroll-box" id="flow-body"></div>
  </article>
  <article class="module" id="sec-earnings">
    <div class="mod-head">
      <div><h2>07 // EARNINGS RADAR</h2><div class="mod-sub" id="ern-sub"></div></div>
      <div class="tabs">
        <button class="tab active" data-ern="watchlist">Watchlist</button>
        <button class="tab" data-ern="market">Market (7d)</button>
      </div>
    </div>
    <div class="scroll-box" id="ern-body"></div>
  </article>
</section>

<section class="bay-row full">
  <article class="module" id="sec-headlines">
    <div class="mod-head">
      <div><h2>08 // HEADLINE TAPE</h2><div class="mod-sub">MARKETWATCH + CNBC MARKETS / ECONOMY / TOP NEWS</div></div>
      <div class="tabs">
        <button class="tab active" data-news="ALL">All</button>
        <button class="tab" data-news="MACRO/FED">Macro / Fed</button>
        <button class="tab" data-news="GEO/ENERGY">Geo / Energy</button>
        <button class="tab" data-news="AI/TECH">AI / Tech</button>
        <button class="tab" data-news="WATCHLIST">Watchlist</button>
      </div>
    </div>
    <div class="feed-list" id="news-body"></div>
  </article>
</section>

<footer><span>COMMAND CENTER // v1.0 // ALL 7 INTEL MODULES ONLINE</span><span>Click START JUNO ARP for the Juno-60 cinematic arpeggiator</span></footer>
</main><script>
const intel = __DATA__;
const rows = intel.macro || [];

function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function safeHref(u){return typeof u==='string'&&/^https?:\/\//i.test(u)?u:'#'}
function money(n){if(n===null||n===undefined)return '—';return n.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}
function fmtInt(n){if(n===null||n===undefined)return '—';return Math.round(n).toLocaleString()}
function fmtNotional(n){if(!n)return '—';if(n>=1e6)return '$'+(n/1e6).toFixed(2)+'M';if(n>=1e3)return '$'+(n/1e3).toFixed(0)+'K';return '$'+Math.round(n)}
function fmtChg(v){if(v===null||v===undefined)return '—';return (v>=0?'+':'')+v.toFixed(2)+'%'}

function spark(c,s,up){
  if(!s||s.length<2)return;
  let x=c.getContext('2d'),w=c.width=c.clientWidth*devicePixelRatio,h=c.height=c.clientHeight*devicePixelRatio,lo=Math.min(...s),hi=Math.max(...s),p=(hi-lo)*.14||1;
  x.scale(devicePixelRatio,devicePixelRatio);w=c.clientWidth;h=c.clientHeight;
  x.beginPath();
  s.forEach((v,i)=>{let a=i*w/(s.length-1),b=h-(v-lo+p)/(hi-lo+2*p)*h;i?x.lineTo(a,b):x.moveTo(a,b)});
  x.strokeStyle=up?'#89d8c9':'#e18072';x.lineWidth=1.5;x.shadowBlur=8;x.shadowColor=x.strokeStyle;x.stroke();
}

// ── HERO MACRO CARDS ──
const cards=document.querySelector('#cards');
rows.forEach(r=>{
  let t=r.change===null?'flat':r.change>=0?'up':'down',e=document.createElement('article');
  e.className='card';e.dataset.code=r.code;
  e.innerHTML=`<div class="label">${esc(r.name)}<span class="ticker">${esc(r.code)}</span></div><div class="price">${money(r.price)}</div><div class="change ${t}">${r.change===null?'NO DATA':(r.change>=0?'▲ +':'▼ ')+Math.abs(r.change).toFixed(2)+'%'}</div><canvas></canvas>`;
  cards.append(e);
  spark(e.querySelector('canvas'),r.series,(r.change||0)>=0);
});

// ── 01 // OPENING POSTURE ──
(() => {
  const v=rows.find(x=>x.code==='VIX'),s=rows.find(x=>x.code==='SPX'),y=rows.find(x=>x.code==='TNX'),o=rows.find(x=>x.code==='WTI');
  const wl=intel.breadth?.watchlist, secs=intel.sectors||[];
  const nextHigh=(intel.econ?.events||[]).find(e=>!e.is_past&&(e.impact==='High'||e.impact==='Holiday'));
  const parts=[];
  if(v&&v.price!==null){
    const regime=v.price<16?'Volatility is compressed—favor selective entries and disciplined strikes.':v.price<20?'Risk appetite is relatively calm—constructive tape for defined-risk premium.':'Volatility is elevated—size risk with care and keep width defensive.';
    parts.push(`<b>${regime}</b> VIX sits at <b>${money(v.price)}</b>${s?.change!==null?`, S&amp;P 500 is <span class="${s.change>=0?'up':'down'}">${s.change>=0?'up':'down'} ${Math.abs(s.change).toFixed(2)}%</span> at ${money(s.price)}`:''}${y?.price!==null?`, and the 10-year yield is at <b class="${y.price>=5?'down':''}">${money(y.price)}%</b>`:''}${o?.price!==null?` with WTI at $${money(o.price)}`:''}.`);
  } else {
    parts.push('Macro snapshot was unavailable (offline mode or feed timeout).');
  }
  if(secs.length>=2){
    const lead=secs[0], lag=secs[secs.length-1];
    parts.push(` Sector leadership: <b class="up">${esc(lead.symbol)} ${fmtChg(lead.chg_1d)}</b> vs laggard <b class="down">${esc(lag.symbol)} ${fmtChg(lag.chg_1d)}</b> (${intel.breadth.sectors_up}/${intel.breadth.sectors_total} sectors green).`);
  }
  document.querySelector('#posture').innerHTML=parts.join('');
  document.querySelector('#posture-meta').textContent=intel.cache_date?`CACHE ${intel.cache_date} // ${intel.cache_tickers} TICKERS`:'LIVE TELEMETRY';

  const pills=[];
  if(nextHigh) pills.push(`<span class="pill ${nextHigh.impact==='High'?'high':'amber'}">NEXT ${esc(nextHigh.impact.toUpperCase())}: ${esc(nextHigh.title)} (${esc(nextHigh.day)} ${esc(nextHigh.time)})</span>`);
  if(y&&y.price>=5.0) pills.push(`<span class="pill high">10Y YIELD ≥ 5.00% WATCH (${money(y.price)}%)</span>`);
  if(wl&&wl.pct_above_50!==null) pills.push(`<span class="pill">WATCHLIST >50MA: ${wl.pct_above_50}% (${wl.adv}↑ / ${wl.dec}↓)</span>`);
  if(intel.flow?.agg?.pc_vol) pills.push(`<span class="pill">OPTIONS P/C VOL: ${intel.flow.agg.pc_vol.toFixed(2)}</span>`);
  if(intel.earnings?.nearest_dte!==null&&intel.earnings?.nearest_dte!==undefined){
    const d=intel.earnings.nearest_dte;
    const cls=d<=7?'high':d<=14?'amber':'good';
    pills.push(`<span class="pill ${cls}">NEAREST WL EARNINGS: ${d}d (${esc(intel.earnings.watchlist[0].ticker)})</span>`);
  }
  document.querySelector('#posture-pills').innerHTML=pills.join('');
})();

// ── 02 // ECONOMIC CALENDAR ──
let econMode='key';
function renderEcon(){
  const evs=intel.econ?.events||[];
  document.querySelector('#econ-sub').textContent=`${(intel.econ?.source||'USD CALENDAR').toUpperCase()} // ${evs.length} USD EVENTS THIS WEEK`;
  const list=econMode==='key'?evs.filter(e=>e.is_key):evs;
  const el=document.querySelector('#econ-body');
  if(!list.length){el.innerHTML=`<div class="empty">${intel.econ?.status==='offline'?'Offline mode — live calendar skipped.':'No scheduled USD economic releases found.'}</div>`;return}
  el.innerHTML=`<table class="tbl"><thead><tr><th>When</th><th>Impact</th><th>Release</th><th class="r">Fcst</th><th class="r">Prev</th></tr></thead><tbody>`+
    list.map(e=>{
      const ic=e.impact==='High'?'high':e.impact==='Medium'?'med':e.impact==='Holiday'?'holiday':'low';
      const rc=(e.is_past?'past ':'')+(e.is_today?'today':'');
      return `<tr class="${rc}"><td>${esc(e.day)} <span style="color:var(--muted)">${esc(e.time)}</span></td><td><span class="badge ${ic}">${esc(e.impact)}</span></td><td>${esc(e.title)}</td><td class="r">${esc(e.forecast||'—')}</td><td class="r">${esc(e.previous||'—')}</td></tr>`;
    }).join('')+`</tbody></table>`;
}
document.querySelectorAll('[data-econ]').forEach(b=>b.onclick=()=>{
  econMode=b.dataset.econ;
  document.querySelectorAll('[data-econ]').forEach(x=>x.classList.toggle('active',x===b));
  renderEcon();
});
renderEcon();

// ── 03 // FED WATCH & SPEAKERS ──
(() => {
  const fed=intel.fed||{};
  const sched=fed.scheduled||[], rel=fed.releases||[];
  let html='<div class="subhead">Scheduled This Week</div>';
  if(sched.length){
    html+=`<table class="tbl"><tbody>`+sched.map(e=>`<tr><td>${esc(e.day)} ${esc(e.time)}</td><td><span class="badge ${e.impact==='High'?'high':'med'}">${esc(e.impact)}</span></td><td>${esc(e.title)}</td></tr>`).join('')+`</tbody></table>`;
  } else {
    html+=`<div class="empty">No scheduled FOMC decision or Fed speakers on this week’s calendar.</div>`;
  }
  html+='<div class="subhead">Latest Official Releases &amp; Speeches</div>';
  if(rel.length){
    html+=`<div class="feed-list" style="max-height:210px">`+rel.map(r=>`
      <div class="feed-item">
        <div class="feed-meta"><span class="badge ${r.kind==='FOMC'?'high':'med'}">${esc(r.kind)}</span><span class="feed-age">${esc(r.date)} · ${esc(r.age)}</span></div>
        <div class="feed-body"><a class="feed-link" href="${safeHref(r.link)}" target="_blank" rel="noopener">${esc(r.title)}</a></div>
      </div>`).join('')+`</div>`;
  } else {
    html+=`<div class="empty">${fed.status==='offline'?'Offline mode — Federal Reserve RSS skipped.':'No recent Fed releases available.'}</div>`;
  }
  document.querySelector('#fed-body').innerHTML=html;
})();

// ── 04 // SECTOR HEATMAP ──
let secMode='1d';
function renderSectors(){
  const raw=[...(intel.sectors||[])];
  const key=secMode==='1d'?'chg_1d':'chg_5d';
  raw.sort((a,b)=>b[key]-a[key]);
  const el=document.querySelector('#sector-body');
  if(!raw.length){el.innerHTML='<div class="empty">Sector ETF data unavailable.</div>';return}
  el.innerHTML=raw.map(s=>{
    const v=s[key], mag=Math.min(Math.abs(v)/(secMode==='1d'?2.2:5.5),1);
    const bg=v>=0
      ?`linear-gradient(145deg,rgba(18,120,126,${(0.18+mag*0.42).toFixed(2)}),rgba(3,22,36,.92))`
      :`linear-gradient(145deg,rgba(168,62,56,${(0.18+mag*0.42).toFixed(2)}),rgba(24,10,16,.92))`;
    const bd=v>=0?`rgba(137,216,201,${(0.26+mag*0.5).toFixed(2)})`:`rgba(225,128,114,${(0.26+mag*0.5).toFixed(2)})`;
    return `<div class="tile" style="background:${bg};border-color:${bd}">
      <div class="tile-top"><span class="tile-sym">${esc(s.symbol)}</span><span class="tile-name">${esc(s.name)}</span></div>
      <div class="tile-chg ${v>=0?'up':'down'}">${fmtChg(v)}</div>
      <div class="tile-sub"><span>$${s.price.toFixed(2)}</span><span>${secMode==='1d'?'5D '+fmtChg(s.chg_5d):'1D '+fmtChg(s.chg_1d)}</span></div>
    </div>`;
  }).join('');
}
document.querySelectorAll('[data-sec]').forEach(b=>b.onclick=()=>{
  secMode=b.dataset.sec;
  document.querySelectorAll('[data-sec]').forEach(x=>x.classList.toggle('active',x===b));
  renderSectors();
});
renderSectors();

// ── 05 // MARKET BREADTH ──
(() => {
  const br=intel.breadth||{}, wl=br.watchlist, sp=br.spreads||[];
  const el=document.querySelector('#breadth-body');
  let html='';
  if(wl){
    document.querySelector('#breadth-sub').textContent=`WATCHLIST (${wl.total} NAMES) + MACRO INTERNALS`;
    const advPct=wl.total?Math.round(wl.adv/wl.total*100):50;
    html+=`<div class="meter-list">
      <div class="meter-row">
        <div class="meter-lbl"><span>Session Adv / Dec</span><span><b class="up">${wl.adv} UP</b> · <b class="down">${wl.dec} DN</b>${wl.flat?` · ${wl.flat} FLAT`:''}</span></div>
        <div class="bar split"><span class="c" style="width:${advPct}%"></span><span class="p" style="width:${100-advPct}%"></span></div>
      </div>
      ${[
        ['Above 20-Day MA', wl.pct_above_20, wl.above_20, wl.total_20],
        ['Above 50-Day MA', wl.pct_above_50, wl.above_50, wl.total_50],
        ['Above 200-Day MA', wl.pct_above_200, wl.above_200, wl.total_200],
      ].filter(x=>x[1]!==null).map(([lbl,pct,ab,tot])=>`
        <div class="meter-row">
          <div class="meter-lbl"><span>${lbl}</span><span><b>${pct}%</b> (${ab}/${tot})</span></div>
          <div class="bar"><i style="width:${pct}%"></i></div>
        </div>`).join('')}
    </div>`;
  } else {
    html+='<div class="empty">Run data_pull.py to populate watchlist breadth.</div>';
  }
  if(sp.length){
    html+=`<div class="spread-grid">`+sp.map(x=>`
      <div class="sp-box">
        <div class="sp-pair">${esc(x.pair)}</div>
        <div class="sp-lbl">${esc(x.label)}</div>
        <div class="sp-val ${x.chg_1d>=0?'up':'down'}">${fmtChg(x.chg_1d)}</div>
        <div class="sp-lbl">5D: <span class="${x.chg_5d>=0?'up':'down'}">${fmtChg(x.chg_5d)}</span></div>
      </div>`).join('')+`</div>`;
  }
  el.innerHTML=html;
})();

// ── 06 // OPTIONS FLOW ──
let flowMode='unusual';
function renderFlow(){
  const fl=intel.flow||{}, agg=fl.agg;
  const sumEl=document.querySelector('#flow-summary'), bodyEl=document.querySelector('#flow-body');
  if(!agg){
    sumEl.innerHTML='';
    bodyEl.innerHTML='<div class="empty">No cached option chains found. Run data_pull.py first.</div>';
    return;
  }
  document.querySelector('#flow-sub').textContent=`${agg.tickers_scanned} CACHED CHAINS // ${fmtInt(agg.total_vol)} CONTRACTS`;
  sumEl.innerHTML=`<div class="flow-summary">
    <span>Calls <b class="up">${fmtInt(agg.call_vol)}</b> (${agg.call_pct}%) · Puts <b class="down">${fmtInt(agg.put_vol)}</b></span>
    <span>P/C Vol: <b>${agg.pc_vol!==null?agg.pc_vol.toFixed(2):'—'}</b> · P/C OI: <b>${agg.pc_oi!==null?agg.pc_oi.toFixed(2):'—'}</b></span>
  </div><div class="bar split" style="margin-bottom:10px"><span class="c" style="width:${agg.call_pct}%"></span><span class="p" style="width:${(100-agg.call_pct).toFixed(1)}%"></span></div>`;

  if(flowMode==='ticker'){
    const list=fl.by_ticker||[];
    bodyEl.innerHTML=`<table class="tbl"><thead><tr><th>Ticker</th><th class="r">Spot</th><th class="r">Call Vol</th><th class="r">Put Vol</th><th class="r">P/C Vol</th><th class="r">P/C OI</th></tr></thead><tbody>`+
      list.map(r=>`<tr><td><b>${esc(r.ticker)}</b></td><td class="r">${r.spot?'$'+r.spot.toFixed(2):'—'}</td><td class="r up">${fmtInt(r.call_vol)}</td><td class="r down">${fmtInt(r.put_vol)}</td><td class="r">${r.pc_vol!==null?r.pc_vol.toFixed(2):'—'}</td><td class="r">${r.pc_oi!==null?r.pc_oi.toFixed(2):'—'}</td></tr>`).join('')+`</tbody></table>`;
    return;
  }
  const list=flowMode==='unusual'?(fl.unusual||[]):(fl.notional||[]);
  if(!list.length){bodyEl.innerHTML='<div class="empty">No unusual contracts above threshold in current snapshot.</div>';return}
  bodyEl.innerHTML=`<table class="tbl"><thead><tr><th>Ticker</th><th>Contract</th><th class="r">Vol</th><th class="r">OI</th><th class="r">Vol/OI</th><th class="r">Est $</th></tr></thead><tbody>`+
    list.map(r=>`<tr>
      <td><b>${esc(r.ticker)}</b></td>
      <td><span class="badge ${r.side==='CALL'?'call':'put'}">${r.side}</span> $${r.strike} <span style="color:var(--muted)">${esc(r.exp.slice(5))}</span></td>
      <td class="r">${fmtInt(r.vol)}</td>
      <td class="r">${fmtInt(r.oi)}</td>
      <td class="r ${r.vol_oi>=3?'warn':''}">${r.vol_oi!==null?r.vol_oi.toFixed(1)+'x':'—'}</td>
      <td class="r">${fmtNotional(r.notional)}</td>
    </tr>`).join('')+`</tbody></table>`;
}
document.querySelectorAll('[data-flow]').forEach(b=>b.onclick=()=>{
  flowMode=b.dataset.flow;
  document.querySelectorAll('[data-flow]').forEach(x=>x.classList.toggle('active',x===b));
  renderFlow();
});
renderFlow();

// ── 07 // EARNINGS RADAR ──
let ernMode='watchlist';
function renderEarnings(){
  const er=intel.earnings||{}, wl=er.watchlist||[], mk=er.market||[];
  const sub=er.nearest_dte!==null&&er.nearest_dte!==undefined
    ?`NEXT WATCHLIST PRINT IN ${er.nearest_dte}D (${wl[0].ticker}) · ${mk.length} MARKET (7D)`
    :`${mk.length} MARKET PRINTS (7D)`;
  document.querySelector('#ern-sub').textContent=sub;
  const el=document.querySelector('#ern-body');
  if(ernMode==='watchlist'){
    if(!wl.length){el.innerHTML='<div class="empty">No upcoming watchlist earnings found in cache.</div>';return}
    el.innerHTML=`<table class="tbl"><thead><tr><th>Ticker</th><th>Date</th><th class="r">DTE</th><th class="r">Wheel Window</th></tr></thead><tbody>`+
      wl.map(r=>`<tr><td><b>${esc(r.ticker)}</b></td><td>${esc(r.date)}</td><td class="r">${r.dte}d</td><td class="r"><span class="badge ${r.risk.toLowerCase()}">${esc(r.risk)}</span></td></tr>`).join('')+
      `</tbody></table>`+(er.etf_or_none?`<div class="empty" style="padding-top:8px">${er.etf_or_none} watchlist ETFs / names have no earnings date.</div>`:'');
  } else {
    if(!mk.length){
      el.innerHTML=`<div class="empty">${er.market_status==='offline'?'Offline mode — market earnings feed skipped.':'Quiet calendar — no major US earnings ($500M+ cap) scheduled over the next 7 days.'}</div>`;
      return;
    }
    el.innerHTML=`<table class="tbl"><thead><tr><th>Ticker</th><th>Company</th><th>Date</th><th class="r">Cap</th><th class="r">EPS</th></tr></thead><tbody>`+
      mk.map(r=>`<tr><td><b>${esc(r.ticker)}</b></td><td>${esc(r.company)}</td><td>${esc(r.date.slice(5))} <span style="color:var(--muted)">${esc(r.timing)}</span></td><td class="r">${r.mcap_b?'$'+r.mcap_b+'B':'—'}</td><td class="r">${r.eps_est!==null?'$'+r.eps_est.toFixed(2):'—'}</td></tr>`).join('')+`</tbody></table>`;
  }
}
document.querySelectorAll('[data-ern]').forEach(b=>b.onclick=()=>{
  ernMode=b.dataset.ern;
  document.querySelectorAll('[data-ern]').forEach(x=>x.classList.toggle('active',x===b));
  renderEarnings();
});
renderEarnings();

// ── 08 // HEADLINE TAPE ──
let newsFilter='ALL';
function renderHeadlines(){
  const items=intel.headlines?.items||[];
  const list=newsFilter==='ALL'?items:newsFilter==='WATCHLIST'?items.filter(x=>x.tickers&&x.tickers.length):items.filter(x=>x.category===newsFilter);
  const el=document.querySelector('#news-body');
  if(!list.length){
    el.innerHTML=`<div class="empty">${intel.headlines?.status==='offline'?'Offline mode — headline RSS feeds skipped.':'No headlines match this filter right now.'}</div>`;
    return;
  }
  el.innerHTML=list.map(it=>{
    const bc=it.category==='MACRO/FED'?'high':it.category==='GEO/ENERGY'?'med':it.category==='AI/TECH'?'holiday':'low';
    const chips=(it.tickers||[]).map(t=>`<span class="tchip">$${esc(t)}</span>`).join('');
    return `<div class="feed-item">
      <div class="feed-meta"><span class="badge ${bc}">${esc(it.category)}</span><span class="feed-age">${esc(it.source)} · ${esc(it.age)}</span></div>
      <div class="feed-body"><a class="feed-link" href="${safeHref(it.link)}" target="_blank" rel="noopener">${esc(it.title)}</a>${chips?`<div class="tag-row">${chips}</div>`:''}</div>
    </div>`;
  }).join('');
}
document.querySelectorAll('[data-news]').forEach(b=>b.onclick=()=>{
  newsFilter=b.dataset.news;
  document.querySelectorAll('[data-news]').forEach(x=>x.classList.toggle('active',x===b));
  renderHeadlines();
});
renderHeadlines();
</script></body></html>'''
    return (
        template
        .replace("__DATA__", _safe_json(intel))
        .replace("__TIME__", timestamp)
        .replace("__SOURCE__", source)
    )


TERMINAL_CSS = '''
/* Rainy 1980s thriller: oxidized teal glass, deep blue shadows, analogue film grain. */
:root{--ink:#02070d;--panel:rgba(3,18,30,.84);--line:rgba(0,181,202,.3);--cyan:#72e6ed;--violet:#386f93;--hot:#e0796b;--lime:#83d6c8;--amber:#f4c96b;--muted:#648ca1;--white:#d9f1f1}
body{background:radial-gradient(ellipse at 76% -4%,#0d5970 0%,transparent 34%),radial-gradient(ellipse at 2% 92%,#08273c 0%,transparent 45%),linear-gradient(135deg,#02070d 36%,#041925 100%);color:var(--white);text-shadow:0 1px 0 rgba(0,0,0,.9)}
body:before{opacity:.9;background:linear-gradient(115deg,rgba(0,166,180,.09),transparent 23%,rgba(0,26,46,.3) 56%,transparent 75%),repeating-linear-gradient(90deg,rgba(92,235,244,.035) 0 1px,transparent 1px 5px),radial-gradient(ellipse at 48% 115%,rgba(0,119,136,.38),transparent 55%);background-size:auto,5px 100%,auto}
body:after{opacity:.22;background-image:repeating-radial-gradient(circle at 20% 30%,rgba(198,252,255,.95) 0 .42px,transparent .65px 3px),repeating-linear-gradient(0deg,transparent 0 2px,rgba(109,229,241,.09) 3px 4px);background-size:4px 4px,100% 4px;mix-blend-mode:screen}
.wrap{max-width:1440px;padding-top:30px}.eyebrow{color:#67d2d7;letter-spacing:2.8px}.meta{color:#78aabd}.pulse{background:#6ee3dd;box-shadow:0 0 13px rgba(42,218,222,.8)}
header{border-bottom-color:rgba(0,193,210,.43)}h1{font-family:'Michroma',sans-serif;letter-spacing:-2px;text-shadow:0 0 19px rgba(0,190,208,.36),0 12px 55px rgba(0,0,0,.95)}h1 span{color:#54b9c8}
.status{background:linear-gradient(90deg,rgba(0,139,158,.2),rgba(3,18,30,.23));border-color:rgba(31,198,211,.4);color:#b0dbe0}.status b,h2{color:#78e0e2}button{color:#b7f2f1;background:rgba(0,123,145,.23);border-color:rgba(67,218,226,.55);text-shadow:0 1px 5px #001}
.card{min-height:186px;background:linear-gradient(145deg,rgba(5,48,66,.94),rgba(3,18,30,.96) 58%,rgba(1,7,14,.99));border-color:rgba(0,178,195,.31);box-shadow:inset 0 1px rgba(170,250,255,.08),inset 14px 0 34px rgba(0,141,161,.12),0 24px 48px rgba(0,0,0,.58)}.card:after{content:'';position:absolute;inset:0;pointer-events:none;background:linear-gradient(110deg,rgba(65,239,244,.11),transparent 19%,transparent 70%,rgba(0,0,0,.36));mix-blend-mode:screen}.card:hover{transform:translateY(-2px);border-color:rgba(86,232,235,.75);box-shadow:inset 0 0 34px rgba(0,155,172,.18),0 25px 50px rgba(0,0,0,.65)}.card:before{color:rgba(86,227,233,.06)}.ticker{color:#72dee0}.price{font-family:'Space Grotesk',sans-serif;letter-spacing:-1.4px}.up{color:#89d8c9}.down{color:#e18072}.module{background:linear-gradient(135deg,rgba(5,43,59,.88),rgba(2,12,23,.95));border-color:rgba(0,170,190,.3);box-shadow:inset 0 1px rgba(168,245,249,.06),0 20px 38px rgba(0,0,0,.45)}.readout{color:#c2e3e3}footer{color:#6d9fb2}
.wrap{max-width:1320px;padding:0 34px 40px}.wrap:before{content:'';position:fixed;z-index:-1;inset:0;background:linear-gradient(116deg,transparent 0 34%,rgba(0,183,203,.13) 47%,transparent 57%),radial-gradient(ellipse at 52% 50%,transparent 20%,rgba(0,0,0,.67) 100%);animation:lightLeak 12s ease-in-out infinite alternate;pointer-events:none}@keyframes lightLeak{to{transform:translateX(5vw);opacity:.64}}
header{min-height:168px;padding:40px 0 25px;align-items:end;position:relative;border-bottom:2px solid rgba(24,215,225,.58)}header:after{content:'01 / MORNING INTAKE';position:absolute;right:0;bottom:8px;color:rgba(119,237,239,.53);font:10px 'DM Mono';letter-spacing:2px}.eyebrow{font-size:9px;color:#69e8ed;text-shadow:0 0 12px rgba(0,234,239,.6)}h1{font:normal clamp(72px,11vw,148px)/.72 'Bebas Neue',sans-serif;letter-spacing:.015em;color:#d6f8f6;text-shadow:3px 0 rgba(0,221,234,.48),0 0 30px rgba(0,198,211,.35),0 20px 40px #000}h1 span{display:block;color:transparent;-webkit-text-stroke:1px rgba(107,235,237,.77);text-shadow:none}.meta{border-left:1px solid rgba(63,218,225,.5);padding:10px 0 4px 16px;color:#8aaeba}.status{margin:20px 0 24px;padding:12px 14px;border-left:4px solid #39e0e4;background:linear-gradient(90deg,rgba(0,174,192,.2),rgba(3,15,27,.32) 72%);box-shadow:0 0 28px rgba(0,132,152,.13)}
.grid{gap:8px}.card{grid-column:span 4;min-height:220px;padding:18px;clip-path:polygon(0 0,calc(100% - 20px) 0,100% 20px,100% 100%,20px 100%,0 calc(100% - 20px));background:linear-gradient(140deg,rgba(4,52,73,.96),rgba(2,18,32,.98) 62%,rgba(0,5,12,.99));border:0;border-top:1px solid rgba(75,236,241,.63);border-right:1px solid rgba(13,119,139,.46);box-shadow:inset 0 0 0 1px rgba(0,0,0,.72),inset 20px 0 40px rgba(0,156,185,.08),0 16px 35px rgba(0,0,0,.58)}.card:nth-child(1){grid-column:span 6;min-height:292px;background:linear-gradient(145deg,rgba(4,69,91,.98),rgba(2,23,40,.98) 58%,rgba(0,7,15,1))}.card:nth-child(2),.card:nth-child(3){grid-column:span 3;min-height:292px}.card:nth-child(1) .price{font-size:58px;margin-top:58px}.card:nth-child(1) .label{font-size:12px}.card:nth-child(1) canvas{height:72px}.label{color:#9bc1cb;font-size:9px;letter-spacing:2px}.price{font:500 37px 'Space Grotesk';margin-top:34px;color:#e2ffff;text-shadow:0 0 14px rgba(83,237,238,.18)}.change{font-size:13px;margin-top:6px}.card:before{font:72px 'Bebas Neue';right:11px;top:8px;letter-spacing:0;color:rgba(84,232,239,.09)}canvas{left:17px;bottom:17px;width:calc(100% - 34px);height:48px}
.module{clip-path:polygon(0 0,100% 0,100% calc(100% - 13px),calc(100% - 13px) 100%,0 100%);padding:22px;border-top-color:rgba(62,224,230,.6);background:linear-gradient(135deg,rgba(3,37,53,.93),rgba(1,11,21,.98))}
h2{font:normal 23px 'Bebas Neue';letter-spacing:2px;color:#73e7e8}.readout{font-size:16px}
footer{border-top:1px solid rgba(0,172,191,.24);padding-top:12px;margin-top:14px}
@media(max-width:800px){h1{font-size:76px}.card,.card:nth-child(1),.card:nth-child(2),.card:nth-child(3){grid-column:span 6;min-height:205px}.card:nth-child(1) .price{font-size:42px;margin-top:36px}}@media(max-width:440px){.wrap{padding:0 16px 28px}.card,.card:nth-child(1),.card:nth-child(2),.card:nth-child(3){grid-column:span 12}header{min-height:142px}h1{font-size:62px}.meta{display:none}}
'''

ATMOSPHERE_CSS = '''
#atmosphere{position:fixed!important;inset:0!important;z-index:0!important;width:100vw!important;height:100vh!important;pointer-events:none;opacity:.78;filter:contrast(1.2) saturate(.82)}
.wrap{z-index:1;isolation:isolate}.wrap:after{content:'';position:fixed;inset:0;z-index:-1;pointer-events:none;background:radial-gradient(ellipse at center,transparent 22%,rgba(0,4,9,.18) 55%,rgba(0,0,0,.82) 100%),linear-gradient(90deg,rgba(0,0,0,.32),transparent 15%,transparent 80%,rgba(0,0,0,.45));mix-blend-mode:multiply}
header{background:linear-gradient(90deg,rgba(0,16,26,.82),transparent 66%)}h1{filter:blur(.08px)}.card,.module{backdrop-filter:blur(2px);filter:contrast(1.08)}.card{background-color:rgba(1,9,17,.7)!important}.card:after{opacity:.65}.status{backdrop-filter:blur(3px)}
'''

ARPEGGIATOR = '''<script>
(() => {
  const c=document.createElement('canvas'); c.id='atmosphere'; c.setAttribute('aria-hidden','true'); document.body.prepend(c);
  const x=c.getContext('2d'); let w,h,drops=[],dust=[];
  function size(){w=c.width=innerWidth*devicePixelRatio;h=c.height=innerHeight*devicePixelRatio;x.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);drops=Array.from({length:110},()=>({x:Math.random()*innerWidth,y:Math.random()*innerHeight,l:18+Math.random()*100,v:4+Math.random()*11,a:.025+Math.random()*.09}));dust=Array.from({length:900},()=>[Math.random()*innerWidth,Math.random()*innerHeight,Math.random()*.16])}addEventListener('resize',size);size();
  function draw(){x.clearRect(0,0,innerWidth,innerHeight);let g=x.createRadialGradient(innerWidth*.77,innerHeight*.18,0,innerWidth*.77,innerHeight*.18,innerWidth*.58);g.addColorStop(0,'rgba(0,184,198,.13)');g.addColorStop(.24,'rgba(0,83,113,.055)');g.addColorStop(1,'rgba(0,0,0,0)');x.fillStyle=g;x.fillRect(0,0,innerWidth,innerHeight);x.lineWidth=1;for(const d of drops){x.strokeStyle=`rgba(74,205,213,${d.a})`;x.beginPath();x.moveTo(d.x,d.y);x.lineTo(d.x-d.l*.18,d.y+d.l);x.stroke();d.y+=d.v;d.x-=d.v*.17;if(d.y>innerHeight+120){d.y=-120;d.x=Math.random()*innerWidth}}for(const p of dust){x.fillStyle=`rgba(197,244,243,${p[2]})`;x.fillRect(p[0],p[1],1,1)}requestAnimationFrame(draw)}draw();
})();
(() => {
  const button = document.querySelector('#music');
  const readout = document.querySelector('#chord-readout');
  // 8-chord non-functional cinematic cycle:
  // C Lydian -> bVI modal interchange -> hexatonic chromatic mediant -> planing m9s (Em9 -> Gm9 -> Bbm9)
  // -> iv9 modal interchange -> bII Lydian (common-tone upper structure) -> bIII lift back to Cmaj9(#11).
  const PROG = [
    { name: 'Cmaj9(#11)', bass: 36, pad: [48,55,59,62,66], arp: [60,64,66,67,71,74] },
    { name: 'Abmaj9',     bass: 44, pad: [44,51,55,58,60], arp: [56,60,63,67,70,72] },
    { name: 'Em9',        bass: 40, pad: [52,55,59,62,66], arp: [59,62,64,66,67,71] },
    { name: 'Gm9',        bass: 43, pad: [55,58,62,65,69], arp: [58,62,65,67,69,74] },
    { name: 'Bbm9',       bass: 46, pad: [46,53,56,60,61], arp: [58,60,61,65,68,72] },
    { name: 'Fm9',        bass: 41, pad: [53,56,60,63,67], arp: [60,63,65,67,68,72] },
    { name: 'Dbmaj9(#11)',bass: 37, pad: [49,56,60,63,67], arp: [60,61,63,65,67,72] },
    { name: 'Ebmaj9(13)', bass: 39, pad: [51,55,58,62,65], arp: [58,62,63,65,67,72] },
  ];
  const UP_DOWN = [0,1,2,3,4,5,4,3,2,1]; // 10-step polymetric Juno up/down over 32-step (2-bar) chords
  const BPM = 122;
  const STEP_SEC = 60 / BPM / 4; // rapid 16th-note Juno arp (~123ms)
  const STEPS_PER_CHORD = 32;
  const hz = n => 440 * Math.pow(2, (n - 69) / 12);

  let ctx = null, timer = null, playing = false;
  let bus = null, padBus = null, bassBus = null;
  let padVoices = [], step = 0, nextTime = 0, startTime = 0;

  function makeReverb(ac, sec = 2.4, decay = 2.8) {
    const len = Math.floor(ac.sampleRate * sec);
    const buf = ac.createBuffer(2, len, ac.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = buf.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < len; i++) {
        const env = Math.pow(1 - i / len, decay);
        const white = (Math.random() * 2 - 1) * env;
        lp = lp * 0.62 + white * 0.38; // warm Lexicon-style HF rolloff
        d[i] = lp;
      }
    }
    const conv = ac.createConvolver();
    conv.buffer = buf;
    return conv;
  }

  function buildGraph() {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -16; comp.knee.value = 18; comp.ratio.value = 3.5;
    comp.attack.value = 0.006; comp.release.value = 0.22;
    const master = ctx.createGain();
    master.gain.value = 0.72;
    comp.connect(master).connect(ctx.destination);

    // Juno-60 Mode II Stereo BBD Chorus
    const chorusIn = ctx.createGain();
    const dry = ctx.createGain(); dry.gain.value = 0.68;
    chorusIn.connect(dry).connect(comp);

    const dL = ctx.createDelay(0.05), dR = ctx.createDelay(0.05);
    dL.delayTime.value = 0.011; dR.delayTime.value = 0.016;
    const lfo = ctx.createOscillator(); lfo.type = 'sine'; lfo.frequency.value = 0.48;
    const gL = ctx.createGain(), gR = ctx.createGain();
    gL.gain.value = 0.0032; gR.gain.value = -0.0032;
    lfo.connect(gL).connect(dL.delayTime);
    lfo.connect(gR).connect(dR.delayTime);
    lfo.start();

    const pL = ctx.createStereoPanner(), pR = ctx.createStereoPanner();
    pL.pan.value = -0.82; pR.pan.value = 0.82;
    const wL = ctx.createGain(), wR = ctx.createGain();
    wL.gain.value = 0.42; wR.gain.value = 0.42;
    chorusIn.connect(dL).connect(wL).connect(pL).connect(comp);
    chorusIn.connect(dR).connect(wR).connect(pR).connect(comp);

    // Tape-damped stereo dotted-8th / quarter ping-pong delay
    const delL = ctx.createDelay(1.5), delR = ctx.createDelay(1.5);
    delL.delayTime.value = STEP_SEC * 3;
    delR.delayTime.value = STEP_SEC * 4;
    const fbL = ctx.createGain(), fbR = ctx.createGain();
    fbL.gain.value = 0.34; fbR.gain.value = 0.32;
    const dampL = ctx.createBiquadFilter(), dampR = ctx.createBiquadFilter();
    dampL.type = 'lowpass'; dampL.frequency.value = 1750;
    dampR.type = 'lowpass'; dampR.frequency.value = 1550;
    const dpL = ctx.createStereoPanner(), dpR = ctx.createStereoPanner();
    dpL.pan.value = -0.65; dpR.pan.value = 0.65;
    const delSend = ctx.createGain(); delSend.gain.value = 0.28;

    chorusIn.connect(delSend);
    delSend.connect(delL).connect(dampL).connect(dpL).connect(comp);
    dampL.connect(fbL).connect(delR);
    delR.connect(dampR).connect(dpR).connect(comp);
    dampR.connect(fbR).connect(delL);

    // Warm hall reverb
    const rev = makeReverb(ctx);
    const revSend = ctx.createGain(); revSend.gain.value = 0.28;
    chorusIn.connect(revSend).connect(rev).connect(comp);

    bus = chorusIn;
    padBus = ctx.createGain(); padBus.gain.value = 0.52; padBus.connect(chorusIn);
    bassBus = ctx.createGain(); bassBus.gain.value = 0.68; bassBus.connect(comp);
  }

  function triggerPad(ch, when) {
    padVoices.forEach(v => {
      try {
        v.g.gain.cancelScheduledValues(when);
        v.g.gain.setTargetAtTime(0.0001, when, 0.32);
        v.o.stop(when + 1.5);
      } catch (_) {}
    });
    padVoices = [];
    const filt = ctx.createBiquadFilter();
    filt.type = 'lowpass';
    filt.frequency.setValueAtTime(520, when);
    filt.frequency.exponentialRampToValueAtTime(1150, when + 1.8);
    filt.frequency.exponentialRampToValueAtTime(680, when + STEPS_PER_CHORD * STEP_SEC);
    filt.Q.value = 1.1;
    filt.connect(padBus);

    ch.pad.forEach((midi, idx) => {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = idx === 0 ? 'triangle' : 'sawtooth';
      o.frequency.value = hz(midi);
      o.detune.value = (idx - 2) * 5.5;
      g.gain.setValueAtTime(0.0001, when);
      g.gain.exponentialRampToValueAtTime(idx === 0 ? 0.095 : 0.042, when + 0.75);
      o.connect(g).connect(filt);
      o.start(when);
      padVoices.push({ o, g });
    });
  }

  function triggerBass(midi, when, accent) {
    const o1 = ctx.createOscillator(), o2 = ctx.createOscillator();
    o1.type = 'triangle'; o1.frequency.value = hz(midi);
    o2.type = 'sawtooth'; o2.frequency.value = hz(midi); o2.detune.value = 3;
    const g1 = ctx.createGain(), g2 = ctx.createGain(), env = ctx.createGain();
    g1.gain.value = 0.24; g2.gain.value = 0.11;
    const f = ctx.createBiquadFilter();
    f.type = 'lowpass'; f.Q.value = 1.6;
    f.frequency.setValueAtTime(accent ? 540 : 340, when);
    f.frequency.exponentialRampToValueAtTime(150, when + STEP_SEC * 1.8);

    env.gain.setValueAtTime(0.0001, when);
    env.gain.linearRampToValueAtTime(accent ? 0.95 : 0.68, when + 0.008);
    env.gain.exponentialRampToValueAtTime(0.0001, when + STEP_SEC * 1.9);

    o1.connect(g1).connect(f);
    o2.connect(g2).connect(f);
    f.connect(env).connect(bassBus);
    o1.start(when); o2.start(when);
    o1.stop(when + STEP_SEC * 2.05); o2.stop(when + STEP_SEC * 2.05);
  }

  function triggerArp(midi, when, localStep, elapsed) {
    // Slow breathing filter sweep across the whole progression
    const breath = 0.5 + 0.5 * Math.sin(elapsed * 0.27);
    const accent = localStep % 4 === 0 ? 1.0 : (localStep % 2 === 0 ? 0.78 : 0.62);
    // Occasional shimmering octave jump on upper turnarounds
    const note = (localStep % 10 === 5 && localStep >= 16) ? midi + 12 : midi;

    const saw = ctx.createOscillator(); saw.type = 'sawtooth'; saw.frequency.value = hz(note);
    const sub = ctx.createOscillator(); sub.type = 'square'; sub.frequency.value = hz(note - 12);
    const sawG = ctx.createGain(); sawG.gain.value = 0.14;
    const subG = ctx.createGain(); subG.gain.value = 0.036;

    const f = ctx.createBiquadFilter();
    f.type = 'lowpass'; f.Q.value = 3.4;
    const peak = (2100 + breath * 2600) * (0.85 + accent * 0.25);
    const floor = 320 + breath * 520;
    f.frequency.setValueAtTime(Math.min(6200, peak), when);
    f.frequency.exponentialRampToValueAtTime(floor, when + STEP_SEC * 1.55);

    const vca = ctx.createGain();
    vca.gain.setValueAtTime(0.0001, when);
    vca.gain.linearRampToValueAtTime(0.85 * accent, when + 0.004);
    vca.gain.exponentialRampToValueAtTime(0.0001, when + STEP_SEC * 1.75);

    saw.connect(sawG).connect(f);
    sub.connect(subG).connect(f);
    f.connect(vca).connect(bus);

    saw.start(when); sub.start(when);
    saw.stop(when + STEP_SEC * 1.9); sub.stop(when + STEP_SEC * 1.9);
  }

  function scheduleStep(curStep, when) {
    const chordIdx = Math.floor(curStep / STEPS_PER_CHORD) % PROG.length;
    const localStep = curStep % STEPS_PER_CHORD;
    const ch = PROG[chordIdx];

    if (localStep === 0) {
      triggerPad(ch, when);
      const delayMs = Math.max(0, (when - ctx.currentTime) * 1000);
      setTimeout(() => {
        if (playing && readout) readout.textContent = 'JUNO-60 // ' + ch.name;
      }, delayMs);
    }
    if (localStep % 2 === 0) {
      triggerBass(ch.bass, when, localStep % 8 === 0);
    }
    const arpNote = ch.arp[UP_DOWN[curStep % UP_DOWN.length]];
    triggerArp(arpNote, when, localStep, Math.max(0, when - startTime));
  }

  function scheduler() {
    if (!ctx || !playing) return;
    while (nextTime < ctx.currentTime + 0.14) {
      scheduleStep(step, nextTime);
      nextTime += STEP_SEC;
      step += 1;
    }
  }

  button.onclick = () => {
    if (playing) {
      playing = false;
      clearInterval(timer);
      timer = null;
      padVoices = [];
      if (ctx) { try { ctx.close(); } catch (_) {} ctx = null; }
      button.textContent = '▶ START JUNO ARP';
      if (readout) readout.style.display = 'none';
      return;
    }
    buildGraph();
    if (ctx.state === 'suspended') ctx.resume();
    playing = true;
    step = 0;
    startTime = ctx.currentTime + 0.05;
    nextTime = startTime;
    if (readout) {
      readout.style.display = 'inline-flex';
      readout.textContent = 'JUNO-60 // ' + PROG[0].name;
    }
    scheduler();
    timer = setInterval(scheduler, 25);
    button.textContent = '■ STOP SYNTH';
  };
})();</script>'''


def page(intel, timestamp, source):
    html = _base_page(intel, timestamp, source)
    return html.replace("</style>", TERMINAL_CSS + ATMOSPHERE_CSS + "</style>").replace("</body>", ARPEGGIATOR + "</body>")


def main():
    p = argparse.ArgumentParser(description="Build the OPTIONS INTEL Morning Briefing")
    p.add_argument("--cache", action="store_true", help="read macro prices from latest local cache first")
    p.add_argument("--offline", action="store_true", help="do not fetch live network data")
    p.add_argument("-o", "--output", default="morning_briefing.html")
    a = p.parse_args()

    local_cache = latest_cache_dir()
    macro_cache = local_cache if a.cache else None
    meta = load_meta(local_cache) if local_cache else None
    if a.offline:
        source = "OFFLINE // CACHE " + meta["pulled_at"][:16] if meta else "OFFLINE MODE"
    elif a.cache and meta:
        source = "CACHE + LIVE INTEL // " + meta["pulled_at"][:16]
    else:
        source = "LIVE SNAPSHOT // YAHOO + FED + RSS"

    intel = collect_intel(macro_cache, local_cache, a.offline)
    with open(a.output, "w") as f:
        f.write(page(intel, datetime.now().strftime("%A // %d %b %Y // %H:%M"), source))

    # Concise terminal readout
    n_econ = len(intel["econ"]["events"])
    n_fed = len(intel["fed"]["releases"])
    n_sec = len(intel["sectors"])
    n_flow = len(intel["flow"]["unusual"])
    n_ern = len(intel["earnings"]["watchlist"])
    n_news = len(intel["headlines"]["items"])
    print(f"Morning Briefing: {a.output}")
    print(f"  Modules: econ={n_econ} · fed={n_fed} · sectors={n_sec}/11 · unusual_flow={n_flow} · wl_earnings={n_ern} · headlines={n_news}")


if __name__ == "__main__":
    main()
