"""Finds anything far outside normal: stock moves, option flow, volatility and news.

Prices and headlines are fetched live (and reused for five minutes). Option flow
and volatility come from the last data refresh.
"""

import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import yfinance as yf

import morning_briefing as mb
from cache_utils import CACHE_ROOT, latest_cache_dir, load_meta

KEEP_SECONDS = 300
NEWS_HOURS = 36

# Daily % move that counts as wild for the broad market.
MARKET_MOVES = {"^GSPC": 2, "^NDX": 2.5, "^DJI": 2, "^RUT": 3, "^VIX": 20, "^TNX": 4,
                "CL=F": 5, "GC=F": 3, "BTC-USD": 7}

# ── STOCK MOVES ────────────────────────────────────────────────────────────


def is_wild_move(pct, typical):
    """Three times the stock's typical day (and 3%+), or any 10% move."""
    return abs(pct) >= 10 or (abs(pct) >= 3 and typical > 0 and abs(pct) / typical >= 3)


def typical_day(closes):
    """Standard deviation of daily % moves over the 60 days before the latest one."""
    moves = closes.pct_change().iloc[:-1].tail(60) * 100
    return float(moves.std()) if len(moves) >= 20 else 0.0


def move_item(ticker, name, closes, volumes=None, late=None):
    """`late` is a (price, label) quote from before or after regular hours."""
    if len(closes) < 22:
        return None
    typical, day = typical_day(closes), closes.index[-1].strftime("%b %-d")
    last, prior = float(closes.iloc[-1]), float(closes.iloc[-2])
    options = [((last / prior - 1) * 100, last, f"on {day}")]
    if late:
        options.append(((late[0] / last - 1) * 100, late[0], late[1]))
    pct, price, when = max(options, key=lambda o: abs(o[0]))
    if ticker in MARKET_MOVES:
        wild = abs(pct) >= MARKET_MOVES[ticker]
    else:
        wild = is_wild_move(pct, typical)
    ratio = 0.0
    if volumes is not None and len(volumes) >= 21 and volumes.iloc[-21:-1].mean() > 0:
        ratio = float(volumes.iloc[-1] / volumes.iloc[-21:-1].mean())
    if not wild and ratio < 4:
        return None
    detail = [f"Now {price:,.2f}."]
    if typical:
        detail.append(f"A typical day is about {typical:.1f}%.")
    if ratio >= 2:
        detail.append(f"Volume is {ratio:.1f}x its 20-day average.")
    size = abs(pct) / typical if typical else 3
    title = (f"{name} {'up' if pct > 0 else 'down'} {abs(pct):.1f}% {when}" if wild
             else f"{name} volume is {ratio:.0f}x normal on {day}")
    return {"kind": "MOVE", "ticker": None if ticker in MARKET_MOVES else ticker, "title": title,
            "detail": " ".join(detail), "score": min(100, 45 + 8 * size + abs(pct)) if wild else 50}


def late_quotes(tickers):
    """Latest price from outside regular hours, when that is the newest trade."""
    raw = yf.download(tickers, period="1d", interval="5m", prepost=True, progress=False, auto_adjust=False)
    out = {}
    for ticker in tickers:
        closes = mb._extract_ticker_close(raw, ticker)
        if closes is None or not len(closes):
            continue
        stamp = closes.index[-1].tz_convert("America/New_York")
        minutes = stamp.hour * 60 + stamp.minute
        if minutes < 570:
            out[ticker] = (float(closes.iloc[-1]), "before the open", stamp.date())
        elif minutes >= 960:
            out[ticker] = (float(closes.iloc[-1]), "after hours", stamp.date())
    return out


def find_moves(tickers):
    names = {code: name for name, code, _ in mb.INSTRUMENTS}
    every = [*tickers, *names]
    raw = yf.download(every, period="6mo", progress=False, auto_adjust=False)
    try:
        late = late_quotes(tickers)
    except Exception:
        late = {}
    items, priced = [], 0
    for ticker in every:
        closes = mb._extract_ticker_close(raw, ticker)
        if closes is None or not len(closes):
            continue
        priced += 1
        volumes = None if ticker in names else raw["Volume"][ticker].reindex(closes.index)
        quote_ = late.get(ticker)
        # A quote older than the last daily bar says nothing new.
        if quote_ and (quote_[2] < closes.index[-1].date()
                       or (quote_[1] == "before the open" and quote_[2] == closes.index[-1].date())):
            quote_ = None
        item = move_item(ticker, names.get(ticker, ticker), closes.astype(float), volumes, quote_)
        if item:
            items.append(item)
    if priced < len(every) / 2:
        raise RuntimeError("most prices are missing")
    return items


# ── OPTION FLOW AND VOLATILITY ─────────────────────────────────────────────


def find_flow(flow):
    """One item per ticker whose option trading is lopsided or piled into new contracts."""
    premium = {}
    for row in flow["notional"]:
        premium[row["ticker"]] = premium.get(row["ticker"], 0) + row["notional"]
    found = {}
    for row in flow["notional"]:
        share = row["notional"] / premium[row["ticker"]]
        if row["vol"] >= 1000 and (row["vol_oi"] or 0) >= 5 and (
                row["notional"] >= 10e6 or (row["notional"] >= 1e6 and share >= 0.15)):
            found.setdefault(row["ticker"], {"contracts": [], "skew": None})["contracts"].append(row)
    for row in flow["by_ticker"]:
        calls, puts = row["call_vol"], row["put_vol"]
        if row["total_vol"] >= 10_000 and (puts >= 5 * calls or calls >= 8 * puts):
            found.setdefault(row["ticker"], {"contracts": [], "skew": None})["skew"] = row
    items = []
    for ticker, hit in found.items():
        detail = []
        for row in hit["contracts"][:3]:
            exp = datetime.strptime(row["exp"], "%Y-%m-%d").strftime("%b %-d %Y")
            detail.append(f"{row['vol']:,} of the {exp} ${row['strike']:g} {row['side'].lower()}s traded "
                          f"against {row['oi']:,} open (about ${row['notional'] / 1e6:.1f}M).")
        sides = {row["side"].lower() for row in hit["contracts"]}
        if hit["skew"]:
            calls, puts = hit["skew"]["call_vol"], hit["skew"]["put_vol"]
            sides = {"put" if puts > calls else "call"}
            detail.append(f"Overall: {puts:,} puts against {calls:,} calls.")
        money = sum(row["notional"] for row in hit["contracts"])
        items.append({"kind": "FLOW", "ticker": ticker,
                      "title": f"{ticker} has unusual {' and '.join(sorted(sides))} flow",
                      "detail": " ".join(detail) + " The data can't show whether these were bought or sold.",
                      "score": min(90, 50 + 12 * math.log10(max(money, 1e6) / 1e6) + (10 if hit["skew"] else 0))})
    return items


def find_volatility(history, today):
    """Implied volatility up 10+ points and 30%+ since the previous reading."""
    items = []
    for ticker, days in history.items():
        dates = sorted(days)
        if len(dates) < 2 or dates[-1] != today:
            continue
        old, new = days[dates[-2]], days[dates[-1]]
        gap = datetime.fromisoformat(dates[-1]) - datetime.fromisoformat(dates[-2])
        # Readings outside 10-200 are bad quotes.
        if gap.days <= 4 and old and new and 10 <= old and new <= 200 and new - old >= 10 and new / old >= 1.3:
            items.append({"kind": "VOLATILITY", "ticker": ticker,
                          "title": f"{ticker} implied volatility jumped from {old:.0f}% to {new:.0f}%",
                          "detail": f"That is since {dates[-2]}. Options are pricing in a bigger move.",
                          "score": min(90, 45 + new - old)})
    return items


# ── NEWS ───────────────────────────────────────────────────────────────────

GOOGLE = "https://news.google.com/rss"
REGION = "hl=en-US&gl=US&ceid=US:en"
FEEDS = [
    ("", f"{GOOGLE}?{REGION}"),
    ("", f"{GOOGLE}/headlines/section/topic/BUSINESS?{REGION}"),
    ("", f"{GOOGLE}/headlines/section/topic/WORLD?{REGION}"),
    ("BBC", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    *[({"MW": "MarketWatch"}.get(source, source), url) for source, _, url in mb.HEADLINE_FEEDS],
]
# Extra names that matter here but are too loose for the briefing's headline tags.
EXTRA_NAMES = {"NVDA": ("jensen huang",), "META": ("meta", "zuckerberg"), "AAPL": ("tim cook",),
               "TSLA": ("elon musk",), "MSFT": ("nadella",), "AMZN": ("jassy",), "GOOG": ("pichai",),
               "JPM": ("jamie dimon",), "PLTR": ("alex karp",)}
FUNDS = {"QQQ", "IWM", "GLD", "XLF", "XLE", "TLT", "IBIT", "ETHA"}

NOISE = re.compile(r"\?|\b(opinion|prediction|if|could|would|might|review|top stories|here[’']s what|how|why|history|"
                   r"best|quiz|podcast|motley fool|maps|photos|rumou?r\w*|stock overview|price target|"
                   r"\d+ (stocks|things|reasons|ways|years ago))\b", re.I)
EXIT = re.compile(r"\b(resign(s|ed|ation)?|ousted|fired|sacked|steps? down|stepping down|dies|arrested|indicted)\b", re.I)
# A return matters more than the exit it undoes, so it leads the story.
BACK = re.compile(r"\b(reinstat(es|ed|ement)|returns? as|back as|rehired)\b", re.I)
BOSS = re.compile(r"\b(ceo|cfo|chief executive|chief financial|chair(man|woman)?|founder|co-founder)\b", re.I)
# Store incidents, crime reports and law-firm adverts that happen to name a company.
LOCAL = re.compile(r"\b(police|sheriff|man|woman|suspects?|teens?|shoplift\w*|credit cards?|jury|worker|"
                   r"class action|law firm|investors? alert|shareholders? alert|sued for securities)\b", re.I)
TROUBLE = re.compile(r"\b(fraud|probes?|investigat\w+|subpoena\w*|raid(s|ed)?|bankrupt\w*|chapter 11|hack(ed|ers)?|"
                     r"breach|stole|recall(s|ed)?|halt(s|ed)?|explo(des|ded|sion)|delist\w*|short[- ]seller|"
                     r"takeover|buyout|to be acquired)\b", re.I)
ATTACK = re.compile(r"\b((air|missile |drone |military |overnight )?strikes?|airstrikes?|bomb(s|ed|ing|ings)?|missiles?|"
                    r"nuclear|invad(es|ed|ing)|invasion|coup|assassinat\w+|blockade|declares? war|martial law)\b", re.I)
MARKET = re.compile(r"circuit breaker|flash crash|emergency (rate|fed)|fed\b.*\bemergency|bank (run|failure|collapse)|"
                    r"debt default|stocks? (crash|plunge|plummet)|worst day since|declares? (a )?pandemic", re.I)
PLACES = {"Cuba": r"cuban?|havana", "Taiwan / China": r"taiwan\w*|china|chinese|beijing",
          "Russia / Ukraine": r"russian?|ukrain\w+|putin|kyiv|moscow|nato", "Iran": r"iran(ian)?|tehran|hormuz",
          "Israel": r"israeli?|gaza|lebanon|hezbollah", "Korea": r"north korean?|pyongyang",
          "Venezuela": r"venezuelan?|caracas", "Saudi Arabia": r"saudi\w*|opec", "India / Pakistan": r"india|pakistan\w*"}


def company_names(ticker):
    return (*mb.TICKER_ALIASES.get(ticker, ()), *EXTRA_NAMES.get(ticker, ()))


def search_url(query):
    return f"{GOOGLE}/search?q={quote(query)}&{REGION}"


def fetch_feed(source, url):
    """Headlines as {title, outlet, link, at}. Google puts the outlet at the end of the title."""
    out = []
    for row in mb._parse_rss_xml(mb._http_get_bytes(url)):
        title, outlet = row["title"], source
        if not outlet:
            title, _, outlet = title.rpartition(" - ")
        if title and row["pub_dt"]:
            out.append({"title": title, "outlet": outlet, "link": row["link"], "at": row["pub_dt"]})
    return out


def subject(title, tickers):
    """What a shocking headline is about, as (key, ticker, base score, outlets needed, position)."""
    if NOISE.search(title):
        return None
    boss = BOSS.search(title) or any(n in title.lower() for names in EXTRA_NAMES.values() for n in names if " " in n)
    base = 50 if TROUBLE.search(title) else None
    if boss and (BACK.search(title) or EXIT.search(title)):
        base = 78 if BACK.search(title) else 75
    if base and not LOCAL.search(title):
        for ticker in tickers:
            names = company_names(ticker) if ticker not in FUNDS else ()
            spots = [m.start() for n in names if (m := re.search(rf"\b{re.escape(n)}(?!\w)", title, re.I))]
            if spots or f"({ticker})" in title:
                return ticker, ticker, base, 2 if base >= 75 else 3, min(spots, default=0)
    if MARKET.search(title):
        return "Markets", None, 70, 2, 0
    if ATTACK.search(title):
        spots = [(m.start(), place) for place, words in PLACES.items()
                 if (m := re.search(rf"\b({words})\b", title, re.I))]
        if spots:
            return min(spots)[1], None, 55, 4, min(spots)[0]
    return None


def group_news(headlines, tickers, now=None):
    """One item per subject, kept only when several outlets report it."""
    now = now or datetime.now(timezone.utc)
    groups, seen = {}, set()
    for row in sorted(headlines, key=lambda h: h["at"], reverse=True):
        key = re.sub(r"[^a-z0-9]+", "", row["title"].lower())[:64]
        if key in seen or now - row["at"] > timedelta(hours=NEWS_HOURS):
            continue
        seen.add(key)
        if hit := subject(row["title"], tickers):
            groups.setdefault(hit[0], []).append((hit, row))
    items = []
    for name, rows_ in groups.items():
        outlets = {row["outlet"] for _, row in rows_}
        # Lead with the most serious headline that is mainly about the subject, newest first.
        rows_.sort(key=lambda r: (-r[0][2], r[0][4] > 40))
        (_, ticker, base, needed, _), lead = rows_[0]
        if len(outlets) < needed:
            continue
        items.append({"kind": "NEWS", "ticker": ticker, "title": lead["title"], "link": lead["link"],
                      "detail": f"{lead['outlet']}, {mb._relative_age(lead['at'], now)}. "
                                f"{len(outlets)} outlets have related stories.",
                      "more": [{"title": r["title"], "outlet": r["outlet"], "link": r["link"]}
                               for _, r in rows_[1:4]],
                      "score": min(100, base + 2.5 * min(len(outlets), 10))})
    return items


def find_news(tickers):
    names = [n for t in tickers if t not in FUNDS
             for n in (*company_names(t)[:1], *(x for x in EXTRA_NAMES.get(t, ()) if " " in x))]
    shocks = '(resigns OR reinstated OR ousted OR fired OR fraud OR investigation OR halted OR hacked OR bankruptcy OR takeover)'
    # Small groups, so one busy company does not crowd out the rest.
    feeds = [*FEEDS, ("", search_url('CEO (fired OR ousted OR resigns OR reinstated OR "steps down") when:2d'))]
    for i in range(0, len(names), 5):
        group = " OR ".join(f'"{n}"' for n in names[i:i + 5])
        feeds.append(("", search_url(f"({group}) {shocks} when:2d")))

    def fetch(feed):
        try:
            return fetch_feed(*feed)
        except Exception:
            return None

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(fetch, feeds))
    if sum(r is None for r in results) > len(results) / 2:
        raise RuntimeError("most news feeds are down")
    return group_news([h for r in results if r for h in r], tickers)


def add_headline(item):
    """Attach the top recent story to a stock move. It may not be the cause."""
    names = company_names(item["ticker"])
    name = names[0] if names else item["ticker"]
    try:
        for row in fetch_feed("", search_url(f'"{name}" stock when:2d')):
            if re.search(rf"\b({re.escape(name)}|{re.escape(item['ticker'])})\b", row["title"], re.I) \
                    and not NOISE.search(row["title"]):
                item["more"] = [{k: row[k] for k in ("title", "outlet", "link")}]
                return
    except Exception:
        pass


# ── EVERYTHING ─────────────────────────────────────────────────────────────


def scan(tickers):
    cache = latest_cache_dir()
    pulled = ((load_meta(cache) or {}).get("pulled_at") if cache else None)

    def volatility():
        with open(os.path.join(CACHE_ROOT, "iv_history.json")) as f:
            history = json.load(f)
        return find_volatility({t: history[t] for t in tickers if t in history}, (pulled or "")[:10])

    parts = {"stock prices": lambda: find_moves(tickers),
             "option flow": lambda: find_flow(mb.compute_options_flow(cache, limit=None)),
             "volatility": volatility, "news": lambda: find_news(tickers)}
    items, failed = [], []
    with ThreadPoolExecutor(len(parts)) as pool:
        jobs = {name: pool.submit(run) for name, run in parts.items()}
        for name, job in jobs.items():
            try:
                items += job.result()
            except Exception:
                failed.append(name)
        items.sort(key=lambda i: i["score"], reverse=True)
        list(pool.map(add_headline, [i for i in items if i["kind"] == "MOVE" and i["ticker"]][:6]))
    return {"items": items, "failed": failed, "checked": datetime.now().isoformat(), "flow_as_of": pulled}


_lock = threading.Lock()
_last = {"at": 0.0, "key": None, "data": None}


def wild(tickers):
    pulled = latest_cache_dir()
    stamp = os.path.getmtime(os.path.join(pulled, "meta.json")) if pulled and load_meta(pulled) else None
    key = (tuple(tickers), stamp)
    with _lock:
        if _last["key"] != key or time.time() - _last["at"] > KEEP_SECONDS:
            _last.update(data=scan(tickers), key=key, at=time.time())
        return _last["data"]
