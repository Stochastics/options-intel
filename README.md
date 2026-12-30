# Options Intel

Options Intel runs local options scanners, generates interactive HTML dashboards, and supports historical options research. The scanners use Yahoo Finance through `yfinance` to rank setups by technical indicators, implied volatility, and earnings proximity. The historical options backtester uses separately imported ORATS data.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
cp watchlist.example.yaml watchlist.yaml
python3 put_scanner.py -w watchlist.yaml
```

Open `put_scanner_dashboard.html` to view the results. On macOS, `./daily.sh`
runs all four scanners and opens their dashboards. Use `./morning.sh` to also
generate and open the market briefing. The individual Python commands below can
generate dashboards on systems without the macOS `open` command.

`watchlist.yaml`, `.env`, market data, and generated dashboards are local files.
To run the test suite, use `python3 -m unittest discover`.

## Historical Options Research Data (ORATS)

`orats_import.py` imports historical end-of-day option chains for the
tickers in `watchlist.yaml`, including bid/ask quotes, IV, Greeks, volume, and
open interest supplied by ORATS.

The importer saves raw provider responses and query-ready Parquet files under
`data/orats/`. That directory and the SQLite resume manifest are intentionally
ignored by Git; they can be regenerated from the provider and must remain local.

```bash
# First: copy the template and fill it locally. The importer loads .env itself.
cp .env.example .env

# Inspect the first five-year pull before using API quota.
python3 orats_import.py --years 5 --dte 7,90 --dry-run

# Import. It is safe to stop and re-run; completed batches are skipped.
python3 orats_import.py --years 5 --dte 7,90

# Months later, only import dates after the latest fully completed day.
python3 orats_import.py --incremental --dte 7,90
```

For the usual full initial pull, the project wrapper supplies `watchlist.yaml`
automatically and keeps the API key in local `.env` rather than the shell
command/history:

```bash
cp .env.example .env
# Edit .env and set ORATS_API_TOKEN=your token.

./import_orats.sh --dry-run  # inspect scope first; makes no API calls
./import_orats.sh            # pull/resume 5 years, 7–540 DTE

# Optional: use a narrower universe for short-premium research.
ORATS_DTE=7,90 ./import_orats.sh
```

Use `--dry-run` with your watchlist to estimate request volume before starting
an import. The wrapper defaults to 7–540 DTE, and the 7–90 DTE example limits
the import to shorter-dated contracts.

## Historical Options Backtester

`options_backtester.py` is the quote-aware research engine built on those local
ORATS files. It is deliberately distinct from the live scanners and their
underlying-price proxy backtests: every result uses a specific historical
contract's bid on entry, ask on exit/mark, a configurable fee schedule, and
expiration or assignment/call-away logic.

V1 supports fully collateralized cash-secured puts and covered calls. It writes
`trades.csv`, `equity_curve.csv`, `summary.json`, and the full run configuration
to a timestamped local directory under `data/backtests/`.

```bash
# Check that imported chains have the fields and coverage needed for a run.
python3 options_backtester.py --inspect-data

# Sell ~30-delta puts, 30–60 DTE, across two imported names.
python3 options_backtester.py --strategy cash_secured_put --tickers PLTR,NVDA \
  --target-delta 0.30 --dte-range 30,60 --entry-every 21

# Covered calls with a 50%-of-credit profit target; -1 disables an exit rule.
python3 options_backtester.py --strategy covered_call --tickers AAPL \
  --profit-target 0.50 --stop-loss -1
```

It will not run against the Yahoo cache because that cache has no historical
contract-level quotes. Import ORATS data first; use the inspect command before
research to verify coverage.

## Scanners

### Put Selling Scanner — `put_scanner.py`

Finds stocks with attractive premium for selling cash-secured puts or iron condors. Scores on Ichimoku / Fibs / RSI / IV / NDX momentum + acceleration / earnings proximity.

```bash
python3 put_scanner.py -w watchlist.yaml
python3 put_scanner.py -w watchlist.yaml --skip-iv         # fast mode
python3 put_scanner.py -w watchlist.yaml --skip-earnings   # skip earnings fetch
```

**Scoring (0–100)** weights RSI 30–45 sweet spot, price above Ichimoku cloud, near Fib 0.618/0.5 support, positive but non-parabolic momentum, NDX outperformance, near 50MA, and high IV.

The final score is now **90% of that setup score plus 0–10 entry-timing
points**, preserving room for a red-day preference even at the score ceiling.
Entry points require price above both the cloud and the 50-day average, with
the 50-day average higher than five sessions ago. A decline of 0.25–1.0 times
the prior 14-bar average true range earns 10 points; smaller declines or
declines over 1.0 through 1.5 ATR earn 4. Larger selloffs, flat/up days, broken
trends, and missing volatility data earn zero. Daily change compares the
latest bar with the prior close, including any overnight gap. These are
unvalidated ranking heuristics, not probabilities or proven return improvements.

The dashboard shows **Day %**, **Entry** points and setup details, the price-bar
date, and an **Uptrend + Pullback** filter. Cached bars can be older than today;
an intraday bar represents the move so far. Actual option quotes and IV remain
separate score inputs: a red day does not guarantee richer premium when the
selected strike changes to maintain the target delta.

**Dashboard header** shows NDX derivatives — NDX′ (momentum) and NDX″ (acceleration). NDX″ > 0 means accelerating market, great for selling puts. NDX″ < 0 means fading rally, be selective.

| Option | Default | Description |
|--------|---------|-------------|
| `-w, --watchlist` | built-in list | Watchlist file (.txt, .csv, .yaml) |
| `-p, --period` | `9mo` | Data lookback period |
| `-o, --output` | `put_scanner_dashboard.html` | Output HTML file |
| `--skip-iv` | off | Skip IV fetch (much faster) |
| `--skip-earnings` | off | Skip earnings-date fetch |
| `--min-price` | none | Min stock price filter |
| `--max-price` | none | Max stock price filter |
| `--cache` | off | Use cached data from `data_pull.py` |

---

### Long Call / LEAPS Scanner — `long_call_scanner.py`

Finds stocks in strong uptrends that just pulled back — the classic swing-LEAPS entry. Includes an embedded backtest plus earnings-proximity risk flagging.

Three conditions must all hold for a signal: (1) strong uptrend — price above 200MA, 50MA above 200MA, 200MA sloping up; (2) recent pullback — 2–12% below 20-day high, or RSI reset; (3) structure intact — still above 200MA.

```bash
python3 long_call_scanner.py -w watchlist.yaml
python3 long_call_scanner.py -w watchlist.yaml --signals-only
python3 long_call_scanner.py -w watchlist.yaml --skip-backtest --skip-iv  # fastest
```

**Scoring (0–100):** trend strength (30), pullback quality (25), momentum inflection (15), trend quality/drawdown (10), IV context (10), backtest edge (10).

**Backtest** walks through 3 years of history, fires the signal at every valid date, and simulates holding for 45/90/180 days. Look for win rate ≥60%, avg return ≥3%, profit factor ≥1.5, with at least 3 signals.

| Option | Default | Description |
|--------|---------|-------------|
| `-w, --watchlist` | required | Watchlist file (.txt, .csv, .yaml) |
| `-p, --period` | `2y` | Data lookback (when skip-backtest) |
| `--backtest-years` | `3` | Backtest history length |
| `-o, --output` | `long_call_dashboard.html` | Output HTML file |
| `--skip-iv` | off | Skip IV fetch |
| `--skip-backtest` | off | Skip backtest (much faster) |
| `--skip-earnings` | off | Skip earnings-date fetch |
| `--signals-only` | off | Only show tickers with active signals |
| `--min-price` | none | Min stock price filter |
| `--max-price` | none | Max stock price filter |
| `--cache` | off | Use cached data from `data_pull.py` |

---

### Butterfly Spread Scanner — `butterfly_scanner.py`

Finds stocks stuck in tight ranges — ideal for butterfly spreads that profit when price stays near a center strike at expiration.

What "good" looks like: low ADX (<25), ADX falling, tight Bollinger Bands, narrow recent range, RSI near 50, IV elevated vs realized vol, price pinned near a round number.

```bash
python3 butterfly_scanner.py -w watchlist.yaml
python3 butterfly_scanner.py -w watchlist.yaml --skip-iv
python3 butterfly_scanner.py --min-price 20 --max-price 500
```

| Option | Default | Description |
|--------|---------|-------------|
| `-w, --watchlist` | built-in list | Watchlist file (.txt, .csv, .yaml) |
| `-p, --period` | `9mo` | Data lookback period |
| `-o, --output` | `butterfly_dashboard.html` | Output HTML file |
| `--skip-iv` | off | Skip IV fetch |
| `--skip-earnings` | off | Skip earnings-date fetch |
| `--min-price` | none | Min stock price filter |
| `--max-price` | none | Max stock price filter |
| `--cache` | off | Use cached data from `data_pull.py` |

---

## Morning Launch — `morning.sh`

This is the opening routine: it runs the strategy scanners, then opens **Morning Briefing**—a retro dark-synth command center for the S&P 500, Nasdaq 100, Dow, Russell 2000, VIX, 10-year yield, WTI crude, gold, and Bitcoin.

```bash
./morning.sh
```

Morning Briefing is an opening snapshot, not an auto-refreshing feed. Press **Start Synth** to enable its browser-generated dark-synth bed (browsers require an interaction before audio can play).

## Scanner Workflow — `daily.sh`

One command to pull data, run all four scanners, and open every strategy dashboard. Use `morning.sh` when you also want the command center.

```bash
./daily.sh
```

What it does:

1. Pulls market data (prices, options chains, earnings) via `data_pull.py`
2. Runs the put scanner against the cache
3. Runs the long call scanner against the cache
4. Runs the butterfly scanner against the cache
5. Runs the straddle scanner against the cache
6. Opens all four dashboards in your browser

The script reads `watchlist.yaml` and passes `--cache` to all four scanners so
they can reuse the data pull. Runtime depends on watchlist size and Yahoo rate
limits.

---

## Morning Data Pull — `data_pull.py`

Fetches all market data once (prices, options chains, earnings) and caches it locally. Then run any scanner with `--cache` to reuse the data instead of hitting yfinance again. Useful when running multiple scanners back-to-back or iterating on one.

```bash
python3 data_pull.py -w watchlist.yaml
python3 data_pull.py -w watchlist.yaml --skip-options  # price + earnings only

# Then run scanners against the cache:
python3 put_scanner.py -w watchlist.yaml --cache
python3 long_call_scanner.py -w watchlist.yaml --cache
python3 butterfly_scanner.py -w watchlist.yaml --cache
python3 straddle_scanner.py -w watchlist.yaml --cache
```

| Option | Default | Description |
|--------|---------|-------------|
| `-w, --watchlist` | required | Watchlist file (.txt, .csv, .yaml) |
| `-p, --period` | `2y` | Price history lookback |
| `--skip-options` | off | Skip options chain fetch (faster) |
| `--skip-earnings` | off | Skip earnings-date fetch |
| `--max-expiries` | `12` | Max option expiry dates to pull per ticker |

---

## Earnings Proximity

Scanners use upcoming earnings dates to flag or adjust setups affected by an
earnings announcement.

**LEAPS penalty (long calls):**
- ≤14 days: −15 (IV crush kills calls regardless of direction)
- 15–30 days: −5 (earnings dynamics dominate the first month)
- \>30 days: no penalty

**Put selling penalty:**
- ≤3 days: −12 (don't sell puts into an imminent print)
- 4–7 days: −8 (gap risk > premium)
- 8–14 days: −3 (acceptable if IV is juicy)
- 15+ days: no penalty — often the sweet spot

**Dashboard features:** ERN column (color-coded days to earnings), "No Earnings Risk" filter button, red warning banner on imminent earnings, terminal warning listing affected signals.

Skip with `--skip-earnings` if you're iterating fast or getting rate-limited.

---

## Watchlist Format

All four scanners accept the same watchlist format. Edit your local copy of
`watchlist.yaml` to change the tickers used by the workflow scripts.

```yaml
tickers:
  - symbol: TSLA
    sector: EV
    notes: always juicy premium
  - symbol: NVDA
    sector: Semis
  - symbol: COIN
    sector: Crypto
```

Also supports `.csv` (`ticker,sector,notes`) and `.txt` (one ticker per line, `#` for comments). Sector and notes are optional.

---

## Dashboard Controls

All three dashboards share the same interaction model:

- **Click column headers** to sort
- **Search box** to filter by ticker or sector
- **Filter buttons** vary by scanner (Top 10, Above Cloud, High IV, Signal Only, BT Edge, etc.)
- **↑↓ or ←→** to cycle through tickers
- **Enter** to select first
- **Chart panel** shows candlesticks with overlays (Ichimoku, Fibs, MAs, volume) — toggle via legend

---

## Troubleshooting

**"ModuleNotFoundError: No module named 'yfinance'"** — your python3 and pip3 point to different installs:
```bash
python3 -m pip install yfinance pandas numpy pyyaml
```

**"JSONDecodeError" on every ticker** — Yahoo is rate-limiting:
```bash
rm -rf ~/Library/Caches/py-yfinance  # clear cache, wait 30s, retry
python3 put_scanner.py -w watchlist.yaml --skip-iv
```

**Stale yfinance:**
```bash
python3 -m pip install --upgrade yfinance
```

---

## Weekly Direction Model

`weekly_direction_model.py` is a three-class classifier that predicts whether
each watchlist ticker finishes the following week **DOWN**, **FLAT**, or **UP**.
It is deliberately unlike the rest of this repo: it touches no option chains and
emits no trade recommendation. It is a research harness for directional edge in
the underlying, validated strictly walk-forward.

```bash
python3 weekly_direction_model.py -w watchlist.yaml            # full run
python3 weekly_direction_model.py -w watchlist.yaml --model logit   # linear baseline
python3 weekly_direction_model.py --tickers NVDA,AMD,SPY --years 5  # quick check
python3 weekly_direction_model.py -w watchlist.yaml --flat-band 0.75
```

Outputs `weekly_direction.html` (diagnostics dashboard), plus
`data/direction/predictions_<date>.csv`, `oos_predictions.csv` and
`diagnostics.json`. Daily bars are cached to `data/direction/raw_daily.parquet`,
so repeat runs skip the download. A full 68-ticker, 10-year run takes about six
minutes; add `--skip-importance` to halve it.

### How the label is defined

The forward one-week log return is bucketed against a **volatility-scaled band**,
not a fixed percentage:

```
UP    if fwd_ret >  max(flat_band * sigma_t, 0.5%)
DOWN  if fwd_ret < -max(flat_band * sigma_t, 0.5%)
FLAT  otherwise
```

`sigma_t` is the trailing 26-week standard deviation of weekly returns, known as
of week `t`. A 2% week in SPY and a 2% week in MSTR are not the same event, and a
fixed threshold would label them identically. Using a trailing rather than
full-sample sigma matters: a full-sample sigma would leak future volatility into
a past label.

### Why it is built this way

**Walk-forward, never k-fold.** Training is on an expanding window of weeks
strictly before each test block, with a one-week purge gap between them. Without
that gap the last training row's outcome window overlaps the first test week and
the model is handed part of its own answer. Random k-fold on a time series leaks
the future into the past and manufactures accuracy that evaporates live.

**Pooled across tickers, not one model per name.** Ten years of weekly bars is
roughly 520 rows per ticker, far too little to fit anything nonlinear. Pooling
~68 tickers gives ~29,000 rows. To make pooling coherent, features are expressed
in ticker-relative units: z-scores, percentiles, sigma multiples and
cross-sectional ranks rather than raw dollars.

### Features

116 columns in eight families, all computed on daily bars and sampled at each
Friday close:

| Family | Examples |
|---|---|
| Momentum and derivatives | returns over 1w–12m, acceleration, jerk, 12-1 momentum |
| Trend structure | price vs 10/20/50/200 SMA, MA slopes, ADX, DI spread, Ichimoku |
| Mean reversion | RSI 5/14, Bollinger %B, stochastic, CCI, 60-day z-score |
| Volatility state | realized vol, vol-of-vol, ATR%, skew, kurtosis, Hurst proxy |
| Volume and flow | MFI, OBV slope, volume surge, Amihud illiquidity |
| Market regime | VIX level and percentile, 10y yield, credit appetite, dollar |
| Cross-sectional | within-week percentile ranks, relative strength vs universe |
| Calendar | cyclically encoded week-of-year |

### Reading a prediction row

Each row carries three probabilities, a predicted class, and a directional
score. **The predicted class and the directional score answer different
questions and will sometimes disagree**, which is expected rather than a bug.

`pred_name` is the argmax, the single most likely of the three outcomes.
`directional_score` is p(UP) minus p(DOWN), which ignores the FLAT mass
entirely and measures only the lean between the two directional outcomes.

A name can therefore show the strongest UP lean in the universe and still be
labeled FLAT, because FLAT was individually the most likely single outcome.
Sort by `directional_score` when you want a ranking of directional conviction,
and read `pred_name` when you want the model's single best guess. Given how
often FLAT wins the argmax, the score is the more useful of the two columns.

The `band` column is how far that ticker must move for the week to count as
directional at all, expressed as a percentage of price. Two names with the same
directional score are not making the same claim if one has a 2% band and the
other a 7% band.

### Reading the diagnostics

The dashboard prints a baseline beneath every metric, because none of these
numbers mean anything alone. Three-class accuracy below the majority-class
baseline is normal and expected here: the model spreads its calls across classes
instead of always guessing FLAT. **Directional AUC** (UP vs DOWN with FLAT
excluded) is the metric that matters, because it asks whether the model calls
direction correctly given that the market actually moved.

The cumulative-edge chart is a **diagnostic, not a backtest**. It has no costs,
no slippage, no borrow and no position limits. It only answers whether errors
are spread randomly or concentrated in the weeks that matter.

### What the results actually show

Measured over 24,727 out-of-sample predictions from 2018 to 2026 using the
original research universe. The example watchlist produces different results.

Mean and standard deviation across five random seeds, each a full
walk-forward over the same 24,727 out-of-sample predictions:

| Metric | Mean | SD | Baseline | SDs above baseline |
|---|---|---|---|---|
| AUC, UP vs rest | 0.5274 | 0.0025 | 0.5000 | ~11 |
| AUC, one-vs-rest macro | 0.5298 | 0.0011 | 0.5000 | ~27 |
| Balanced accuracy | 0.3569 | 0.0029 | 0.3333 | ~8 |
| Directional AUC (UP vs DOWN) | 0.5067 | 0.0034 | 0.5000 | ~2 |
| 3-class accuracy | 0.3992 | 0.0026 | 0.4208 (majority) | below |
| Log loss | ~1.14 | — | 1.080 (prior) | worse |

**There is a small but statistically real signal here, and it is not the one
you would expect.** Four things to be honest about:

1. **Directional skill is the weakest part, not the strongest.** Directional
   AUC averages 0.5067 with a standard deviation of 0.0034 across seeds,
   roughly two standard deviations above chance. Runs also drifted between
   0.5030 and 0.5176 during development, but part of that spread turned out to
   be a cache bug (see below) rather than model variance. Either way the
   margin is thin: do not build a long/short strategy on this number, and do
   not treat a single run of it as evidence for anything.

   *On the cache bug and the seed table.* The seed sweep was measured before
   the META truncation was found and fixed. A clean rerun afterwards gave
   directional AUC 0.5110 and UP-vs-rest 0.5258, within the spread already
   reported, so repairing the data changed nothing material. One ticker out of
   68 could not have manufactured the result either way.
2. **Separating UP weeks from everything else is far more robust.** UP-vs-rest
   AUC averages 0.5274 with a standard deviation of 0.0025, about eleven
   standard deviations above chance and stable across every seed. The model is
   better at recognizing conditions that precede an up week than at calling
   direction once the market has decided to move. That asymmetry is the most
   useful thing this harness found.
3. **Log loss is worse than the prior baseline.** The probabilities are
   overconfident in absolute terms even where their *ranking* has real skill.
   Treat the outputs as a relative sort, not as literal probabilities.
4. **The model's most confident directional calls are its worst ones.** This
   is the finding that should stop you from trading it. As the probability
   threshold rises, the hit rate on positions actually taken goes *down*, and
   crosses below a coin flip:

   | min p | coverage | directional hit rate | edge (bps) |
   |---|---|---|---|
   | 0.34 | 99.8% | 0.512 | +3.9 |
   | 0.45 | 64.9% | 0.514 | +5.7 |
   | 0.50 | 43.4% | 0.496 | −24.7 |
   | 0.55 | 27.0% | 0.469 | −62.6 |
   | 0.65 | 8.6% | 0.463 | −82.7 |
   | 0.70 | 4.0% | 0.448 | −119.0 |

   A model with no edge would hold flat near 0.500. This one inverts, and it
   inverts exactly where you would size up. Sizing by model confidence would
   have been actively harmful.

   The trap is that plain accuracy rises over the same range, from 0.400 to
   0.444, which looks like confidence filtering working. That climb is entirely
   the model getting better at calling FLAT. FLAT pays nothing. Never read the
   accuracy column on its own.

Gradient boosting beats the linear baseline on every metric, so the
nonlinearity is earning its place. The honest summary: weekly *direction* from
public price and regime data is close to unpredictable, but the *state* of a
name relative to its universe carries a small, repeatable signal. That is the
expected result and exactly what a leak-free harness should report.

Run the same seed sweep on your watchlist with:

```bash
for s in 1 7 42 99 2024; do
  python3 weekly_direction_model.py -w watchlist.yaml --seed "$s" \
      --skip-importance -o "weekly_direction_seed_${s}_dashboard.html" \
    | grep -E "AUC|accuracy|seed=" | sed "s/^/seed $s: /"
done
```

Each run is a full walk-forward and takes several minutes. Give each one its
own `-o` path, otherwise every run overwrites the same dashboard and the last
seed silently wins. Compare the spread across seeds, not any single number.

### A cache trap worth knowing about

Daily bars are cached in `data/direction/raw_daily.parquet` and shared across
runs. Until this was fixed, a narrow run such as

```bash
python3 weekly_direction_model.py --tickers META,NVDA --years 6
```

replaced those symbols' cached rows with the shorter pull, silently truncating
their history for every later full-watchlist run. The damage is invisible in
the output: the affected names simply contribute fewer early weeks, which
shifts breadth, cross-sectional ranks and every fold spanning the lost period.
It cost real confusion here before it was caught.

The merge now keeps the union of old and new bars per symbol, so a short run
can no longer shorten a longer one, while genuine split and dividend
re-adjustments still win on conflict. If you suspect a stale cache, audit it:

```bash
python3 -c "
import pandas as pd
df = pd.read_parquet('data/direction/raw_daily.parquet')
g = df.groupby('symbol')['date'].agg(['min','count']).sort_values('min')
print(g.tail(25))"
```

Every late start date should correspond to a real listing or IPO date. Anything
else is a truncated symbol; refetch it with `--no-cache`.

### Where this could go

**Follow the signal that is actually there.** The seed table says UP-vs-rest
is roughly eleven standard deviations above chance while direction is barely
two. The natural next model is therefore a binary UP-vs-rest classifier rather
than a three-class one. That reframing costs nothing, since the label and
feature code already support it, and it optimizes the thing the data says is
learnable instead of the thing that sounded intuitive at the outset.

**Then add the ORATS data** already imported for the backtester. Implied
volatility, skew, term structure and put/call open-interest ratios carry
forward-looking information that price history structurally cannot, and are the
natural next feature family.

Beyond those two: earnings proximity as an explicit feature, sector-relative
rather than universe-relative ranks, and a regime-gated model that predicts
only when the tape is in a state it has demonstrated skill in.

Whatever you try, re-run across several seeds and compare the spread. The
0.518 directional AUC that looked like a result turned out to be a lucky draw
against a true value near 0.507, and any single run can mislead you the same
way.

---

## Files

| Files | Purpose |
|---|---|
| `put_scanner.py`, `long_call_scanner.py`, `condor_scanner.py`, `butterfly_scanner.py`, `straddle_scanner.py` | Strategy scanners |
| `data_pull.py`, `cache_utils.py` | Market data and shared cache |
| `daily.sh`, `morning.sh`, `morning_briefing.py` | Scanner and market briefing workflows |
| `strategy_selector.py` | Compare and rank strategy setups |
| `orats_import.py`, `import_orats.sh`, `options_backtester.py` | Historical chain import and daily options backtests |
| `weekly_direction_model.py`, `regime_signal.py`, `zerodte_backtester.py` | Direction, regime, and intraday options research |
| `watchlist.example.yaml`, `.env.example` | Sample watchlist and ORATS configuration |
