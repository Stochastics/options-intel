#!/usr/bin/env python3
"""Resumable importer for ORATS historical end-of-day option-chain data.

The importer reads the project's watchlist, requests ORATS strikes history in
10-ticker batches, and saves both the unmodified API payload and a query-ready
Parquet copy.  A local SQLite manifest records completed requests so retries,
interruptions, and later incremental updates do not re-download completed work.

Examples:
  # Validate scope before spending API quota.
  python3 orats_import.py --years 5 --dry-run

  # Initial historical pull (requires ORATS_API_TOKEN in the environment).
  ORATS_API_TOKEN=... python3 orats_import.py --years 5 --dte 7,90

  # A later refresh. Completed requests are skipped by default.
  ORATS_API_TOKEN=... python3 orats_import.py --incremental --dte 7,90

This uses ORATS's delayed/historical `hist/strikes` endpoint.  Each result row
contains call and put quotes for one strike; do not split it into legs until the
strategy engine selects a contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
import yaml


API_URL = "https://api.orats.io/datav2/hist/strikes"
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "orats"
MAX_TICKERS_PER_REQUEST = 10


@dataclass(frozen=True)
class RequestSpec:
    trade_date: str
    tickers: tuple[str, ...]
    dte: str

    @property
    def batch_id(self) -> str:
        payload = f"{','.join(self.tickers)}|{self.dte}".encode()
        return hashlib.sha1(payload).hexdigest()[:12]

    @property
    def key(self) -> str:
        return f"{self.trade_date}:{self.batch_id}"


def load_tickers(path: Path) -> list[str]:
    """Load symbols from the existing YAML watchlist without importing scanners."""
    with path.open() as handle:
        payload = yaml.safe_load(handle) or {}
    root = payload.get("options_bag") if isinstance(payload, dict) and isinstance(payload.get("options_bag"), dict) else payload
    entries = root.get("tickers", root) if isinstance(root, dict) else root
    if not isinstance(entries, list):
        raise ValueError(f"{path} must contain a ticker list")

    tickers: list[str] = []
    for entry in entries:
        symbol = (entry.get("symbol") or entry.get("ticker")) if isinstance(entry, dict) else entry
        if not symbol:
            continue
        symbol = str(symbol).strip().upper()
        if symbol and symbol not in tickers:
            tickers.append(symbol)
    if not tickers:
        raise ValueError(f"No tickers found in {path}")
    return tickers


def load_local_env(path: Path) -> None:
    """Load simple KEY=VALUE lines from a local .env without another dependency."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def chunks(items: list[str], size: int) -> Iterable[tuple[str, ...]]:
    for index in range(0, len(items), size):
        yield tuple(items[index:index + size])


def default_start(years: int) -> date:
    # A calendar-year subtraction handles leap years without extra dependencies.
    today = date.today()
    try:
        return today.replace(year=today.year - years)
    except ValueError:
        return today.replace(year=today.year - years, month=2, day=28)


def business_days(start: date, end: date) -> list[str]:
    if start > end:
        return []
    # ORATS simply returns no data for exchange holidays; avoiding weekends saves
    # quota without requiring a separate exchange-calendar dependency.
    return [day.strftime("%Y-%m-%d") for day in pd.bdate_range(start, end)]


class ImportState:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "import_state.sqlite"
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS requests (
                request_key TEXT PRIMARY KEY,
                trade_date TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                tickers TEXT NOT NULL,
                dte TEXT NOT NULL,
                status TEXT NOT NULL,
                row_count INTEGER,
                raw_path TEXT,
                parquet_path TEXT,
                error TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_batch_date "
            "ON requests(batch_id, trade_date, status)"
        )
        self.connection.commit()

    def is_complete(self, spec: RequestSpec) -> bool:
        row = self.connection.execute(
            "SELECT status FROM requests WHERE request_key = ?", (spec.key,)
        ).fetchone()
        return bool(row and row[0] == "complete")

    def record(self, spec: RequestSpec, status: str, *, row_count: int | None = None,
               raw_path: Path | None = None, parquet_path: Path | None = None,
               error: str | None = None) -> None:
        self.connection.execute(
            """
            INSERT INTO requests (
                request_key, trade_date, batch_id, tickers, dte, status, row_count,
                raw_path, parquet_path, error, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(request_key) DO UPDATE SET
                status = excluded.status,
                row_count = excluded.row_count,
                raw_path = excluded.raw_path,
                parquet_path = excluded.parquet_path,
                error = excluded.error,
                updated_at = excluded.updated_at
            """,
            (
                spec.key, spec.trade_date, spec.batch_id, ",".join(spec.tickers),
                spec.dte, status, row_count,
                str(raw_path) if raw_path else None,
                str(parquet_path) if parquet_path else None,
                error, datetime.now().isoformat(timespec="seconds"),
            ),
        )
        self.connection.commit()

    def latest_common_date(self, batch_ids: list[str]) -> date | None:
        """Return the latest date completed by every current ticker batch."""
        if not batch_ids:
            return None
        placeholders = ",".join("?" for _ in batch_ids)
        rows = self.connection.execute(
            f"""
            SELECT trade_date
            FROM requests
            WHERE status = 'complete' AND batch_id IN ({placeholders})
            GROUP BY trade_date
            HAVING COUNT(DISTINCT batch_id) = ?
            ORDER BY trade_date DESC
            LIMIT 1
            """,
            (*batch_ids, len(batch_ids)),
        ).fetchall()
        return datetime.strptime(rows[0][0], "%Y-%m-%d").date() if rows else None

    def close(self) -> None:
        self.connection.close()


def request_chain(session: requests.Session, token: str, spec: RequestSpec,
                  timeout: int, retries: int) -> list[dict]:
    params = {
        "token": token,
        "ticker": ",".join(spec.tickers),
        "tradeDate": spec.trade_date,
        "dte": spec.dte,
    }
    last_error = "unknown error"
    for attempt in range(retries + 1):
        try:
            response = session.get(API_URL, params=params, timeout=timeout)
            if response.status_code == 200:
                payload = response.json()
                if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                    raise ValueError("response did not contain a data list")
                return payload["data"]
            retryable = response.status_code == 429 or response.status_code >= 500
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
            if not retryable:
                break
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)
        if attempt < retries:
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(last_error)


def output_paths(root: Path, spec: RequestSpec) -> tuple[Path, Path]:
    stem = f"batch={spec.batch_id}__tickers={'-'.join(spec.tickers)}"
    raw_path = root / "raw" / f"trade_date={spec.trade_date}" / f"{stem}.json"
    parquet_path = root / "parquet" / f"trade_date={spec.trade_date}" / f"{stem}.parquet"
    return raw_path, parquet_path


def persist(root: Path, spec: RequestSpec, rows: list[dict]) -> tuple[Path, Path]:
    raw_path, parquet_path = output_paths(root, spec)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    # Keep a provider-faithful record alongside the normalized analytical table.
    raw_path.write_text(json.dumps({"data": rows}, separators=(",", ":")))
    frame = pd.DataFrame(rows)
    # A holiday or unsupported symbol can legitimately return no rows. Preserve
    # that completed request with a schema-valid empty Parquet file instead of
    # making it look like an unfinished import on every later resume.
    if frame.empty:
        frame = pd.DataFrame({
            "source": pd.Series(dtype="string"),
            "imported_at": pd.Series(dtype="string"),
        })
    else:
        frame.insert(0, "source", "orats")
        frame.insert(1, "imported_at", datetime.now().isoformat(timespec="seconds"))
    frame.to_parquet(parquet_path, index=False)
    return raw_path, parquet_path


def parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("dates must be YYYY-MM-DD") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import ORATS historical option chains into local Parquet storage")
    parser.add_argument("--watchlist", "-w", default="watchlist.yaml", help="YAML watchlist (default: watchlist.yaml)")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="local output directory")
    parser.add_argument("--start", type=parse_date, help="first date to import (YYYY-MM-DD)")
    parser.add_argument("--end", type=parse_date, help="last date to import (default: yesterday)")
    parser.add_argument("--years", type=int, default=5, help="history length when --start is omitted (default: 5)")
    parser.add_argument("--incremental", action="store_true", help="start after the latest fully imported date")
    parser.add_argument("--dte", default="7,90", help="ORATS DTE range, e.g. 7,90 (default: 7,90)")
    parser.add_argument("--pause", type=float, default=0.05, help="seconds between API calls (default: 0.05)")
    parser.add_argument("--timeout", type=int, default=60, help="per-request timeout in seconds")
    parser.add_argument("--retries", type=int, default=4, help="retry count for temporary errors")
    parser.add_argument("--force", action="store_true", help="re-import already completed requests")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without requiring a token or making requests")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.years < 1:
        raise SystemExit("--years must be at least 1")
    if args.pause < 0:
        raise SystemExit("--pause cannot be negative")

    watchlist = Path(args.watchlist).expanduser().resolve()
    root = Path(args.data_root).expanduser().resolve()
    tickers = load_tickers(watchlist)
    ticker_batches = list(chunks(tickers, MAX_TICKERS_PER_REQUEST))
    state = ImportState(root)
    try:
        end = args.end or (date.today() - timedelta(days=1))
        start = args.start or default_start(args.years)
        if args.incremental:
            ids = [RequestSpec("2000-01-01", batch, args.dte).batch_id for batch in ticker_batches]
            latest = state.latest_common_date(ids)
            if latest:
                start = latest + timedelta(days=1)

        days = business_days(start, end)
        request_count = len(days) * len(ticker_batches)
        print("ORATS historical import")
        print(f"  Watchlist: {watchlist.name} ({len(tickers)} tickers, {len(ticker_batches)} batches)")
        print(f"  Range:     {start} through {end} ({len(days)} weekdays)")
        print(f"  DTE:       {args.dte}")
        print(f"  Requests:  up to {request_count:,} before resume skips")
        print(f"  Output:    {root}")
        if args.dry_run:
            print("  Dry run complete — no API token or network request used.")
            return 0

        load_local_env(PROJECT_ROOT / ".env")
        token = os.environ.get("ORATS_API_TOKEN", "").strip()
        if not token:
            raise SystemExit("ORATS_API_TOKEN is required. Copy .env.example to .env and fill in the token.")

        session = requests.Session()
        session.headers.update({"User-Agent": "options-intel-orats-importer/1.0"})
        completed = skipped = empty = failed = 0
        total = len(days) * len(ticker_batches)
        index = 0
        for trade_day in days:
            for batch in ticker_batches:
                index += 1
                spec = RequestSpec(trade_day, batch, args.dte)
                if not args.force and state.is_complete(spec):
                    skipped += 1
                    continue
                try:
                    rows = request_chain(session, token, spec, args.timeout, args.retries)
                    raw_path, parquet_path = persist(root, spec, rows)
                    state.record(spec, "complete", row_count=len(rows), raw_path=raw_path, parquet_path=parquet_path)
                    completed += 1
                    empty += int(not rows)
                    print(f"[{index:>5}/{total}] {trade_day} {','.join(batch):<52} {len(rows):>5} rows")
                except Exception as exc:  # Keep going; the manifest enables a safe later resume.
                    failed += 1
                    state.record(spec, "failed", error=str(exc))
                    print(f"[{index:>5}/{total}] {trade_day} {','.join(batch):<52} FAILED: {exc}", file=sys.stderr)
                if args.pause:
                    time.sleep(args.pause)

        print("\nImport summary")
        print(f"  completed: {completed:,}")
        print(f"  skipped:   {skipped:,}")
        print(f"  empty:     {empty:,} (typically holidays or unsupported symbols)")
        print(f"  failed:    {failed:,}")
        print(f"  manifest:  {state.path}")
        return 1 if failed else 0
    finally:
        state.close()


if __name__ == "__main__":
    raise SystemExit(main())
