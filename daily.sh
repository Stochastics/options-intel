#!/usr/bin/env bash
# Scanner workflow. Use ./morning.sh for the complete opening routine.
# Usage: ./daily.sh

set -euo pipefail
cd "$(dirname "$0")"

W=watchlist.yaml

echo "═══════════════════════════════════════════════════"
echo "  OPTIONS INTEL — SCANNER RUN  $(date '+%Y-%m-%d %H:%M')"
echo "═══════════════════════════════════════════════════"

echo ""
echo "[1/5] Pulling market data (prices, options, earnings)..."
python3 data_pull.py -w "$W" -p 2y

echo ""
echo "[2/5] Running put scanner..."
python3 put_scanner.py -w "$W" --cache

echo ""
echo "[3/5] Running long call scanner..."
python3 long_call_scanner.py -w "$W" --cache

echo ""
echo "[4/5] Running butterfly scanner..."
python3 butterfly_scanner.py -w "$W" --cache

echo ""
echo "[5/5] Running straddle scanner..."
python3 straddle_scanner.py -w "$W" --cache

echo ""
echo "═══════════════════════════════════════════════════"
echo "  Done. Opening dashboards..."
echo "═══════════════════════════════════════════════════"

open put_scanner_dashboard.html
open long_call_dashboard.html
open butterfly_dashboard.html
open straddle_dashboard.html
