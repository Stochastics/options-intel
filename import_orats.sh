#!/usr/bin/env bash
# Start or resume the local ORATS historical-options import for watchlist.yaml.
#
# Setup once (never paste a real token into this script or Git):
#   cp .env.example .env
#   # edit .env: ORATS_API_TOKEN=...
#
# Usage:
#   ./import_orats.sh --dry-run       # inspect the request plan, free
#   ./import_orats.sh                 # import/resume 5y, 7–540 DTE
#   ORATS_DTE=7,90 ./import_orats.sh # short-premium-only range

set -euo pipefail
cd "$(dirname "$0")"

ORATS_YEARS="${ORATS_YEARS:-5}"
ORATS_DTE="${ORATS_DTE:-7,540}"

if [[ ! "$ORATS_YEARS" =~ ^[0-9]+$ ]] || (( ORATS_YEARS < 1 )); then
  echo "ORATS_YEARS must be a positive whole number." >&2
  exit 2
fi
if [[ ! "$ORATS_DTE" =~ ^[0-9]+,[0-9]+$ ]]; then
  echo "ORATS_DTE must be MIN,MAX (for example 7,540)." >&2
  exit 2
fi

dry_run=false
for argument in "$@"; do
  [[ "$argument" == "--dry-run" ]] && dry_run=true
done

if [[ "$dry_run" == false ]]; then
  if [[ ! -f .env ]] || ! grep -qE '^ORATS_API_TOKEN=[^[:space:]#]+' .env || grep -q 'replace_with_your_orats_token' .env; then
    echo "Missing ORATS token. Create .env from .env.example and set ORATS_API_TOKEN there." >&2
    echo "  cp .env.example .env" >&2
    exit 2
  fi
fi

echo "ORATS import: watchlist.yaml | ${ORATS_YEARS} years | ${ORATS_DTE} DTE"
python3 orats_import.py \
  --watchlist watchlist.yaml \
  --years "$ORATS_YEARS" \
  --dte "$ORATS_DTE" \
  "$@"
