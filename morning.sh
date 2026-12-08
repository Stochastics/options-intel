#!/usr/bin/env bash
# Morning Launch: run the scanner workflow and open the macro command center.
set -euo pipefail
cd "$(dirname "$0")"
./daily.sh
python3 morning_briefing.py
open morning_briefing.html
