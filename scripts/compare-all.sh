#!/usr/bin/env bash
# Compatibility wrapper; workflow and fixed controls live in Python.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if (( $# < 2 || $# > 3 )); then
    echo 'Usage: bash scripts/compare-all.sh --steps|--report RESULTS_DIR [--auto|--cpu|--gpu]' >&2
    exit 2
fi
case "$1" in
    --steps) exec python scripts/run.py compare-all "$2" "${3:---auto}" ;;
    --report) exec python scripts/run.py report "$2" ;;
    *) echo 'Expected --steps or --report' >&2; exit 2 ;;
esac
