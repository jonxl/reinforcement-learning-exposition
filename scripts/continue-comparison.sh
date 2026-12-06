#!/usr/bin/env bash
# Copy completed work, continue missing seed batches, then rebuild the full report.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if (( $# < 2 )); then
    echo 'Usage: bash scripts/continue-comparison.sh SOURCE NEW_OUTPUT [--auto|--cpu|--gpu] [--inspect] [--seed-batch-size N] [--workers-per-gpu N] [--cpu-workers N]' >&2
    exit 2
fi
python scripts/run.py continue-comparison "$@"
