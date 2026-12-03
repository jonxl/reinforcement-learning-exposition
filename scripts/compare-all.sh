#!/usr/bin/env bash
# Train once per algorithm/problem; reuse saved runs for all three report views.
# Usage: bash scripts/compare-all.sh --steps RESULTS_DIR [--auto|--cpu|--gpu]
# Rebuild only: bash scripts/compare-all.sh --report RESULTS_DIR
# --steps explicitly selects environment steps, NOT completed episodes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-}
root=${2:-}
device=${3:---auto}
if [[ "$mode" != --steps && "$mode" != --report ]] || [[ -z "$root" ]] || (( $# > 3 )); then
    echo 'Usage: bash scripts/compare-all.sh --steps|--report RESULTS_DIR [--auto|--cpu|--gpu]' >&2
    echo '--steps means exactly 1,000,000 environment steps per seed; episodes are not supported.' >&2
    exit 2
fi
if [[ "$device" != --auto && "$device" != --cpu && "$device" != --gpu ]]; then
    echo 'Device must be --auto, --cpu or --gpu.' >&2
    exit 2
fi
if [[ "$mode" == --steps ]]; then
    if [[ -e "$root" ]]; then
        echo "Output already exists: $root; choose a fresh directory or use --report." >&2
        exit 2
    fi
    # Fixed statistical controls. Seed batching is a memory/scheduling control;
    # all 256 seeds still run. Diverged seeds retain the runner's freeze behavior.
    controls=(--seeds 256 --steps 1000000 --checkpoints 100 --master-seed 0
              --workers 4 --seed-batch-size 8 --workers-per-gpu 1 "$device")
    # Monte Carlo is trained once and shown as a reference in all three views.
    python scripts/run.py matched-lq "${controls[@]}" \
        --algos monte_carlo ppo-lg td3-lg td-mpc2-lg ppo-nn td3-nn td-mpc2-nn \
        --out "$root/lqr"
    # TD-MPC2-LG supports only bounded scalar LQR; it cannot run these NLQRs.
    # Matched presets give the same per-algorithm settings across problem sets
    # and divide 1,000,000 exactly. No extra linear reference is trained here.
    python scripts/run.py suite "${controls[@]}" \
        --algos monte_carlo ppo-lg td3-lg ppo-nn td3-nn td-mpc2-nn \
        --count 10 --generator-seed 0 --profile moderate --gamma .99 \
        --training-profile matched --no-lqr-reference --out "$root/nlqr"
fi
python scripts/run.py report "$root/lqr" "$root/nlqr" --grouped --out "$root/report"
printf 'Final report: %s/report/benchmark.tex (and benchmark.pdf when LaTeX is installed)\n' "$root"
