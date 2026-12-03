#!/usr/bin/env bash
# One matched LQR report per representation, with a shared Monte Carlo reference.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
report_root=${1:-results/variants_$(date +%Y%m%d-%H%M%S)}
report_steps=${2:-10000}
neural_device=${3:---auto}
if [[ ! "$report_steps" =~ ^[0-9]+$ ]] || (( report_steps < 2000 || report_steps % 2000 != 0 )); then
    echo 'Steps must be a positive multiple of 2000.' >&2
    exit 2
fi
if [[ "$neural_device" != --cpu && "$neural_device" != --gpu && "$neural_device" != --auto ]]; then
    echo 'Device must be --cpu, --gpu or --auto.' >&2
    exit 2
fi
if [[ -e "$report_root" ]]; then
    echo "Output already exists: $report_root; choose a fresh directory." >&2
    exit 2
fi
python scripts/run.py matched-lq \
    --algos monte_carlo ppo-lg td3-lg td-mpc2-lg \
    --seeds 1 --steps "$report_steps" --checkpoints 5 \
    --workers 1 --master-seed 0 --cpu --out "$report_root/structured"
python scripts/run.py matched-lq \
    --algos monte_carlo ppo-nn td3-nn td-mpc2-nn \
    --seeds 1 --steps "$report_steps" --checkpoints 5 \
    --workers 1 --master-seed 0 "$neural_device" --out "$report_root/neural"
printf 'Reports:\n  %s/structured/benchmark_report/benchmark.tex\n  %s/neural/benchmark_report/benchmark.tex\n' "$report_root" "$report_root"
