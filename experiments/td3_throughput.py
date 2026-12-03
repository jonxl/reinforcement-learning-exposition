"""TD3-LG throughput benchmark on the matched bounded LQR protocol. Run from repository root.

Example: uv run python -m experiments.td3_throughput --out results/td3_throughput

Times the frozen default configuration (``algos.td3.LGConfig``) on the matched protocol's 40 training
seeds for 100,000 interactions each, through the common runner, before any million-step allocation
(the same gate as TD-MPC2-LQ's throughput run). It is a timing measurement: its learning curves are
not part of any comparison, and no setting is chosen from them.
"""
import argparse
import hashlib
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from utils import rollouts
from algos import td3
from utils import envs
from utils.seeds import split_seeds

SOURCES = ['algos/td3.py', 'utils/optim.py', 'utils/rollouts.py', 'utils/gpu.py', 'utils/envs.py', 'experiments/td3_throughput.py']
FULL_STEPS = 1_000_000  # the matched protocol's interactions per seed
FULL_CHECKPOINTS = 20


def time_scoring(problem, n_seeds: int, repeats: int = 3) -> float:
    """Seconds for one checkpoint's certified evaluation of ``n_seeds`` gains (best of ``repeats``)."""
    K = np.linspace(0.0, 1.2, n_seeds).reshape(n_seeds, 1, 1)  # from the initial gain to past K*
    best = np.inf
    for _ in range(repeats):
        tic = time.perf_counter()
        envs.score_gains(problem, K)
        best = min(best, time.perf_counter() - tic)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, default=40)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--checkpoints', type=int, default=2, help='default 2: steps 0, 50k, 100k, on the full grid')
    parser.add_argument('--workers', type=int, default=None, help='processes (default: one per core, up to #seeds)')
    parser.add_argument('--master-seed', type=int, default=0)
    parser.add_argument('--out', default='results/td3_throughput')
    args = parser.parse_args()
    folder = Path(args.out)
    if folder.exists():
        raise FileExistsError(f'{folder} exists; preserve earlier benchmarks and choose a new --out')

    cfg = td3.LGConfig(total_steps=args.steps, n_checkpoints=args.checkpoints)
    problem = envs.make_problem('lqr_bounded')
    tic = time.perf_counter()
    run_dir = rollouts.run('td3-lg', 'lqr_bounded', args.seeds, args.master_seed, problem.gamma, args.workers,
                           dict(total_steps=args.steps, n_checkpoints=args.checkpoints), out_dir=folder / 'td3-lg')
    elapsed = time.perf_counter() - tic
    arrays, meta = rollouts.load(run_dir)
    score_seconds = time_scoring(problem, args.seeds)

    workers = meta['workers']
    train_seconds = meta['wall_seconds']
    per_step = train_seconds / args.steps  # every worker runs its seed chunk through all steps in parallel
    full_train = per_step * FULL_STEPS
    full_eval = score_seconds * (FULL_CHECKPOINTS + 1)
    # td3.Replay in float64: states (episodes x (L + 1) x n), actions (steps x m), rewards (steps)
    replay_bytes = np.dtype(float).itemsize * (
        FULL_STEPS * (problem.n_state + problem.n_control + 1) + -(-FULL_STEPS // cfg.episode_length) * problem.n_state)
    summary = dict(
        purpose='throughput gate; excluded from every comparison; no setting chosen from its outcomes',
        algorithm='td3-lg', problem='lqr_bounded', config=asdict(cfg),
        seeds=split_seeds(0, args.seeds, args.master_seed).eval.tolist(), master_seed=args.master_seed,
        steps_per_seed=args.steps, workers=workers, seeds_per_worker=meta['execution']['seed_batch_size'],
        cpu_count=os.cpu_count(), python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
        source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in SOURCES},
        wall_seconds_total=elapsed, wall_seconds_runner=train_seconds,
        critic_updates_per_seed=meta['critic_updates'], actor_updates_per_seed=meta['actor_updates'],
        interactions_per_second_all_seeds=args.seeds * args.steps / train_seconds,
        microseconds_per_step_per_worker=1e6 * per_step,
        checkpoint_scoring_seconds=score_seconds,
        estimate_full_run=dict(
            steps_per_seed=FULL_STEPS, checkpoints=FULL_CHECKPOINTS, seeds=args.seeds, workers=workers,
            training_seconds=full_train, evaluation_seconds=full_eval, total_seconds=full_train + full_eval,
            replay_bytes_per_seed=replay_bytes, replay_bytes_all_seeds=replay_bytes * args.seeds,
            assumption='linear in steps: same per-step cost, replay sampling is O(batch) at any buffer size'),
        final_mean_gap_at_benchmark_end=float(arrays['gaps'][:, -1].mean()),
        diverged_at_benchmark_end=int(arrays['diverged'][:, -1].sum()),
    )
    (folder / 'manifest.json').write_text(json.dumps(summary, indent=2))
    est = summary['estimate_full_run']
    print(f"td3-lg: {args.seeds} seeds x {args.steps:,} steps on {workers} workers in {train_seconds:.1f} s "
          f"({summary['interactions_per_second_all_seeds']:,.0f} interactions/s, "
          f"{summary['microseconds_per_step_per_worker']:.0f} us per step per worker)")
    print(f"estimate for {args.seeds} x {FULL_STEPS:,}: training {est['training_seconds'] / 60:.1f} min + "
          f"evaluation {est['evaluation_seconds']:.1f} s; replay {est['replay_bytes_all_seeds'] / 2**30:.2f} GiB in total")
    print(f"saved {folder}/")


if __name__ == '__main__':
    main()
