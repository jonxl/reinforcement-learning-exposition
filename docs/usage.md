# Running experiments

[README](../README.md) · [Reading the graphs](reading-the-graphs.md) · [Creating reports](reports.md)

## Install

Run commands from the repository root with Python 3.12+ and `uv` installed:

```sh
uv sync --extra lq
```

The `lq` extra adds Numba for structured TD-MPC2. `uv sync` alone is sufficient
for the other variants. The project uses NumPy, SciPy, Matplotlib, and PyTorch;
PyTorch wheels are selected by platform as described under CPU and CUDA below.

## Start with one run

```sh
uv run main.py baseline --problem lqr
uv run main.py crude --algos monte_carlo --problem lqr \
  --seeds 1 --workers 1 \
  --set total_steps=10000 n_checkpoints=10
```

`baseline` prints the exact optimal cost and controller. `crude` trains, saves
results, and generates figures and a summary. Its output is
`results/crude_<timestamp>_lqr/`, with `monte_carlo/arrays.npz`,
`monte_carlo/meta.json`, and a `report/` directory. Start with
`report/monte_carlo_runs.png`. One seed illustrates a trajectory; it cannot measure
variation across training runs.

To compare Monte Carlo and linear-Gaussian PPO across seeds:

```sh
uv run main.py crude --algos monte_carlo ppo-lg --problem lqr \
  --seeds 8 --workers 4 \
  --set total_steps=100000 n_checkpoints=10
```

Use `run --algo ...` instead of `crude --algos ...` to save one algorithm without
generating a report. Rebuild figures later with `report`, passing the printed run
directory. Runs combined in one report must have the same problem, parameters,
and discount.

## Single-seed reports by representation

```sh
bash scripts/report-variants.sh
```

This runs structured variants (`ppo-lg`, `td3-lg`, `td-mpc2-lg`), then neural
variants (`ppo-nn`, `td3-nn`, `td-mpc2-nn`), with Monte Carlo in both reports.
Each uses one seed, the same bounded LQR problem, and 10,000 interactions.
Open `structured/benchmark_report/benchmark.pdf` and
`neural/benchmark_report/benchmark.pdf` in the printed output directory.
LaTeX sources (`benchmark.tex`) and HTML are also saved. PDF compilation
requires `latexmk` and `pdflatex`; without them the sources remain available.
These are single trajectories, not estimates of variation across seeds.

Optional arguments set a fresh output directory, steps (a multiple of 2,000),
and neural execution device:

```sh
bash scripts/report-variants.sh results/variants_long 1000000 --gpu
```

Algorithm families live in `algos/ppo.py`, `algos/td3.py`, and
`algos/td_mpc2.py`, each exposing `LGConfig`/`train_lg` and
`NNConfig`/`train_nn`. Monte Carlo lives in `algos/monte_carlo.py`.
TD3-LG retains its matched defaults and their known critic instability;
its report description records that limitation.

## All algorithms on one matched problem

```sh
uv run --extra lq main.py matched-lq \
  --algos monte_carlo ppo-nn ppo-lg td-mpc2-nn td-mpc2-lg td3-lg td3-nn \
  --seeds 40 --steps 1000000 --checkpoints 20 \
  --workers 4 --master-seed 0 \
  --out results/all_algorithms
```

This uses bounded scalar LQR: initial state 1, discount 0.99, dynamics
`x_next = x + u`, stage cost `x² + u²`, and applied actions clipped to `[-2, 2]`.
The exact LQR optimum is attainable from this initial state under those bounds.
Methods receive the same physical interaction budget per seed, although their
optimizer work, resets, and planning costs differ.

The full command uses 280 million training interactions plus evaluation. Try
`--seeds 3 --steps 10000 --checkpoints 5 --out results/all_algorithms_trial`
first for a smaller experiment. Matched budgets must be positive multiples
of 2,000. Structured TD-MPC2 and TD3-LG start with 2,500 warmup interactions.

The command automatically creates an HTML and LaTeX report under
`results/all_algorithms/benchmark_report/`.

## Generated nonlinear suite

```sh
uv run main.py suite \
  --algos monte_carlo ppo-nn ppo-lg td-mpc2-nn \
  --count 10 --seeds 40 --steps 102400 --checkpoints 20 \
  --workers 4 --generator-seed 0 --master-seed 0 \
  --out results/nonlinear_suite
```

This runs one scalar LQR reference and ten generated nonlinear problems with known
optima. Each problem gets its own seed averages and report; results are not pooled
across problems. This allocates 180,224,000 training interactions plus evaluation.
Suite budgets must be positive multiples of 512. For a small trial, use
`--count 1 --seeds 2 --steps 4096 --checkpoints 4` and a fresh output path.

Both neural algorithms default to two hidden layers of 64 units with tanh
activations, including in this suite. This matches hidden width and depth, not
total parameter count: TD-MPC2 retains its encoder, dynamics, cost, actor and
five critics, with a 16-dimensional latent state. It remains a compact adaptation
of TD-MPC2 rather than the upstream reference architecture.

`--generator-seed` fixes the problem collection; `--master-seed` fixes the training
seed draws. `--profile moderate` is the default generator profile; `aggressive`
selects the alternative profile. Saved `problems.json` records the actual problem
parameters and exact references.

## Algorithm choices

| CLI name | Implementation | Matched bounded LQR | Generated suite |
| --- | --- | --- | --- |
| `monte_carlo` | Tabular first-visit Monte Carlo control | Yes | Yes |
| `ppo-nn` | Neural Gaussian actor and neural value critic | Yes | Yes |
| `ppo-lg` | Linear-Gaussian actor and quadratic-feature critic | Yes | Yes |
| `td-mpc2-nn` | Neural encoder, dynamics, cost model, actor prior, and distributional critics | Yes | Yes |
| `td3-lg` | Deterministic linear actor and twin quadratic-feature critics (TD3) | Yes | Yes |
| `td3-nn` | Deterministic neural actor (`b·tanh` when bounded) and twin neural critics, the paper's 400-300 ReLU networks (TD3) | Yes | Yes |
| `td-mpc2-lg` | Scalar structured models and a linear-Gaussian actor prior | Yes | No |

The TD-MPC2 variants are project adaptations, not exact upstream reproductions.
The neural variant uses the problem's discount and imposes no artificial action
bounds on unbounded nonlinear problems. The structured variant supports only
`lqr_bounded`. PPO variants differ in critic and implementation as well as actor.

Legacy aliases remain accepted: `ppo` means `ppo-nn`; `ppo_linear` and `ppo-lq`
mean `ppo-lg`; `tdmpc2_lq` and `td-mpc2-lq` mean `td-mpc2-lg`. Historical reports
may use older labels; consult their recorded setup before comparing results.

## Configuration and seeds

| Option | Meaning |
| --- | --- |
| `--seeds` | Independent training runs per algorithm and problem |
| `--master-seed` | Seed used to draw training seed identifiers |
| `--steps` | Training interactions per seed in `suite` and `matched-lq` |
| `--checkpoints` | Evaluation schedule setting in `suite` and `matched-lq` |
| `--workers` | CPU worker processes |
| `--seed-batch-size` | Seeds per worker job, independent of total seed count |
| `--out` | New experiment directory for `suite` and `matched-lq` |

For `run` and `crude`, use `--set total_steps=... n_checkpoints=...` for algorithm
settings and `--problem-set key=value` for problem parameters. Overrides must be
fields supported by the chosen algorithm; shared overrides in `crude` must work
for every selected algorithm. These commands also accept `--gamma` and `--problem`.
Use `uv run main.py <command> --help` for command-specific options.

Seed batching controls execution rather than sample count. Each seed has its own
random stream. Keep configuration, seed identifiers, problem parameters, and
software versions with results you want to reproduce.

## CPU and CUDA

CPU is the default. Training commands accept mutually exclusive `--cpu` and
`--gpu`. GPU execution requires a CUDA-enabled PyTorch installation and a working
NVIDIA driver compatible with the installed CUDA runtime. Run `uv sync` on all
platforms: the project automatically selects CUDA 13.2 PyTorch wheels on Windows
and Linux, and native PyTorch wheels on macOS (Apple Silicon, macOS 14 or newer
with the current dependency versions; Intel Macs are not supported by this lockfile).
No separate CUDA toolkit is needed.
The process must have access to the GPU devices (a restricted sandbox may hide them).
`--gpu` checks visible CUDA devices with a small float64 computation, skips
unusable devices, and falls back to CPU with a warning if none work. This handles
missing GPUs and drivers that cannot execute this build; it does not install a
different CUDA runtime or update drivers automatically. macOS uses CPU; Apple
Metal/MPS acceleration is not implemented. Structured variants and Monte Carlo
retain CPU backends. A failure later during training is not automatically retried.

The same command works in Windows PowerShell, macOS, and Linux shells:

```sh
uv run main.py run --algo ppo-nn --seeds 8 --gpu --seed-batch-size 4
```

```sh
uv run main.py suite --algos ppo-nn td-mpc2-nn \
  --count 2 --seeds 8 --steps 10240 \
  --gpu --seed-batch-size 4 --out results/gpu_trial
```

CUDA defaults to one spawned worker per device with work. Set `--workers-per-gpu`
to run multiple independent training processes on each GPU; `--workers` controls
CPU execution and CPU fallback. Workers pull seed batches as they finish, and
their total number is capped by the number of batches. For example, this runs
64 seeds in batches of 8, with up to two concurrent workers per GPU:

```sh
uv run main.py run --algo ppo-nn --seeds 64 --gpu --workers-per-gpu 2 --seed-batch-size 8
```

Each worker uses additional GPU memory. More workers are not guaranteed to be
faster; compare elapsed time for the same experiment. Suites still run algorithms
and problems in sequence; this option parallelizes seed jobs within each run.

Interactive terminals automatically show an overall completed-seed bar and one
training bar for each active seed, with physical steps, PPO iterations or TD
updates, elapsed time, and estimated time remaining. PPO and TD-MPC2-NN seeds in the same batch
advance together, with one row for every active seed. The
rows use compact labels: `B1` is batch 1, `s...` is the seed identifier, `it` is
PPO iteration, `upd` is learner updates, and `eval` marks evaluation. Completed
seed bars disappear as workers take the next seed or batch. Evaluation is labeled
separately and a seed counts as complete only after its final evaluation. Progress
is rendered by the parent process, including worker warnings, and is throttled to
avoid printing on every training step. Redirected output disables live bars.
The seed counter describes completed computation. Each completed batch is also
saved under `batches/`; the consolidated run is saved after all batches complete.

The default CUDA seed batch is set per algorithm where measured throughput levels
off: 1024 seeds for `ppo-nn` and 256 for `td-mpc2-nn` (`gpu_seed_batch` in
`algos/families.py`). Each seed is an independent network on a leading seed axis,
so a batch is one set of batched GPU calls; larger `--seeds` are split into such
batches. Batches larger than eight seeds show one progress row per batch.

Neural networks run in float32 on CUDA and float64 on CPU by default
(`--set precision=float64` forces float64 on the GPU; consumer GPUs run float64 at
a small fraction of float32 speed). Environments, costs, gaps and replay stay
float64 NumPy. Compare GPU runs with GPU runs: a float32 run is not bit-identical
to a CPU run of the same seed.

Measured on an RTX 3060 (nonlinear suite problem, per seed; old = float64, 16 seeds
per batch): TD-MPC2-NN 4.35 s -> 0.22 s at 256 seeds; PPO-NN 192 ms -> 10 ms at
1024 seeds. TD-MPC2-NN plans every evaluation stream in one batch and keeps the
planner on the device, with one host transfer per environment step. Environment
simulation stays on the CPU. Large batches need host memory for TD-MPC2 replay
(about 5.6 MB per seed at the full 100k capacity). There is no automatic
out-of-memory retry. Metadata records requested and actual execution devices.

## Saved results and reruns

Suite and matched runs refuse an existing output directory. Choose a new path
for another experiment. Each contains:

- `problems.json`: problem collection, algorithms, seeds, and experiment settings.
- `<problem>/<algorithm>/arrays.npz`: training checkpoints and per-seed metrics.
- `<problem>/<algorithm>/meta.json`: configuration, seeds, reference, and execution metadata.
- `benchmark_report/`: HTML, figures, statistics, and LaTeX source.

The common runner saves after an entire algorithm run completes. It does not
provide incremental persistence or training resume. Preserve raw `results/`
directories when sharing an experiment: they are ignored by Git, and figures
alone are insufficient to regenerate the analysis.

See [creating reports](reports.md) to rebuild outputs without retraining.

## Extending the implementation

One file per algorithm family:

| File | Contents |
|---|---|
| `algos/ppo.py` | PPO-NN (`NNConfig`, `train_nn`), PPO-LG (`LGConfig`, `train_lg`), the published linear PPO (`PublishedConfig`, `train_published`), and their shared training loop |
| `algos/td_mpc2.py` | TD-MPC2-NN (`NNConfig`, `NNLearner`, `train_nn`), TD-MPC2-LG (`LQConfig`, `LQLearner`, `lq_plan`, `LGConfig`, `train_lg`), replay storage, and the certified bounded evaluator |
| `algos/monte_carlo.py` | Tabular Monte Carlo control |
| `algos/families.py` | Registry: each variant's module, config and train names, devices, GPU batch, presets, labels |
| `utils/envs.py` | Control math, LQR/LQI/NLQR baselines, the energy NLQR family, bounded LQR, registry, simulator, scoring |
| `utils/networks.py` | Independent per-seed MLPs, masked Adam, per-seed clipping and reductions, precision |
| `utils/seeds.py` | Seed drawing, per-seed random streams, training reward window |
| `utils/learning_curves.py` | Concentration bounds and learning-curve statistics |
| `utils/graphs.py`, `utils/benchmarks.py` | Figures; suites, matched comparison and reports |
| `utils/progress.py` | Terminal progress |
| `rollouts.py` | Run driver, device selection, batch merging and persistence |

A registered variant names its module (`backend`) and the config and train
functions in it (`config_name`, `train_name`). Results carry a leading seed axis
and one shared `steps` array; `rollouts.merge_batches` validates that contract
before merging worker results. CPU and CUDA jobs use the same scheduler.
Adding a learner still requires expressing its numerical operations with a seed
axis; a scheduler cannot vectorize an arbitrary Python training loop.

The bounded scalar evaluator retains its certified tail protocol separately from
generic rollout evaluation. Structured TD-MPC2 training accepts an optional
observer for historical checkpoint files, without depending on experiment scripts.
Completed batch files preserve finished work after interruption, but automatic
resume of an interrupted suite is not implemented.
