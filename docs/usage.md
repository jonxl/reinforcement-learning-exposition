# Running experiments

[README](../README.md) · [Reading the graphs](reading-the-graphs.md) · [Creating reports](reports.md)

## Install

Run commands from the repository root with Python 3.12+ and `uv` installed:

```sh
python scripts/run.py devices
```

The launcher installs the dependencies and the `lq` extra (Numba) in a dedicated
`.venv-hardware` environment, then reports the installed PyTorch backend and
usable devices. `devices` probes kernels without training. All commands below
use this launcher so an AMD installation is preserved.

The existing `uv sync --extra lq` / `uv run main.py ...` workflow remains available
for the repository's NVIDIA lockfile. It pins CUDA wheels on Linux and Windows;
it is not the AMD setup path. The two environments are separate.

## Start with one run

```sh
python scripts/run.py baseline --problem lqr
python scripts/run.py crude --algos monte_carlo --problem lqr \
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
python scripts/run.py crude --algos monte_carlo ppo-lg --problem lqr \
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
python scripts/run.py matched-lq \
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
python scripts/run.py suite \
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
Use `python scripts/run.py <command> --help` for command-specific options.

Seed batching controls execution rather than sample count. Each seed has its own
random stream. Keep configuration, seed identifiers, problem parameters, and
software versions with results you want to reproduce.

## Hardware setup and seed batching

```sh
python scripts/run.py devices
python scripts/run.py run --algo ppo-nn --seeds 64 --seed-batch-size 8 --workers-per-gpu 2
```

The first invocation creates `.venv-hardware` using Python 3.12 and installs
`pyproject.toml` requirements with `uv pip install --torch-backend auto`.
uv selects a backend based on detected hardware/drivers. Setup requires network
access; later invocations reuse the environment. The launcher does not install
drivers. AMD ROCm requires an officially supported GPU/OS/driver combination;
not every Radeon or AMD operating-system configuration is supported.

PyTorch ROCm deliberately uses `torch.cuda` and `cuda:0` device names. These names
in logs therefore do not imply NVIDIA. `devices` and each run's provenance record
CUDA versus ROCm and the runtime version. The probe checks per-seed batched
matrix operations and backward gradients in float32 and float64, skipping devices
that fail. A runtime failure during training is propagated, not silently retried.

Training commands default to `--auto`: use supported NVIDIA/AMD GPUs for neural
algorithms, otherwise CPU. `--gpu` requests the same selection with a warning
when no GPU can be used. `--cpu` avoids GPU probing. Structured algorithms and
Monte Carlo stay on CPU. Apple MPS and Intel XPU execution are not implemented.
An Intel PyTorch build selected by uv will therefore use CPU in this project.

To refresh setup after changing GPUs/drivers, use `--refresh-env`. To select a
backend explicitly, use `--torch-backend` (a value supported by the installed uv):

```sh
python scripts/run.py --refresh-env devices
python scripts/run.py --torch-backend cpu devices
```

For an explicit ROCm/CUDA backend, pass the same `--torch-backend` on subsequent
launcher calls, or set `RL_TORCH_BACKEND` in your shell. Otherwise the default
`auto` selection is reapplied. Changing project requirements also reruns setup.
This hardware-specific environment resolves dependency versions from the project
constraints rather than the NVIDIA `uv.lock`. Its exact installed versions are
saved in `.venv-hardware/requirements-resolved.txt`; run provenance records
PyTorch, NumPy, runtime versions, platform, and source hashes. Preserve these with
results. The locked NVIDIA workflow remains available for reproducing that setup.

All three neural variants train independent seeds together:

| Component | Work and placement |
| --- | --- |
| `utils/networks.py` | Seed-axis MLP tensors, batched matrix products and per-seed gradients |
| `utils/optim.py` | Shared NumPy and PyTorch Adam backends and optimizer state |
| `algos/ppo.py` | Neural actor and critic, one independent parameter set per seed |
| `algos/td3.py` | Neural actor and twin critics; the critic axis is flattened as `2 * seeds` |
| `algos/td_mpc2.py` | Neural world model, critic ensemble, and sampling planner batched over seeds |
| `utils/gpu.py` | Hardware environment setup, NVIDIA/AMD discovery, kernel probes and CPU fallback |
| `utils/rollouts.py` | Splitting seed batches, scheduling processes and merging results |
| `utils/envs.py` | CPU NumPy simulation, costs and reference scoring; neural policy calls transfer tensors |

A weight tensor is effectively `(seeds, inputs, outputs)` and a network input is
`(seeds, samples, inputs)`. Seeds have independent random streams, parameters and
optimizer states; they do not share a trained network. `--seeds` counts independent
runs; `--seed-batch-size` sets how many are stacked in each worker job.
`--workers-per-gpu` sets concurrent worker processes per GPU (default 1).
`--workers` controls CPU work and CPU fallback. Workers pull another seed batch
when they finish, and total workers are capped by the number of available batches.

PPO and TD-MPC2 default to float32 neural calculations on GPU, float64 on CPU;
`--set precision=float64` overrides this for those algorithms. TD3 currently uses
float64 on either device. Environment calculations remain float64. GPU batch
size defaults were tuned on NVIDIA hardware and are not AMD performance claims;
start with an explicit small batch such as 8. More workers and larger batches
consume more memory and are not necessarily faster. Suites run algorithms and
problems in sequence; this concurrency applies within each algorithm's run.

References: [uv PyTorch backend selection](https://docs.astral.sh/uv/guides/integration/pytorch/)
and [PyTorch ROCm semantics](https://docs.pytorch.org/docs/stable/notes/hip.html).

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
| `utils/networks.py` | Independent per-seed MLPs, per-seed clipping and reductions, precision |
| `utils/optim.py` | Shared NumPy and PyTorch Adam backends |
| `utils/seeds.py` | Seed drawing, per-seed random streams, training reward window |
| `utils/learning_curves.py` | Concentration bounds and learning-curve statistics |
| `utils/graphs.py`, `utils/benchmarks.py` | Figures; suites, matched comparison and reports |
| `utils/progress.py` | Terminal progress |
| `utils/gpu.py` | Hardware environment setup, device detection and CPU fallback; independent of algorithms |
| `utils/rollouts.py` | Run driver, worker scheduling, batch merging and persistence |

A registered variant names its module (`backend`) and the config and train
functions in it (`config_name`, `train_name`). Results carry a leading seed axis
and one shared `steps` array; `utils.rollouts.merge_batches` validates that contract
before merging worker results. CPU and CUDA jobs use the same scheduler.
Adding a learner still requires expressing its numerical operations with a seed
axis; a scheduler cannot vectorize an arbitrary Python training loop.

The bounded scalar evaluator retains its certified tail protocol separately from
generic rollout evaluation. Structured TD-MPC2 training accepts an optional
observer for historical checkpoint files, without depending on experiment scripts.
Completed batch files preserve finished work after interruption, but automatic
resume of an interrupted suite is not implemented.
