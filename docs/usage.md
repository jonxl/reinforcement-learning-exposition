# Running experiments

[README](../README.md) · [Algorithm settings](algos.md) · [Reading the graphs](reading-the-graphs.md) · [Creating reports](reports.md)

## Install

Run commands from the repository root with Python 3.12+ and `uv` installed:

```sh
python scripts/run.py devices
```

The launcher picks one PyTorch build from `uv.lock` for this machine: `cu132`
when `nvidia-smi` is found, `rocm` when `rocminfo`, `amd-smi` or `/dev/kfd` is
found, otherwise `cpu` (always `cpu` on macOS). It then runs `uv run --extra
<backend> --extra lq main.py ...` in the project `.venv`, so NVIDIA machines do
not download ROCm packages and AMD/CPU machines do not download CUDA packages.
`devices` reports the installed backend and probes kernels without training.

Without the launcher, name the backend yourself on every `uv` command:

```sh
uv run --extra cu132 --extra lq main.py devices   # NVIDIA
uv run --extra rocm  --extra lq main.py devices   # AMD (Linux)
uv run --extra cpu   --extra lq main.py devices   # CPU only
```

A bare `uv sync` or `uv run main.py` installs no PyTorch (uv syncs exactly the
extras requested), and `main.py` then says so.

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
These are single trajectories, not estimates of variation across seeds. The
default 10,000-step TD3-NN run covers warm-up only; pass a larger step count to
include learning.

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
TD-MPC2-NN also defaults to 2,500 via its episode-length heuristic; TD3-NN uses
10,000. A TD3-NN run must exceed 10,000 interactions to update its networks.
PPO-NN uses a final partial rollout to reach the requested budget exactly.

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

PPO-NN uses two 64-unit tanh hidden layers. TD3-NN uses 400–300 ReLU
networks. TD-MPC2-NN uses the paper's default 5M architecture: a 256-wide
encoder hidden layer, 512-dimensional latent state, 512–512 model/policy/critic
hidden layers, LayerNorm + Mish, and five critics. Neural experiment profiles
retain their dataclass learning defaults. See [algorithm settings](algos.md) for
complete tables, including structured variants and profile overrides.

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
| `td3-nn` | Deterministic neural actor (`b·tanh`) and twin neural critics, the paper's 400-300 ReLU networks (TD3) | Yes | Yes |
| `ddpg-nn` | Deterministic neural actor (`b·tanh`) and one neural critic with batch normalization, the paper's 400-300 ReLU networks and Ornstein–Uhlenbeck exploration (DDPG); select explicitly | Yes | Yes |
| `ddpg-lg` | Deterministic linear actor and one quadratic-feature critic (DDPG); LQR only; select explicitly | Yes | No |
| `sac-lg` | Linear-location Gaussian actor and twin quadratic soft-Q critics (SAC); LQR only; select explicitly | Yes | No |
| `td-mpc2-lg` | Vector linear dynamics, quadratic cost/twin critics and a linear-Gaussian prior | Yes | Yes |

The TD-MPC2 variants are project adaptations, not exact upstream reproductions.
The neural variant uses the problem's discount and bounded actions: the supplied
physical bound, or a controller bound of 1 on unbounded nonlinear problems. The registered structured variant supports vector LQR/NLQR; the historical
`train_lg_scalar` reproduction entry point is restricted to `lqr_bounded`.
Monte Carlo requires scalar actions. PPO variants differ in critic and implementation as well as actor.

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

### Native Windows and WSL

The same Python entry points work in native Windows and Linux/WSL. Selection uses
the Python process's operating system (`os.name`), not the host computer: Windows
Python selects `platform_support/windows.py`; Linux Python inside WSL retains the
existing Linux paths. No WSL installation or algorithm-specific Windows fork is
required. In PowerShell, use a single line rather than Bash's `\` continuation:

```powershell
python scripts/run.py devices
```

This installs/checks the isolated hardware environment and probes the GPU without
starting training. Once prepared, its interpreter can also be used directly:

```powershell
.\.venv-hardware\Scripts\python.exe main.py devices
```

Windows uses nonblocking `msvcrt` file locks, `psutil` memory/process measurements,
and worker Job Objects that stop descendants on normal exit, crashes and forced
cancellation. Admission credits use private resident bytes (USS), excluding shared
pages; this can admit fewer batches than Linux's proportional-memory measurement.
Missing process measurements retain conservative reservations. A Job Object setup
failure is reported, rather than running workers without descendant cleanup.
`psutil` is a Windows-only dependency; Linux dependencies and lock behavior stay
unchanged.

Native Windows executes the existing Adam tensor equations eagerly, without
requiring Inductor/Triton or a C++ compiler installation. Linux/WSL retains the
compiled optimizer. Network sizes, training controls, losses, precision and seed
streams are not changed. Eager versus fused execution can change throughput and
floating-point rounding; cross-platform runs are not promised bit-identical.
Windows batched tensor reductions can also differ by a few float64 ulps with
batch width; the parameter batching regression allows four relative machine
epsilons there, while metric checks and Linux exactness checks remain unchanged.
Saved per-seed optimizer provenance reports `eager_windows` or `compiled`, and the
run hashes include the platform-support source. Windows CPU and GPU training use
the same Windows backend selection. No environment variable silently switches
the backend.

Cancellation restarts interrupted seed batches on resume; it does not save their
replay or optimizer state mid-training. This matches the existing resume contract.
The optional shell report/build helpers (`*.sh`) still require a Bash environment;
the Python experiment commands do not. On native Windows, compile generated
LaTeX directly with your installed TeX tools if Bash is unavailable.

For development, install pytest in the chosen environment and run the suite with
a repository-local temporary directory (also keeps generated LaTeX paths away
from sandbox-specific temporary-directory characters):

```powershell
.\.venv-hardware\Scripts\python.exe -m pytest tests --basetemp tmp/pytest-windows
```

The POSIX Bash-wrapper test is excluded on native Windows; the Python command,
lock, memory, worker-lifecycle and numerical optimizer tests still run.

```sh
python scripts/run.py devices
python scripts/run.py run --algo ppo-nn --seeds 64 --seed-batch-size 8 --workers-per-gpu 2
```

The first invocation syncs `.venv` from `uv.lock` with the detected backend
extra; this needs network access, and later invocations only check the lock. The
launcher does not install drivers. AMD ROCm requires an officially supported
GPU/OS/driver combination; not every Radeon or AMD configuration is supported.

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

To override detection, pass `--torch-backend cpu|cu132|rocm` or set
`RL_TORCH_BACKEND`. Switching backend replaces the PyTorch build in `.venv`:

```sh
python scripts/run.py --torch-backend cpu devices
```

All three builds are pinned in `uv.lock` (torch 2.15.0 `+cu132`, `+rocm7.14`,
`+cpu`), so every machine resolves the same versions; run provenance records
PyTorch, NumPy, runtime versions, platform, and source hashes. Preserve these with
results.

All three neural variants train independent seeds together:

| Component | Work and placement |
| --- | --- |
| `utils/networks.py` | Seed-axis MLP tensors, batched matrix products and per-seed gradients |
| `utils/optim.py` | Shared NumPy and PyTorch Adam backends and optimizer state |
| `algos/ppo.py` | Neural actor and critic, one independent parameter set per seed |
| `algos/td3.py` | Neural actor and twin critics; the critic axis is flattened as `2 * seeds` |
| `algos/td_mpc2.py` | Neural world model, critic ensemble, and sampling planner batched over seeds |
| `utils/gpu.py` | PyTorch backend detection for the launcher, NVIDIA/AMD discovery, kernel probes and CPU fallback |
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
`--set precision=float64` overrides this for those algorithms. TD3 defaults to
float64 on either device and accepts explicit `precision=float32` or `precision=auto`. Environment calculations remain float64. GPU batch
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

The generic runner's default seed batch is 1024 for PPO-NN and 256 for TD3-NN
and TD-MPC2-NN (`algos/families.py`). These are execution settings, not validated
capacity guarantees for every architecture or device. The full TD-MPC2 model
requires substantially more memory than compact ablations. Start with an explicit
small seed batch and use memory diagnostics when sizing a run.
Batches larger than eight seeds show a single batch progress row.

`compare-all`, `resume`, and `continue-comparison` run one algorithm at a time,
in `--algos` order: an algorithm has the whole machine until every seed of every
selected problem is saved, then the next starts. Within it, a shared queue spans
all problems. Every neural algorithm (`ppo-nn`, `td3-nn`, `sac-nn`, `ddpg-nn`,
`td-mpc2-nn`) trains the seeds of problems with the same shape in one large GPU batch.

For `compare-all` and `resume`, `--seeds` is a minimum. Before a neural algorithm
starts, a probe grows a throwaway batch until the GPU's total seed-steps per second
stop rising by 10% or memory is full (S seeds). The algorithm then trains
n = S / problems seeds on every problem, at least `--seeds` and at most
`--max-seeds` (no ceiling by default), as one batch of n x problems seeds that only
memory may split. n is saved per algorithm in `problems.json` (`seeds_by_algorithm`),
so `resume` keeps it; seeds are drawn so that a larger n only adds seeds. CPU
algorithms and fixed `--seed-batch-size N` keep `--seeds`. With `--seed-batch-size auto`
seeds are saved in pieces of 32, and each GPU decides how many to train together:

- **Memory (measured per seed, scaled linearly).** Before any batch has run, the
  queue uses a conservative estimate of model, replay and temporary memory. After
  each finished batch it records the worker's fixed RAM, RAM per seed and VRAM per
  seed, and from then on sizes batches as fixed + seeds x per-seed (+10%). A batch
  is admitted only if this fits in currently free memory minus a reserve of
  max(2 GiB RAM / 1 GiB VRAM, 10% of total).
- **Compute (searched, not extrapolated).** A short probe runs throwaway seeds with
  the real training code beside the running batches and measures the GPU's total
  seed-steps per second. It doubles the batch while that total rises by at least
  10%, and stops at the memory limit, the job's remaining seeds, or no gain. The
  probe repeats whenever a batch finishes, so idle capacity is refilled; one probe
  runs per GPU at a time.
- **Remembered sizes.** Chosen sizes are stored per GPU model and configuration in
  `~/.cache/rl-exposition/probe_sizes.json` (or under `$XDG_CACHE_HOME`); the next
  run starts its probe there. Delete the file to probe from scratch.

At most `--max-gpu-batches` (alias `--workers-per-gpu`, default 10) batches run
per GPU and `--cpu-workers` (default 4) on CPU; CPU batches keep the fixed chunk
size. The queue does not retry an out-of-memory training failure. Batch size
changes only how seeds are grouped: each seed keeps its own random streams, so
saved per-seed results do not depend on it (last-digit floating-point
differences are possible on GPU). These defaults differ from the generic
single-run GPU worker default of 1.

## Saved results and reruns

Suite and matched runs refuse an existing output directory. Choose a new path
for another experiment. Each contains:

- `problems.json`: problem collection, algorithms, seeds, and experiment settings.
- `<problem>/<algorithm>/arrays.npz`: training checkpoints and per-seed metrics.
- `<problem>/<algorithm>/meta.json`: configuration, seeds, reference, and execution metadata.
- `benchmark_report/`: HTML, figures, statistics, and LaTeX source.

Each completed seed batch is saved under `<problem>/<algorithm>/batches/`,
including arrays and metadata. Consolidated algorithm results are written after
all batches finish. Preserve raw `results/` directories when sharing experiments:
they are ignored by Git, and figures alone cannot regenerate the analysis.

The fixed comparison workflow supports starting, inspecting and resuming:

```sh
python scripts/run.py compare-all results/full_comparison
python scripts/run.py inspect results/full_comparison
python scripts/run.py resume results/full_comparison --seed-batch-size 8 --max-gpu-batches 2
```

To split the comparison across machines, use the same code revision on each:

```sh
# Resume only neural PPO in the existing continuation directory.
uv run main.py resume results/full_comparison_continued --algos ppo-nn --saved-config --gpu --seed-batch-size 32 --workers-per-gpu 10 --cpu-workers 4
# Fresh TD3 and TD-MPC2 runs, one command per colleague.
uv run main.py compare-all results/td3_nlqr --groups nlqr --algos td3-nn --gpu --seed-batch-size 32 --workers-per-gpu 10 --cpu-workers 4
uv run main.py compare-all results/tdmpc2_nlqr --groups nlqr --algos td-mpc2-nn --gpu --seed-batch-size 32 --workers-per-gpu 10 --cpu-workers 4
```

Each fresh nonlinear comparison generates the same ten problems (generator seed
0). All selected problems feed the existing shared queue; memory checks limit
active batches below the requested per-GPU ceiling when necessary. Ten active
batches does not guarantee ten distinct problems running simultaneously. Reduce
`--seed-batch-size` if batches are too large for the available memory. On resume,
keep the saved batch size to reuse completed batches.

`--algos` filters training and reporting without changing existing manifests.
`--groups nlqr` excludes LQR; omit it when resuming PPO on both problem groups.
New comparisons remember these selections for later `resume` calls. Filtered
reports are saved under `report/<groups>__<algorithms>/`. Resume reuses complete
seed batches and restarts partial batches; saved training settings must match
the current implementation. Older PPO batches from before the paper corrections
cannot be combined with corrected PPO results. To finish the older experiment,
`resume ROOT --algos ppo-nn --saved-config` recovers its consistent saved settings
for every selected problem, including those with no completed batches. This
explicit legacy continuation preserves the old settings; it does not convert
them to the paper defaults. Inconsistent saved settings are rejected.

It uses 256 seeds, one million interactions and 100 checkpoint intervals, with
all seven algorithms on bounded LQR and Monte Carlo/PPO-NN/TD3-NN/TD-MPC2-NN on
ten NLQR problems. To copy a compatible fixed comparison to a fresh continuation
directory, use `continue-comparison SOURCE DESTINATION`; `--inspect` previews
saved progress without copying or training.

Resume reuses completed seed batches, not optimizer/replay snapshots within a
partly trained seed. Interrupted batches restart. Saved configurations, seed IDs,
problem parameters and requested budgets must match. Neural configurations include
`implementation_version="paper-v2"`; old compact runs cannot be silently reused
as corrected runs. Start a fresh comparison for incompatible settings. Existing
results remain available for reporting with their original recorded settings.

See [creating reports](reports.md) to rebuild outputs without retraining.

## Extending the implementation

One file per algorithm family:

| File | Contents |
|---|---|
| `algos/ppo.py` | PPO-NN (`NNConfig`, `train_nn`), PPO-LG (`LGConfig`, `train_lg`), the published linear PPO (`PublishedConfig`, `train_published`), and their shared training loop |
| `algos/td_mpc2.py` | TD-MPC2-NN (`NNConfig`, `NNLearner`, `NormedMLP`, `train_nn`); vector TD-MPC2-LG (`LGConfig`, `VectorLQLearner`, `train_lg`); separate scalar reproduction and certified evaluator |
| `algos/td3.py` | TD3-NN and TD3-LG configs, actors, twin critics, replay and training |
| `algos/monte_carlo.py` | Tabular Monte Carlo control |
| `algos/families.py` | Registry: each variant's module, config and train names, devices, GPU batch, presets, labels |
| `utils/envs.py` | Control math, LQR/LQI/NLQR baselines, the energy NLQR family, bounded LQR, registry, simulator, scoring |
| `utils/networks.py` | PPO tanh MLPs, shared per-seed clipping/reductions and precision; TD-MPC2 defines its own LayerNorm/Mish MLPs |
| `utils/optim.py` | Shared NumPy and PyTorch Adam backends |
| `utils/seeds.py` | Seed drawing, per-seed random streams, training reward window |
| `utils/learning_curves.py` | Concentration bounds and learning-curve statistics |
| `utils/graphs.py`, `utils/benchmarks.py` | Figures; suites, matched comparison and reports |
| `utils/progress.py` | Terminal progress |
| `utils/gpu.py` | PyTorch backend detection, device detection and CPU fallback; independent of algorithms |
| `utils/rollouts.py` | Run driver, batch merging and persistence |
| `utils/scheduling.py`, `utils/resources.py` | Shared worker queue and memory-aware admission |
| `utils/continuation.py` | Fixed comparison setup, inspection and completed-batch resume |

A registered variant names its module (`backend`) and the config and train
functions in it (`config_name`, `train_name`). Results carry a leading seed axis
and one shared `steps` array; `utils.rollouts.merge_batches` validates that contract
before merging worker results. CPU and CUDA jobs use the same scheduler.
Adding a learner still requires expressing its numerical operations with a seed
axis; a scheduler cannot vectorize an arbitrary Python training loop.

The bounded scalar evaluator retains its certified tail protocol separately from
generic rollout evaluation. The historical scalar TD-MPC2 training path accepts an optional observer for
checkpoint files, without depending on experiment scripts.
Completed compatible batches can be reused by the fixed comparison resume
workflow described above. The scalar reproduction retains its own historical
checkpoint and evaluation protocol.
