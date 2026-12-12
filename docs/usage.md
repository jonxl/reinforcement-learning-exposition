# Running experiments

[README](../README.md) · [Algorithm settings](algos.md) · [Reading the graphs](reading-the-graphs.md) · [Creating reports](reports.md)

## Install

You must have Python 3.12 or later and `uv`. Do all commands from the repository
root:

```sh
python scripts/run.py devices
```

<<<<<<< HEAD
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
=======
The launcher installs the dependencies and the `lq` extra (Numba) in a separate
`.venv-hardware` environment. Then it shows the installed PyTorch backend and the
usable devices. `devices` tests the kernels, but it does not train. All the
commands below use this launcher. This keeps an AMD installation unchanged.

You can also use the `uv sync --extra lq` / `uv run main.py ...` workflow with the
NVIDIA lockfile of the repository. This lockfile pins CUDA wheels on Linux and
Windows. Do not use it for AMD. The two environments are separate.
>>>>>>> presentation-drafting

## Start with one run

```sh
python scripts/run.py baseline --problem lqr
python scripts/run.py crude --algos monte_carlo --problem lqr \
  --seeds 1 --workers 1 \
  --set total_steps=10000 n_checkpoints=10
```

`baseline` shows the exact optimal cost and controller. `crude` trains, saves the
results, and makes figures and a summary. Its output directory is
`results/crude_<timestamp>_lqr/`. This directory contains
`monte_carlo/arrays.npz`, `monte_carlo/meta.json` and a `report/` directory. Start
with `report/monte_carlo_runs.png`. One seed shows one trajectory. It cannot
measure how training runs differ.

To compare Monte Carlo and linear-Gaussian PPO across seeds, do this command:

```sh
python scripts/run.py crude --algos monte_carlo ppo-lg --problem lqr \
  --seeds 8 --workers 4 \
  --set total_steps=100000 n_checkpoints=10
```

To save one algorithm without a report, use `run --algo ...` instead of
`crude --algos ...`. To make the figures later, use `report` with the run directory
that `run` shows. All runs in one report must have the same problem, parameters and
discount.

## Single-seed reports by representation

```sh
bash scripts/report-variants.sh
```

This script makes two reports. Monte Carlo is in the two reports:

- Structured variants: `ppo-lg`, `td3-lg` and `td-mpc2-lg`.
- Neural variants: `ppo-nn`, `td3-nn` and `td-mpc2-nn`.

Each report uses one seed, the same bounded LQR problem and 10,000 interactions.
In the output directory that the script shows, open
`structured/benchmark_report/benchmark.pdf` and
`neural/benchmark_report/benchmark.pdf`. The script also saves the LaTeX sources
(`benchmark.tex`) and the HTML. To compile the PDF, you must have `latexmk` and
`pdflatex`. If they are not installed, you still get the sources.

These reports show single trajectories. They do not estimate how seeds differ. The
default 10,000-step TD3-NN run does only the warm-up. To include learning, give a
larger number of steps.

Optional arguments set a new output directory, the number of steps (a multiple of
2,000) and the device for neural runs:

```sh
bash scripts/report-variants.sh results/variants_long 1000000 --gpu
```

Each algorithm family is in one file: `algos/ppo.py`, `algos/td3.py` and
`algos/td_mpc2.py`. Each file has `LGConfig`/`train_lg` and `NNConfig`/`train_nn`.
Monte Carlo is in `algos/monte_carlo.py`. TD3-LG keeps its matched defaults and
their known critic instability. Its report description records this limit.

## All algorithms on one matched problem

```sh
python scripts/run.py matched-lq \
  --algos monte_carlo ppo-nn ppo-lg td-mpc2-nn td-mpc2-lg td3-lg td3-nn \
  --seeds 40 --steps 1000000 --checkpoints 20 \
  --workers 4 --master-seed 0 \
  --out results/all_algorithms
```

This command uses bounded scalar LQR:

- Initial state 1 and discount 0.99
- Dynamics `x_next = x + u` and stage cost `x² + u²`
- Applied actions clipped to `[-2, 2]`

With these bounds, the exact LQR optimum is possible from this initial state. All
methods get the same physical interaction budget for each seed. Their optimizer
work, resets and planning costs are different.

The full command uses 280 million training interactions, plus evaluation. For a
smaller experiment, try
`--seeds 3 --steps 10000 --checkpoints 5 --out results/all_algorithms_trial` first.
Matched budgets must be positive multiples of 2,000.

The warm-up lengths are different:

- Structured TD-MPC2 and TD3-LG start with 2,500 warm-up interactions.
- TD-MPC2-NN also uses 2,500 by default, from its episode-length rule.
- TD3-NN uses 10,000. A TD3-NN run must have more than 10,000 interactions to
  update its networks.

PPO-NN uses a final partial rollout to get the exact requested budget.

The command makes an HTML and LaTeX report automatically in
`results/all_algorithms/benchmark_report/`.

## Generated nonlinear suite

```sh
python scripts/run.py suite \
  --algos monte_carlo ppo-nn ppo-lg td-mpc2-nn \
  --count 10 --seeds 40 --steps 102400 --checkpoints 20 \
  --workers 4 --generator-seed 0 --master-seed 0 \
  --out results/nonlinear_suite
```

This command runs one scalar LQR reference and ten generated nonlinear problems.
Each problem has a known optimum. Each problem gets its own seed averages and its
own report. The results of different problems are not combined. The command uses
180,224,000 training interactions, plus evaluation. Suite budgets must be positive
multiples of 512. For a small trial, use
`--count 1 --seeds 2 --steps 4096 --checkpoints 4` and a new output path.

The neural networks have these sizes:

- PPO-NN: two tanh hidden layers of 64 units.
- TD3-NN: ReLU networks of 400 and 300 units.
- TD-MPC2-NN: the default 5M architecture of the paper. It has a 256-wide encoder
  hidden layer, a 512-dimensional latent state, 512–512 hidden layers in the
  model, policy and critics, LayerNorm and Mish, and five critics.

The neural experiment profiles keep their dataclass learning defaults. For all the
tables, including the structured variants and the profile overrides, see
[algorithm settings](algos.md).

`--generator-seed` sets the collection of problems. `--master-seed` sets the
training seeds. `--profile moderate` is the default generator profile, and
`aggressive` selects the other profile. The saved `problems.json` records the real
problem parameters and the exact references.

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

The TD-MPC2 variants are project adaptations. They are not exact copies of the
upstream code. The neural variant uses the discount of the problem and bounded
actions. The bound is the physical bound of the problem. If the nonlinear problem
has no bound, the controller bound is 1.

The registered structured variant supports vector LQR and NLQR. Only the
historical `train_lg_scalar` reproduction entry point is limited to `lqr_bounded`.
Monte Carlo must have scalar actions. The PPO variants have different actors,
different critics and different implementations.

The old aliases are still accepted:

- `ppo` means `ppo-nn`.
- `ppo_linear` and `ppo-lq` mean `ppo-lg`.
- `tdmpc2_lq` and `td-mpc2-lq` mean `td-mpc2-lg`.

Historical reports can use older labels. Before you compare their results, read
their recorded setup.

## Problems

Use `--problem` with `baseline`, `run` and `crude` to select a problem. Each
problem has a known optimal cost.

| CLI name | Problem | Used by |
| --- | --- | --- |
| `lqr` | Scalar LQR: `a = b = q = r = x0 = 1`, `gamma = 0.99` by default | Default for `baseline`, `run` and `crude`; the LQR reference of `suite` |
| `lqr_bounded` | Scalar LQR with a bound on the action | `matched-lq` |
| `lqi` | Scalar tracking with integral action | Direct runs |
| `nlqr` | Two-state nonlinear benchmark: the control gain changes with the state; `J* = 3.5` | Direct runs |
| `nlqr_scalar` | Scalar LQR with the same state-dependent control gain; `J*` is the LQR value | Direct runs |
| `nlqr_energy` | Inverse-Bellman construction with a rotation field (Ibrahim et al.) | The ten generated problems of `suite` |

To change a problem parameter, use `--problem-set key=value`. For example,
`--problem-set k=3` sets the nonlinearity `k` of `nlqr`. To show the exact optimum
of a problem, use `baseline`.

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

For `run` and `crude`, use these options:

- `--set total_steps=... n_checkpoints=...` for algorithm settings.
- `--problem-set key=value` for problem parameters.
- `--gamma` and `--problem`.

Each override must be a field of the selected algorithm. In `crude`, a shared
override must be a field of each selected algorithm. For the options of one
command, use `python scripts/run.py <command> --help`.

Seed batches control how the runs execute. They do not change the number of
samples. Each seed has its own random stream. To make results again later, keep the
configuration, the seed identifiers, the problem parameters and the software
versions with the results.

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

<<<<<<< HEAD
The first invocation syncs `.venv` from `uv.lock` with the detected backend
extra; this needs network access, and later invocations only check the lock. The
launcher does not install drivers. AMD ROCm requires an officially supported
GPU/OS/driver combination; not every Radeon or AMD configuration is supported.
=======
The first command creates `.venv-hardware` with Python 3.12. It installs the
`pyproject.toml` requirements with `uv pip install --torch-backend auto`. uv
selects a backend from the hardware and drivers that it finds. Setup needs network
access. Later commands use the same environment. The launcher does not install
drivers. AMD ROCm needs an officially supported combination of GPU, operating
system and driver. Not all Radeon or AMD configurations are supported.
>>>>>>> presentation-drafting

PyTorch ROCm uses the `torch.cuda` and `cuda:0` device names. Thus, these names in
the logs do not mean NVIDIA. `devices` and the provenance of each run record CUDA
or ROCm and the runtime version. The test does batched matrix operations for each
seed, and backward gradients in float32 and float64. It does not use devices that
fail. If a failure occurs during training, the error stops the run. The run does
not try again silently.

Training commands use `--auto` by default:

<<<<<<< HEAD
To override detection, pass `--torch-backend cpu|cu132|rocm` or set
`RL_TORCH_BACKEND`. Switching backend replaces the PyTorch build in `.venv`:
=======
- `--auto`: neural algorithms use supported NVIDIA or AMD GPUs. If there is no
  usable GPU, they use the CPU.
- `--gpu`: the same selection, but with a warning if no GPU is usable.
- `--cpu`: no GPU test.

Structured algorithms and Monte Carlo always use the CPU. Apple MPS and Intel XPU
are not implemented. Thus, if uv selects an Intel PyTorch build, this project uses
the CPU.

After you change GPUs or drivers, use `--refresh-env` to set up the environment
again. To select a backend, use `--torch-backend` with a value that your uv
version supports:
>>>>>>> presentation-drafting

```sh
python scripts/run.py --torch-backend cpu devices
```

<<<<<<< HEAD
All three builds are pinned in `uv.lock` (torch 2.15.0 `+cu132`, `+rocm7.14`,
`+cpu`), so every machine resolves the same versions; run provenance records
PyTorch, NumPy, runtime versions, platform, and source hashes. Preserve these with
results.
=======
If you select a ROCm or CUDA backend, give the same `--torch-backend` each time
you use the launcher. You can also set `RL_TORCH_BACKEND` in your shell. If you do
not, the launcher selects `auto` again. A change to the project requirements also
starts the setup again.
>>>>>>> presentation-drafting

This hardware environment gets its dependency versions from the project
constraints, not from the NVIDIA `uv.lock`. It saves the installed versions in
`.venv-hardware/requirements-resolved.txt`. The provenance of each run records
PyTorch, NumPy, the runtime versions, the platform and the source hashes. Keep this
data with the results. To reproduce the NVIDIA setup, use the locked NVIDIA
workflow.

The three neural variants train independent seeds together:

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

A weight tensor has the shape `(seeds, inputs, outputs)`. A network input has the
shape `(seeds, samples, inputs)`. Each seed has its own random stream, parameters
and optimizer state. The seeds do not share a trained network.

The batch options are:

- `--seeds`: the number of independent runs.
- `--seed-batch-size`: the number of seeds in each worker job.
- `--workers-per-gpu`: the number of worker processes on each GPU at the same time
  (default 1).
- `--workers`: the number of CPU workers, also for CPU fallback.

When a worker completes a seed batch, it takes the next batch. The number of
workers is not more than the number of available batches.

Neural precision is different for each algorithm:

- PPO and TD-MPC2 use float32 on the GPU and float64 on the CPU. To use float64 on
  the GPU too, use `--set precision=float64`.
- TD3 uses float64 on the two devices. It also accepts `precision=float32` and
  `precision=auto`.
- Environment calculations always use float64.

The GPU batch defaults were tuned on NVIDIA hardware. They are not performance
data for AMD. Start with a small batch, for example 8. More workers and larger
batches use more memory, and they are not always faster. A suite runs its
algorithms and problems one after the other. This concurrency applies in the run of
each algorithm.

References: [uv PyTorch backend selection](https://docs.astral.sh/uv/guides/integration/pytorch/)
and [PyTorch ROCm semantics](https://docs.pytorch.org/docs/stable/notes/hip.html).

In an interactive terminal, the run shows progress bars automatically:

<<<<<<< HEAD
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
=======
- One bar for all completed seeds.
- One training bar for each active seed. It shows the physical steps, the PPO
  iterations or TD updates, the time used and the estimated time that remains.

The seeds of PPO and TD-MPC2-NN in the same batch move forward together, with one
row for each active seed. The rows use short labels:

- `B1`: batch 1.
- `s...`: the seed identifier.
- `it`: PPO iteration.
- `upd`: learner updates.
- `eval`: evaluation.

When a worker takes the next seed or batch, the bars of the completed seeds go
away. Evaluation has a separate label. A seed is complete only after its final
evaluation. The parent process shows the progress, and also the worker warnings.
It does not update the display at each training step. If you redirect the output,
the live bars do not show.

The seed counter shows completed computation. The run saves each completed batch
in `batches/`. It saves the combined run after all batches are complete.

The generic runner uses a default seed batch of 1024 for PPO-NN, and 256 for
TD3-NN and TD-MPC2-NN (`algos/families.py`). These values are execution settings.
They do not guarantee enough memory for each architecture or device. The full
TD-MPC2 model needs much more memory than small ablations. Start with a small seed
batch, and use the memory diagnostics to select the size of a run.

The shared comparison queue estimates the model, replay and temporary memory
before it starts a batch. It does not make a batch smaller automatically. It also
does not try again after an out-of-memory failure. A batch with more than eight
seeds shows one progress row for the full batch.

`compare-all`, `resume` and `continue-comparison` use one shared queue for all
problems and algorithms. Their defaults are:

- 32 seeds in each batch.
- Not more than 10 batches at the same time on each GPU.
- 4 CPU batches.

To change these limits, use `--seed-batch-size`, `--max-gpu-batches` (alias
`--workers-per-gpu`) and `--cpu-workers`. The available memory also limits how many
batches run at the same time. These defaults are different from the default of 1
GPU worker for a single run.
>>>>>>> presentation-drafting

## Saved results and reruns

Suite and matched runs do not use an existing output directory. For a new
experiment, select a new path. Each output directory contains:

- `problems.json`: problem collection, algorithms, seeds, and experiment settings.
- `<problem>/<algorithm>/arrays.npz`: training checkpoints and per-seed metrics.
- `<problem>/<algorithm>/meta.json`: configuration, seeds, reference, and execution metadata.
- `benchmark_report/`: HTML, figures, statistics, and LaTeX source.

The run saves each completed seed batch, with its arrays and metadata, in
`<problem>/<algorithm>/batches/`. It writes the combined algorithm results after
all batches are complete. When you share experiments, keep the raw `results/`
directories. Git ignores them, and the figures alone cannot make the analysis again.

The fixed comparison workflow can start, examine and continue a comparison:

```sh
python scripts/run.py compare-all results/full_comparison
python scripts/run.py inspect results/full_comparison
python scripts/run.py resume results/full_comparison --seed-batch-size 8 --max-gpu-batches 2
```

To divide the comparison across computers, use the same code revision on each
computer:

```sh
# Resume only neural PPO in the existing continuation directory.
uv run main.py resume results/full_comparison_continued --algos ppo-nn --saved-config --gpu --seed-batch-size 32 --workers-per-gpu 10 --cpu-workers 4
# Fresh TD3 and TD-MPC2 runs, one command per colleague.
uv run main.py compare-all results/td3_nlqr --groups nlqr --algos td3-nn --gpu --seed-batch-size 32 --workers-per-gpu 10 --cpu-workers 4
uv run main.py compare-all results/tdmpc2_nlqr --groups nlqr --algos td-mpc2-nn --gpu --seed-batch-size 32 --workers-per-gpu 10 --cpu-workers 4
```

Each new nonlinear comparison makes the same ten problems (generator seed 0). All
selected problems go into the shared queue. If necessary, the memory checks keep
the number of active batches below the requested limit for each GPU. Ten active
batches do not always mean ten different problems at the same time. If the batches
are too large for the available memory, decrease `--seed-batch-size`. When you
continue a comparison, keep the saved batch size. Then `resume` can use the
completed batches again.

The selection options work as follows:

- `--algos` selects the algorithms for training and reports. It does not change
  the existing manifests.
- `--groups nlqr` excludes LQR. To continue PPO on the two problem groups, do not
  use it.
- A new comparison remembers these selections for later `resume` commands.
- Filtered reports go to `report/<groups>__<algorithms>/`.

`resume` uses the complete seed batches again and starts the partial batches again.
The saved training settings must agree with the current implementation. You cannot
combine PPO batches from before the paper corrections with corrected PPO results.

To complete the older experiment, use `resume ROOT --algos ppo-nn --saved-config`.
This command gets the consistent saved settings back for each selected problem,
also for problems with no completed batches. It keeps the old settings. It does not
change them to the paper defaults. If the saved settings are not consistent, the
command stops.

The fixed comparison uses 256 seeds, one million interactions and 100 checkpoint
intervals:

- On bounded LQR: all seven algorithms.
- On ten NLQR problems: Monte Carlo, PPO-NN, TD3-NN and TD-MPC2-NN.

To copy a compatible fixed comparison to a new continuation directory, use
`continue-comparison SOURCE DESTINATION`. With `--inspect`, the command shows the
saved progress, but it does not copy or train.

`resume` uses completed seed batches again. It does not use optimizer or replay
snapshots from a partly trained seed. An interrupted batch starts again. The saved
configurations, seed identifiers, problem parameters and requested budgets must
agree. Neural configurations include `implementation_version="paper-v2"`. Old
compact runs cannot be used again as corrected runs. If your settings are not
compatible, start a new comparison. You can still make reports from the existing
results with their original recorded settings.

To make outputs again without training, see [creating reports](reports.md).

## Extending the implementation

Each algorithm family is in one file:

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
<<<<<<< HEAD
| `utils/gpu.py` | PyTorch backend detection, device detection and CPU fallback; independent of algorithms |
=======
| `utils/telemetry.py` | Optional benchmark measurements, such as success thresholds; never changes learning or its random streams |
| `utils/gpu.py` | Hardware environment setup, device detection and CPU fallback; independent of algorithms |
>>>>>>> presentation-drafting
| `utils/rollouts.py` | Run driver, batch merging and persistence |
| `utils/scheduling.py`, `utils/resources.py` | Shared worker queue and memory-aware admission |
| `utils/continuation.py` | Fixed comparison setup, inspection and completed-batch resume |

A registered variant gives the name of its module (`backend`). It also gives the
names of the config and train functions in that module (`config_name`,
`train_name`). The results have a leading seed axis and one shared `steps` array.
Before `utils.rollouts.merge_batches` combines the worker results, it makes sure
that they obey this rule. CPU and CUDA jobs use the same scheduler.

To add a learner, you must write its numerical operations with a seed axis. The
scheduler cannot vectorize a general Python training loop.

The bounded scalar evaluator keeps its certified tail protocol separate from the
generic rollout evaluation. The historical scalar TD-MPC2 training path accepts an
optional observer for checkpoint files. It does not depend on the experiment
scripts. The fixed comparison `resume` workflow above can use completed compatible
batches again. The scalar reproduction keeps its own historical checkpoint and
evaluation protocol.
