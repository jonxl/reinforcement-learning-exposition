# reinforcement-learning-exposition

SAC is available as `sac-lg` for LQR and `sac-nn` for LQR/NLQR comparisons.
See [the structured adaptation](docs/sac-lqr.md) and
[neural SAC setup and WSL commands](docs/sac-nn.md).
DDPG (Lillicrap et al. 2015) is available as `ddpg-nn` (alias `ddpg`) for NLQR and
`ddpg-lg` for LQR; see [DDPG](docs/ddpg.md). Select SAC and DDPG explicitly;
existing comparison defaults are unchanged.

Compare reinforcement-learning algorithms on control problems with known optimal
costs. Run independent training seeds, measure how far each policy is from optimal,
and generate graphs and draft numerical-experiment reports.

The project includes tabular Monte Carlo control, neural and linear-Gaussian PPO,
neural and structured TD-MPC2, and linear and neural TD3 variants. Experiments
cover linear-quadratic regulation (LQR) and nonlinear quadratic regulation (NLQR): nonlinear dynamics
with quadratic costs, constructed so the optimal value and policy are known.

## Quick start

From the repository root, with Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```sh
python scripts/run.py devices

# One Monte Carlo training seed on scalar LQR, with figures.
python scripts/run.py crude --algos monte_carlo --problem lqr \
  --seeds 1 --workers 1 \
  --set total_steps=10000 n_checkpoints=10
```

The launcher checks for an NVIDIA (`nvidia-smi`) or AMD (`rocminfo`, `amd-smi`,
`/dev/kfd`) driver and runs uv with the matching locked PyTorch build (`cu132`,
`rocm` or `cpu`), so packages for absent hardware are never downloaded. Neural
training automatically selects usable GPUs, with CPU fallback;
pass `--cpu` to force CPU. AMD needs a supported GPU, OS and driver.
See [hardware setup and batching](docs/usage.md#hardware-setup-and-seed-batching).

The command prints its output directory under `results/crude_<timestamp>_lqr/`.
Open `report/monte_carlo_runs.png` for the learning curve and `report/summary.md`
for the results. This small example demonstrates the workflow; use multiple seeds
and longer training to study performance.

## Compare all algorithms on bounded LQR

Run all seven algorithms on the same bounded scalar LQR problem:

```sh
python scripts/run.py matched-lq \
  --algos monte_carlo ppo-nn ppo-lg td-mpc2-nn td-mpc2-lg td3-lg td3-nn \
  --seeds 40 --steps 1000000 --checkpoints 20 \
  --workers 4 --master-seed 0 \
  --out results/all_algorithms
```

This is a substantial experiment: 280 million training interactions, plus
evaluation. For a smaller trial, use `--seeds 3 --steps 10000 --checkpoints 5`.
Choose a fresh output directory for each experiment. TD3-NN uses 10,000 warm-up
interactions, so the small trial exercises collection/evaluation but does not train
its networks; use a larger budget to assess learning. TD-MPC2-NN uses the default
5M architecture, so even small seed counts involve substantial computation.

Open `results/all_algorithms/benchmark_report/index.html` to browse the results.
To rebuild the report and compile its LaTeX draft:

```sh
python scripts/run.py report results/all_algorithms
bash scripts/build-latex.sh results/all_algorithms/benchmark_report/benchmark.tex
```

Compilation requires `latexmk` and a LaTeX installation; the PDF appears beside
`benchmark.tex`. See [running experiments](docs/usage.md) for the nonlinear suite
and [creating reports](docs/reports.md) for the complete reporting workflow.

Current neural runs use `paper-v2`: PPO separates rollout collection from episode
resets; TD3 uses unscaled paper noise magnitudes; TD3 and TD-MPC2 use bounded
controller actions. Start a fresh output directory after this protocol change.
See [algorithm settings](docs/algos.md) for bounds and benchmark choices.

## Run the nonlinear benchmark

The NLQR suite tests learning beyond linear dynamics while retaining an exact
optimal reference. This command runs ten generated nonlinear problems plus one
scalar LQR reference, reporting each problem separately:

```sh
python scripts/run.py suite \
  --algos monte_carlo ppo-nn ppo-lg td-mpc2-nn \
  --count 10 --seeds 40 --steps 102400 --checkpoints 20 \
  --workers 4 --generator-seed 0 --master-seed 0 \
  --out results/nonlinear_suite
```

The original seven variants and `sac-nn` support these scalar-action suite problems, including
the vector structured `td-mpc2-lg` implementation. See [algorithm settings](docs/algos.md)
for network sizes, actor/critic counts, and learning defaults. For a small trial, use
`--count 1 --seeds 2 --steps 4096 --checkpoints 4` and a fresh output directory.
The full command uses about 180 million training interactions, plus evaluation.

Open `results/nonlinear_suite/benchmark_report/index.html` for the results.
The same directory contains `benchmark.tex`, ready to compile with the build
command above. See the [experiment guide](docs/usage.md#generated-nonlinear-suite)
for problem generation and seed controls.

## What the graphs show

Lower gap means closer to optimal. Each faint line is one training seed; the thick
line is the mean across seeds. The dotted lines show the smallest and largest gaps.

![Monte Carlo learning curves: individual seeds and their mean](notes/numerical-experiments/first-ppo-lqr-baseline/figures/monte_carlo_runs.png)

Monte Carlo control: in this initial experiment, the mean remains far from optimal.

![Linear-Gaussian PPO learning curves: individual seeds and their mean](notes/numerical-experiments/first-ppo-lqr-baseline/figures/ppo_runs.png)

Linear-Gaussian PPO: individual runs vary, while the mean reaches a much smaller gap.

These are historical illustrations from the [first LQR experiment](notes/numerical-experiments/first-ppo-lqr-baseline/first-ppo-lqr-baseline-test.pdf):
40 seeds per algorithm, one million training steps per seed, discount 0.99, and
unbounded scalar LQR. The PPO figure uses the original linear-Gaussian implementation.
They are separate from the bounded eleven-algorithm experiment above.

## Fixed comparison and resume

```sh
python scripts/run.py compare-all results/full_comparison
python scripts/run.py inspect results/full_comparison
python scripts/run.py resume results/full_comparison
```

This fixes 256 seeds (`--seeds`) and one million interactions (`--steps`) per
algorithm/problem: all eleven algorithms on bounded LQR, and Monte Carlo plus the
five neural algorithms on ten NLQR problems. Algorithms run one at a time; each
one's batches span all problems and are sized by throughput and memory.
Resume reuses completed compatible seed batches; interrupted batches restart.
See [saved results and reruns](docs/usage.md#saved-results-and-reruns).
Use `compare-all --groups nlqr --algos td3-nn` (or `td-mpc2-nn`) for a fresh
single-algorithm shared queue across all ten nonlinear problems, and
`resume ROOT --algos ppo-nn` to finish only PPO. See that guide for full commands.

## Guides

- [Algorithm settings](docs/algos.md): current architectures, actor/critic counts, complete defaults, profiles and paper references.

- [Running experiments](docs/usage.md): algorithms, problems, seeds, budgets, CPU/GPU, and saved data.
- [Reading the graphs](docs/reading-the-graphs.md): single runs, averages, uncertainty, and limiting arguments.
- [Creating reports](docs/reports.md): figures, HTML, LaTeX drafts, and historical experiments.
