# reinforcement-learning-exposition

This project compares reinforcement-learning algorithms on control problems.
For each problem, the optimal cost is known. The project does these tasks:

- It trains each algorithm with independent seeds.
- It measures the gap between each policy and the optimum.
- It makes graphs and draft reports of the numerical experiments.

The project has these algorithms:

- Tabular Monte Carlo control
- PPO: neural and linear-Gaussian
- TD-MPC2: neural and structured
- TD3: linear and neural

The experiments use two types of problem:

- Linear-quadratic regulation (LQR).
- Nonlinear quadratic regulation (NLQR). These problems have nonlinear dynamics and
  quadratic costs. Their construction makes the optimal value and policy known.

## Quick start

You must have Python 3.12 or later and [uv](https://docs.astral.sh/uv/).
Do these commands from the repository root:

```sh
python scripts/run.py devices

# One Monte Carlo training seed on scalar LQR, with figures.
python scripts/run.py crude --algos monte_carlo --problem lqr \
  --seeds 1 --workers 1 \
  --set total_steps=10000 n_checkpoints=10
```

On the first run, the launcher creates `.venv-hardware`. Then uv selects a PyTorch
build for your hardware: NVIDIA CUDA, AMD ROCm, or CPU. Later runs use the same
environment.

Neural training selects the usable GPUs automatically. If no GPU is usable, training
uses the CPU. To use only the CPU, add `--cpu`. An AMD GPU must have a supported
GPU model, operating system and driver. For more data, see
[hardware setup and batching](docs/usage.md#hardware-setup-and-seed-batching).

The command shows its output directory, `results/crude_<timestamp>_lqr/`.
In this directory:

- `report/monte_carlo_runs.png` shows the learning curve.
- `report/summary.md` shows the results.

This example only shows the workflow. To study performance, use more seeds and
longer training.

## Compare all algorithms on bounded LQR

This command runs all seven algorithms on the same bounded scalar LQR problem:

```sh
python scripts/run.py matched-lq \
  --algos monte_carlo ppo-nn ppo-lg td-mpc2-nn td-mpc2-lg td3-lg td3-nn \
  --seeds 40 --steps 1000000 --checkpoints 20 \
  --workers 4 --master-seed 0 \
  --out results/all_algorithms
```

This experiment is large. It uses 280 million training interactions, plus
evaluation. For a smaller trial, use `--seeds 3 --steps 10000 --checkpoints 5`.
Use a new output directory for each experiment.

Small trials have these limits:

- TD3-NN uses 10,000 warm-up interactions. Thus, a small trial tests collection and
  evaluation, but it does not train the TD3-NN networks. To measure learning, use a
  larger budget.
- TD-MPC2-NN uses the default 5M architecture. Thus, a small number of seeds also
  needs much computation.

To see the results, open `results/all_algorithms/benchmark_report/index.html`.
To make the report again and compile its LaTeX draft, do these commands:

```sh
python scripts/run.py report results/all_algorithms
bash scripts/build-latex.sh results/all_algorithms/benchmark_report/benchmark.tex
```

To compile, you must have `latexmk` and a LaTeX installation. The PDF is in the
same directory as `benchmark.tex`. For the nonlinear suite, see
[running experiments](docs/usage.md). For the full report workflow, see
[creating reports](docs/reports.md).

The current neural runs use the `paper-v2` protocol:

- PPO collects rollouts separately from episode resets.
- TD3 uses the noise magnitudes of the paper, without scaling.
- TD3 and TD-MPC2 use bounded controller actions.

The protocol changed, thus start each new run in a new output directory.
For bounds and benchmark choices, see [algorithm settings](docs/algos.md).

## Run the nonlinear benchmark

The NLQR suite tests learning on nonlinear dynamics. Each problem keeps an exact
optimal reference. This command runs ten generated nonlinear problems and one scalar
LQR reference. It reports each problem separately:

```sh
python scripts/run.py suite \
  --algos monte_carlo ppo-nn ppo-lg td-mpc2-nn \
  --count 10 --seeds 40 --steps 102400 --checkpoints 20 \
  --workers 4 --generator-seed 0 --master-seed 0 \
  --out results/nonlinear_suite
```

All seven registered variants can run these scalar-action suite problems. This
includes the vector structured `td-mpc2-lg` implementation. For network sizes,
actor and critic counts, and learning defaults, see
[algorithm settings](docs/algos.md).

For a small trial, use `--count 1 --seeds 2 --steps 4096 --checkpoints 4` and a new
output directory. The full command uses approximately 180 million training
interactions, plus evaluation.

To see the results, open `results/nonlinear_suite/benchmark_report/index.html`.
The same directory contains `benchmark.tex`. To compile it, use the build command
above. For problem generation and seed controls, see the
[experiment guide](docs/usage.md#generated-nonlinear-suite).

## What the graphs show

A lower gap is closer to optimal. In each graph:

- Each light line is one training seed.
- The thick line is the mean of all seeds.
- The dotted lines show the smallest gap and the largest gap.

![Monte Carlo learning curves: individual seeds and their mean](notes/numerical-experiments/first-ppo-lqr-baseline/figures/monte_carlo_runs.png)

Monte Carlo control: in this first experiment, the mean stays far from optimal.

![Linear-Gaussian PPO learning curves: individual seeds and their mean](notes/numerical-experiments/first-ppo-lqr-baseline/figures/ppo_runs.png)

Linear-Gaussian PPO: the seeds are different from each other, but the mean gap
becomes much smaller.

These figures are historical examples from the
[first LQR experiment](notes/numerical-experiments/first-ppo-lqr-baseline/first-ppo-lqr-baseline-test.pdf).
That experiment used these settings:

- 40 seeds for each algorithm
- One million training steps for each seed
- Discount 0.99
- Unbounded scalar LQR

The PPO figure uses the original linear-Gaussian implementation. These figures are
not part of the bounded seven-algorithm experiment above.

## Fixed comparison and resume

```sh
python scripts/run.py compare-all results/full_comparison
python scripts/run.py inspect results/full_comparison
python scripts/run.py resume results/full_comparison
```

This comparison uses 256 seeds and one million interactions for each algorithm and
problem:

- On bounded LQR: all seven algorithms.
- On ten NLQR problems: Monte Carlo and the three neural algorithms.

A shared queue starts batches when memory is available. The `resume` command uses
the completed compatible seed batches again. An interrupted batch starts again from
the beginning. For more data, see
[saved results and reruns](docs/usage.md#saved-results-and-reruns).

You can also do these tasks:

- To start a new shared queue for one algorithm on all ten nonlinear problems, use
  `compare-all --groups nlqr --algos td3-nn` (or `td-mpc2-nn`).
- To complete only PPO, use `resume ROOT --algos ppo-nn`.

For the full commands, see that guide.

## Guides

- [Algorithm settings](docs/algos.md): current architectures, actor and critic counts, all defaults, profiles and paper references.
- [Running experiments](docs/usage.md): algorithms, problems, seeds, budgets, CPU and GPU, and saved data.
- [Reading the graphs](docs/reading-the-graphs.md): single runs, averages, uncertainty and limiting arguments.
- [Creating reports](docs/reports.md): figures, HTML, LaTeX drafts, presentation slides and historical experiments.
