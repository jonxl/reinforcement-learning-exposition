# reinforcement-learning-exposition

Can we measure reinforcement learning with machine precision?

We train algorithms on control problems whose **optimal cost is known exactly**, so every
policy gets a grade: its **gap** to the optimum, $g = 1 - J^\star / J$ (0 is optimal).
Run over many independent seeds, the average gap settles on an expected value, and
**Hoeffding's inequality** tells us how close a finite number of seeds gets us to it.
We use this to compare **PPO** with **Monte Carlo** control and to build toward a
limiting argument: what the comparison looks like as the number of seeds grows.

The derivations are in [theoretical learning curves](notes/theoretical-learning-curves/main.pdf)
([source](notes/theoretical-learning-curves/main.tex)). This page stays graphical.

All figures below come from one run: Monte Carlo and PPO-NN on ten generated nonlinear
problems, **10,240 seeds** per algorithm and problem, 100,000 interactions per seed.

## 1. The optimal path and the learned paths

![Exact optimal path, then 300 Monte Carlo and 300 PPO-NN greedy paths on nlqr_00](docs/figures/nlqr00_paths.png)

Problem `nlqr_00`, starting from the square. Left: the exact optimal path (purple, dashed)
on the contours of the exact value function. Middle and right: the greedy paths of 300
seeds after training. Monte Carlo's paths scatter around the origin; PPO-NN's lie almost
on top of the optimum.

## 2. The learning gap and its Hoeffding band

![Mean gap with a 95% Hoeffding band from the first 100, 1,000 and 10,240 seeds](docs/figures/nlqr00_bands.png)

Mean gap over training, from the first $N$ seeds, with a 95% Hoeffding band that holds
at every checkpoint at once. The band's half-width shrinks like $1/\sqrt{N}$:
±0.204 at 100 seeds, ±0.064 at 1,000 and ±0.020 at 10,240.

## 3. How many seeds before the comparison is certain?

![Final-gap 95% interval against the number of seeds](docs/figures/nlqr00_intervals.png)

The final gap's 95% interval for each algorithm as seeds are added. Below **322 seeds** the
intervals overlap, so the data cannot yet say which algorithm is better on this problem.

## 4. Toward a limit

![Distance of disjoint-group means from the all-seed mean, log-log, under the Hoeffding line](docs/figures/nlqr00_deviation.png)

Split the 10,240 seeds into disjoint groups of $N$. Each dot is one group's distance from
the all-seed mean. The cloud falls with slope $-1/2$ on log-log axes and stays under the
Hoeffding line $\varepsilon(N)$.

## 5. Ten nonlinear problems

![Final mean gap on ten problems, Monte Carlo against PPO-NN](docs/figures/nlqr_final_10k.png)

Final gap after 100,000 interactions on every problem, ±ε = 0.013 (95%). Averaged over
the ten problems: Monte Carlo 18.6%, PPO-NN 2.3%.

## The problems

- **LQR**: linear dynamics, quadratic cost; the Riccati equation gives the optimum.
- **NLQR**: nonlinear dynamics with quadratic cost, built by converse optimality so the
  optimal value and policy are known in closed form. See
  [nonlinear problems](notes/nonlinear-problems/nonlinear-problems.tex).

## Run it with uv

Everything runs through [uv](https://docs.astral.sh/uv/) and Python 3.12+. PyTorch is a
hardware extra, so pick one: `cu132` (NVIDIA), `rocm` (AMD) or `cpu`.

```sh
uv sync --extra cu132                    # or --extra rocm / --extra cpu
uv run --extra cu132 main.py devices     # what PyTorch sees
```

A bare `uv run main.py` installs no PyTorch. TD-MPC2 also needs `--extra lq` (numba). The launcher `python scripts/run.py <command>`
detects the GPU and calls `uv run` with the right extra for you; override it with
`--torch-backend cpu|cu132|rocm`. Neural training uses every usable GPU and falls back to
the CPU; add `--cpu` to force it. See
[hardware setup and batching](docs/usage.md#hardware-setup-and-seed-batching).

**Reproduce the figures above** (Monte Carlo + PPO-NN, ten NLQR problems, recorded paths):

```sh
uv run --extra cu132 main.py compare-all results/mc_ppo_100k_10240 \
  --groups nlqr --algos monte_carlo ppo-nn \
  --seeds 10240 --max-seeds 10240 --steps 100000 --traces

uv run --extra cu132 main.py inspect results/mc_ppo_100k_10240   # progress, no training
uv run --extra cu132 main.py resume  results/mc_ppo_100k_10240   # finish after a stop
uv run --extra cpu   main.py report  results/mc_ppo_100k_10240 --out results/mc_ppo_100k_10240/report/focus
bash scripts/build-latex.sh results/mc_ppo_100k_10240/report/focus/benchmark.tex
```

`resume` reuses every completed seed batch; an interrupted batch starts again. Reports
need `latexmk` and a LaTeX installation to compile.

**A quick trial** (one Monte Carlo seed on scalar LQR, with every figure):

```sh
uv run --extra cpu main.py crude --algos monte_carlo --problem lqr \
  --seeds 1 --workers 1 --set total_steps=10000 n_checkpoints=10
```

**The slides** (Beamer PDF and a PowerPoint with one image per slide):

```sh
uv run --extra slides main.py presentation presentation/final-presentation.tex
```

### Other experiments

- `compare-all ROOT` with no `--groups`/`--algos`: the fixed comparison, 256 seeds and
  one million interactions per algorithm and problem, every algorithm on bounded LQR and
  Monte Carlo plus the neural algorithms on the ten NLQR problems.
- `matched-lq`: every algorithm on one bounded scalar LQR problem.
- `suite`: generated NLQR problems plus a scalar LQR reference.

Commands, budgets and saved data are in [running experiments](docs/usage.md); see also
[the nonlinear suite](docs/usage.md#generated-nonlinear-suite) and
[saved results and reruns](docs/usage.md#saved-results-and-reruns).

## Next algorithms

The numerical experiments so far use Monte Carlo and PPO-NN only. These are implemented
and set aside for the next round:

| Family | Variants | Notes |
|---|---|---|
| PPO | `ppo-lg` | linear-Gaussian policy |
| TD3 | `td3-lg`, `td3-nn` | |
| SAC | `sac-lg`, `sac-nn` | [structured](docs/sac-lqr.md), [neural](docs/sac-nn.md) |
| DDPG | `ddpg-lg`, `ddpg-nn` | [DDPG](docs/ddpg.md) |
| TD-MPC2 | `td-mpc2-lg`, `td-mpc2-nn` | model-based |

Network sizes, defaults and paper references: [algorithm settings](docs/algos.md).

## Guides

- [Algorithm settings](docs/algos.md): architectures, actor and critic counts, defaults, profiles and paper references.
- [Running experiments](docs/usage.md): algorithms, problems, seeds, budgets, CPU and GPU, and saved data.
- [Reading the graphs](docs/reading-the-graphs.md): single runs, averages, uncertainty and limiting arguments.
- [Creating reports](docs/reports.md): figures, HTML, LaTeX drafts, presentation slides and historical experiments.
