# Reading the graphs

[README](../README.md) · [Algorithm settings](algos.md) · [Running experiments](usage.md) · [Creating reports](reports.md)

## What the graphs measure

The learner sees states, actions and rewards. The evaluator uses the known optimal
cost as a reference. At each training checkpoint, the evaluator tests the current
controller and gives the normalized cost gap:

$$g = 1 - J^*/J.$$

`J` is the evaluated discounted cost. `J*` is the optimal cost from the same
initial state. A lower gap is better:

- A gap of zero is optimal.
- A gap of 0.1 is approximately 11% more cost than the optimum.
- A gap of 0.5 is two times the optimal cost.
- An evaluation that fails, or that has an infinite cost, gets a gap of one.

Do not look only at the mean. Also examine the failure and stability diagnostics.

Each algorithm evaluates a specified controller:

- PPO: the deterministic mean controller. During training, PPO samples Gaussian
  actions.
- TD3: its deterministic actor.
- Monte Carlo: its greedy table policy.
- TD-MPC2, the two variants: the sampling planner, with fixed evaluation streams.
  These streams are not more independent training seeds.

Each run saves its evaluation details. These details can be different for
different problem families. For actor and critic counts, hidden widths and training
schedules, see [algorithm settings](algos.md). To find the settings of an existing
curve, use its saved configuration.

The interaction axis does not include optimizer-only updates, planning work or
evaluation. Thus, two equal interaction budgets can need different computation or
different time.

## One run, then many runs

A single-run learning curve follows one trained agent over the environment steps.
Read it from left to right. The policy changes during training, and its evaluated
gap can increase or decrease. The quick-start Monte Carlo command makes this graph
with one seed. For each algorithm, the `single_seed.png` figure of the suite report
shows the seed with the smallest saved identifier. This selection does not depend
on performance.

If you train again with different random seeds, you get different curves. The
`seeds_and_mean.png` benchmark figure shows each seed as a light line and the mean
as a thick line. The two historical figures in the
[README](../README.md#what-the-graphs-show) show the same idea. They also show
dotted lines for the minimum and the maximum.

At training step `N`, the average over `M` training seeds is:

$$\widehat g_M(N) = \frac{1}{M}\sum_{j=1}^{M} g_j(N).$$

Each seed has equal weight. This value is the average of the individual gaps. It is
not the gap of an average cost. A low mean can occur together with bad individual
runs. Thus, also read the light curves and the failure statistics.

The axes of the historical README figures are different:

- The Monte Carlo figure uses a linear gap axis from 0 to 1. This keeps the
  differences between runs visible. Its dashed optimum line is at zero.
- The PPO figure uses a logarithmic axis. Each major tick is a factor of ten. Zero
  cannot be on a logarithmic axis, thus the dashed optimum line is at a floor of
  `1e-8`.

The current benchmark figures each use their own labeled scale. In one problem,
they use the same limits for the training axis. Before you compare visual
distances, examine the ticks.

## Two different limit questions

**More training:** Increase the environment steps. Follow one fixed seed, or the
average of a fixed set of seeds. This question asks if the learning procedure
improves with experience. A flat curve at the end of a finite run does not show a
limit of performance. It also does not prove convergence to the optimum.

**More seeds:** Keep the training checkpoint fixed and average more independent
runs. This gives a more precise estimate of the expected gap of the algorithm at
that checkpoint. It does not train an individual policy more. If the runs are
independent and identically distributed, bounded gaps obey the law of large
numbers. Thus, the seed average moves nearer to the expected gap when the number of
seeds increases.

![Monte Carlo final-gap averages as more training seeds are included](../notes/numerical-experiments/first-ppo-lqr-baseline/figures/monte_carlo_running_means.png)

This historical figure uses one million training steps on unbounded scalar LQR.
It adds the same 40 seeds in 20 different sequences. The horizontal solid line is
the mean of all 40 seeds. Each sequence ends on this line, because each sequence
contains the same observations. The lines are not 20 new experiments. They do not
show that the average is equal to the true expected value.

The dotted funnel uses Hoeffding half-widths around that final mean. Use it to see
the size of the uncertainty. Do not use it as a confidence sequence for the full
running-average path. The current benchmark reports have the `seed_averaging.png`
figure. This figure shows clear labels for the mean of all seeds and for the
checkpoint.

## Uncertainty and interpretation

The spread of the individual runs measures how much the trained policies change
from seed to seed. The standard error measures the uncertainty of their estimated
mean. Usually, the standard error becomes smaller with more independent seeds.
Neither value gives a guarantee about the next trained policy.

The `crude` and fixed-run report has Hoeffding bands for bounded gaps. These bands
use a union bound across the specified training checkpoints. For small numbers of
seeds, the bands can be wide. To find how many seeds a tolerance needs, use this
command:

```sh
uv run main.py budget --eps 0.05 --delta 0.05 --checkpoints 20 --seeds 40
```

`eps` is an absolute gap tolerance. `delta` is the probability of failure. Use the
real number of evaluated checkpoints, and include the initial checkpoint if it
exists. The mean-learning-curve figure of the shared suite and matched report does
not show confidence bands.

Compare algorithms only on the same problem with the same evaluation setup. The
generated suite keeps the problems separate, because each problem has its own exact
reference. A better mean on one task is evidence about that configuration and that
budget only. It does not show a general ranking of algorithms, convergence or
physical stability.
