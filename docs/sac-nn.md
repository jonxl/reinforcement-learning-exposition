# Neural SAC for LQR and NLQR

`sac-nn` lives alongside `sac-lg` in `algos/sac.py`. It uses the existing
registry, environments, seed scheduler, Adam, telemetry, persistence,
continuation and reports. PPO, TD3 and comparison defaults are unchanged.

## Algorithm and declared defaults

Each seed has one actor and two independent reward Q critics. All three
networks have two 256-unit ReLU hidden layers. The actor outputs a
state-dependent Gaussian mean and log standard deviation. Each critic takes
the concatenated state and physical action and outputs one value. Actions
enter only at the input. Two Polyak critic copies supply targets; there is
no target actor, separate value network, learned model or planner.

With z = mu(x) + exp(log_sigma(x)) epsilon, actions are u = b tanh(z).
Log densities include the tanh Jacobian and the physical scaling term
A log(b), computed stably. The task's scalar bound takes priority; otherwise
the controller bound defaults to 1, as in TD3-NN. SAC-LG's existing physical
Gaussian parameterization is unchanged.

For replay rewards r = -stage_cost, the stopped Bellman target is

    y = r + gamma [min_i Q_target_i(x_next,u_next) - alpha log pi(u_next|x_next)]

Both critics minimize mean squared error against y. The actor minimizes
mean(alpha log pi - min_i Q_i) using reparameterized actions. Log temperature
minimizes -mean(log_alpha (log_pi + target_entropy).detach()). Target entropy
defaults to -A in the physical-action density convention. Keep action units
and bounds fixed when comparing runs: rescaling changes entropy learning.

One critic, actor and temperature update follows each post-warmup interaction;
target critics then move toward online critics by tau. Episode resets are
time limits and retain next-state bootstrapping. No optimum is used in training.

Defaults: batch 256, Adam learning rate 0.0003, tau 0.005, initial alpha 0.2,
automatic temperature, 2,500 uniform warmup steps, 500-step resets, log-std
clamped to [-20,2]. Initialization uses the repository's independent
orthogonal weights, hidden gain sqrt(2), actor output gain 0.01 and critic
output gain 1. Biases are zero except the log-std head bias log(0.5). Its
initial standard deviation is approximately 0.5 near zero input, rather
than constant for all states. Warmup, reset length, initial temperature and
initialization are explicit project choices. No gradient clipping, delayed
actor updates or TD3 target smoothing is added.

The update structure follows [SAC Applications](https://arxiv.org/abs/1812.05905)
and [Spinning Up's SAC equations](https://spinningup.openai.com/en/latest/algorithms/sac.html).
This is a project implementation, not the authors' software.

## Comparison and results

Networks default to precision `auto`, as TD3-NN and PPO-NN: float32 on CUDA
(float64 runs at a small fraction of float32 speed on most GPUs) and float64
on CPU; `float64` remains available explicitly. Plant dynamics, costs and scoring remain NumPy float64. Precision
is recorded and must be reported when comparing differently configured runs.

The runner supplies the same problems, training seeds, per-seed interaction
budgets, checkpoint grids and optimum as for other algorithms. Each seed has
independent initialization, collection and replay streams. Replay retains
all scheduled transitions, like TD3, so memory still grows with the budget.
Admission estimates SAC network sizes separately from TD3.

Evaluation deploys **b tanh(mu(x))**, the transformed Gaussian location.
This is neither the expected squashed action nor a sampled stochastic policy.
The shared evaluator measures physical cost only; entropy never enters J or
g = 1 - J_star/J. Findings therefore concern deterministic controller quality
after stochastic training, not the stochastic training policy's cost or the
entropy-regularized optimum. NLQR rollout horizons and divergence conventions
are inherited; no new certified infinite-horizon NLQR tail is asserted.

Failed training seeds remain in results with gap 1 and failure flags. Saved
arrays include gaps, physical-cost telemetry, fitted rollout gains, reward
counts, alpha, raw Gaussian location/std at x0, and both `soft_q_x0` values.
Soft Q includes entropy and must not be interpreted as physical J. Full
network snapshots are not saved at every checkpoint, consistent with TD3-NN.
`meta.json` records the configuration and source provenance.

## WSL commands

From the updated Linux checkout:

```bash
cd ~/reinforcement-learning-exposition
uv run main.py devices
```

A small pilot using the shared generated-problem methodology (one NLQR case,
two seeds, 4,096 steps, four checkpoint intervals):

```bash
uv run main.py suite --out results/sac_nlqr_pilot \
  --algos sac-nn --no-lqr-reference \
  --count 1 --seeds 2 --steps 4096 --checkpoints 4 \
  --gpu --seed-batch-size 2 --workers-per-gpu 1 --workers 1
```

The existing full allocation is 10 NLQR problems x 256 seeds x 1,000,000
interactions, with 100 checkpoint intervals. Select SAC explicitly:

```bash
uv run main.py compare-all results/sac_nlqr \
  --groups nlqr --algos sac-nn \
  --gpu --seed-batch-size 32 --workers-per-gpu 1 --cpu-workers 1
```

```bash
uv run main.py resume results/sac_nlqr \
  --gpu --seed-batch-size 32 --workers-per-gpu 1 --cpu-workers 1
```

Worker limits are caps subject to memory admission, not changes to the
scientific allocation. Ctrl+C stops execution. Completed seed batches are
reused; interrupted batches restart. Use a fresh directory for a fresh run.
Select `--algos ppo-nn td3-nn sac-nn` to queue all three under the same controls;
this multiplies total work. Compare historical outputs only after checking
saved manifests, evaluation conventions and configurations. SAC remains a
substantial job; smoke tests establish execution, not long-run speed or
algorithmic superiority.
