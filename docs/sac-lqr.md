# Structured SAC for the shared LQR benchmark

`sac-lg` implements the twin-Q, no-separate-value-network SAC formulation from
[Haarnoja et al. (2019)](https://arxiv.org/abs/1812.05905). It is a structured
function-class adaptation, not a neural implementation. SAC-LG rejects NLQR; use the separately implemented [SAC-NN](sac-nn.md)
for neural NLQR experiments.

The actor has learned linear location `-Kx` and state-independent log standard
deviation. Each reward critic uses the same symmetric quadratic features plus a
constant as TD3-LG. Scalar LQR has ten online actor/critic coefficients, plus one
learned log-temperature when automatic entropy adjustment is enabled. Targets
are moving copies of both critics; there is no target actor or learned model.

For bounded LQR, actions are `b*tanh((-Kx + sigma*epsilon)/b)`. Log probabilities
include the stable change-of-variables correction in physical action units.
This is a squashed linear-location Gaussian, not a globally linear controller;
quadratic critics are approximations under saturation. Unbounded LQR uses the
ordinary Gaussian. Entropy targets therefore depend on the declared action units.

Replay targets are `r + gamma*(min(Q1_target,Q2_target) - alpha*log_pi)`.
The reparameterized actor minimizes `alpha*log_pi - min(Q1,Q2)`. Temperature
defaults to automatic adjustment, starting at0.2, target entropy minus the action
dimension, and loss `-log_alpha*(log_pi + target_entropy).detach()`.
Each update trains both critics, the actor and (when enabled) temperature, then
Polyak-updates both target critics. Time-limit transitions always bootstrap.

The matching contract is the physical problem, initial state, discount, action
bounds, training seed IDs, interaction allocation, checkpoints, evaluator,
failure handling and report statistics. These are shared with PPO/TD3. SAC's
off-policy replay, soft Bellman target and stochastic actor are intentionally
different from PPO's on-policy update; making those identical would cease to be
SAC. Equal interaction budgets do not imply equal gradient or compute budgets.

Structured defaults use250-step episodes to match original PPO-LG's resets,
with the existing structured off-policy scale for the other shared settings:
2500 uniform warmup steps;batch64;lr0.0003;tau0.01;
one update per subsequent interaction;initial gain0/std0.5;critic init std0.01;
float64 CPU tensors;learned log std clipped to[-10,2]. These are declared starting
settings, not tuned or validated performance claims. Like TD3-LG, raw quadratic
off-policy TD regression can be unstable; failures are retained, not replaced.
Existing TD3-LG defaults retain500-step episodes; they are not silently changed.
Thus a default three-way report compares declared implementations, not identical
collection hyperparameters. The SAC/PPO reset schedule matches, but SAC still
collects serially rather than PPO's eight parallel environments. Document those
data-use differences alongside the equal physical interaction budgets.

Deployment evaluation uses the deterministic transformed Gaussian location,
without sampling or an entropy reward. This matches the deterministic-deployment
question asked of PPO's mean and TD3's actor. It does not measure the expected
cost of SAC's exploratory stochastic policy or imply it is optimal for the
entropy-free objective. Unbounded linear deployment uses exact LQR gain scoring;
bounded deployment uses the shared certified scalar rollout-tail evaluator.

Run a comparison only after choosing the allocation; this example reproduces
the prior40-seed,1M-step,21-checkpoint bounded-LQR methodology:

```bash
uv run main.py matched-lq --algos ppo-lg td3-lg sac-lg \
  --seeds 40 --steps 1000000 --checkpoints 20 --workers 4 \
  --master-seed 0 --out results/ppo_td3_sac_lqr
```

This command is documentation, not a completed experiment. It allocates120M
training interactions. Saved arrays include actor gains, standard deviations,
twin critic coefficients, temperatures, gaps, failures and reward windows, using
the common runner's arrays/meta/batches/report layout. Existing default experiment
lists are unchanged; select `sac-lg` explicitly. No full comparison has been run.

Validation: soft-target sign and zero-temperature exact Bellman fixed point,
independent quadratic-matrix evaluation, density Jacobian and finite-difference
actor gradients, seed batching invariance, fixed/learned temperature, failure
retention, physical-budget accounting, bounded initial score and runner persistence.
