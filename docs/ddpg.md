# DDPG: `ddpg-nn` for NLQR, `ddpg-lg` for LQR

[README](../README.md) · [Algorithm settings](algos.md) · [Source](../algos/ddpg.py)

Both variants implement Algorithm 1 of
[Lillicrap et al. (2015), "Continuous control with deep reinforcement learning"](https://arxiv.org/abs/1509.02971).
Every setting the paper states keeps the paper's value. The
[source](../algos/ddpg.py) tags each configuration field `[paper]`, `[shared]` or
`[ours]` and quotes the paper where it matters. As for the other families, the
neural variant is the one meant for NLQR and the structured variant for LQR.
Select both explicitly; the existing default comparison lists are unchanged.

## The algorithm (both variants)

At every environment step, once the replay buffer holds one minibatch:

1. act `a = mu(x) + N`, where `N` is an Ornstein–Uhlenbeck process
   (`theta = 0.15`, `sigma = 0.2`) restarted at the start of each episode. Then
   store `(x, a, r, x')` in a FIFO replay buffer of 10⁶ transitions;
2. sample 64 transitions uniformly;
3. critic: minimize the mean of `(y - Q(x, a))²` with
   `y = r + gamma Q'(x', mu'(x'))`, plus L2 weight decay `1e-2`. Adam, learning rate `1e-3`;
4. actor: ascend the mean of `Q(x, mu(x))` through the updated critic. Adam, learning rate `1e-4`;
5. targets: `theta' <- tau theta + (1 - tau) theta'`, with `tau = 0.001`, for both actor and critic.

There is one critic, no target smoothing and no delayed update; those are TD3's
additions. There is no random warm-up by default, because Algorithm 1 has none.
Episodes are 500 steps, end on a time limit and always bootstrap. The discount is
the problem's.

## `ddpg-nn`: the paper's networks

| Component | Layers |
| --- | --- |
| Actor | `BN(x) → 400 → BN → ReLU → 300 → BN → ReLU → A → b·tanh` |
| Critic | `BN(x) → 400 → BN → ReLU → concat(a) → 300 → ReLU → 1` |

The action enters the critic at the second hidden layer. Batch normalization
covers the state input, every actor layer, and the critic layers before the action
enters. It uses minibatch statistics in training and running averages for
exploration and evaluation. Final-layer weights and biases are drawn from
`U[-3e-3, 3e-3]`; every other layer from `U[-1/sqrt(f), 1/sqrt(f)]`, where `f` is
the layer's fan-in.

Where the paper is silent: PyTorch's batch-normalization epsilon (`1e-5`) and
momentum (`0.1`); the target networks normalize with their own minibatch
statistics; weight decay applies to weight matrices only. Noise is in physical
action units and the exploratory action is clipped to the bound, as in `td3-nn`.

## `ddpg-lg`: linear actor, quadratic critic

The actor is `b·tanh(-Kx/b)` on bounded LQR (the paper's final tanh, with slope 1
at the origin so `K` is the gain there) and `-Kx` without a bound. There is one
quadratic critic `Q(x,u) = z'Wz + c`, using the features of `td3-lg` and `sac-lg`.
Both models are a single "final layer", so `K` and the critic coefficients start in
`U[-3e-3, 3e-3]`. There is no batch normalization (no hidden layers). Weight decay
skips the constant.

It supports unbounded and bounded LQR only and refuses NLQR, as `sac-lg` does.
Unbounded LQR is scored by the gain's exact cost; bounded LQR by a deterministic
rollout of the squashed actor.

## Running

```bash
# structured DDPG next to the other structured variants on bounded LQR
uv run main.py matched-lq --algos ppo-lg td3-lg sac-lg ddpg-lg \
  --seeds 40 --steps 1000000 --checkpoints 20 --workers 4 --master-seed 0 \
  --out results/structured_lqr
# neural DDPG on the ten NLQR problems
uv run main.py compare-all results/ddpg_nlqr --groups nlqr --algos ddpg-nn
```

These commands are documentation; no full comparison has been run.

## Observed behaviour (short checks, not results)

* `ddpg-lg`, LQR and bounded LQR, 2 seeds × 20k steps: the gain moves from ~0 to
  around `K* = 0.615` (gaps as low as `1e-4`), then overshoots and oscillates.
* `ddpg-nn` on bounded LQR (1 seed, 50k steps; not its target problem class): the
  tanh actor saturates at the bound within about 3k steps and the gap stays at 1.
  Removing weight decay or batch normalization does not prevent this. Logs are in
  `results/ddpg_nn_check/`.
