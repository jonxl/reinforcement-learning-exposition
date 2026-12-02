"""Twin Delayed DDPG (TD3; Fujimoto, van Hoof and Meger 2018) with a linear actor and quadratic twin critics.

Linear/quadratic TD3 variant, the TD3 counterpart of ``algos.ppo_lg`` and ``algos.td_mpc2_lg``.
Actor and critics are chosen so that, on a linear-quadratic problem, the optimum is representable:

* actor    mu_K(x) = clip(-K x, -b, b), deterministic. The optimal LQR controller is u = -K* x, so the
  gap can go to zero and the learned K *is* the gain, scored like PPO-LG's mean by ``envs.score_gains``.
* critics  Q_i(x, u) = z'W_i z + c_i, z = (x, u), i = 1, 2; as features, w_i . [z_k z_l (doubled for
  k < l), 1], which for a scalar problem are [x^2, 2xu, u^2, 1], the features of TD-MPC2-LG's critics.
  The action value of a linear policy on a linear-quadratic system has this form (the constant takes
  up the target-smoothing noise). Under action bounds it holds wherever the actuator does not saturate.

The three changes TD3 makes to DDPG, as in the paper's Algorithm 1 and the authors' code:

1. clipped double Q: both critics regress on one target, y = r + gamma min_i Q'_i(x', a');
2. delayed policy updates: the actor and every target parameter move once per ``policy_delay``
   critic updates, the targets by Polyak averaging with rate ``tau``;
3. target policy smoothing: a' = clip(mu_K'(x') + clip(N(0, s^2), -c, c), -b, b).

The actor ascends the mean of Q_1(x, mu_K(x)) over the critic's minibatch; where the actuator
saturates the gradient is zero. Gradients are written out in closed form (a few lines for these
families), the step is Adam (``algos.optim``) with separate actor and critic states, and there is no
gradient clipping (TD3 uses none).

Collection: one environment per seed, episodes of ``episode_length`` steps from x0 ended by a time
limit, so targets always bootstrap (no terminal mask). The first ``warmup`` actions are uniform on
[-b, b]; after that the action is mu_K(x) plus N(0, (sigma b)^2), clipped. The replay buffer keeps
every transition. After the warm-up, every ``update_every`` environment steps there is one critic
update on a minibatch drawn uniformly from all transitions so far (TD3: one per step).

Settings are tagged [shared] when they take the value PPO-LG / TD-MPC2-LG use in the matched protocol
(``experiments/lq-comparison-protocol.md``) and [paper] for TD3's own settings, from the paper and the
authors' code; as in that code, the noise scales are multiplied by the action bound b. On a problem
without an action bound nothing is clipped and ``action_scale`` stands in for b.

Seeds: every random number of seed omega comes from three streams spawned from it (initialization,
collection, replay), drawn in blocks of a fixed size, so a seed's run does not depend on the batch.
A seed whose state diverges or whose parameters stop being finite stops learning and is scored gap 1
from then on.

Known issue: with the default settings the critics' TD learning is unstable; see ``KNOWN_ISSUE`` below.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from algos.optim import Adam
from utils import envs
from utils.rewards import RewardWindow

NAME = "td3-lg"
BLOCK = 1000  # environment steps of random numbers drawn at once, per seed and stream

KNOWN_ISSUE = """Known issue, open decision (found 30 November 2026, before any 40-seed run).

With the default (matched) configuration the critics' temporal-difference learning is unstable.
This is not a code bug; it is a property of the agreed settings on this problem. Treat any run
of these defaults as provisional until the configuration decision below is made.

Symptom. With the actor held fixed at the optimal gain K* (and the targets updating as usual), the
critic should learn the exact action value Q^{K*}. Instead it drifts away: the learned u^2
coefficient takes the wrong sign and Q_1(x0, mu(x0)) reaches about +20 to +45, although every
reward is negative. In a normal 50,000-step run the actor follows the critic's greedy gain and
stalls near K = 0.1 (K* = 0.615).

What is correct. The tests verify each piece: the exact Q^K is a fixed point of the TD target, the
actor gradient vanishes at K* under the exact critic, and every gradient matches finite
differences.

Cause: the warm-up data. The first 2,500 actions are uniform on [-2, 2] in 500-step episodes, a
random walk that reaches |x| ~ 25-50, while the policy keeps |x| ~ 0.2. The quadratic features of
the warm-up transitions are therefore about 10^5 times larger. On a buffer of warm-up data alone,
expected linear TD has an eigenvalue with positive real part (+0.028): it diverges (the
"deadly triad" of bootstrapping, function approximation and off-policy data). As on-policy data
accumulates it becomes stable but extremely stiff (eigenvalues ~ -10^2 against ~ -10^-2), and the
critic, thrown far off at the start, recovers slowly or oscillates.

Evidence (actor frozen at K*, 200,000 steps, one factor changed at a time):
  default                    unstable
  no warm-up data            stable; greedy gain 0.37 -> 0.48, moving towards 0.615
  learning rate 3e-5         stable, slow
  one critic instead of min  same as default (clipped double Q is not the cause)

Decision pending. Either keep the matched configuration (TD3-LG likely performs poorly, and that is
the result), or define a separately named configuration that removes the instability, e.g.
shorter warm-up episodes, normalized critic features, or TD-MPC2-LG's gradient-norm clip of 20.
As the matched protocol requires, choose before the 40-seed run, not from its outcome.
TD-MPC2-LG starts from the same warm-up; whether that contributed to its decline is untested.

Decision (1 December 2026): keep the matched configuration as the default, unchanged, so that
TD3-LG stays directly comparable to PPO-LG and TD-MPC2-LG; the instability above is part of the
result and must be reported with it. Any stabilized variant is a separately named configuration."""


@dataclass
class Config:
    batch_size: int = 64  # [shared] TD-MPC2-LG replay batch (paper 100, code 256)
    lr: float = 3e-4  # [shared] Adam step, actor and critics (code 3e-4, paper 1e-3)
    tau: float = 0.01  # [shared] TD-MPC2-LG Polyak rate (paper and code 0.005)
    warmup: int = 2500  # [shared] uniform random actions before learning (paper 1e4, code 2.5e4)
    episode_length: int = 500  # [shared] TD-MPC2-LG episode; a time limit, bootstrapped
    init_gain: float = 0.0  # [shared] every entry of K at the start, as PPO-LG and TD-MPC2-LG
    critic_init_std: float = 0.01  # [shared] critic coefficients ~ N(0, std^2), as TD-MPC2-LG
    exploration_noise: float = 0.1  # [paper] std of the Gaussian action noise, times b
    policy_noise: float = 0.2  # [paper] std of the target smoothing noise, times b
    noise_clip: float = 0.5  # [paper] smoothing noise clipped to +-(noise_clip * b)
    policy_delay: int = 2  # [paper] d: critic updates per actor and target update
    update_every: int = 1  # [paper] environment steps per critic update
    action_scale: float = 2.0  # [ours] b for the noise and warm-up on problems without an action bound
    total_steps: int = 1_000_000  # environment steps per seed
    n_checkpoints: int = 20
    eval_horizon: int = envs.EVAL_HORIZON  # scoring rollout; unused where the cost of a gain is exact


# -- actor and critics ------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _quadratic_index(d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upper-triangle indices (k, l) of a d x d matrix, and the feature weight (1 on, 2 off the diagonal)."""
    k, l = np.triu_indices(d)
    return k, l, np.where(k == l, 1.0, 2.0)


def n_features(n_state: int, n_control: int) -> int:
    d = n_state + n_control
    return d * (d + 1) // 2 + 1


def features(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Critic features [z_k z_l (doubled for k < l), 1] of z = (x, u): (..., n), (..., m) -> (..., p)."""
    z = np.concatenate([x, u], axis=-1)
    k, l, weight = _quadratic_index(z.shape[-1])
    out = np.empty(z.shape[:-1] + (len(k) + 1,))
    out[..., :-1] = z[..., k] * z[..., l] * weight
    out[..., -1] = 1.0
    return out


def symmetric(w: np.ndarray, d: int) -> np.ndarray:
    """The matrix W of a critic's quadratic part, Q(z) = z'Wz + w[-1]: (..., p) -> (..., d, d)."""
    k, l, _ = _quadratic_index(d)
    W = np.empty(w.shape[:-1] + (d, d))
    W[..., k, l] = w[..., :-1]
    W[..., l, k] = w[..., :-1]
    return W


def actions(K: np.ndarray, x: np.ndarray) -> np.ndarray:
    """-K x per seed, before the actuator: K (M, m, n), x (M, B, n) -> (M, B, m)."""
    return -(x @ K.transpose(0, 2, 1))


def q_values(w: np.ndarray, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Q_i(x, u) of critics w (M, c, p) at x (M, B, n), u (M, B, m) -> (M, c, B)."""
    return w @ features(x, u).transpose(0, 2, 1)


def td_target(r: np.ndarray, x_next: np.ndarray, noise: np.ndarray, K_target: np.ndarray,
              w_target: np.ndarray, gamma: float, bound: float | None) -> np.ndarray:
    """y = r + gamma min_i Q'_i(x', clip(-K' x' + noise)) per seed and sample (M, B).

    ``noise`` is the smoothing noise, already clipped; the episode end is a time limit, never terminal.
    """
    a = actions(K_target, x_next) + noise
    if bound is not None:
        np.clip(a, -bound, bound, out=a)
    return r + gamma * q_values(w_target, x_next, a).min(axis=1)


def critic_loss_and_grad(w: np.ndarray, phi: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum over both critics of the mean squared TD error (per seed), and its gradient w.r.t. w (M, 2, p).

    phi (M, B, p) are the features of the replayed (x, u); y (M, B) the shared target.
    """
    err = w @ phi.transpose(0, 2, 1) - y[:, None, :]  # (M, 2, B)
    return (err**2).mean(axis=2).sum(axis=1), (2.0 / phi.shape[1]) * (err @ phi)


def actor_grad(K: np.ndarray, w1: np.ndarray, x: np.ndarray, bound: float | None) -> np.ndarray:
    """Gradient w.r.t. K of the minibatch mean of Q_1(x, mu_K(x)): K (M, m, n), w1 (M, p), x (M, B, n).

    dQ/du = 2 (W z)_u at z = (x, mu_K(x)), and d mu_j / dK_jk = -x_k where the actuator does not saturate.
    """
    n, B = x.shape[-1], x.shape[1]
    raw = actions(K, x)
    a = raw if bound is None else np.clip(raw, -bound, bound)
    z = np.concatenate([x, a], axis=-1)
    W = symmetric(w1, z.shape[-1])
    dq_du = 2.0 * (z @ W[:, :, n:])  # (M, B, m); W is symmetric, so z'W = (Wz)'
    if bound is not None:
        dq_du *= np.abs(raw) < bound
    return -(dq_du.transpose(0, 2, 1) @ x) / B


def critic_gain(w: np.ndarray, n_state: int, n_control: int) -> np.ndarray:
    """K_Q = W_uu^-1 W_ux, the gain of the critic's stationary action u = -K_Q x: (M, p) -> (M, m, n).

    It is the critic's greedy action where W_uu is negative definite; NaN where W_uu is singular
    or the critic is not finite.
    """
    n = n_state
    W = symmetric(w, n_state + n_control)
    W_uu, W_ux = W[:, n:, n:], W[:, n:, :n]
    out = np.full(W_ux.shape, np.nan)
    ok = np.isfinite(W).all(axis=(1, 2))
    if ok.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            ok[ok] = np.linalg.cond(W_uu[ok]) < 1e12
    if ok.any():
        out[ok] = np.linalg.solve(W_uu[ok], W_ux[ok])
    return out


class Replay:
    """Every transition of every seed, stored by episode, so x' of step t is x of step t + 1.

    Episodes end by the time limit only; a minibatch is drawn uniformly from all stored transitions.
    """

    def __init__(self, n_seeds: int, n_state: int, n_control: int, capacity: int, episode_length: int):
        L = episode_length
        episodes = -(-capacity // L)
        self.x = np.zeros((n_seeds, episodes, L + 1, n_state))
        self.u = np.zeros((n_seeds, episodes, L, n_control))
        self.r = np.zeros((n_seeds, episodes, L))
        self.L, self.capacity, self.size = L, capacity, 0
        self._seed = np.arange(n_seeds)[:, None]

    def add(self, x: np.ndarray, u: np.ndarray, r: np.ndarray, x_next: np.ndarray) -> None:
        if self.size == self.capacity:
            raise IndexError("replay buffer is full")
        e, t = divmod(self.size, self.L)
        self.x[:, e, t], self.x[:, e, t + 1] = x, x_next
        self.u[:, e, t], self.r[:, e, t] = u, r
        self.size += 1

    def sample(self, uniforms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(x, u, r, x') at the transitions picked by ``uniforms`` (M, B) in [0, 1), uniformly over all stored."""
        i = np.minimum((uniforms * self.size).astype(np.int64), self.size - 1)
        e, t = np.divmod(i, self.L)
        s = self._seed
        return self.x[s, e, t], self.u[s, e, t], self.r[s, e, t], self.x[s, e, t + 1]


# -- training ---------------------------------------------------------------------------------------


def _validate(cfg: Config) -> None:
    if min(cfg.batch_size, cfg.episode_length, cfg.policy_delay, cfg.update_every,
           cfg.total_steps, cfg.n_checkpoints, cfg.eval_horizon) < 1 or cfg.warmup < 0:
        raise ValueError("counts must be positive (warmup nonnegative)")
    if not 0.0 < cfg.tau <= 1.0 or cfg.lr <= 0.0 or cfg.action_scale <= 0.0:
        raise ValueError("need 0 < tau <= 1, lr > 0 and action_scale > 0")
    if min(cfg.exploration_noise, cfg.policy_noise, cfg.noise_clip, cfg.critic_init_std) < 0.0:
        raise ValueError("noise scales must be nonnegative")


def train(problem: envs.Problem, seeds: np.ndarray, cfg: Config) -> dict:
    """Train one actor and twin critics per seed; return checkpoints and per-seed metrics (M, n_ckpt, ...)."""
    _validate(cfg)
    M, n, m = len(seeds), problem.n_state, problem.n_control
    gamma, B, L = problem.gamma, cfg.batch_size, cfg.episode_length
    bound = getattr(problem, "action_bound", None)
    scale = cfg.action_scale if bound is None else bound
    explore_std, smooth_std, smooth_clip = (s * scale for s in (cfg.exploration_noise, cfg.policy_noise, cfg.noise_clip))
    streams = [np.random.SeedSequence(int(s)).spawn(3) for s in seeds]
    init_rngs, collect_rngs, replay_rngs = ([np.random.default_rng(ss[k]) for ss in streams] for k in range(3))

    actor = {"K": np.full((M, m, n), cfg.init_gain)}
    critic = {"w": cfg.critic_init_std * np.stack([g.standard_normal((2, n_features(n, m))) for g in init_rngs])}
    target = {"K": actor["K"].copy(), "w": critic["w"].copy()}
    actor_opt, critic_opt = Adam(actor, cfg.lr), Adam(critic, cfg.lr)
    replay = Replay(M, n, m, cfg.total_steps, L)
    alive = np.ones(M, dtype=bool)
    x0 = np.tile(problem.x0, (M, 1))
    x = x0.copy()

    checkpoints = set(np.linspace(0, cfg.total_steps, cfg.n_checkpoints + 1).astype(int).tolist())
    rewards = RewardWindow(M)
    reward_block = np.empty((M, BLOCK))  # seed-major: each seed's sum is independent of the batch
    filled = 0
    critic_updates = actor_updates = 0
    out = {k: [] for k in ("training_stage_reward", "training_reward_count", "steps", "gaps", "gains", "unstable",
                           "diverged", "critic", "critic_gain", "critic_value_x0", "policy_value_x0")}

    def drain() -> None:
        nonlocal filled
        if filled:
            rewards.add(reward_block[:, :filled].T, failed=~alive)
            filled = 0

    def fail(dead: np.ndarray) -> None:
        """Stop the seeds in ``dead``; keep their entries finite so the batch stays harmless."""
        alive[dead] = False
        for params, opt, init in ((actor, actor_opt, cfg.init_gain), (critic, critic_opt, 0.0)):
            for k in params:
                params[k][dead], opt.m[k][dead], opt.v[k][dead] = init, 0.0, 0.0
        target["K"][dead], target["w"][dead] = cfg.init_gain, 0.0

    def draw(size: int) -> tuple[np.ndarray, ...]:
        """The next ``size`` steps of every seed's random numbers, seeds on axis 1."""
        explore = explore_std * np.stack([g.standard_normal((size, m)) for g in collect_rngs], axis=1)
        warm = np.stack([g.uniform(-scale, scale, (size, m)) for g in collect_rngs], axis=1)
        pick = np.stack([g.random((size, B)) for g in replay_rngs], axis=1)
        smooth = smooth_std * np.stack([g.standard_normal((size, B, m)) for g in replay_rngs], axis=1)
        return explore, warm, pick, np.clip(smooth, -smooth_clip, smooth_clip, out=smooth)

    def score(step: int) -> None:
        reward, count = rewards.flush()
        out["training_stage_reward"].append(reward)
        out["training_reward_count"].append(count)
        K, w = actor["K"], critic["w"]
        gaps = np.ones(M)
        unstable = np.ones(M, dtype=bool)
        if alive.any():
            gaps[alive], unstable[alive] = envs.score_gains(problem, K[alive], cfg.eval_horizon)
        a0 = actions(K, x0[:, None])
        if bound is not None:
            np.clip(a0, -bound, bound, out=a0)
        with np.errstate(divide="ignore"):
            value = np.where(gaps < 1.0, -problem.J_star / (1.0 - gaps), -np.inf)  # -J(K): what Q_i(x0, mu(x0)) estimates
        out["steps"].append(step)
        out["gaps"].append(gaps)
        out["gains"].append(K.reshape(M, -1).copy())
        out["unstable"].append(unstable)
        out["diverged"].append(~alive)
        out["critic"].append(w.copy())
        out["critic_gain"].append(critic_gain(w[:, 0], n, m).reshape(M, -1))
        out["critic_value_x0"].append(q_values(w, x0[:, None], a0)[:, :, 0])
        out["policy_value_x0"].append(value)

    score(0)
    for t in range(1, cfg.total_steps + 1):
        j = (t - 1) % BLOCK
        if j == 0:
            drain()
            explore, warm, pick, smooth = draw(min(BLOCK, cfg.total_steps - t + 1))

        # 1. act and store the transition; the episode end is a time limit
        if t <= cfg.warmup:
            u = warm[j]
        else:
            u = actions(actor["K"], x[:, None])[:, 0] + explore[j]
            if bound is not None:
                np.clip(u, -bound, bound, out=u)
        cost = problem.stage_cost(x, u)
        x_next = problem.dynamics(x, u)
        bad = ~(np.abs(x_next) <= envs.BLOWUP).all(axis=1)  # NaN fails the comparison too
        if bad.any():
            fail(bad)
        if not alive.all():
            dead = ~alive
            u, cost, x_next = u.copy(), cost.copy(), x_next.copy()
            u[dead], cost[dead], x_next[dead] = 0.0, 0.0, 0.0
        replay.add(x, u, -cost, x_next)
        reward_block[:, filled] = -cost
        filled += 1
        x = x0.copy() if t % L == 0 else x_next

        # 2. critic update every update_every steps; actor and targets every policy_delay critic updates
        if t > cfg.warmup and (t - cfg.warmup) % cfg.update_every == 0:
            xb, ub, rb, xb_next = replay.sample(pick[j])
            y = td_target(rb, xb_next, smooth[j], target["K"], target["w"], gamma, bound)
            _, g = critic_loss_and_grad(critic["w"], features(xb, ub), y)
            critic_opt.step(critic, {"w": -g}, alive)
            critic_updates += 1
            if critic_updates % cfg.policy_delay == 0:
                actor_opt.step(actor, {"K": actor_grad(actor["K"], critic["w"][:, 0], xb, bound)}, alive)
                actor_updates += 1
                for k, params in (("K", actor), ("w", critic)):
                    target[k] = cfg.tau * params[k] + (1.0 - cfg.tau) * target[k]
            finite = np.isfinite(critic["w"]).all(axis=(1, 2)) & np.isfinite(actor["K"]).all(axis=(1, 2))
            if not finite.all():
                fail(~finite)

        if t in checkpoints:
            drain()
            score(t)

    result = {k: np.stack(v, axis=1) if k != "steps" else np.asarray(v) for k, v in out.items()}
    result["reward_metric"] = {
        "name": "training_stage_reward", "definition": "mean observed reward per transition since previous checkpoint",
        "includes_exploration": True, "step_zero": "NaN: no training transitions yet",
        "nonfinite_window": "-inf; failed seeds are not dropped", "higher_is_better": True,
    }
    result["config"] = asdict(cfg)
    result["action_bound"] = bound
    result["critic_updates"] = critic_updates
    result["actor_updates"] = actor_updates
    return result
