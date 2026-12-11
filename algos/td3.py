"""Twin Delayed DDPG (TD3; Fujimoto, van Hoof and Meger 2018) with a linear actor and quadratic twin critics.

Linear/quadratic TD3 variant, the TD3 counterpart of ``algos.ppo`` and ``algos.td_mpc2``.
Actor and critics are chosen so that, on a linear-quadratic problem, the optimum is representable:

* actor    mu_K(x) = b tanh(-K x / b), deterministic (``actor_output="tanh"``, the paper's final tanh;
  ``"clip"`` gives the original clip(-K x, -b, b)). The optimal LQR controller is u = -K* x, so the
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
families), the step is Adam (``utils.optim``) with separate actor and critic states, and there is no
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
import torch

from utils import envs, networks, telemetry
from utils.optim import NumpyAdam, TorchAdam
from utils.seeds import RewardWindow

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
class LGConfig:
    trace_paths: bool = False  # runner-set (--traces): keep the greedy evaluation path from x0 at each checkpoint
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
    # [paper] the actor's final tanh bounds its actions (Appendix C): mu_K(x) = b tanh(-K x / b), as
    # td3-nn, sac-lg and ddpg-lg; "clip" is the original td3-lg actor clip(-K x, -b, b), kept to
    # reproduce earlier runs (its gradient is zero wherever the actuator saturates).
    actor_output: str = "tanh"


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


ACTOR_OUTPUTS = ("tanh", "clip")


def bounded_actions(K: np.ndarray, x: np.ndarray, bound: float | None, output: str = "clip") -> np.ndarray:
    """mu_K(x): b tanh(-K x / b) ("tanh") or clip(-K x, -b, b) ("clip"); -K x without a bound."""
    raw = actions(K, x)
    if bound is None:
        return raw
    return bound * np.tanh(raw / bound) if output == "tanh" else np.clip(raw, -bound, bound)


def noise_free_actions(K: np.ndarray, x: np.ndarray, bound: float | None, output: str = "clip") -> np.ndarray:
    """The action noise is added to before the actuator clip: -K x for "clip" (as originally), mu_K(x) for "tanh"."""
    return actions(K, x) if output == "clip" else bounded_actions(K, x, bound, output)


def q_values(w: np.ndarray, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Q_i(x, u) of critics w (M, c, p) at x (M, B, n), u (M, B, m) -> (M, c, B)."""
    return w @ features(x, u).transpose(0, 2, 1)


def td_target(r: np.ndarray, x_next: np.ndarray, noise: np.ndarray, K_target: np.ndarray,
              w_target: np.ndarray, gamma: float, bound: float | None, output: str = "clip") -> np.ndarray:
    """y = r + gamma min_i Q'_i(x', clip(mu_K'(x') + noise)) per seed and sample (M, B).

    ``noise`` is the smoothing noise, already clipped; the episode end is a time limit, never terminal.
    """
    a = noise_free_actions(K_target, x_next, bound, output) + noise
    if bound is not None:
        np.clip(a, -bound, bound, out=a)
    return r + gamma * q_values(w_target, x_next, a).min(axis=1)


def critic_loss_and_grad(w: np.ndarray, phi: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum over both critics of the mean squared TD error (per seed), and its gradient w.r.t. w (M, 2, p).

    phi (M, B, p) are the features of the replayed (x, u); y (M, B) the shared target.
    """
    err = w @ phi.transpose(0, 2, 1) - y[:, None, :]  # (M, 2, B)
    return (err**2).mean(axis=2).sum(axis=1), (2.0 / phi.shape[1]) * (err @ phi)


def actor_grad(K: np.ndarray, w1: np.ndarray, x: np.ndarray, bound: float | None,
               output: str = "clip") -> np.ndarray:
    """Gradient w.r.t. K of the minibatch mean of Q_1(x, mu_K(x)): K (M, m, n), w1 (M, p), x (M, B, n).

    dQ/du = 2 (W z)_u at z = (x, mu_K(x)); d mu_j / dK_jk = -x_k times 1 - tanh^2(raw_j / b) for the
    tanh actor, or times 1 where the clipped actor does not saturate (0 where it does).
    """
    n, B = x.shape[-1], x.shape[1]
    raw = actions(K, x)
    a = bounded_actions(K, x, bound, output)
    z = np.concatenate([x, a], axis=-1)
    W = symmetric(w1, z.shape[-1])
    dq_du = 2.0 * (z @ W[:, :, n:])  # (M, B, m); W is symmetric, so z'W = (Wz)'
    if bound is not None:
        dq_du *= (1.0 - np.tanh(raw / bound) ** 2) if output == "tanh" else np.abs(raw) < bound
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


def _validate_lg(cfg: LGConfig) -> None:
    if min(cfg.batch_size, cfg.episode_length, cfg.policy_delay, cfg.update_every,
           cfg.total_steps, cfg.n_checkpoints, cfg.eval_horizon) < 1 or cfg.warmup < 0:
        raise ValueError("counts must be positive (warmup nonnegative)")
    if not 0.0 < cfg.tau <= 1.0 or cfg.lr <= 0.0 or cfg.action_scale <= 0.0:
        raise ValueError("need 0 < tau <= 1, lr > 0 and action_scale > 0")
    if min(cfg.exploration_noise, cfg.policy_noise, cfg.noise_clip, cfg.critic_init_std) < 0.0:
        raise ValueError("noise scales must be nonnegative")
    if cfg.actor_output not in ACTOR_OUTPUTS:
        raise ValueError(f"actor_output must be one of {ACTOR_OUTPUTS}")


def train_lg(problem: envs.Problem, seeds: np.ndarray, cfg: LGConfig) -> dict:
    """Train one actor and twin critics per seed; return checkpoints and per-seed metrics (M, n_ckpt, ...)."""
    _validate_lg(cfg)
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
    actor_opt, critic_opt = NumpyAdam(actor, cfg.lr, maximize=True), NumpyAdam(critic, cfg.lr, maximize=True)
    replay = Replay(M, n, m, cfg.total_steps, L)
    alive = np.ones(M, dtype=bool)
    x0 = envs.initial_states(problem, M)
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

    @telemetry.checkpoint()
    def score(step: int) -> None:
        reward, count = rewards.flush()
        out["training_stage_reward"].append(reward)
        out["training_reward_count"].append(count)
        K, w = actor["K"], critic["w"]
        gaps = np.ones(M)
        unstable = np.ones(M, dtype=bool)
        if cfg.actor_output == "tanh" and bound is not None:  # the squashed actor is not a plain gain
            s = envs.score_policy(problem, lambda obs: bounded_actions(K, obs[:, None], bound, "tanh")[:, 0],
                                  M, cfg.eval_horizon)
            gaps[alive], unstable[alive] = s["gaps"][alive], s["unstable"][alive]
        elif alive.any():
            gaps[alive], unstable[alive] = envs.score_gains(problem, K[alive], cfg.eval_horizon, seed_indices=np.flatnonzero(alive))
        a0 = bounded_actions(K, x0[:, None], bound, cfg.actor_output)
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
        telemetry.interactions(1,alive)
        j = (t - 1) % BLOCK
        if j == 0:
            drain()
            explore, warm, pick, smooth = draw(min(BLOCK, cfg.total_steps - t + 1))

        # 1. act and store the transition; the episode end is a time limit
        if t <= cfg.warmup:
            u = warm[j]
        else:
            u = noise_free_actions(actor["K"], x[:, None], bound, cfg.actor_output)[:, 0] + explore[j]
            if bound is not None:
                np.clip(u, -bound, bound, out=u)
        cost = problem.stage_cost(x, u)
        x_next = problem.dynamics(x, u)
        bad = ~(np.abs(x_next) <= envs.BLOWUP).all(axis=1)  # NaN fails the comparison too
        if bad.any():
            telemetry.failure(t,bad,'nonfinite_or_blowup_transition')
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
            y = td_target(rb, xb_next, smooth[j], target["K"], target["w"], gamma, bound, cfg.actor_output)
            _, g = critic_loss_and_grad(critic["w"], features(xb, ub), y)
            critic_opt.step(critic, {"w": -g}, alive)
            critic_updates += 1
            if critic_updates % cfg.policy_delay == 0:
                actor_opt.step(actor, {"K": actor_grad(actor["K"], critic["w"][:, 0], xb, bound, cfg.actor_output)}, alive)
                actor_updates += 1
                for k, params in (("K", actor), ("w", critic)):
                    target[k] = cfg.tau * params[k] + (1.0 - cfg.tau) * target[k]
            finite = np.isfinite(critic["w"]).all(axis=(1, 2)) & np.isfinite(actor["K"]).all(axis=(1, 2))
            if not finite.all():
                telemetry.failure(t,~finite,'nonfinite_parameters')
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


# Neural representation: same replay and TD3 update schedule.
# Twin Delayed DDPG (TD3; Fujimoto, van Hoof and Meger 2018) with neural actor and twin critics.
#
# Neural TD3 variant, the TD3 counterpart of ``algos.ppo`` and ``algos.td_mpc2``. Everything except
# the function approximators is ``algos.td3``: the same replay buffer, warm-up, episodes, noise,
# update schedule and random streams. Neural defaults follow the original paper;
# the structured variant retains its separate matched-LQ defaults. The representations are:
#
# The networks are the paper's (Fujimoto et al. 2018, Section 6.1 and Appendix C, "Our Actor/Critic
# Architecture"): two hidden layers of 400 and 300 units with ReLU, for actor and critics alike.
#
# * actor    x -> Linear(n, 400) -> ReLU -> Linear(400, 300) -> ReLU -> Linear(300, m) -> b tanh,
#   mu_theta(x) in (-b, b) on a problem with action bound b. The paper's "final tanh unit" is in
#   (-1, 1); its environments mostly have b = 1, and the authors' code scales it by ``max_action``.
#   TD3's actor learns through dQ/du d mu/d theta, so the bound is built into the network rather than
#   clipped: clipping would zero the gradient wherever the network's output passes the bound. Without a
#   bound the output is not squashed, as in ``td-mpc2-nn``.
# * critics  (x, u) -> Linear(n + m, 400) -> ReLU -> concat u -> Linear(400 + m, 300) -> ReLU -> Linear(300, 1),
#   a linear output; the action enters the first layer and again the second, as the paper's table
#   lists. Q_1 and Q_2 are separate networks, each with its own target network.
#
# What the paper does not state is kept from this module's first version (and ``ppo-nn``): orthogonal
# initialization with gain sqrt(2) on hidden layers, zero biases, output gain 0.01 for the actor (an
# untrained policy acts close to zero) and 1 for the critics.
#
# The three TD3 changes are those of ``algos.td3``: clipped double Q (one target,
# y = r + gamma min_i Q'_i(x', a')), delayed actor and target updates (once per ``policy_delay``
# critic updates, Polyak rate ``tau``), and target smoothing a' = clip(mu'(x') + clip(N(0, s^2), -c, c), -b, b).
# The actor ascends the mean of Q_1(x, mu_theta(x)) over the critic's minibatch. Gradients come from
# PyTorch; the step is Adam (``utils.optim.TorchAdam``), separate for actor and critics, with no gradient
# clipping (TD3 uses none).
#
# Scoring uses the deterministic actor mu_theta in a long rollout (``envs.score_policy``); the reported
# "gain" is the effective linear gain fitted along that rollout, as for ``ppo-nn``.
#
# Seeds: every random number of seed omega comes from three streams spawned from it (initialization,
# collection, replay), drawn in blocks of ``td3.BLOCK`` steps, so a seed's run does not depend on the
# batch. A seed whose state diverges or whose parameters stop being finite stops learning and is
# scored gap 1 from then on.
#
# The matched configuration's warm-up makes ``td3-lg``'s linear TD unstable (``td3.KNOWN_ISSUE``).
# The structured-critic instability above is not a claim about the neural variant.

DTYPE = networks.DTYPE


@dataclass
class NNConfig:
    trace_paths: bool = False  # runner-set (--traces): keep the greedy evaluation path from x0 at each checkpoint
    implementation_version: str = "paper-v2"
    device: str = "cpu"
    precision: str = "auto"  # float32 on CUDA (float64 is ~1/32 speed there), float64 on CPU; as ppo-nn
    """[paper] = Fujimoto et al. (2018); [ppo-nn] = as ``algos.ppo`` where the paper is silent;
    [shared] as in ``algos.td3.LGConfig`` (the matched protocol's value)."""

    hidden_sizes: tuple[int, ...] = (400, 300)  # [paper] two ReLU hidden layers, actor and critics
    actor_out_gain: float = 0.01  # [ppo-nn] small output layer: the untrained policy acts close to zero
    critic_out_gain: float = 1.0  # [ppo-nn] the value network's output gain
    batch_size: int = 100  # [paper] Section 6.1
    lr: float = 1e-3  # [paper] Adam step, actor and critics
    tau: float = 0.005  # [paper] Polyak rate
    warmup: int = 10000  # [paper] fixed-length tasks; paper uses 1000 for other tasks
    episode_length: int = 500  # [shared] a time limit, bootstrapped
    exploration_noise: float = 0.1  # [paper] std of Gaussian action noise in physical action units
    policy_noise: float = 0.2  # [paper] std of target smoothing noise in physical action units
    noise_clip: float = 0.5  # [paper] smoothing noise clipped to +/-noise_clip
    policy_delay: int = 2  # [paper] critic updates per actor and target update
    update_every: int = 1  # [paper] environment steps per critic update
    action_scale: float = 1.0  # [ours] controller action bound when the task supplies none
    total_steps: int = 1_000_000  # environment steps per seed
    n_checkpoints: int = 20
    eval_horizon: int = envs.EVAL_HORIZON


# -- actor and critics ------------------------------------------------------------------------------


def _init_layers(rngs: list[np.random.Generator], shapes: list[tuple[int, int]], out_gain: float,
                 device: str, dtype: torch.dtype = DTYPE) -> networks.Params:
    """[W_1, b_1, ...] with W_l (len(rngs), n_in, n_out): orthogonal, gain sqrt(2) except ``out_gain`` last.

    Layer by layer, network j draws only from ``rngs[j]`` (as ``networks.init_mlp``), so a seed's
    weights do not depend on the batch.
    """
    params: networks.Params = []
    for layer, (n_in, n_out) in enumerate(shapes):
        gain = out_gain if layer == len(shapes) - 1 else np.sqrt(2.0)
        W = np.stack([networks._orthogonal(g, n_in, n_out, gain) for g in rngs])
        params.append(torch.tensor(W, dtype=dtype, device=device, requires_grad=True))
        params.append(torch.zeros((len(rngs), n_out), dtype=dtype, device=device, requires_grad=True))
    return params


def init_actor(rngs: list[np.random.Generator], n: int, m: int, hidden: tuple[int, ...], out_gain: float,
               device: str, dtype: torch.dtype = DTYPE) -> networks.Params:
    """M actors: n -> hidden[0] -> ... -> m."""
    sizes = (n, *hidden, m)
    return _init_layers(rngs, list(zip(sizes[:-1], sizes[1:])), out_gain, device, dtype)


def init_critics(rngs: list[np.random.Generator], n: int, m: int, hidden: tuple[int, ...], out_gain: float,
                 device: str, dtype: torch.dtype = DTYPE) -> networks.Params:
    """Twin critics of each seed from its own generator: 2M networks, seed-major (2j + i is Q_i of seed j).

    Layer 1 takes (x, u); every later hidden layer takes the previous layer and u again (the paper's
    second layer is Linear(400 + action dim, 300)); the output layer takes the last hidden layer.
    """
    shapes = [(n + m, hidden[0])] + [(h + m, k) for h, k in zip(hidden[:-1], hidden[1:])] + [(hidden[-1], 1)]
    return _init_layers([g for g in rngs for _ in range(2)], shapes, out_gain, device, dtype)


def actor_raw(actor: networks.Params, x: torch.Tensor) -> torch.Tensor:
    """f_theta(x) before the output squashing: x (M, B, n) -> (M, B, m), ReLU between layers."""
    h = x
    for i in range(0, len(actor), 2):
        h = torch.baddbmm(actor[i + 1][:, None, :], h, actor[i])
        if i + 2 < len(actor):
            h = torch.relu(h)
    return h


def actor_forward(actor: networks.Params, x: torch.Tensor, bound: float | None) -> torch.Tensor:
    """Batched tanh actor; a missing bound means normalized actions in (-1, 1)."""
    f = actor_raw(actor, x)
    return (1.0 if bound is None else bound) * torch.tanh(f)


def critic_forward(critics: networks.Params, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Q_1, Q_2 of every seed: x (M, B, n), u (M, B, m) -> (M, 2, B).

    Each seed's input is repeated once per critic; u is concatenated again before every hidden layer
    after the first.
    """
    u2 = u.repeat_interleave(2, dim=0)  # (2M, B, m)
    h = torch.cat([x.repeat_interleave(2, dim=0), u2], dim=-1)
    n_layers = len(critics) // 2
    for layer in range(n_layers):
        if 0 < layer < n_layers - 1:
            h = torch.cat([h, u2], dim=-1)
        h = torch.baddbmm(critics[2 * layer + 1][:, None, :], h, critics[2 * layer])
        if layer < n_layers - 1:
            h = torch.relu(h)
    return h[..., 0].reshape(x.shape[0], 2, x.shape[1])


def first_critic_forward(critics: networks.Params, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Q1 alone for the actor objective; avoid evaluating the unused Q2 branch."""
    h = torch.cat([x,u],dim=-1)
    n_layers = len(critics)//2
    for layer in range(n_layers):
        if 0 < layer < n_layers-1:
            h = torch.cat([h,u],dim=-1)
        h = torch.baddbmm(critics[2*layer+1][::2,None,:],h,critics[2*layer][::2])
        if layer < n_layers-1:
            h = torch.relu(h)
    return h[...,0]


def _validate_nn(cfg: NNConfig) -> None:
    if not cfg.hidden_sizes or min(cfg.hidden_sizes) < 1:
        raise ValueError("need at least one hidden layer, every width positive")
    if min(cfg.batch_size, cfg.episode_length, cfg.policy_delay, cfg.update_every, cfg.total_steps, cfg.n_checkpoints, cfg.eval_horizon) < 1 or cfg.warmup < 0:
        raise ValueError("counts must be positive (warmup nonnegative)")
    if not 0.0 < cfg.tau <= 1.0 or cfg.lr <= 0.0 or cfg.action_scale <= 0.0:
        raise ValueError("need 0 < tau <= 1, lr > 0 and action_scale > 0")
    if min(cfg.exploration_noise, cfg.policy_noise, cfg.noise_clip) < 0.0:
        raise ValueError("noise scales must be nonnegative")


# -- training ---------------------------------------------------------------------------------------


def train_nn(problem: envs.Problem, seeds: np.ndarray, cfg: NNConfig) -> dict:
    """Train one actor and twin critics per seed; return checkpoints and per-seed metrics (M, n_ckpt, ...)."""
    _validate_nn(cfg)
    dtype = networks.resolve_dtype(cfg.device,cfg.precision)
    M, n, m = len(seeds), problem.n_state, problem.n_control
    gamma, B, L, dev = problem.gamma, cfg.batch_size, cfg.episode_length, cfg.device
    bound = getattr(problem, "action_bound", cfg.action_scale)
    scale = bound
    # Paper noise magnitudes are in action units, independent of the action bound.
    explore_std, smooth_std, smooth_clip = cfg.exploration_noise, cfg.policy_noise, cfg.noise_clip
    streams = [np.random.SeedSequence(int(s)).spawn(3) for s in seeds]
    init_rngs, collect_rngs, replay_rngs = ([np.random.default_rng(ss[k]) for ss in streams] for k in range(3))

    hidden = tuple(cfg.hidden_sizes)
    actor = init_actor(init_rngs, n, m, hidden, cfg.actor_out_gain, dev, dtype)
    critics = init_critics(init_rngs, n, m, hidden, cfg.critic_out_gain, dev, dtype)
    actor_target = [p.detach().clone() for p in actor]
    critics_target = [p.detach().clone() for p in critics]
    actor_opt, critic_opt = TorchAdam(actor, cfg.lr), TorchAdam(critics, cfg.lr)
    replay = Replay(M, n, m, cfg.total_steps, L)
    alive = np.ones(M, dtype=bool)
    x0 = envs.initial_states(problem, M)
    x = x0.copy()

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=dtype, device=dev)

    def policy(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return actor_forward(actor, tensor(obs)[:, None, :], bound)[:, 0, :].cpu().numpy()

    checkpoints = set(np.linspace(0, cfg.total_steps, cfg.n_checkpoints + 1).astype(int).tolist())
    rewards = RewardWindow(M)
    reward_block = np.empty((M, BLOCK))  # seed-major: each seed's sum is independent of the batch
    filled = 0
    critic_updates = actor_updates = 0
    out = {k: [] for k in ("training_stage_reward", "training_reward_count", "steps", "gaps", "gains", "unstable",
                           "final_abs_state", "diverged", "critic_value_x0", "policy_value_x0")}

    def drain() -> None:
        nonlocal filled
        if filled:
            rewards.add(reward_block[:, :filled].T, failed=~alive)
            filled = 0

    def fail(dead: np.ndarray) -> None:
        """Stop the seeds in ``dead``; zero their networks and moments so the batch stays finite."""
        alive[dead] = False
        d = torch.as_tensor(dead, device=dev)
        d2 = d.repeat_interleave(2)
        with torch.no_grad():
            for params, opt, mask in ((actor, actor_opt, d), (critics, critic_opt, d2)):
                for i, p in enumerate(params):
                    p[mask] = 0.0
                    opt.m[i][mask] = 0.0
                    opt.v[i][mask] = 0.0
            for p in actor_target:
                p[d] = 0.0
            for p in critics_target:
                p[d2] = 0.0

    def draw(size: int) -> tuple[np.ndarray, ...]:
        """The next ``size`` steps of every seed's random numbers, seeds on axis 1 (as ``TD3-LG``)."""
        explore = explore_std * np.stack([g.standard_normal((size, m)) for g in collect_rngs], axis=1)
        warm = np.stack([g.uniform(-scale, scale, (size, m)) for g in collect_rngs], axis=1)
        pick = np.stack([g.random((size, B)) for g in replay_rngs], axis=1)
        smooth = smooth_std * np.stack([g.standard_normal((size, B, m)) for g in replay_rngs], axis=1)
        return explore, warm, pick, np.clip(smooth, -smooth_clip, smooth_clip, out=smooth)

    @telemetry.checkpoint()
    def score(step: int) -> None:
        reward, count = rewards.flush()
        out["training_stage_reward"].append(reward)
        out["training_reward_count"].append(count)
        s = envs.score_policy(problem, policy, M, cfg.eval_horizon)
        gaps = np.where(alive, s["gaps"], 1.0)
        with torch.no_grad():
            xt = tensor(x0[:, None])
            q0 = critic_forward(critics, xt, actor_forward(actor, xt, bound))[:, :, 0].cpu().numpy()
        with np.errstate(divide="ignore"):
            value = np.where(gaps < 1.0, -problem.J_star / (1.0 - gaps), -np.inf)  # -J(mu): what Q_i(x0, mu(x0)) estimates
        out["steps"].append(step)
        out["gaps"].append(gaps)
        out["gains"].append(s["gains"])
        out["unstable"].append(s["unstable"] | ~alive)
        out["final_abs_state"].append(s["final_abs_state"])
        out["diverged"].append(~alive)
        out["critic_value_x0"].append(q0)
        out["policy_value_x0"].append(value)

    score(0)
    for t in range(1, cfg.total_steps + 1):
        telemetry.interactions(1,alive)
        j = (t - 1) % BLOCK
        if j == 0:
            drain()
            explore, warm, pick, smooth = draw(min(BLOCK, cfg.total_steps - t + 1))

        # 1. act and store the transition; the episode end is a time limit
        if t <= cfg.warmup:
            u = warm[j]
        else:
            u = policy(x) + explore[j]
            if bound is not None:
                np.clip(u, -bound, bound, out=u)
        with np.errstate(over="ignore", invalid="ignore"):
            cost = problem.stage_cost(x, u)
            x_next = problem.dynamics(x, u)
        bad = ~(np.abs(x_next) <= envs.BLOWUP).all(axis=1)  # NaN fails the comparison too
        if bad.any():
            telemetry.failure(t,bad,'nonfinite_or_blowup_transition')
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
            xb, ub, rb, xb_next = (tensor(a) for a in replay.sample(pick[j]))
            alive_t = torch.as_tensor(alive, device=dev)
            with torch.no_grad():
                a_next = actor_forward(actor_target, xb_next, bound) + tensor(smooth[j])
                if bound is not None:
                    a_next = a_next.clamp(-bound, bound)
                y = rb + gamma * critic_forward(critics_target, xb_next, a_next).min(dim=1).values  # (M, B)
            critic_loss = ((critic_forward(critics, xb, ub) - y[:, None, :]) ** 2).mean(dim=2).sum()
            g_critic = torch.autograd.grad(critic_loss, critics)
            ok = alive_t & networks.finite_by_seed([g.reshape(M, -1) for g in g_critic])
            critic_opt.step(list(g_critic), ok.repeat_interleave(2))
            critic_updates += 1
            if critic_updates % cfg.policy_delay == 0:
                actor_loss = -first_critic_forward(critics, xb, actor_forward(actor, xb, bound)).mean(dim=1).sum()
                g_actor = torch.autograd.grad(actor_loss, actor)
                actor_opt.step(list(g_actor), alive_t & networks.finite_by_seed(list(g_actor)))
                actor_updates += 1
                with torch.no_grad():
                    for p_t, p in zip(actor_target + critics_target, actor + critics):
                        p_t.mul_(1.0 - cfg.tau).add_(cfg.tau * p)
            with torch.no_grad():
                finite = networks.finite_by_seed(list(actor))
                finite &= networks.finite_by_seed([p.reshape(M, -1) for p in critics])
            finite = finite.cpu().numpy()
            if not finite.all():
                telemetry.failure(t,~finite & alive,'nonfinite_parameters')
                fail(~finite & alive)

        if t in checkpoints:
            drain()
            score(t)

    result = {k: np.stack(v, axis=1) if k != "steps" else np.asarray(v) for k, v in out.items()}
    result["reward_metric"] = {
        "name": "training_stage_reward", "definition": "mean observed reward per transition since previous checkpoint",
        "includes_exploration": True, "step_zero": "NaN: no training transitions yet",
        "nonfinite_window": "-inf; failed seeds are not dropped", "higher_is_better": True,
    }
    result["precision"] = str(dtype).removeprefix("torch.")
    result["config"] = asdict(cfg)
    result["action_bound"] = bound
    result["critic_updates"] = critic_updates
    result["actor_updates"] = actor_updates
    return result
