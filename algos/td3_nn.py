"""Twin Delayed DDPG (TD3; Fujimoto, van Hoof and Meger 2018) with neural actor and twin critics.

Neural TD3 variant, the TD3 counterpart of ``algos.ppo_nn`` and ``algos.td_mpc2_nn``. Everything except
the function approximators is ``algos.td3_lg``: the same replay buffer, warm-up, episodes, noise,
update schedule, random streams and defaults. Only the actor and the critics change:

The networks are the paper's (Fujimoto et al. 2018, Section 6.1 and Appendix C, "Our Actor/Critic
Architecture"): two hidden layers of 400 and 300 units with ReLU, for actor and critics alike.

* actor    x -> Linear(n, 400) -> ReLU -> Linear(400, 300) -> ReLU -> Linear(300, m) -> b tanh,
  mu_theta(x) in (-b, b) on a problem with action bound b. The paper's "final tanh unit" is in
  (-1, 1); its environments mostly have b = 1, and the authors' code scales it by ``max_action``.
  TD3's actor learns through dQ/du d mu/d theta, so the bound is built into the network rather than
  clipped: clipping would zero the gradient wherever the network's output passes the bound. Without a
  bound the output is not squashed, as in ``td-mpc2-nn``.
* critics  (x, u) -> Linear(n + m, 400) -> ReLU -> concat u -> Linear(400 + m, 300) -> ReLU -> Linear(300, 1),
  a linear output; the action enters the first layer and again the second, as the paper's table
  lists. Q_1 and Q_2 are separate networks, each with its own target network.

What the paper does not state is kept from this module's first version (and ``ppo-nn``): orthogonal
initialization with gain sqrt(2) on hidden layers, zero biases, output gain 0.01 for the actor (an
untrained policy acts close to zero) and 1 for the critics.

The three TD3 changes are those of ``algos.td3_lg``: clipped double Q (one target,
y = r + gamma min_i Q'_i(x', a')), delayed actor and target updates (once per ``policy_delay``
critic updates, Polyak rate ``tau``), and target smoothing a' = clip(mu'(x') + clip(N(0, s^2), -c, c), -b, b).
The actor ascends the mean of Q_1(x, mu_theta(x)) over the critic's minibatch. Gradients come from
PyTorch; the step is Adam (``utils.networks.Adam``), separate for actor and critics, with no gradient
clipping (TD3 uses none).

Scoring uses the deterministic actor mu_theta in a long rollout (``envs.score_policy``); the reported
"gain" is the effective linear gain fitted along that rollout, as for ``ppo-nn``.

Seeds: every random number of seed omega comes from three streams spawned from it (initialization,
collection, replay), drawn in blocks of ``td3_lg.BLOCK`` steps, so a seed's run does not depend on the
batch. A seed whose state diverges or whose parameters stop being finite stops learning and is
scored gap 1 from then on.

The matched configuration's warm-up makes ``td3-lg``'s linear TD unstable (``td3_lg.KNOWN_ISSUE``).
Whether the neural critics are affected the same way is untested; the defaults are kept matched.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from algos.td3_lg import BLOCK, Replay
from utils import envs, networks
from utils.rewards import RewardWindow

NAME = "td3-nn"
DTYPE = networks.DTYPE


@dataclass
class Config:
    device: str = "cpu"
    """[paper] = Fujimoto et al. (2018); [ppo-nn] = as ``algos.ppo_nn`` where the paper is silent;
    [shared] as in ``algos.td3_lg.Config`` (the matched protocol's value)."""

    hidden_sizes: tuple[int, ...] = (400, 300)  # [paper] two ReLU hidden layers, actor and critics
    actor_out_gain: float = 0.01  # [ppo-nn] small output layer: the untrained policy acts close to zero
    critic_out_gain: float = 1.0  # [ppo-nn] the value network's output gain
    batch_size: int = 64  # [shared] as td3-lg
    lr: float = 3e-4  # [shared] Adam step, actor and critics
    tau: float = 0.01  # [shared] Polyak rate
    warmup: int = 2500  # [shared] uniform random actions before learning
    episode_length: int = 500  # [shared] a time limit, bootstrapped
    exploration_noise: float = 0.1  # [paper] std of the Gaussian action noise, times b
    policy_noise: float = 0.2  # [paper] std of the target smoothing noise, times b
    noise_clip: float = 0.5  # [paper] smoothing noise clipped to +-(noise_clip * b)
    policy_delay: int = 2  # [paper] critic updates per actor and target update
    update_every: int = 1  # [paper] environment steps per critic update
    action_scale: float = 2.0  # [ours] b for the noise and warm-up on problems without an action bound
    total_steps: int = 1_000_000  # environment steps per seed
    n_checkpoints: int = 20
    eval_horizon: int = envs.EVAL_HORIZON


# -- actor and critics ------------------------------------------------------------------------------


def _init_layers(rngs: list[np.random.Generator], shapes: list[tuple[int, int]], out_gain: float,
                 device: str) -> networks.Params:
    """[W_1, b_1, ...] with W_l (len(rngs), n_in, n_out): orthogonal, gain sqrt(2) except ``out_gain`` last.

    Layer by layer, network j draws only from ``rngs[j]`` (as ``networks.init_mlp``), so a seed's
    weights do not depend on the batch.
    """
    params: networks.Params = []
    for layer, (n_in, n_out) in enumerate(shapes):
        gain = out_gain if layer == len(shapes) - 1 else np.sqrt(2.0)
        W = np.stack([networks._orthogonal(g, n_in, n_out, gain) for g in rngs])
        params.append(torch.tensor(W, dtype=DTYPE, device=device, requires_grad=True))
        params.append(torch.zeros((len(rngs), n_out), dtype=DTYPE, device=device, requires_grad=True))
    return params


def init_actor(rngs: list[np.random.Generator], n: int, m: int, hidden: tuple[int, ...], out_gain: float,
               device: str) -> networks.Params:
    """M actors: n -> hidden[0] -> ... -> m."""
    sizes = (n, *hidden, m)
    return _init_layers(rngs, list(zip(sizes[:-1], sizes[1:])), out_gain, device)


def init_critics(rngs: list[np.random.Generator], n: int, m: int, hidden: tuple[int, ...], out_gain: float,
                 device: str) -> networks.Params:
    """Twin critics of each seed from its own generator: 2M networks, seed-major (2j + i is Q_i of seed j).

    Layer 1 takes (x, u); every later hidden layer takes the previous layer and u again (the paper's
    second layer is Linear(400 + action dim, 300)); the output layer takes the last hidden layer.
    """
    shapes = [(n + m, hidden[0])] + [(h + m, k) for h, k in zip(hidden[:-1], hidden[1:])] + [(hidden[-1], 1)]
    return _init_layers([g for g in rngs for _ in range(2)], shapes, out_gain, device)


def actor_raw(actor: networks.Params, x: torch.Tensor) -> torch.Tensor:
    """f_theta(x) before the output squashing: x (M, B, n) -> (M, B, m), ReLU between layers."""
    h = x
    for i in range(0, len(actor), 2):
        h = torch.baddbmm(actor[i + 1][:, None, :], h, actor[i])
        if i + 2 < len(actor):
            h = torch.relu(h)
    return h


def actor_forward(actor: networks.Params, x: torch.Tensor, bound: float | None) -> torch.Tensor:
    """mu_theta(x) of the M actors: x (M, B, n) -> (M, B, m), inside (-b, b) when there is a bound."""
    f = actor_raw(actor, x)
    return f if bound is None else bound * torch.tanh(f)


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


def _validate(cfg: Config) -> None:
    if not cfg.hidden_sizes or min(cfg.hidden_sizes) < 1:
        raise ValueError("need at least one hidden layer, every width positive")
    if min(cfg.batch_size, cfg.episode_length, cfg.policy_delay, cfg.update_every, cfg.total_steps, cfg.n_checkpoints, cfg.eval_horizon) < 1 or cfg.warmup < 0:
        raise ValueError("counts must be positive (warmup nonnegative)")
    if not 0.0 < cfg.tau <= 1.0 or cfg.lr <= 0.0 or cfg.action_scale <= 0.0:
        raise ValueError("need 0 < tau <= 1, lr > 0 and action_scale > 0")
    if min(cfg.exploration_noise, cfg.policy_noise, cfg.noise_clip) < 0.0:
        raise ValueError("noise scales must be nonnegative")


# -- training ---------------------------------------------------------------------------------------


def train(problem: envs.Problem, seeds: np.ndarray, cfg: Config) -> dict:
    """Train one actor and twin critics per seed; return checkpoints and per-seed metrics (M, n_ckpt, ...)."""
    _validate(cfg)
    M, n, m = len(seeds), problem.n_state, problem.n_control
    gamma, B, L, dev = problem.gamma, cfg.batch_size, cfg.episode_length, cfg.device
    bound = getattr(problem, "action_bound", None)
    scale = cfg.action_scale if bound is None else bound
    explore_std, smooth_std, smooth_clip = (s * scale for s in (cfg.exploration_noise, cfg.policy_noise, cfg.noise_clip))
    streams = [np.random.SeedSequence(int(s)).spawn(3) for s in seeds]
    init_rngs, collect_rngs, replay_rngs = ([np.random.default_rng(ss[k]) for ss in streams] for k in range(3))

    hidden = tuple(cfg.hidden_sizes)
    actor = init_actor(init_rngs, n, m, hidden, cfg.actor_out_gain, dev)
    critics = init_critics(init_rngs, n, m, hidden, cfg.critic_out_gain, dev)
    actor_target = [p.detach().clone() for p in actor]
    critics_target = [p.detach().clone() for p in critics]
    actor_opt, critic_opt = networks.Adam(actor, cfg.lr), networks.Adam(critics, cfg.lr)
    replay = Replay(M, n, m, cfg.total_steps, L)
    alive = np.ones(M, dtype=bool)
    x0 = np.tile(problem.x0, (M, 1))
    x = x0.copy()

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=DTYPE, device=dev)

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
        """The next ``size`` steps of every seed's random numbers, seeds on axis 1 (as ``td3_lg``)."""
        explore = explore_std * np.stack([g.standard_normal((size, m)) for g in collect_rngs], axis=1)
        warm = np.stack([g.uniform(-scale, scale, (size, m)) for g in collect_rngs], axis=1)
        pick = np.stack([g.random((size, B)) for g in replay_rngs], axis=1)
        smooth = smooth_std * np.stack([g.standard_normal((size, B, m)) for g in replay_rngs], axis=1)
        return explore, warm, pick, np.clip(smooth, -smooth_clip, smooth_clip, out=smooth)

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
                actor_loss = -critic_forward(critics, xb, actor_forward(actor, xb, bound))[:, 0].mean(dim=1).sum()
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
    result["config"] = asdict(cfg)
    result["action_bound"] = bound
    result["critic_updates"] = critic_updates
    result["actor_updates"] = actor_updates
    return result
