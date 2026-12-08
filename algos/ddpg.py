"""Deep Deterministic Policy Gradient (DDPG; Lillicrap et al. 2015, arXiv:1509.02971), neural variant.

The algorithm is the paper's Algorithm 1; the networks and settings are its Section 3 and
Section 7 ("Experiment Details"), low-dimensional case. Everything the paper states is tagged
[paper]; what it leaves open is tagged [ours] or [shared] (the value the other benchmark variants
use) and listed at the end of this docstring.

Networks (one actor and ONE critic per seed, each with a target copy):

* actor   x -> BN -> Linear(n, 400) -> BN -> ReLU -> Linear(400, 300) -> BN -> ReLU -> Linear(300, m) -> b tanh
* critic  x -> BN -> Linear(n, 400) -> BN -> ReLU -> concat u -> Linear(400 + m, 300) -> ReLU -> Linear(300, 1)

  "The low-dimensional networks had 2 hidden layers with 400 and 300 units", ReLU on every hidden
  layer, "the final output layer of the actor was a tanh layer, to bound the actions" (scaled here by
  the action bound b), and "actions were not included until the 2nd hidden layer of Q".
  Batch normalization (Ioffe and Szegedy 2015) is used "on the state input and all layers of the mu
  network and all layers of the Q network prior to the action input". It normalizes "across the
  samples in a minibatch" during training and keeps "a running average of the mean and variance to
  use for normalization during testing (in our case, during exploration or evaluation)".
* initialization: final-layer weights and biases ~ U[-3e-3, 3e-3]; every other layer ~ U[-1/sqrt(f),
  1/sqrt(f)], f the layer's fan-in (for the critic's second layer f = 400 + m). BN scale 1, shift 0.

Algorithm 1, per environment step t:

1. act a_t = mu(x_t) + N_t, N an Ornstein-Uhlenbeck process (theta 0.15, sigma 0.2) that is
   re-initialized at the start of every episode; store (x_t, a_t, r_t, x_{t+1}) in the replay buffer
   R (capacity 10^6, the oldest transition discarded when full);
2. sample a minibatch of N = 64 transitions uniformly from R;
3. critic: minimize (1/N) sum_i (y_i - Q(x_i, a_i))^2 with y_i = r_i + gamma Q'(x_{i+1}, mu'(x_{i+1}))
   plus L2 weight decay 1e-2 on Q; Adam, learning rate 1e-3;
4. actor: ascend (1/N) sum_i Q(x_i, mu(x_i)), the sampled deterministic policy gradient
   grad_a Q * grad_theta mu, through the updated critic; Adam, learning rate 1e-4;
5. targets: theta' <- tau theta + (1 - tau) theta', tau = 0.001, for actor and critic, every step.

There is a single critic, no target-policy smoothing and no delayed update: those are TD3's changes
(``algos.td3``), not DDPG's.

Choices the paper does not fix:

* learning starts once R holds a full minibatch (Algorithm 1 samples from step one; that needs N
  transitions); there is no random warm-up by default (``warmup`` = 0 [paper], configurable);
* 500-step episodes ended by a time limit, so every target bootstraps [shared]; the discount is the
  problem's (the paper's tasks use 0.99) [shared];
* noise is in physical action units, as in ``td3-nn``, and the exploratory action is clipped to the
  bound; the OU process is the unit-time-step discretization N <- N - theta N + sigma eps, advanced
  before it is used, so the first action of an episode already carries noise [ours];
* weight decay acts on the critic's weight matrices, not on biases or BN parameters, as the gradient
  term ``weight_decay * W`` (coupled to Adam, like the era's L2 loss) [ours];
* BN uses PyTorch's defaults: epsilon 1e-5, running averages with momentum 0.1, the running variance
  unbiased. Running statistics update on the online networks' training passes (critic loss and
  actor loss). Target networks are evaluated in training mode on the minibatch of next states, as the
  online networks are on the current states, so they need no running statistics of their own [ours];
* no gradient clipping (the paper mentions none); separate Adam states for actor and critic, Adam
  defaults otherwise (``utils.optim.TorchAdam``) [ours].

Seeds: every random number of seed omega comes from three streams spawned from it (initialization,
collection, replay) drawn in blocks of ``td3.BLOCK`` steps, and batch normalization averages only
within a seed's own minibatch, so a seed's run does not depend on the batch. A seed whose state
diverges or whose parameters stop being finite stops learning and is scored gap 1 from then on.
Scoring uses the deterministic actor with running BN statistics in a long rollout
(``envs.score_policy``); the reported "gain" is the effective linear gain fitted along that rollout.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from algos.td3 import BLOCK
from utils import envs, networks, telemetry
from utils.optim import TorchAdam
from utils.seeds import RewardWindow

DTYPE = networks.DTYPE


@dataclass
class NNConfig:
    """[paper] = Lillicrap et al. (2015), Section 7 and Algorithm 1; [shared] = the other benchmark
    variants' value; [ours] = a choice where the paper is silent (see the module docstring)."""

    implementation_version: str = "paper-v1"
    device: str = "cpu"
    precision: str = "float64"  # as td3-nn; float32/auto are explicit choices

    hidden_sizes: tuple[int, ...] = (400, 300)  # [paper] ReLU hidden layers, actor and critic
    batch_norm: bool = True  # [paper] state input, actor layers, critic layers before the action
    bn_eps: float = 1e-5  # [ours] PyTorch default
    bn_momentum: float = 0.1  # [ours] PyTorch default: running <- (1 - momentum) running + momentum batch
    final_init: float = 3e-3  # [paper] final-layer weights and biases ~ U[-final_init, final_init]
    actor_lr: float = 1e-4  # [paper]
    critic_lr: float = 1e-3  # [paper]
    weight_decay: float = 1e-2  # [paper] L2 weight decay on Q
    tau: float = 0.001  # [paper] soft target update, every step
    batch_size: int = 64  # [paper] low-dimensional problems
    replay_capacity: int = 1_000_000  # [paper] oldest transitions discarded when full
    ou_theta: float = 0.15  # [paper] Ornstein-Uhlenbeck mean reversion
    ou_sigma: float = 0.2  # [paper] Ornstein-Uhlenbeck scale, physical action units
    warmup: int = 0  # [paper] Algorithm 1 has no random warm-up; uniform actions for this many steps
    update_every: int = 1  # [paper] one critic, actor and target update per environment step
    episode_length: int = 500  # [shared] a time limit, bootstrapped
    action_scale: float = 1.0  # [ours] controller action bound when the task supplies none
    total_steps: int = 1_000_000  # environment steps per seed
    n_checkpoints: int = 20
    eval_horizon: int = envs.EVAL_HORIZON


# -- networks ---------------------------------------------------------------------------------------
#
# A network is a dict of per-seed tensors with a leading seed axis M: "W{l}" (M, n_in, n_out) and
# "b{l}" (M, n_out) per linear layer l, and "g{k}", "s{k}" (M, d) for the scale and shift of the k-th
# BN layer. Running BN statistics live in a separate dict of "mean{k}" and "var{k}" (M, d).


def _uniform(rngs: list[np.random.Generator], shape: tuple[int, ...], limit: float) -> np.ndarray:
    return np.stack([g.uniform(-limit, limit, shape) for g in rngs])


def _linear(rngs, n_in: int, n_out: int, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Weights then biases, each seed from its own generator: U[-limit, limit]."""
    return _uniform(rngs, (n_in, n_out), limit), _uniform(rngs, (n_out,), limit)


def _actor_shapes(n: int, m: int, hidden: tuple[int, ...]) -> list[tuple[int, int]]:
    sizes = (n, *hidden, m)
    return list(zip(sizes[:-1], sizes[1:]))


def _critic_shapes(n: int, m: int, hidden: tuple[int, ...]) -> list[tuple[int, int]]:
    """The action joins the input of the second linear layer (the paper's 2nd hidden layer of Q)."""
    sizes = (n, *hidden, 1)
    return [(a + (m if layer == 1 else 0), b) for layer, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))]


def actor_bn_sizes(n: int, hidden: tuple[int, ...]) -> list[int]:
    """BN on the state input and after every hidden layer of the actor."""
    return [n, *hidden]


def critic_bn_sizes(n: int, hidden: tuple[int, ...]) -> list[int]:
    """BN on the state input and on the first hidden layer: every critic layer before the action."""
    return [n, hidden[0]]


def _build(rngs, shapes: list[tuple[int, int]], bn_sizes: list[int], final_init: float,
           device: str, dtype: torch.dtype) -> tuple[dict, dict]:
    params, stats = {}, {}
    for layer, (n_in, n_out) in enumerate(shapes):
        limit = final_init if layer == len(shapes) - 1 else 1.0 / np.sqrt(n_in)
        params[f"W{layer}"], params[f"b{layer}"] = _linear(rngs, n_in, n_out, limit)
    M = len(rngs)
    for k, d in enumerate(bn_sizes):
        params[f"g{k}"], params[f"s{k}"] = np.ones((M, d)), np.zeros((M, d))
        stats[f"mean{k}"], stats[f"var{k}"] = np.zeros((M, d)), np.ones((M, d))
    as_tensor = lambda a, grad: torch.tensor(a, dtype=dtype, device=device, requires_grad=grad)
    return ({k: as_tensor(v, True) for k, v in params.items()},
            {k: as_tensor(v, False) for k, v in stats.items()})


def init_actor(rngs, n: int, m: int, hidden: tuple[int, ...], final_init: float, batch_norm: bool,
               device: str = "cpu", dtype: torch.dtype = DTYPE) -> tuple[dict, dict]:
    """M actors, seed j from ``rngs[j]`` only: (params, running BN statistics)."""
    bn = actor_bn_sizes(n, hidden) if batch_norm else []
    return _build(rngs, _actor_shapes(n, m, hidden), bn, final_init, device, dtype)


def init_critic(rngs, n: int, m: int, hidden: tuple[int, ...], final_init: float, batch_norm: bool,
                device: str = "cpu", dtype: torch.dtype = DTYPE) -> tuple[dict, dict]:
    """M critics, seed j from ``rngs[j]`` only: (params, running BN statistics)."""
    bn = critic_bn_sizes(n, hidden) if batch_norm else []
    return _build(rngs, _critic_shapes(n, m, hidden), bn, final_init, device, dtype)


def batch_norm(h: torch.Tensor, params: dict, stats: dict | None, k: int, training: bool,
               eps: float, momentum: float, update: bool) -> torch.Tensor:
    """BN of h (M, B, d) per seed and feature. Training: minibatch statistics over B (biased variance),
    and if ``update`` the running averages move towards them (unbiased variance). Otherwise: running."""
    if training:
        mean = h.mean(dim=1)
        var = h.var(dim=1, unbiased=False)
        if update:
            with torch.no_grad():
                B = h.shape[1]
                unbiased = var * (B / (B - 1)) if B > 1 else var
                stats[f"mean{k}"].mul_(1.0 - momentum).add_(momentum * mean.detach())
                stats[f"var{k}"].mul_(1.0 - momentum).add_(momentum * unbiased.detach())
    else:
        mean, var = stats[f"mean{k}"], stats[f"var{k}"]
    normalized = (h - mean[:, None, :]) / torch.sqrt(var[:, None, :] + eps)
    return params[f"g{k}"][:, None, :] * normalized + params[f"s{k}"][:, None, :]


def _n_linear(params: dict) -> int:
    return sum(1 for k in params if k.startswith("W"))


def actor_forward(params: dict, stats: dict, x: torch.Tensor, bound: float | None, *, training: bool,
                  eps: float = 1e-5, momentum: float = 0.1, update: bool = False) -> torch.Tensor:
    """mu(x) = b tanh(f(x)): x (M, B, n) -> (M, B, m); a missing bound means actions in (-1, 1)."""
    use_bn = "g0" in params
    bn = lambda h, k: batch_norm(h, params, stats, k, training, eps, momentum, update) if use_bn else h
    h = bn(x, 0)
    L = _n_linear(params)
    for layer in range(L):
        h = torch.baddbmm(params[f"b{layer}"][:, None, :], h, params[f"W{layer}"])
        if layer < L - 1:
            h = torch.relu(bn(h, layer + 1))
    return (1.0 if bound is None else bound) * torch.tanh(h)


def critic_forward(params: dict, stats: dict, x: torch.Tensor, u: torch.Tensor, *, training: bool,
                   eps: float = 1e-5, momentum: float = 0.1, update: bool = False) -> torch.Tensor:
    """Q(x, u): x (M, B, n), u (M, B, m) -> (M, B). The action enters the second linear layer."""
    use_bn = "g0" in params
    bn = lambda h, k: batch_norm(h, params, stats, k, training, eps, momentum, update) if use_bn else h
    h = bn(x, 0)
    L = _n_linear(params)
    for layer in range(L):
        if layer == 1:
            h = torch.cat([h, u], dim=-1)
        h = torch.baddbmm(params[f"b{layer}"][:, None, :], h, params[f"W{layer}"])
        if layer < L - 1:
            h = bn(h, 1) if layer == 0 else h
            h = torch.relu(h)
    return h[..., 0]


def ou_step(noise: np.ndarray, eps: np.ndarray, theta: float, sigma: float) -> np.ndarray:
    """One unit-time-step Ornstein-Uhlenbeck update around zero: N <- N - theta N + sigma eps."""
    return noise - theta * noise + sigma * eps


class RingReplay:
    """A FIFO replay buffer per seed: (x, u, r, x') in flat arrays; the oldest overwritten when full."""

    def __init__(self, n_seeds: int, n_state: int, n_control: int, capacity: int):
        self.x = np.zeros((n_seeds, capacity, n_state))
        self.u = np.zeros((n_seeds, capacity, n_control))
        self.r = np.zeros((n_seeds, capacity))
        self.x_next = np.zeros((n_seeds, capacity, n_state))
        self.capacity, self.size, self.head = capacity, 0, 0
        self._seed = np.arange(n_seeds)[:, None]

    def add(self, x: np.ndarray, u: np.ndarray, r: np.ndarray, x_next: np.ndarray) -> None:
        i = self.head
        self.x[:, i], self.u[:, i], self.r[:, i], self.x_next[:, i] = x, u, r, x_next
        self.head = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, uniforms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(x, u, r, x') at the transitions picked by ``uniforms`` (M, B) in [0, 1), uniformly over all stored."""
        i = np.minimum((uniforms * self.size).astype(np.int64), self.size - 1)
        s = self._seed
        return self.x[s, i], self.u[s, i], self.r[s, i], self.x_next[s, i]


def _validate_nn(cfg: NNConfig) -> None:
    if not cfg.hidden_sizes or min(cfg.hidden_sizes) < 1:
        raise ValueError("need at least one hidden layer, every width positive")
    if min(cfg.batch_size, cfg.episode_length, cfg.update_every, cfg.replay_capacity, cfg.total_steps,
           cfg.n_checkpoints, cfg.eval_horizon) < 1 or cfg.warmup < 0:
        raise ValueError("counts must be positive (warmup nonnegative)")
    if cfg.batch_norm and cfg.batch_size < 2:
        raise ValueError("batch normalization needs a minibatch of at least 2")
    if not 0.0 < cfg.tau <= 1.0 or min(cfg.actor_lr, cfg.critic_lr, cfg.action_scale, cfg.bn_eps) <= 0.0:
        raise ValueError("need 0 < tau <= 1 and positive learning rates, action_scale and bn_eps")
    if not 0.0 <= cfg.bn_momentum <= 1.0 or not 0.0 <= cfg.ou_theta <= 1.0:
        raise ValueError("bn_momentum and ou_theta must lie in [0, 1]")
    if min(cfg.ou_sigma, cfg.weight_decay, cfg.final_init) < 0.0:
        raise ValueError("ou_sigma, weight_decay and final_init must be nonnegative")


# -- training ---------------------------------------------------------------------------------------


def train_nn(problem: envs.Problem, seeds: np.ndarray, cfg: NNConfig) -> dict:
    """Train one actor and one critic per seed; return checkpoints and per-seed metrics (M, n_ckpt, ...)."""
    _validate_nn(cfg)
    dtype = networks.resolve_dtype(cfg.device, cfg.precision)
    M, n, m = len(seeds), problem.n_state, problem.n_control
    gamma, B, L, dev = problem.gamma, cfg.batch_size, cfg.episode_length, cfg.device
    bound = getattr(problem, "action_bound", cfg.action_scale)
    bn_kw = dict(eps=cfg.bn_eps, momentum=cfg.bn_momentum)
    streams = [np.random.SeedSequence(int(s)).spawn(3) for s in seeds]
    init_rngs, collect_rngs, replay_rngs = ([np.random.default_rng(ss[k]) for ss in streams] for k in range(3))

    hidden = tuple(cfg.hidden_sizes)
    actor, actor_stats = init_actor(init_rngs, n, m, hidden, cfg.final_init, cfg.batch_norm, dev, dtype)
    critic, critic_stats = init_critic(init_rngs, n, m, hidden, cfg.final_init, cfg.batch_norm, dev, dtype)
    actor_target = {k: p.detach().clone() for k, p in actor.items()}
    critic_target = {k: p.detach().clone() for k, p in critic.items()}
    actor_keys, critic_keys = list(actor), list(critic)
    decayed = [k.startswith("W") for k in critic_keys]
    actor_opt = TorchAdam([actor[k] for k in actor_keys], cfg.actor_lr)
    critic_opt = TorchAdam([critic[k] for k in critic_keys], cfg.critic_lr)
    replay = RingReplay(M, n, m, min(cfg.replay_capacity, cfg.total_steps))
    alive = np.ones(M, dtype=bool)
    x0 = np.tile(problem.x0, (M, 1))
    x = x0.copy()
    ou = np.zeros((M, m))

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=dtype, device=dev)

    def policy(obs: np.ndarray) -> np.ndarray:
        """The deterministic actor with running BN statistics: acting and evaluation."""
        with torch.no_grad():
            u = actor_forward(actor, actor_stats, tensor(obs)[:, None, :], bound, training=False, **bn_kw)
            return u[:, 0, :].cpu().numpy()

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
        """Stop the seeds in ``dead``; reset their networks and moments so the batch stays finite."""
        alive[dead] = False
        d = torch.as_tensor(dead, device=dev)
        ou[dead] = 0.0
        with torch.no_grad():
            for params, keys, opt in ((actor, actor_keys, actor_opt), (critic, critic_keys, critic_opt)):
                for i, k in enumerate(keys):
                    params[k][d] = 1.0 if k.startswith("g") else 0.0
                    opt.m[i][d] = 0.0
                    opt.v[i][d] = 0.0
            for target in (actor_target, critic_target):
                for k, p in target.items():
                    p[d] = 1.0 if k.startswith("g") else 0.0
            for stats in (actor_stats, critic_stats):
                for k, s in stats.items():
                    s[d] = 1.0 if k.startswith("var") else 0.0

    def draw(size: int) -> tuple[np.ndarray, ...]:
        """The next ``size`` steps of every seed's random numbers, seeds on axis 1."""
        eps = np.stack([g.standard_normal((size, m)) for g in collect_rngs], axis=1)
        warm = np.stack([g.uniform(-bound, bound, (size, m)) for g in collect_rngs], axis=1)
        pick = np.stack([g.random((size, B)) for g in replay_rngs], axis=1)
        return eps, warm, pick

    @telemetry.checkpoint()
    def score(step: int) -> None:
        reward, count = rewards.flush()
        out["training_stage_reward"].append(reward)
        out["training_reward_count"].append(count)
        s = envs.score_policy(problem, policy, M, cfg.eval_horizon)
        gaps = np.where(alive, s["gaps"], 1.0)
        with torch.no_grad():
            xt = tensor(x0[:, None])
            ut = actor_forward(actor, actor_stats, xt, bound, training=False, **bn_kw)
            q0 = critic_forward(critic, critic_stats, xt, ut, training=False, **bn_kw)[:, :1].cpu().numpy()
        with np.errstate(divide="ignore"):
            value = np.where(gaps < 1.0, -problem.J_star / (1.0 - gaps), -np.inf)  # -J(mu): what Q(x0, mu(x0)) estimates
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
        telemetry.interactions(1, alive)
        j = (t - 1) % BLOCK
        if j == 0:
            drain()
            eps, warm, pick = draw(min(BLOCK, cfg.total_steps - t + 1))

        # 1. act with OU exploration (the process restarts with each episode) and store the transition
        if (t - 1) % L == 0:
            ou[:] = 0.0
        ou[:] = ou_step(ou, eps[j], cfg.ou_theta, cfg.ou_sigma)
        if t <= cfg.warmup:
            u = warm[j].copy()
        else:
            u = policy(x) + ou
            if bound is not None:
                np.clip(u, -bound, bound, out=u)
        with np.errstate(over="ignore", invalid="ignore"):
            cost = problem.stage_cost(x, u)
            x_next = problem.dynamics(x, u)
        bad = ~(np.abs(x_next) <= envs.BLOWUP).all(axis=1)  # NaN fails the comparison too
        if bad.any():
            telemetry.failure(t, bad & alive, "nonfinite_or_blowup_transition")
            fail(bad)
        if not alive.all():
            dead = ~alive
            u, cost, x_next = u.copy(), cost.copy(), x_next.copy()
            u[dead], cost[dead], x_next[dead] = 0.0, 0.0, 0.0
        replay.add(x, u, -cost, x_next)
        reward_block[:, filled] = -cost
        filled += 1
        x = x0.copy() if t % L == 0 else x_next

        # 2. once a minibatch is stored: critic, then actor through the updated critic, then targets
        if t > cfg.warmup and replay.size >= B and t % cfg.update_every == 0:
            xb, ub, rb, xb_next = (tensor(a) for a in replay.sample(pick[j]))
            alive_t = torch.as_tensor(alive, device=dev)
            with torch.no_grad():
                a_next = actor_forward(actor_target, None, xb_next, bound, training=True, **bn_kw)
                y = rb + gamma * critic_forward(critic_target, None, xb_next, a_next, training=True, **bn_kw)
            q = critic_forward(critic, critic_stats, xb, ub, training=True, update=True, **bn_kw)
            critic_loss = ((q - y) ** 2).mean(dim=1).sum()
            g_critic = list(torch.autograd.grad(critic_loss, [critic[k] for k in critic_keys]))
            if cfg.weight_decay:
                g_critic = [g + cfg.weight_decay * critic[k].detach() if wd else g
                            for g, k, wd in zip(g_critic, critic_keys, decayed)]
            critic_opt.step(g_critic, alive_t & networks.finite_by_seed(g_critic))
            critic_updates += 1

            a = actor_forward(actor, actor_stats, xb, bound, training=True, update=True, **bn_kw)
            actor_loss = -critic_forward(critic, critic_stats, xb, a, training=True, **bn_kw).mean(dim=1).sum()
            g_actor = list(torch.autograd.grad(actor_loss, [actor[k] for k in actor_keys]))
            actor_opt.step(g_actor, alive_t & networks.finite_by_seed(g_actor))
            actor_updates += 1

            with torch.no_grad():
                for target, online in ((actor_target, actor), (critic_target, critic)):
                    for k, p in online.items():
                        target[k].mul_(1.0 - cfg.tau).add_(cfg.tau * p)
                finite = networks.finite_by_seed([p.reshape(M, -1) for p in actor.values()])
                finite &= networks.finite_by_seed([p.reshape(M, -1) for p in critic.values()])
                if actor_stats:  # empty without batch normalization
                    finite &= networks.finite_by_seed([s.reshape(M, -1) for s in actor_stats.values()])
            finite = finite.cpu().numpy()
            if not (finite | ~alive).all():
                telemetry.failure(t, ~finite & alive, "nonfinite_parameters")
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


# ==================================================================================================
# Linear/quadratic DDPG (``ddpg-lg``) for LQR
# ==================================================================================================
#
# The structured counterpart of ``train_nn``, as ``td3-lg`` and ``sac-lg`` are for their families: an
# explicit function-class adaptation for LQR, not the paper's networks. The algorithm is unchanged:
# Algorithm 1 with one critic, a target actor and a target critic, Ornstein-Uhlenbeck exploration and
# one critic step, one actor step through the updated critic and one soft target update per
# environment step, from the first stored minibatch on. Every setting the paper states that has a
# meaning for these models keeps the paper's value [paper]:
#
# * actor   mu_K(x) = b tanh(-K x / b) on a problem with action bound b, the paper's final tanh "to
#   bound the actions" (slope 1 at the origin, so K is the gain there, and the actor keeps its
#   gradient where clipping would zero it); mu_K(x) = -K x without a bound. The optimal LQR controller
#   is u = -K* x, so on unbounded LQR the optimum is representable.
# * critic  Q(x, u) = z'Wz + c, z = (x, u): the quadratic features of ``td3-lg`` and ``sac-lg``, one
#   critic. On unbounded LQR the exact action value of a linear policy has this form.
# * initialization: both models are a single "final layer", so K and the critic coefficients start
#   ~ U[-3e-3, 3e-3], the paper's final-layer initialization;
# * no batch normalization: the paper places it on hidden layers and the state input of networks; a
#   linear actor and a quadratic critic have no hidden layers, and normalizing the state would make the
#   actor's gain depend on running statistics rather than be K;
# * L2 weight decay 1e-2 on the critic's quadratic coefficients (its weights), not on the constant
#   (its bias), as for ``ddpg-nn``.
#
# Problems: unbounded and bounded LQR only (``sac-lg``'s convention); NLQR is for ``ddpg-nn``.
# Scoring: on unbounded LQR the gain's exact discounted cost (``envs.score_gains``); on bounded LQR a
# long deterministic rollout of the squashed actor (``envs.score_policy``), as ``sac-lg``.


@dataclass
class LGConfig:
    """[paper] = Lillicrap et al. (2015) where the setting applies to a linear actor and quadratic
    critic; [shared] = the other benchmark variants' value; [ours] = a choice where the paper is silent."""

    implementation_version: str = "structured-ddpg-v1"
    actor_lr: float = 1e-4  # [paper]
    critic_lr: float = 1e-3  # [paper]
    weight_decay: float = 1e-2  # [paper] L2 on Q's quadratic coefficients
    tau: float = 0.001  # [paper] soft target update, every step
    batch_size: int = 64  # [paper]
    replay_capacity: int = 1_000_000  # [paper] oldest transitions discarded when full
    ou_theta: float = 0.15  # [paper]
    ou_sigma: float = 0.2  # [paper] physical action units, as ddpg-nn
    init_limit: float = 3e-3  # [paper] final-layer init: K and critic coefficients ~ U[-limit, limit]
    warmup: int = 0  # [paper] no random warm-up; uniform actions on [-b, b] for this many steps
    update_every: int = 1  # [paper]
    episode_length: int = 500  # [shared] td3-lg / ddpg-nn; a time limit, bootstrapped
    action_scale: float = 2.0  # [ours] warm-up range on unbounded LQR (td3-lg's value)
    total_steps: int = 1_000_000
    n_checkpoints: int = 20
    eval_horizon: int = envs.EVAL_HORIZON


def lg_actions(K: torch.Tensor, x: torch.Tensor, bound: float | None) -> torch.Tensor:
    """mu_K(x) = b tanh(-K x / b), or -K x without a bound: K (M, m, n), x (M, B, n) -> (M, B, m)."""
    raw = -torch.bmm(x, K.transpose(1, 2))
    return raw if bound is None else bound * torch.tanh(raw / bound)


def lg_q(w: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Q(x, u) of one quadratic critic per seed: w (M, p), x (M, B, n), u (M, B, m) -> (M, B)."""
    from algos.sac import q_values  # the shared quadratic features (td3-lg's)
    return q_values(w[:, None, :], x, u)[:, 0]


def _validate_lg(cfg: LGConfig) -> None:
    if min(cfg.batch_size, cfg.episode_length, cfg.update_every, cfg.replay_capacity, cfg.total_steps,
           cfg.n_checkpoints, cfg.eval_horizon) < 1 or cfg.warmup < 0:
        raise ValueError("counts must be positive (warmup nonnegative)")
    if not 0.0 < cfg.tau <= 1.0 or min(cfg.actor_lr, cfg.critic_lr, cfg.action_scale) <= 0.0:
        raise ValueError("need 0 < tau <= 1 and positive learning rates and action_scale")
    if not 0.0 <= cfg.ou_theta <= 1.0 or min(cfg.ou_sigma, cfg.weight_decay, cfg.init_limit) < 0.0:
        raise ValueError("need ou_theta in [0, 1] and nonnegative ou_sigma, weight_decay and init_limit")


def train_lg(problem: envs.Problem, seeds: np.ndarray, cfg: LGConfig) -> dict:
    """Train one linear actor and one quadratic critic per seed; checkpoints and per-seed metrics."""
    from algos.td3 import critic_gain, n_features

    if not isinstance(problem, (envs.LQRProblem, envs.BoundedScalarLQR)):
        raise ValueError("DDPG-LG supports LQR only; use ddpg-nn for NLQR")
    _validate_lg(cfg)
    M, n, m = len(seeds), problem.n_state, problem.n_control
    gamma, B, L = problem.gamma, cfg.batch_size, cfg.episode_length
    bound = getattr(problem, "action_bound", None)
    scale = cfg.action_scale if bound is None else bound
    p = n_features(n, m)
    streams = [np.random.SeedSequence(int(s)).spawn(3) for s in seeds]
    init_rngs, collect_rngs, replay_rngs = ([np.random.default_rng(ss[k]) for ss in streams] for k in range(3))
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float64)

    K = tensor(_uniform(init_rngs, (m, n), cfg.init_limit)).requires_grad_()
    w = tensor(_uniform(init_rngs, (p,), cfg.init_limit)).requires_grad_()
    K_target, w_target = K.detach().clone(), w.detach().clone()
    actor_opt, critic_opt = TorchAdam([K], cfg.actor_lr), TorchAdam([w], cfg.critic_lr)
    decay = torch.ones(p, dtype=torch.float64)
    decay[-1] = 0.0  # the constant is the critic's bias: not decayed
    replay = RingReplay(M, n, m, min(cfg.replay_capacity, cfg.total_steps))
    alive = np.ones(M, dtype=bool)
    x0 = np.tile(problem.x0, (M, 1))
    x = x0.copy()
    ou = np.zeros((M, m))

    def policy(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return lg_actions(K, tensor(obs)[:, None, :], bound)[:, 0].numpy()

    checkpoints = set(np.linspace(0, cfg.total_steps, cfg.n_checkpoints + 1).astype(int).tolist())
    rewards = RewardWindow(M)
    reward_block = np.empty((M, BLOCK))
    filled = 0
    updates = 0
    out = {k: [] for k in ("training_stage_reward", "training_reward_count", "steps", "gaps", "gains", "unstable",
                           "final_abs_state", "diverged", "critic", "critic_gain", "critic_value_x0",
                           "policy_value_x0")}

    def drain() -> None:
        nonlocal filled
        if filled:
            rewards.add(reward_block[:, :filled].T, failed=~alive)
            filled = 0

    def fail(dead: np.ndarray, step: int, reason: str) -> None:
        dead = dead & alive
        if not dead.any():
            return
        telemetry.failure(step, dead, reason)
        alive[dead] = False
        ou[dead] = 0.0
        d = torch.as_tensor(dead)
        with torch.no_grad():
            for param, opt in ((K, actor_opt), (w, critic_opt)):
                param[d] = 0.0
                opt.m[0][d] = 0.0
                opt.v[0][d] = 0.0
            K_target[d], w_target[d] = 0.0, 0.0

    def draw(size: int) -> tuple[np.ndarray, ...]:
        eps = np.stack([g.standard_normal((size, m)) for g in collect_rngs], axis=1)
        warm = np.stack([g.uniform(-scale, scale, (size, m)) for g in collect_rngs], axis=1)
        pick = np.stack([g.random((size, B)) for g in replay_rngs], axis=1)
        return eps, warm, pick

    @telemetry.checkpoint()
    def score(step: int) -> None:
        reward, count = rewards.flush()
        out["training_stage_reward"].append(reward)
        out["training_reward_count"].append(count)
        gain = K.detach().numpy().copy()
        if isinstance(problem, envs.LQRProblem):  # exact cost of the linear actor
            gaps, unstable = envs.score_gains(problem, gain, cfg.eval_horizon)
            with np.errstate(over="ignore", invalid="ignore"):
                final = np.array([np.linalg.matrix_power(problem.A - problem.B @ k, cfg.eval_horizon) @ problem.x0
                                  for k in gain])
            s = dict(gaps=gaps, unstable=unstable, gains=gain.reshape(M, -1), final_abs_state=np.abs(final).max(1))
        else:  # the squashed actor on the bounded problem
            s = envs.score_policy(problem, policy, M, cfg.eval_horizon)
        gaps = np.where(alive, s["gaps"], 1.0)
        with torch.no_grad():
            xt = tensor(x0[:, None])
            q0 = lg_q(w, xt, lg_actions(K, xt, bound))[:, :1].numpy()
        with np.errstate(divide="ignore"):
            value = np.where(gaps < 1.0, -problem.J_star / (1.0 - gaps), -np.inf)  # what Q(x0, mu(x0)) estimates
        coefficients = w.detach().numpy().copy()
        out["steps"].append(step)
        out["gaps"].append(gaps)
        out["gains"].append(s["gains"])
        out["unstable"].append(s["unstable"] | ~alive)
        out["final_abs_state"].append(s["final_abs_state"])
        out["diverged"].append(~alive)
        out["critic"].append(coefficients)
        out["critic_gain"].append(critic_gain(coefficients, n, m).reshape(M, -1))
        out["critic_value_x0"].append(q0)
        out["policy_value_x0"].append(value)

    score(0)
    for t in range(1, cfg.total_steps + 1):
        telemetry.interactions(1, alive)
        j = (t - 1) % BLOCK
        if j == 0:
            drain()
            eps, warm, pick = draw(min(BLOCK, cfg.total_steps - t + 1))

        # 1. act with OU exploration (restarted each episode) and store the transition
        if (t - 1) % L == 0:
            ou[:] = 0.0
        ou[:] = ou_step(ou, eps[j], cfg.ou_theta, cfg.ou_sigma)
        if t <= cfg.warmup:
            u = warm[j].copy()
        else:
            u = policy(x) + ou
            if bound is not None:
                np.clip(u, -bound, bound, out=u)
        with np.errstate(over="ignore", invalid="ignore"):
            cost = problem.stage_cost(x, u)
            x_next = problem.dynamics(x, u)
        fail(~np.isfinite(cost) | ~(np.abs(x_next) <= envs.BLOWUP).all(axis=1), t, "nonfinite_or_blowup_transition")
        if not alive.all():
            dead = ~alive
            u, cost, x_next = u.copy(), cost.copy(), x_next.copy()
            u[dead], cost[dead], x_next[dead] = 0.0, 0.0, 0.0
        replay.add(x, u, -cost, x_next)
        reward_block[:, filled] = -cost
        filled += 1
        x = x0.copy() if t % L == 0 else x_next

        # 2. critic, then actor through the updated critic, then both targets
        if t > cfg.warmup and replay.size >= B and t % cfg.update_every == 0:
            xb, ub, rb, xn = (tensor(a) for a in replay.sample(pick[j]))
            mask = torch.as_tensor(alive)
            with torch.no_grad():
                y = rb + gamma * lg_q(w_target, xn, lg_actions(K_target, xn, bound))
            loss = ((lg_q(w, xb, ub) - y) ** 2).mean(dim=1).sum()
            (g_w,) = torch.autograd.grad(loss, [w])
            g_w = g_w + cfg.weight_decay * decay * w.detach()
            critic_opt.step([g_w], mask & networks.finite_by_seed([g_w]))
            actor_loss = -lg_q(w, xb, lg_actions(K, xb, bound)).mean(dim=1).sum()
            (g_K,) = torch.autograd.grad(actor_loss, [K])
            actor_opt.step([g_K], mask & networks.finite_by_seed([g_K]))
            with torch.no_grad():
                K_target.lerp_(K, cfg.tau)
                w_target.lerp_(w, cfg.tau)
                finite = networks.finite_by_seed([K, w]).numpy()
            fail(~finite, t, "nonfinite_parameters")
            updates += 1

        if t in checkpoints:
            drain()
            score(t)

    result = {k: np.stack(v, axis=1) if k != "steps" else np.asarray(v) for k, v in out.items()}
    result["reward_metric"] = {
        "name": "training_stage_reward", "definition": "mean observed reward per transition since previous checkpoint",
        "includes_exploration": True, "step_zero": "NaN: no training transitions yet",
        "nonfinite_window": "-inf; failed seeds are not dropped", "higher_is_better": True,
    }
    result["precision"] = "float64"
    result["config"] = asdict(cfg)
    result["action_bound"] = bound
    result["critic_updates"] = result["actor_updates"] = updates
    result["evaluation_policy"] = ("exact cost of the linear gain" if isinstance(problem, envs.LQRProblem)
                                   else "deterministic squashed linear actor; rollout")
    return result
