"""Proximal Policy Optimization: one family, three representations, one training loop.

* PPO-NN  (``NNConfig``, ``train_nn``): tanh-MLP Gaussian actor and MLP critic, PyTorch, CPU or CUDA.
* PPO-LG  (``LGConfig``, ``train_lg``): linear-Gaussian actor, quadratic-feature critic, closed-form
  gradients in NumPy.
* Published (``PublishedConfig``, ``train_published``): the historical linear PPO of the published
  bounded comparison, kept bit-for-bit for reproduction (``experiments/lq_comparison.py``).

All share ``_train``: rollouts with per-seed noise, GAE, minibatch epochs, checkpoint scoring.
Seeds sit on a leading batch axis and never mix (``utils.networks``, ``utils.seeds``).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import torch

from utils import envs, networks, progress, telemetry
from utils.optim import NumpyAdam, TorchAdam, clip_grad_norm as _clip_grad_norm
from utils.seeds import rng_for, RewardWindow, reward_metric

LOG_2PI = np.log(2.0 * np.pi)


# ================================================================================================
# Shared hyperparameters
# Common PPO optimizer and training-budget defaults across representations.
# ================================================================================================


@dataclass
class PPOConfig:
    trace_paths: bool = False  # runner-set (--traces): keep the greedy evaluation path from x0 at each checkpoint
    epochs: int = 10  # E
    lr: float = 3e-4
    gae_lambda: float = 0.95
    clip: float = 0.2  # epsilon_clip
    c_value: float = 0.5  # c1
    c_entropy: float = 0.0  # c2
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True
    init_std: float = 0.5  # sigma at the start
    total_steps: int = 1_000_000  # environment steps per seed
    n_checkpoints: int = 20


# ================================================================================================
# Generalized advantage estimation
# Advantage estimation shared by the actor-critic algorithms.
# ================================================================================================


def gae(rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float,
        continuation=None, next_values=None) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and return targets. rewards (T, ...), values (T + 1, ...) incl. the bootstrap V(x_T)."""
    # Time limits bootstrap from the final pre-reset observation, but advantages
    # must not propagate into the next episode. Legacy callers have no boundaries.
    deltas = rewards + gamma * (values[1:] if next_values is None else next_values) - values[:-1]
    adv = np.empty_like(deltas)
    acc = np.zeros(deltas.shape[1:])
    for t in range(deltas.shape[0] - 1, -1, -1):
        acc = deltas[t] + gamma * lam * acc * (1 if continuation is None else continuation[t])
        adv[t] = acc
    return adv, adv + values[:-1]


# ================================================================================================
# Linear-Gaussian actor, quadratic critic: closed-form objective and gradients
# Linear Gaussian actor, quadratic value function and analytical PPO derivatives.
# ================================================================================================

def features(x: np.ndarray) -> np.ndarray:
    """Quadratic features [1, x, x_i x_j (i <= j)] of states x (..., n) -> (..., 1 + n + n(n+1)/2)."""
    n = x.shape[-1]
    i, j = np.triu_indices(n)
    quad = x[..., i] * x[..., j]
    return np.concatenate([np.ones(x.shape[:-1] + (1,)), x, quad], axis=-1)

def n_features(n_state: int) -> int:
    return 1 + n_state + n_state * (n_state + 1) // 2

def log_prob(params: dict, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """log pi(u | x) per seed and sample: x (M, b, n), u (M, b, m) -> (M, b)."""
    mu = -np.einsum("mbn,mjn->mbj", x, params["K"])
    z = (u - mu) / np.exp(params["log_std"])[:, None, :]
    return (-0.5 * z**2 - params["log_std"][:, None, :] - 0.5 * LOG_2PI).sum(axis=-1)

def objective_and_grads(params: dict, batch: dict, cfg) -> tuple[np.ndarray, dict]:
    """Combined objective L (per seed) on one minibatch and its gradient w.r.t. (K, log_std, w).

    batch: x (M, b, n), u (M, b, m), logp_old (M, b), adv (M, b), ret (M, b).
    """
    x, u, adv, ret = batch["x"], batch["u"], batch["adv"], batch["ret"]
    b = x.shape[1]
    if cfg.normalize_advantages:
        adv = (adv - adv.mean(axis=1, keepdims=True)) / (adv.std(axis=1, keepdims=True) + 1e-8)

    K, log_std, w = params["K"], params["log_std"], params["w"]
    sigma = np.exp(log_std)[:, None, :]  # (M, 1, m)
    mu = -np.einsum("mbn,mjn->mbj", x, K)
    z = (u - mu) / sigma  # standardized action noise
    logp = (-0.5 * z**2 - log_std[:, None, :] - 0.5 * LOG_2PI).sum(axis=-1)
    ratio = np.exp(logp - batch["logp_old"])

    # clipped objective: the gradient flows through rho only where the unclipped term is the min
    clipped = np.clip(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip)
    l_clip = np.minimum(ratio * adv, clipped * adv).mean(axis=1)
    active = ~(((adv > 0) & (ratio > 1.0 + cfg.clip)) | ((adv < 0) & (ratio < 1.0 - cfg.clip)))
    coef = np.where(active, ratio * adv, 0.0) / b  # d L_clip / d log pi, per sample

    # d log pi / d K_jk = (z_j / sigma_j) (-x_k);  d log pi / d log sigma_j = z_j^2 - 1
    g_K = np.einsum("mb,mbj,mbk->mjk", coef, z / sigma, -x)
    g_log_std = np.einsum("mb,mbj->mj", coef, z**2 - 1.0)

    # entropy of a Gaussian: sum_j log sigma_j + const, the same at every state
    entropy = log_std.sum(axis=1) + 0.5 * log_std.shape[1] * (1.0 + LOG_2PI)
    g_log_std = g_log_std + cfg.c_entropy

    # value loss (V - R)^2 with V = phi . w
    phi = features(x)
    err = np.einsum("mbp,mp->mb", phi, w) - ret
    l_value = (err**2).mean(axis=1)
    g_w = -cfg.c_value * 2.0 * np.einsum("mb,mbp->mp", err, phi) / b

    objective = l_clip - cfg.c_value * l_value + cfg.c_entropy * entropy
    return objective, {"K": g_K, "log_std": g_log_std, "w": g_w}

# ================================================================================================
# Actor-critic representations used by the shared loop
# Actor–critic components for the common PPO trainer.
#
# Analytical ascent and neural descent deliberately retain their own loss and
# clipping conventions. Collection, scheduling and seed permutations are shared.
# ================================================================================================


def losses(actor: networks.Params, log_std: torch.Tensor, critic: networks.Params, batch: dict, cfg):
    """Per-seed actor loss and critic loss (both to be minimized) on one minibatch.

    batch: x (M, b, n), u (M, b, m), logp_old (M, b), adv (M, b), ret (M, b), as tensors.
    """
    adv = batch["adv"]
    if cfg.normalize_advantages:
        adv = (adv - adv.mean(dim=1, keepdim=True)) / (adv.std(dim=1, keepdim=True, correction=0) + 1e-8)
    z = (batch["u"] - networks.mlp(actor, batch["x"])) / torch.exp(log_std)[:, None, :]
    logp = (-0.5 * z**2 - log_std[:, None, :] - 0.5 * LOG_2PI).sum(dim=-1)
    ratio = torch.exp(logp - batch["logp_old"])
    clipped = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip)
    l_clip = torch.minimum(ratio * adv, clipped * adv).mean(dim=1)
    entropy = log_std.sum(dim=1) + 0.5 * log_std.shape[1] * (1.0 + LOG_2PI)
    value = networks.mlp(critic, batch["x"])[..., 0]
    l_value = ((value - batch["ret"]) ** 2).mean(dim=1)
    return -(l_clip + cfg.c_entropy * entropy), cfg.c_value * l_value


class LinearActorCritic:
    final_state_metric = False

    def __init__(self, problem, rngs, cfg):
        self.cfg = cfg
        M, n, m = len(rngs), problem.n_state, problem.n_control
        self.params = dict(K=np.full((M, m, n), cfg.init_gain),
                           log_std=np.full((M, m), np.log(cfg.init_std)),
                           w=np.zeros((M, n_features(n))))
        self.opt = NumpyAdam(self.params, cfg.lr, maximize=True)

    def log_sigma(self):
        return self.params['log_std']

    def sigma(self):
        return np.exp(self.log_sigma())

    def mean(self, x):
        return -np.einsum('men,mjn->mej', x, self.params['K'])

    def values(self, x):
        return np.einsum('tmep,mp->tme', features(x), self.params['w'])

    def prepare(self, data):
        return data

    def update(self, data, idx, alive):
        batch = {key: np.take_along_axis(a, idx.reshape(idx.shape + (1,) * (a.ndim - 2)), axis=1)
                 for key, a in data.items()}
        _, grads = objective_and_grads(self.params, batch, self.cfg)
        self.opt.step(self.params, _clip_grad_norm(grads, self.cfg.max_grad_norm), alive)

    def score(self, problem, alive, step, *, evaluator, historical, action_bound):
        gains = self.params['K']
        gaps, unstable = np.ones(len(alive)), np.ones(len(alive), dtype=bool)
        if historical:
            for j in np.flatnonzero(alive):
                gaps[j] = problem.gap(gains[j])
                unstable[j] = not problem.is_stable(gains[j])
            if evaluator is not None:
                gaps = evaluator(step, self.params, alive)
            elif action_bound is not None:
                raise ValueError('Bounded policies need an explicit deployed-policy evaluator')
        elif alive.any():
            gaps[alive], unstable[alive] = envs.score_gains(problem, gains[alive], self.cfg.eval_horizon, seed_indices=np.flatnonzero(alive))
        return dict(gaps=gaps, unstable=unstable, gains=gains.reshape(len(alive), -1).copy())


class NeuralActorCritic:
    final_state_metric = True

    def __init__(self, problem, rngs, cfg):
        self.cfg = cfg
        M, n, m = len(rngs), problem.n_state, problem.n_control
        hidden = (cfg.hidden_size,) * cfg.hidden_layers
        self.dtype = networks.resolve_dtype(cfg.device, cfg.precision)
        self.actor = networks.init_mlp(rngs, (n, *hidden, m), out_gain=cfg.actor_out_gain, device=cfg.device, dtype=self.dtype)
        self.critic = networks.init_mlp(rngs, (n, *hidden, 1), device=cfg.device, dtype=self.dtype)
        self.log_std = torch.full((M, m), float(np.log(cfg.init_std)), dtype=self.dtype,
                                  device=cfg.device, requires_grad=True)
        self.actor_params = [*self.actor, self.log_std]
        self.actor_opt = TorchAdam(self.actor_params, cfg.lr)
        self.critic_opt = TorchAdam(self.critic, cfg.lr)
        self.mean_action = networks.as_policy(self.actor)

    def tensor(self, a):
        return torch.as_tensor(a, dtype=self.dtype, device=self.cfg.device)

    def log_sigma(self):
        # Preserve the historical collection likelihood calculation.
        return np.log(self.sigma())

    def sigma(self):
        return np.exp(self.log_std.detach().cpu().numpy().astype(np.float64))

    @torch.no_grad()
    def mean(self, x):
        return networks.mlp(self.actor, self.tensor(x)).cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def values(self, x):
        T, M, E, n = x.shape
        v = networks.mlp(self.critic, self.tensor(np.moveaxis(x, 1, 0).reshape(M, T * E, n)))[..., 0]
        return np.moveaxis(v.cpu().numpy().astype(np.float64).reshape(M, T, E), 0, 1)

    def prepare(self, data):
        return {key: self.tensor(value) for key, value in data.items()}

    def update(self, data, idx, alive):
        idx = torch.as_tensor(idx, device=self.cfg.device)
        batch = {key: torch.gather(a, 1, idx.reshape(idx.shape + (1,) * (a.dim() - 2)).expand(-1, -1, *a.shape[2:]))
                 for key, a in data.items()}
        actor_loss, critic_loss = losses(self.actor, self.log_std, self.critic, batch, self.cfg)
        actor_grads = torch.autograd.grad(actor_loss.sum(), self.actor_params)
        critic_grads = torch.autograd.grad(critic_loss.sum(), self.critic)
        mask = torch.as_tensor(alive, device=self.cfg.device)
        self.actor_opt.step(networks.clip_by_seed(actor_grads, self.cfg.max_grad_norm), mask & networks.finite_by_seed(actor_grads))
        self.critic_opt.step(networks.clip_by_seed(critic_grads, self.cfg.max_grad_norm), mask & networks.finite_by_seed(critic_grads))

    def score(self, problem, alive, step, **kwargs):
        result = envs.score_policy(problem, self.mean_action, len(alive), self.cfg.eval_horizon)
        return dict(gaps=np.where(alive, result['gaps'], 1.0), gains=result['gains'],
                    unstable=result['unstable'] | ~alive, final_abs_state=result['final_abs_state'])


# ================================================================================================
# Shared training loop
# Shared PPO training loop; representations supply policy, value, update and evaluation operations.
# ================================================================================================

def _train(problem, seeds, cfg, component, *, action_bound=None, evaluator=None, historical=False):
    """Train one policy per seed; return checkpoints and per-seed metrics (arrays (M, n_ckpt, ...))."""
    M, n, m = len(seeds), problem.n_state, problem.n_control
    T, E, gamma = cfg.horizon, cfg.n_envs, problem.gamma
    N = T * E
    b = cfg.minibatch_size if hasattr(cfg, 'minibatch_size') else N // cfg.n_minibatches
    if b < 1 or N % b or (hasattr(cfg, 'n_minibatches') and N % cfg.n_minibatches):
        raise ValueError('horizon * n_envs must be divisible into complete minibatches')
    rngs = [rng_for(s) for s in seeds]
    env = envs.Env(problem, M * E)
    model = component(problem, rngs, cfg)
    alive = np.ones(M, dtype=bool)

    neural = component is NeuralActorCritic
    separate_episodes = neural and cfg.implementation_version == 'paper-v2'
    if separate_episodes and (cfg.episode_length is None or cfg.episode_length < 1):
        raise ValueError('Neural PPO episode_length must be positive')
    episode_step = 0
    if separate_episodes:
        x = env.reset().reshape(M, E, n)
    full_N = N
    if neural and cfg.total_steps % E:
        raise ValueError('Neural PPO total_steps must be divisible by n_envs')
    n_iters = max(1, (cfg.total_steps + N - 1)//N if neural else cfg.total_steps//N)
    step_at = lambda it: min(it*full_N, cfg.total_steps) if neural else it*full_N
    checkpoint_iters = np.unique(np.linspace(0, n_iters, cfg.n_checkpoints + 1).astype(int))
    rewards = RewardWindow(M)
    out = {k: [] for k in ('steps', 'gaps', 'gains', 'sigma', 'unstable', 'diverged')}
    if not historical:
        out.update(training_stage_reward=[], training_reward_count=[])
    if model.final_state_metric:
        out['final_abs_state'] = []

    @telemetry.checkpoint(lambda it: step_at(it))
    def score(it):
        progress.update(seeds, step_at(it), step_at(n_iters), f'iteration {it}/{n_iters}', 'evaluating')
        if not historical:
            reward, count = rewards.flush()
            out['training_stage_reward'].append(reward)
            out['training_reward_count'].append(count)
        metrics = model.score(problem, alive, step_at(it), evaluator=evaluator, historical=historical,
                              action_bound=action_bound)
        out['steps'].append(step_at(it))
        out['sigma'].append(model.sigma().copy())
        out['diverged'].append(~alive)
        for key, value in metrics.items():
            out[key].append(value)

    progress.update(seeds, 0, step_at(n_iters), f'iteration 0/{n_iters}', 'initial evaluation')
    score(0)
    for it in range(1, n_iters + 1):
        if neural:
            T = min(cfg.horizon, (cfg.total_steps-(it-1)*full_N)//E)
            N = T*E
        progress.update(seeds, step_at(it-1), step_at(n_iters), f'iteration {it - 1}/{n_iters}')
        telemetry.interactions(N,alive)
        # 1. rollout with the current policy (theta_old); each seed's noise from its own stream
        noise = np.stack([g.standard_normal((T, E, m)) for g in rngs], axis=1)  # (T, M, E, m)
        X = np.empty((T + 1, M, E, n))
        U = np.empty((T, M, E, m))
        Rw = np.empty((T, M, E))
        sigma = model.sigma()[:, None, :]
        if separate_episodes:
            next_X = np.empty_like(X[:-1])
            continuation = np.ones((T, 1, 1))
        else:
            x = env.reset().reshape(M, E, n)
        for t in range(T):
            X[t] = x
            U[t] = model.mean(x) + sigma * noise[t]
            applied = U[t] if action_bound is None else np.clip(U[t], -action_bound, action_bound)
            obs, r = env.step(applied.reshape(M * E, m))
            x, Rw[t] = obs.reshape(M, E, n), r.reshape(M, E)
            if separate_episodes:
                next_X[t] = x
                episode_step += 1
                if episode_step == cfg.episode_length:
                    continuation[t] = 0.
                    x = env.reset().reshape(M, E, n)
                    episode_step = 0
        X[T] = x
        logp_old = (-0.5 * noise**2 - model.log_sigma()[None, :, None, :] - 0.5 * LOG_2PI).sum(axis=-1)

        bad = ~np.isfinite(X).all(axis=(0, 2, 3)) | (np.abs(X).max(axis=(0, 2, 3)) > envs.BLOWUP)
        if separate_episodes:
            bad |= ~np.isfinite(next_X).all(axis=(0, 2, 3)) | (np.abs(next_X).max(axis=(0, 2, 3)) > envs.BLOWUP)
        telemetry.failure(step_at(it),bad,'nonfinite_or_blowup_rollout')
        alive &= ~bad
        rewards.add(Rw, failed=~alive)
        if not alive.any():
            if it in checkpoint_iters:
                score(it)
            continue
        X[:, ~alive], U[:, ~alive], Rw[:, ~alive], logp_old[:, ~alive] = 0.0, 0.0, 0.0, 0.0

        # 2. advantages and return targets
        V = model.values(X)
        if separate_episodes:
            next_X[:, ~alive] = 0.
            adv, ret = gae(Rw, V, gamma, cfg.gae_lambda, continuation, model.values(next_X))
        else:
            adv, ret = gae(Rw, V, gamma, cfg.gae_lambda)

        flat = lambda a: np.moveaxis(a, 1, 0).reshape(M, N, *a.shape[3:])
        data = model.prepare({"x": flat(X[:-1]), "u": flat(U), "logp_old": flat(logp_old),
                              "adv": flat(adv), "ret": flat(ret)})
        for _ in range(cfg.epochs):
            perm = np.stack([g.permutation(N) for g in rngs])
            for k in range((N+b-1)//b if neural else N//b):
                model.update(data, perm[:, k * b:(k + 1) * b], alive)

        if it in checkpoint_iters:
            score(it)

    progress.update(seeds, step_at(n_iters), step_at(n_iters), f'iteration {n_iters}/{n_iters}')
    progress.finish(seeds)
    result = {k: np.stack(v, axis=1) if k != "steps" else np.asarray(v) for k, v in out.items()}
    if not historical:
        result['reward_metric'] = reward_metric()
    result["config"] = asdict(cfg)
    result["iterations"] = n_iters
    return result


# ================================================================================================
# PPO-NN
# Proximal Policy Optimization with neural networks (notes, Appendix "PPO").
#
# Policy and value function are multilayer perceptrons (``utils.networks``), one independent pair per seed:
#
# * policy  pi_theta(u | x) = N(mu_theta(x), diag(sigma^2)), with mu_theta a tanh MLP and a
#   state-independent log sigma. The mean can approximate nonlinear feedback laws;
#   finite network capacity and optimization can still limit its performance.
# * value   V_phi(x), a second tanh MLP with its own weights.
#
# This is the primary PPO benchmark. Both implementations use PPO-Clip, but differ in
# actor and critic parameterizations, gradient implementation, clipping, and defaults.
# Their comparison does not isolate actor architecture. Both collect rollouts of ``horizon`` steps in
# ``n_envs`` environments, generalized advantage estimation with the problem's discount gamma
# (bootstrapped with V at the truncation step, since the episode end is a time limit, not a terminal
# state), then ``epochs`` passes of minibatch gradient steps on
#
#     L = E[ min(rho A, clip(rho, 1 - eps, 1 + eps) A) ] - c1 E[(V - R)^2] + c2 E[S[pi]].
#
# Gradients come from PyTorch. The actor (with log sigma) and the critic are separate networks and
# their gradients are clipped separately, per seed, so the scale of the value loss cannot crowd out the
# policy gradient. Scoring uses the mean action mu_theta(x) in a long deterministic rollout
# (``envs.score_policy``); the reported "gain" is the effective linear gain fitted along that rollout,
# as for the Monte Carlo table.
#
# Seeds: all random numbers of seed omega (initial weights, action noise, minibatch shuffles) come from
# ``rng_for(omega)``, so a seed's run does not depend on the batch. A seed whose training rollout
# diverges stops learning and is scored gap 1 from then on.
# ================================================================================================


@dataclass
class NNConfig(PPOConfig):
    """Defaults follow Schulman et al. (2017), Section 6.1 and Table 3 (the MuJoCo benchmark).

    [paper] = stated there; [ours] = not stated in the paper, our choice. The discount gamma = 0.99
    of Table 3 is the problem's, not set here.
    """

    implementation_version: str = "paper-v2"
    device: str = "cpu"
    precision: str = "auto"  # [ours] network dtype: auto = float32 on CUDA, float64 on CPU
    hidden_size: int = 64  # [paper] "two hidden layers of 64 units, and tanh nonlinearities"
    hidden_layers: int = 2  # [paper]
    actor_out_gain: float = 0.01  # [ours] small output layer: the untrained policy acts close to zero
    horizon: int = 2048  # [paper] T, steps each actor collects per update; gamma^2048 ~ 1e-9
    n_envs: int = 1  # [ours] number of actors N; Table 3 does not state it, one actor gives T samples
    episode_length: int | None = 500  # [ours] benchmark time limit, independent of rollout length
    minibatch_size: int = 64  # [paper] M; 2048 / 64 = 32 minibatches per epoch
    eval_horizon: int = envs.EVAL_HORIZON  # [ours] length of the deterministic scoring rollout


def train_nn(problem, seeds, cfg):
    return _train(problem, seeds, cfg, NeuralActorCritic)


# ================================================================================================
# PPO-LG
# Proximal Policy Optimization with a linear-Gaussian policy (notes, Appendix "PPO").
#
# Linear-Gaussian PPO variant; ``train_nn`` supplies the neural variant.
# On LQR, this actor's mean contains the optimal controller and can be scored exactly.
# On NLQR it measures the performance achieved by this linear-policy training setup;
# its observed gap does not establish the best achievable linear-policy cost.
#
# Policy and value function, chosen so that the optimum of a linear-quadratic problem is representable:
#
# * policy  pi_theta(u | x) = N(-K x, diag(sigma^2)),  theta = (K, log sigma).  The optimal LQR policy
#   u = -K* x is the mean of this family, so the gap can go to zero and the learned K *is* the gain
#   (no effective-gain fit, unlike the table of Monte Carlo control).
# * value   V_phi(x) = phi . [1, x, upper triangle of x x'].  The value of a linear-Gaussian policy on
#   a linear-quadratic system is exactly of this form.
#
# The algorithm runs unchanged on any problem of ``utils.envs`` (it only sees observations and
# rewards). On a nonlinear problem the optimal controller need not be linear, and the
# current policy's value need not be quadratic, even when the optimal value is quadratic.
# A positive approximation floor is not guaranteed. A positive-variance Gaussian is
# not the deterministic LQR optimum; evaluation scores its mean controller.
#
# Everything else follows the appendix: rollouts of ``horizon`` steps in ``n_envs`` environments,
# temporal-difference errors and generalized advantage estimation with the problem's discount gamma
# (bootstrapped with V at the truncation step, since the episode end is a time limit, not a terminal
# state), then ``epochs`` passes of minibatch gradient ascent on
#
#     L = E[ min(rho A, clip(rho, 1 - eps, 1 + eps) A) ] - c1 E[(V - R)^2] + c2 E[S[pi]].
#
# The gradients are written out in closed form (``objective_and_grads``) rather than taken by an
# automatic-differentiation library; for this policy they are a few lines. The step is Adam, as in
# the reference implementations, with the gradient norm clipped per seed. Scoring uses the mean
# action -K x through ``envs.score_gains``: exact on a linear problem (Lyapunov equation), a long
# deterministic rollout otherwise.
#
# Seeds: all random numbers of seed omega (action noise, minibatch shuffles) come from
# ``rng_for(omega)``, so a seed's run does not depend on the batch. A seed whose training rollout
# diverges stops learning and is scored gap 1 from then on (a real implementation would produce NaNs).
# ================================================================================================


@dataclass
class LGConfig(PPOConfig):
    horizon: int = 250  # T: steps per rollout; gamma^250 ~ 0.08, the rest is bootstrapped by V
    n_envs: int = 8  # parallel environments per seed; one iteration = horizon * n_envs = 2000 steps,
    #                  so the default checkpoints (every 50k steps) coincide with Monte Carlo's
    n_minibatches: int = 4
    init_gain: float = 0.0  # every entry of K at the start
    eval_horizon: int = envs.EVAL_HORIZON  # scoring rollout; unused where the cost of a gain is exact


def train_lg(problem, seeds, cfg):
    return _train(problem, seeds, cfg, LinearActorCritic)


# ================================================================================================
# Published linear PPO (historical, bounded comparison)
# Historical linear PPO used in the colleague's published bounded comparison.
#
# Preserved separately from the primary neural implementation in ``algos.ppo``.
# With action_bound enabled, deployment is clipped and the quadratic critic is an
# approximation. The statements about exact linear/quadratic structure below apply
# to the original unbounded LQR setting.
#
# Policy and value function, chosen so that the optimum is representable:
#
# * policy  pi_theta(u | x) = N(-K x, diag(sigma^2)),  theta = (K, log sigma).  The optimal LQR policy
#   u = -K* x is the mean of this family, so the gap can go to zero and the learned K *is* the gain
#   (no effective-gain fit, unlike the table of Monte Carlo control).
# * value   V_phi(x) = phi . [1, x, upper triangle of x x'].  The value of a linear-Gaussian policy on
#   a linear-quadratic system is exactly of this form.
#
# Everything else follows the appendix: rollouts of ``horizon`` steps in ``n_envs`` environments,
# temporal-difference errors and generalized advantage estimation with the problem's discount gamma
# (bootstrapped with V at the truncation step, since the episode end is a time limit, not a terminal
# state), then ``epochs`` passes of minibatch gradient ascent on
#
#     L = E[ min(rho A, clip(rho, 1 - eps, 1 + eps) A) ] - c1 E[(V - R)^2] + c2 E[S[pi]].
#
# The gradients are written out in closed form (``objective_and_grads``) rather than taken by an
# automatic-differentiation library; for this policy they are a few lines. The step is Adam, as in
# the reference implementations, with the gradient norm clipped per seed. Scoring uses the mean
# action -K x, whose discounted cost is exact (Lyapunov equation, ``LQRProblem.gap``).
#
# Seeds: all random numbers of seed omega (action noise, minibatch shuffles) come from
# ``rng_for(omega)``, so a seed's run does not depend on the batch. A seed whose training rollout
# diverges stops learning and is scored gap 1 from then on (a real implementation would produce NaNs).
# ================================================================================================


@dataclass
class PublishedConfig(PPOConfig):
    horizon: int = 250  # T: steps per rollout; gamma^250 ~ 0.08, the rest is bootstrapped by V
    n_envs: int = 8  # parallel environments per seed; one iteration = horizon * n_envs = 2000 steps,
    #                  so the default checkpoints (every 50k steps) coincide with Monte Carlo's
    n_minibatches: int = 4
    init_gain: float = 0.0  # every entry of K at the start


def train_published(problem, seeds, cfg, *, action_bound=None, evaluator=None):
    return _train(problem, seeds, cfg, LinearActorCritic, action_bound=action_bound, evaluator=evaluator, historical=True)
