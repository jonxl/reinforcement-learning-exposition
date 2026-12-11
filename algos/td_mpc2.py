"""TD-MPC2: one family, two representations.

* TD-MPC2-NN (``NNConfig``, ``NNLearner``, ``train_nn``): neural encoder, latent dynamics, cost model,
  Gaussian actor prior and distributional critic ensemble with a sampling (MPPI/CEM) planner.
  PyTorch, CPU or CUDA; runs on every registered problem.
* TD-MPC2-LG (``LGConfig``, ``VectorLQLearner``, ``train_lg``): vector linear/quadratic
  adaptation using the supplied environment. Structured losses use CPU autograd.
  The original scalar learner/planner and ``train_lg_scalar`` remain for published reproductions.

numba is the optional ``lq`` extra; only the original scalar reproduction needs it.
"""

from collections import deque
from dataclasses import dataclass, asdict
import copy
import time

from scipy.special import ndtr, ndtri

from torch import nn
from torch.nn import functional as F
import numpy as np
import torch

from utils import envs, networks, progress, telemetry
from utils.envs import BoundedScalarLQR, scalar_lqr
from utils.networks import per_seed_mean, finite
from utils.optim import NumpyAdam, TorchAdam
from utils.seeds import SeedStreams, draw, choose, RewardWindow

try:
    from numba import njit
except ImportError:  # optional 'lq' extra
    def njit(**_):
        def wrap(function):
            def missing(*args, **kwargs):
                raise ImportError('TD-MPC2-LG needs numba: use python scripts/run.py, or add --extra lq to uv run')
            return missing
        return wrap

DTYPE = networks.DTYPE


# ================================================================================================
# Replay storage
# Replay storage independent of the learner and execution device.
# ================================================================================================


class Replay:
    """Ring buffer; sampled multi-step sequences never cross a reset or overwrite.

    With ``seeds`` it holds one buffer per seed, written in lockstep (rows (capacity, seeds, ...)):
    every seed adds a transition at every step, so the episode bookkeeping is shared, while each seed
    samples with its own generator (``sample_seeds``).
    """
    def __init__(self, capacity, n_state, n_action, seeds=None):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity=capacity; self.total=0
        self._segments=deque()
        lead = (capacity,) if seeds is None else (capacity, seeds)
        self.x=np.empty(lead+(n_state,)); self.xp=np.empty_like(self.x)
        self.u=np.empty(lead+(n_action,)); self.cost=np.empty(lead)
        self.episode=np.empty(capacity,dtype=np.int64)

    def add(self, x, u, cost, xp, episode):
        i=self.total%self.capacity
        self.x[i],self.u[i],self.cost[i],self.xp[i],self.episode[i]=x,u,cost,xp,episode
        if self._segments and self._segments[-1][2] == episode:
            start, _, label = self._segments[-1]
            self._segments[-1] = (start, self.total+1, label)
        else:
            self._segments.append((self.total, self.total+1, episode))
        self.total+=1
        oldest=max(0,self.total-self.capacity)
        while self._segments and self._segments[0][1] <= oldest:
            self._segments.popleft()

    def _intervals(self, batch, horizon):
        if horizon < 1 or batch < 1:
            raise ValueError('Replay horizon and batch size must be positive')
        oldest=max(0,self.total-self.capacity)
        # Sample the union of within-episode intervals. Cost depends on the
        # number of episodes, rather than scanning every stored transition.
        starts=np.array([max(oldest,start) for start,stop,_ in self._segments],dtype=np.int64)
        counts=np.array([max(0,stop-max(oldest,start)-horizon+1)
                         for start,stop,_ in self._segments],dtype=np.int64)
        ends=np.cumsum(counts)
        if not len(ends) or ends[-1] == 0:
            raise ValueError('No complete within-episode replay sequences')
        return starts, ends

    def _indices(self, starts, ends, offsets, horizon):
        segments=np.searchsorted(ends,offsets,side='right')
        before=np.r_[0,ends[:-1]]
        selected=starts[segments]+offsets-before[segments]
        return (selected[...,None]+np.arange(horizon))%self.capacity

    def sample(self, rng, batch, horizon):
        starts, ends = self._intervals(batch, horizon)
        indices=self._indices(starts, ends, rng.integers(ends[-1],size=batch), horizon)
        x=np.concatenate([self.x[indices[:,:1]],self.xp[indices]],axis=1)
        return tuple(torch.tensor(a,dtype=DTYPE) for a in (x,self.u[indices],self.cost[indices]))

    def sample_seeds(self, rngs, batch, horizon, alive):
        """Per seed (leading axis): (x (B, H+1, n), u (B, H, m), cost (B, H)); failed seeds get zeros."""
        starts, ends = self._intervals(batch, horizon)
        offsets=np.zeros((len(rngs), batch), dtype=np.int64)
        for j in np.flatnonzero(alive):
            offsets[j]=rngs[j].integers(ends[-1],size=batch)
        indices=self._indices(starts, ends, offsets, horizon)  # (seeds, B, H)
        seed=np.arange(len(rngs))[:, None, None]
        x=np.concatenate([self.x[indices[:,:,:1],seed],self.xp[indices,seed]],axis=2)
        out=[x,self.u[indices,seed],self.cost[indices,seed]]
        for a in out:
            a[~alive]=0.
        return tuple(torch.from_numpy(a) for a in out)


class EpisodeReplay:
    """Uniform valid H-transition starts; never sample across a 500-step reset."""
    def __init__(self, count, steps, horizon=3):
        episodes=(steps+499)//500
        self.x=np.empty((count,episodes,501))
        self.u=np.empty((count,episodes,500));self.c=np.empty_like(self.u)
        self.horizon=horizon;self.count=count;self.size=0

    def add(self,x,u,cost,xp):
        e,t=divmod(self.size,500)
        self.x[:,e,t]=x;self.x[:,e,t+1]=xp
        self.u[:,e,t]=u;self.c[:,e,t]=cost;self.size+=1

    def sample(self,rngs,batch):
        H=self.horizon
        # Each complete episode has 501-H valid starts; the partial episode
        # contributes max(0, partial-H+1). Map a uniform index to this union.
        complete,partial=divmod(self.size,500);per=501-H
        total=complete*per+max(0,partial-H+1)
        ind=np.stack([r.integers(total,size=batch) for r in rngs])
        ep=ind//per;start=ind%per
        m=np.arange(self.count)[:,None,None]
        xx=self.x[m,ep[:,:,None],start[:,:,None]+np.arange(H+1)]
        uu=self.u[m,ep[:,:,None],start[:,:,None]+np.arange(H)]
        cc=self.c[m,ep[:,:,None],start[:,:,None]+np.arange(H)]
        return xx,uu,cc


# ================================================================================================
# TD-MPC2-NN
# Neural TD-MPC2 variant for the repository's state-observation benchmarks.
#
# Neural encoder/dynamics with simplex normalization; neural distributional cost
# and Q ensemble; neural Gaussian actor prior; receding-horizon sampling planner;
# multistep consistency, two-hot symlog losses, actor updates and target critics.
#
# This is a CPU/CUDA benchmark implementation (float64 on CPU, float32 on CUDA by default),
# with the paper's default 5M architecture and training settings.
# Benchmark adaptations retain the problem discount and cost
# minimization. Priors and planner proposals use normalized bounded actions,
# scaled to the task bound or a configurable controller bound on unbounded tasks.
# Only observations, physical actions and costs enter learning. Exact references
# are used exclusively for evaluation. Each seed has independent training streams.
# ================================================================================================


@dataclass
class NNConfig:
    trace_paths: bool = False  # runner-set (--traces): keep the greedy evaluation path from x0 at each checkpoint
    device: str = "cpu"
    precision: str = "auto"  # network dtype: auto = float32 on CUDA, float64 on CPU
    hidden_size: int = 512  # Appendix H, default 5M single-task model.
    encoder_dim: int = 256
    latent_dim: int = 512
    simnorm_dim: int = 8
    critic_dropout: float = .01
    encoder_lr: float = 1e-4  # Table 8 (released code uses 0.3 * lr).
    log_std_min: float = -10.
    log_std_max: float = 2.
    implementation_version: str = "paper-v2"
    action_scale: float = 1.0  # controller bound when the task supplies none
    num_critics: int = 5
    num_bins: int = 101
    value_limit: float = 10.
    horizon: int = 3
    candidates: int = 512
    elites: int = 64
    prior_candidates: int = 24
    iterations: int = 6
    min_std: float = .05
    max_std: float = 2.
    temperature: float = .5
    batch_size: int = 256
    replay_capacity: int = 1000000
    warmup: int | None = None  # max(5 * episode_length, 1000), Appendix H.
    pretrain: bool = True  # One update per seed transition before online learning.
    update_every: int = 1
    episode_length: int = 500
    lr: float = 3e-4
    tau: float = .01
    rho: float = .5
    entropy: float = 1e-4
    grad_clip: float = 20.
    consistency_weight: float = 20.
    cost_weight: float = .1
    value_weight: float = .1
    total_steps: int = 10000
    n_checkpoints: int = 10
    eval_horizon: int = envs.EVAL_HORIZON
    eval_streams: int = 3

    @property
    def seed_steps(self):
        return max(5*self.episode_length, 1000) if self.warmup is None else self.warmup

    def validate(self):
        positive = (self.hidden_size, self.encoder_dim, self.simnorm_dim, self.latent_dim, self.horizon, self.candidates, self.iterations,
                    self.batch_size, self.replay_capacity, self.update_every, self.episode_length,
                    self.total_steps, self.n_checkpoints, self.eval_horizon, self.eval_streams)
        if min(positive) < 1 or self.latent_dim % self.simnorm_dim or self.num_critics < 2 or self.num_bins < 3:
            raise ValueError('Positive sizes, latent_dim divisible by simnorm_dim, >=2 critics and >=3 bins required')
        if not (1 <= self.elites <= self.candidates and 0 <= self.prior_candidates <= self.candidates):
            raise ValueError('Invalid planner candidate counts')
        if self.horizon > min(self.replay_capacity, self.episode_length) or self.seed_steps < self.horizon:
            raise ValueError('Replay, episodes and warmup must accommodate the planning horizon')
        if not (0 < self.tau <= 1 and 0 < self.rho <= 1 and 0 < self.min_std <= self.max_std):
            raise ValueError('Invalid target update, temporal weight, or proposal standard deviation')
        if min(self.lr, self.value_limit, self.grad_clip, self.temperature, self.action_scale) <= 0:
            raise ValueError('Optimizer, value support and temperature must be positive')
        if not 0 <= self.critic_dropout < 1 or self.encoder_lr <= 0 or self.log_std_min >= self.log_std_max:
            raise ValueError('Invalid dropout, encoder learning rate, or policy standard deviation range')
        if self.precision not in networks.PRECISIONS:
            raise ValueError(f'precision must be one of {networks.PRECISIONS}')


def symlog(x):
    return x.sign()*torch.log1p(x.abs())


def symexp(x):
    return x.sign()*torch.expm1(x.abs())


def two_hot(x, bins, limit):
    position = (symlog(x).clamp(-limit, limit)+limit)*(bins-1)/(2*limit)
    # Keep invalid targets nonfinite for per-seed failure detection, while
    # ensuring scatter indices remain valid for the rest of the batch.
    lower = torch.nan_to_num(position, nan=0.).floor().long()
    upper = (lower+1).clamp(max=bins-1)
    fraction = position-lower
    target = torch.zeros(*x.shape, bins, dtype=x.dtype, device=x.device)
    target.scatter_add_(-1, lower.unsqueeze(-1), (1-fraction).unsqueeze(-1))
    target.scatter_add_(-1, upper.unsqueeze(-1), fraction.unsqueeze(-1))
    return target


def decode(logits, limit):
    support = torch.linspace(-limit, limit, logits.shape[-1], dtype=logits.dtype, device=logits.device)
    return symexp((logits.softmax(-1)*support).sum(-1))


def soft_ce(logits, target, cfg):
    return -(two_hot(target, cfg.num_bins, cfg.value_limit)*logits.log_softmax(-1)).sum(-1)


class SimNorm(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.reshape(*x.shape[:-1], -1, self.dim).softmax(-1).reshape_as(x)


class NormedMLP(nn.Module):
    """Appendix H MLP with independent parameters and dropout streams per seed.

    Linear -> optional dropout -> LayerNorm -> Mish; normalized output layers
    use SimNorm instead of Mish. Reward, policy and Q outputs remain linear.
    """
    def __init__(self, sizes, rngs, cfg, *, normalized=False, zero_output=False,
                 dropout=0., dtype=DTYPE):
        super().__init__()
        self.sizes, self.normalized = tuple(sizes), normalized
        self.simnorm_dim, self.dropout = cfg.simnorm_dim, dropout
        self.layers = nn.ParameterList()
        self.dropout_rngs = None
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            # Official trunc_normal_(std=.02, a=-2, b=2); inverse CDF preserves
            # seed independence and the same truncated-normal distribution.
            w = np.clip(.02*ndtri(np.stack([r.uniform(ndtr(-100.), ndtr(100.), (n_out,n_in)) for r in rngs])), -2., 2.)
            if zero_output and i == len(sizes)-2:
                w.fill(0)
            values = [w, np.zeros((len(rngs),n_out))]
            if i < len(sizes)-2 or normalized:
                values += [np.ones((len(rngs),n_out)), np.zeros((len(rngs),n_out))]
            self.layers.extend(nn.Parameter(torch.as_tensor(v, dtype=dtype, device=cfg.device)) for v in values)

    def forward_parameters(self, params, x, rngs=None):
        shape = x.shape
        h = x.reshape(shape[0], -1, shape[-1])
        offset = 0
        for i in range(len(self.sizes)-1):
            w, b = params[offset:offset+2]
            offset += 2
            h = torch.baddbmm(b[:, None], h, w.transpose(-1,-2))
            if i == 0 and self.training and self.dropout:
                if rngs is None:
                    raise RuntimeError('Training dropout requires per-seed random streams')
                mask = np.stack([r.random(h.shape[1:]) >= self.dropout for r in rngs])
                h = h * torch.as_tensor(mask, dtype=h.dtype, device=h.device)/(1-self.dropout)
            if i < len(self.sizes)-2 or self.normalized:
                gain, bias = params[offset:offset+2]
                offset += 2
                h = F.layer_norm(h, (h.shape[-1],)) * gain[:, None] + bias[:, None]
                if i == len(self.sizes)-2:
                    h = h.reshape(*h.shape[:-1], -1, self.simnorm_dim).softmax(-1).reshape_as(h)
                else:
                    h = F.mish(h)
        return h.reshape(*shape[:-1], h.shape[-1])

    def forward(self, x):
        return self.forward_parameters(self.layers, x, self.dropout_rngs)


def mlp(n_in, n_out, cfg, rng, normalized=False, zero_output=False, dtype=DTYPE,
        encoder=False, dropout=0.):
    rngs = [rng] if isinstance(rng, np.random.Generator) else rng
    hidden = (cfg.encoder_dim,) if encoder else (cfg.hidden_size, cfg.hidden_size)
    return NormedMLP((n_in, *hidden, n_out), rngs, cfg, normalized=normalized,
                     zero_output=zero_output, dropout=dropout, dtype=dtype)


class Ensemble(nn.Module):
    """Five separate critics, vectorized over seed and ensemble dimensions."""
    def __init__(self, members):
        super().__init__()
        self.layers = nn.ParameterList([nn.Parameter(torch.stack([p.detach() for p in group], 1))
                                        for group in zip(*(m.layers for m in members))])
        # Forward specification without registering another set of parameters.
        self.spec = members[0]
        self.spec.layers = nn.ParameterList()
        self.dropout_rngs = None

    def forward(self, x):
        M, K = self.layers[0].shape[:2]
        h = x.reshape(M, 1, -1, x.shape[-1]).expand(M, K, -1, -1).reshape(M*K, -1, x.shape[-1])
        params = [p.reshape(M*K, *p.shape[2:]) for p in self.layers]
        rngs = None if self.dropout_rngs is None else [r for r in self.dropout_rngs for _ in range(K)]
        out = self.spec.forward_parameters(params, h, rngs)
        return out.reshape(M, K, *x.shape[1:-1], out.shape[-1])


class WorldModel(nn.Module):
    def __init__(self, n_state, n_action, cfg, rng, dtype=DTYPE):
        super().__init__()
        self.encoder = mlp(n_state,cfg.latent_dim,cfg,rng,normalized=True,dtype=dtype,encoder=True)
        self.dynamics = mlp(cfg.latent_dim+n_action,cfg.latent_dim,cfg,rng,normalized=True,dtype=dtype)
        self.cost = mlp(cfg.latent_dim+n_action,cfg.num_bins,cfg,rng,zero_output=True,dtype=dtype)
        self.actor = mlp(cfg.latent_dim,2*n_action,cfg,rng,dtype=dtype)
        self.critics = Ensemble([mlp(cfg.latent_dim+n_action,cfg.num_bins,cfg,rng,zero_output=True,
                                   dtype=dtype,dropout=cfg.critic_dropout) for _ in range(cfg.num_critics)])
        self.target_critics = copy.deepcopy(self.critics).requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        self.target_critics.eval()
        return self

    def model_parameters(self):
        return [p for module in (self.encoder,self.dynamics,self.cost,self.critics) for p in module.parameters()]


class NNLearner:
    """TD-MPC2 state for independent seeds, using the common seed-axis networks."""
    def __init__(self, n_state, n_action, gamma, seed, cfg, bound=None):
        cfg.validate()
        self.single = np.ndim(seed) == 0
        seeds = [seed] if self.single else list(seed)
        self.count = len(seeds)
        self.cfg, self.gamma, self.bound, self.n_action = cfg, gamma, cfg.action_scale if bound is None else bound, n_action
        self.streams = SeedStreams(seeds, ('init', 'collect', 'replay', 'update', 'dropout'))
        self.device = torch.device(cfg.device)
        self.dtype = networks.resolve_dtype(self.device, cfg.precision)
        self.model = WorldModel(n_state, n_action, cfg, self.streams['init'], self.dtype).to(self.device)
        self.model.critics.dropout_rngs = self.streams['dropout']
        self.encoder_params = list(self.model.encoder.parameters())
        self.other_params = [p for module in (self.model.dynamics,self.model.cost,self.model.critics)
                             for p in module.parameters()]
        self.encoder_opt = TorchAdam(self.encoder_params, cfg.encoder_lr)
        self.model_opt = TorchAdam(self.other_params, cfg.lr)
        self.actor_opt = TorchAdam(list(self.model.actor.parameters()), cfg.lr, eps=1e-5)
        self.planning_iterations = cfg.iterations + 2*int(n_action >= 20)
        # Warm start of the training planner, (seed, stream = 1, horizon, action).
        self.mean = torch.zeros((self.count, 1, cfg.horizon, n_action), dtype=self.dtype, device=self.device)
        self.scale = torch.ones(self.count, dtype=self.dtype, device=self.device)
        self.updates = np.zeros(self.count, dtype=int)
        self.alive = np.ones(self.count, dtype=bool)
        c = cfg  # normals one plan consumes per stream, in the order the planner uses them
        self.plan_normals = (c.horizon*c.prior_candidates + self.planning_iterations*c.candidates*(c.horizon+1))*n_action + 2*self.planning_iterations

    def tensor(self, x):
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def prior(self, z, rngs=None, eps=None):
        mean, raw_std = self.model.actor(z).chunk(2, -1)
        log_std = self.cfg.log_std_min + .5*(self.cfg.log_std_max-self.cfg.log_std_min)*(raw_std.tanh()+1)
        if eps is None:
            eps = self.tensor(draw(rngs, 'standard_normal', mean.shape[1:]))
        raw = mean + log_std.exp() * eps
        logp = (-.5 * eps.square() - log_std - .5 * np.log(2*np.pi)).sum(-1)
        if self.bound is None:
            return raw, logp
        logp = logp - torch.log(F.relu(1-raw.tanh().square())+1e-6).sum(-1)
        return raw.tanh(), logp

    def q(self, z, u, target=False):
        net = self.model.target_critics if target else self.model.critics
        # (seed, critic, ...); reductions over critics never cross seeds.
        return decode(net(torch.cat([z, u], -1)), self.cfg.value_limit)

    def q_pair(self, z, u, rngs):
        values = self.q(z, u)
        pair = draw(rngs, 'choice', self.cfg.num_critics, size=2, replace=False)
        return values[torch.arange(self.count, device=self.device)[:, None],
                      torch.as_tensor(pair, device=self.device)]

    def _step(self, loss, parameters, optimizer, encoder=False):
        grads = torch.autograd.grad(loss.sum(), parameters)
        ok = finite(loss[:, None]) & networks.finite_by_seed(grads)
        self.alive &= ok.cpu().numpy()
        grads = networks.clip_by_seed(grads, self.cfg.grad_clip, eps=1e-6)
        mask = torch.as_tensor(self.alive, device=self.device)
        if encoder:
            split = len(self.encoder_params)
            self.encoder_opt.step(grads[:split], mask)
            optimizer.step(grads[split:], mask)
        else:
            optimizer.step(grads, mask)

    def update(self, x, u, cost):
        c, H = self.cfg, self.cfg.horizon
        if self.single:
            x, u, cost = (t.unsqueeze(0) for t in (x, u, cost))
        x, u, cost = (t.to(self.device, self.dtype) for t in (x, u, cost))
        rngs = self.streams['update']
        if self.bound is not None:
            u = u / self.bound
        self.model.eval()
        with torch.no_grad():
            next_z = self.model.encoder(x[:, :, 1:])
            next_u, _ = self.prior(next_z, rngs)
            pair = draw(rngs, 'choice', c.num_critics, size=2, replace=False)
            q = self.q(next_z, next_u, target=True)
            targets = cost + self.gamma * q[torch.arange(self.count, device=self.device)[:, None],
                                             torch.as_tensor(pair, device=self.device)].max(1).values
        self.model.train()
        z = self.model.encoder(x[:, :, 0])
        zs = [z]
        loss = torch.zeros(self.count, dtype=self.dtype, device=self.device)
        for h in range(H):
            features = torch.cat([z, u[:, :, h]], -1)
            prediction = self.model.dynamics(features)
            consistency = per_seed_mean((prediction-next_z[:, :, h]).square())
            cost_loss = per_seed_mean(soft_ce(self.model.cost(features), cost[:, :, h], c))
            # (seed, critic, batch) -> mean over the batch, then over critics.
            value_loss = soft_ce(self.model.critics(features), targets[:, None, :, h], c).mean(2).mean(1)
            loss = loss + c.rho**h * (c.consistency_weight*consistency+c.cost_weight*cost_loss+c.value_weight*value_loss)/H
            z = prediction
            zs.append(z)
        self._step(loss, self.model.model_parameters(), self.model_opt, encoder=True)
        z = torch.stack(zs, dim=2).detach()
        self.model.critics.requires_grad_(False)
        try:
            action, logp = self.prior(z, rngs)
            q = self.q_pair(z, action, rngs).mean(1)
            with torch.no_grad():
                quantiles = torch.quantile(q[:, :, 0], self.tensor([.05, .95]), dim=1)
                self.scale = (1-c.tau)*self.scale + c.tau*(quantiles[1]-quantiles[0]).clamp(min=1.)
            weights = self.tensor(c.rho**np.arange(H+1))
            actor_loss = per_seed_mean((q/self.scale[:, None, None]+c.entropy*logp)*weights)
            self._step(actor_loss, list(self.model.actor.parameters()), self.actor_opt)
        finally:
            self.model.critics.requires_grad_(True)
        with torch.no_grad():
            mask = torch.as_tensor(self.alive, device=self.device)
            for target, online in zip(self.model.target_critics.parameters(), self.model.critics.parameters()):
                target.copy_(torch.where(mask.reshape((-1,)+(1,)*(target.ndim-1)),
                                         torch.lerp(target, online, c.tau), target))
        self.model.eval()
        self.alive &= networks.finite_by_seed(list(self.model.parameters())).cpu().numpy()
        self.updates += self.alive
        if self.single and not self.alive[0]:
            raise FloatingPointError('Nonfinite neural update')
        return float(loss.detach().mean()), float(actor_loss.detach().mean())

    def plan_noise(self, rngs, training):
        """One plan's random numbers from each generator, in the order the planner consumes them:
        every proposal normal, then the uniform of the elite choice, then the exploration normal."""
        normals = np.stack([r.standard_normal(self.plan_normals) for r in rngs])
        uniform = np.array([r.random() for r in rngs])
        explore = np.stack([r.standard_normal(self.n_action) for r in rngs]) if training else None
        return normals, uniform, explore

    @torch.no_grad()
    def plan(self, x, rng=None, training=False, reset=False):
        """Training planner: x (seeds, n) -> actions (seeds, m); one stream per seed."""
        rngs = self.streams['collect'] if rng is None else ([rng] if self.single else rng)
        if reset:
            self.mean.zero_()
        normals, uniform, explore = self.plan_noise(rngs, training)
        action = self.plan_batch(self.tensor(np.reshape(x, (self.count, 1, -1))), self.tensor(normals[:, None]),
                                 self.tensor(uniform[:, None]), self.mean,
                                 None if explore is None else self.tensor(explore[:, None]))
        action = action[:, 0].cpu().numpy().astype(np.float64)
        if self.single:
            if not np.isfinite(action).all():
                raise FloatingPointError('Nonfinite planner scores')
            return action[0]
        return action

    @torch.no_grad()
    def plan_batch(self, x, normals, uniform, mean, explore=None):
        """Sampling planner for S independent streams per seed, entirely on the learner's device.

        x (seeds, S, n); normals (seeds, S, plan_normals); uniform (seeds, S); mean (seeds, S, H, m)
        is the warm start, updated in place; explore (seeds, S, m) adds training noise.
        Returns actions (seeds, S, m).
        """
        c, M, S, A, H = self.cfg, self.count, x.shape[1], self.n_action, self.cfg.horizon
        P, C, E = c.prior_candidates, c.candidates, c.elites
        used = 0

        def take(*shape):
            nonlocal used
            n = int(np.prod(shape))
            out = normals[:, :, used:used+n].reshape(M, S, *shape)
            used += n
            return out

        initial = self.model.encoder(x)  # (seeds, S, latent)
        mu = torch.zeros_like(mean)
        mu[:, :, :-1] = mean[:, :, 1:]
        std = torch.full_like(mu, c.max_std)
        prior = torch.empty((M, S, P, H, A), dtype=self.dtype, device=self.device)
        z = initial[:, :, None].expand(M, S, P, -1).reshape(M, S*P, -1)
        for h in range(H):
            u, _ = self.prior(z, eps=take(P, A).reshape(M, S*P, A))
            prior[:, :, :, h] = u.reshape(M, S, P, A)
            z = self.model.dynamics(torch.cat([z, u], -1))
        for iteration in range(self.planning_iterations):
            actions = mu[:, :, None] + std[:, :, None] * take(C, H, A)  # (seeds, S, C, H, m)
            if self.bound is not None:
                actions = actions.clamp(-1., 1.)
            actions[:, :, :P] = prior
            flat = actions.reshape(M, S*C, H, A)
            z = initial[:, :, None].expand(M, S, C, -1).reshape(M, S*C, -1)
            score = torch.zeros((M, S*C), dtype=self.dtype, device=self.device)
            for h in range(H):
                features = torch.cat([z, flat[:, :, h]], -1)
                score += self.gamma**h * decode(self.model.cost(features), c.value_limit)
                z = self.model.dynamics(features)
            u, _ = self.prior(z, eps=take(C, A).reshape(M, S*C, A))
            values = self.q(z, u).reshape(M, c.num_critics, S, C).permute(0,2,1,3)
            # Normal CDF gives independent uniforms without another global RNG.
            pair_uniform = .5*(1+torch.erf(take(2)/np.sqrt(2.)))
            first = (pair_uniform[...,0]*c.num_critics).long().clamp(max=c.num_critics-1)
            second = (pair_uniform[...,1]*(c.num_critics-1)).long().clamp(max=c.num_critics-2)
            second = second + (second >= first)
            pair = torch.stack((first,second),-1)
            terminal = values.gather(2,pair[...,None].expand(M,S,2,C)).mean(2)
            score = score.reshape(M,S,C) + self.gamma**H * terminal
            valid = torch.isfinite(score).all(-1)
            # Failed seeds cannot poison selection or another seed's parameters.
            score = torch.where(valid[..., None], score, torch.zeros_like(score))
            # Stable: equal scores (e.g. zero-initialized heads) keep candidate order.
            selected, indices = (v[..., :E] for v in torch.sort(score, dim=-1, stable=True))
            elite = torch.gather(actions, 2, indices[..., None, None].expand(M, S, E, H, A))
            weights = torch.exp(-c.temperature*(selected-selected[..., :1]))
            weights = weights / weights.sum(-1, keepdim=True)
            mu = (weights[..., None, None]*elite).sum(2)
            std = (weights[..., None, None]*(elite-mu[:, :, None])**2).sum(2).sqrt().clamp(c.min_std, c.max_std)
            # Preserve failure reporting without forcing healthy seeds to stop.
            mu = torch.where(valid[..., None, None], mu, torch.full_like(mu, float('nan')))
        cdf = weights.cumsum(-1)
        cdf = cdf / cdf[..., -1:]
        chosen = torch.searchsorted(cdf.contiguous(), uniform[..., None].contiguous(), right=True).clamp(max=E-1)
        action = torch.gather(elite[:, :, :, 0], 2, chosen[..., None].expand(M, S, 1, A))[:, :, 0]
        if explore is not None:
            action = action + std[:, :, 0]*explore
        action = torch.where(torch.isfinite(mu).all(-1).all(-1)[..., None], action, torch.full_like(action, float('nan')))
        mean.copy_(mu)
        if self.bound is not None:
            action = self.bound * action.clamp(-1., 1.)
        return action


def evaluate_nn(learner, problem, cfg):
    """Evaluate every seed with the same fixed, independent planner streams.

    All streams run as one batch of (seed, stream) environments. Every seed uses an identically
    seeded generator per stream, so one draw per stream, broadcast over seeds, is exactly the noise
    each seed would draw itself.
    """
    M, S, n = learner.count, cfg.eval_streams, problem.n_state
    rngs = [np.random.default_rng(910000+stream) for stream in range(S)]
    mean = torch.zeros((M, S, cfg.horizon, learner.n_action), dtype=learner.dtype, device=learner.device)

    def policy(x):
        normals, uniform, _ = learner.plan_noise(rngs, training=False)
        action = learner.plan_batch(learner.tensor(x.reshape(M, S, n)),
                                    learner.tensor(normals)[None].expand(M, -1, -1),
                                    learner.tensor(uniform)[None].expand(M, -1), mean)
        action = action.cpu().numpy().astype(np.float64).reshape(M*S, -1)
        if learner.single and not np.isfinite(action).all():
            raise FloatingPointError('Nonfinite planner scores')
        return action

    result = envs.Env(problem, M*S).evaluate(policy, cfg.eval_horizon)
    telemetry.observe(result,streams=S)
    costs = result['J'].reshape(M, S)
    terminal = np.abs(result['final_state']).max(axis=-1).reshape(M, S)
    mean_cost = costs.mean(axis=1)
    if np.any(mean_cost < problem.J_star*(1-1e-6)):
        raise ValueError('Evaluation cost below exact optimum; increase eval_horizon')
    values = (np.maximum(0., 1-problem.J_star/mean_cost), terminal.mean(axis=1),
              result['diverged'].reshape(M, S).any(axis=1))
    return tuple(v[0] for v in values) if learner.single else values


def train_nn(problem, seeds, cfg):
    cfg.validate()
    M = len(seeds)
    progress.update(seeds, 0, cfg.total_steps, 'updates 0', 'initializing / evaluation')
    learner = NNLearner(problem.n_state, problem.n_control, problem.gamma, seeds, cfg,
                      bound=getattr(problem, 'action_bound', None))
    replay = Replay(min(cfg.replay_capacity, cfg.total_steps), problem.n_state, problem.n_control, seeds=M)
    checkpoints = set(np.linspace(0, cfg.total_steps, cfg.n_checkpoints+1, dtype=int))
    x = np.broadcast_to(problem.x0, (M, problem.n_state)).copy()
    episode = 0
    reward_window = RewardWindow(M)
    history = []

    @telemetry.checkpoint()
    def score(step):
        progress.update(seeds, step, cfg.total_steps, f'updates {learner.updates.max()}', 'evaluating')
        reward, count = reward_window.flush()
        gap, final, diverged = evaluate_nn(learner, problem, cfg)
        history.append(dict(step=step, gaps=np.where(learner.alive, gap, 1.),
                            final_abs_state=np.where(learner.alive, final, np.inf), diverged=~learner.alive.copy(),
                            evaluation_diverged=diverged | ~learner.alive, training_stage_reward=reward,
                            training_reward_count=count, updates=learner.updates.copy()))

    score(0)
    for step in range(1, cfg.total_steps+1):
        telemetry.interactions(1,learner.alive)
        progress.update(seeds, step-1, cfg.total_steps, f'updates {learner.updates.max()}')
        if step <= cfg.seed_steps:
            bound = learner.bound or cfg.max_std
            action = draw(learner.streams['collect'], 'uniform', -bound, bound, problem.n_control)
        else:
            action = learner.plan(x, training=True, reset=(step-1) % cfg.episode_length == 0)
        with np.errstate(over='ignore', invalid='ignore'):
            cost = problem.stage_cost(x, action)
            xp = problem.dynamics(x, action)
        learner.alive &= np.isfinite(cost) & np.isfinite(xp).all(axis=1) & (np.abs(xp).max(axis=1) <= envs.BLOWUP)
        telemetry.failure(step,~learner.alive,'nonfinite_or_blowup_transition')
        # Every seed writes in lockstep; a failed seed's rows are never sampled.
        replay.add(x, action, cost, xp, episode)
        reward_window.add((-cost)[None], failed=~learner.alive)
        x = np.where(learner.alive[:, None], xp, 0.)
        if learner.alive.any() and step >= cfg.seed_steps and (step-cfg.seed_steps) % cfg.update_every == 0:
            updates = cfg.seed_steps if cfg.pretrain and step == cfg.seed_steps else 1
            for _ in range(updates):
                if not learner.alive.any():
                    break
                learner.update(*replay.sample_seeds(learner.streams['replay'], cfg.batch_size, cfg.horizon,
                                                    learner.alive))
            reward_window.total[~learner.alive] = -np.inf
        telemetry.failure(step,~learner.alive,'nonfinite_training_update')
        if step % cfg.episode_length == 0:
            x[:] = problem.x0
            episode += 1
        if step in checkpoints:
            score(step)
    result = {key: np.stack([r[key] for r in history], axis=1) for key in history[0] if key != 'step'}
    result['steps'] = np.asarray([r['step'] for r in history])
    result['model_parameters'] = torch.cat([p.detach().reshape(M, -1) for p in learner.model.parameters()],
                                           dim=1).cpu().numpy().astype(np.float64)
    result['config'] = asdict(cfg)
    result['precision'] = str(learner.dtype).removeprefix('torch.')
    result['evaluation_protocol'] = dict(planner_streams=list(range(910000, 910000+cfg.eval_streams)),
        score='gap of mean cost over fixed planner streams', action_bound=learner.bound,
        neural_components=['encoder', 'dynamics', 'cost', 'actor', 'critics'],
        implementation='Paper 5M LayerNorm/Mish architecture; problem discount and cost convention; '
                       'normalized bounded actions on every task',
        reference='Hansen et al. 2024, Appendix H; upstream 57158282b46ebc5c329c5be9cfe2b0094126d1ca',
        action_coordinates='normalized [-1,1]',
        planning_iterations=learner.planning_iterations)
    progress.update(seeds, cfg.total_steps, cfg.total_steps, f'updates {learner.updates.max()}')
    progress.finish(seeds)
    return result


# ================================================================================================
# TD-MPC2-LG learner (structured scalar model, closed-form gradients)
# Experimental bounded scalar TD-MPC2-LQ; not standard neural TD-MPC2.
#
# Cost convention: pessimistic max target, optimistic mean in planning.
# All learners use observations only; this module contains no plant/Riccati solver.
# ================================================================================================

@dataclass
class LQConfig:
    horizon:int=3
    candidates:int=64
    elites:int=8
    prior_candidates:int=8
    iterations:int=3
    batch:int=64
    update_every:int=16
    lr:float=3e-4
    tau:float=.01
    rho:float=.5
    gamma:float=.99
    bound:float=2.
    entropy:float=1e-4

def features(x,u):
    return np.stack([x*x,2*x*u,u*u,np.ones_like(x)],axis=-1)

def values(w,x,u):return np.einsum('mk,mbk->mb',w,features(x,u))

def model_loss_grad(p,x,u,c,targets,cfg):
    """Joint loss, exact reverse-mode derivatives through H model predictions.

    p=(M,16), x=(M,B,H+1), u,c,targets=(M,B,H).
    Targets fixed by caller. Actor columns have zero gradient here.
    """
    M,B,H=u.shape; z=np.empty_like(x); z[:,:,0]=x[:,:,0]
    for h in range(H):z[:,:,h+1]=p[:,0,None]*z[:,:,h]+p[:,1,None]*u[:,:,h]
    g=np.zeros_like(p); dz=np.zeros_like(z); loss=np.zeros(M)
    for h in range(H):
        a=z[:,:,h];b=u[:,:,h];phi=features(a,b);w=cfg.rho**h/(B*H)
        em=z[:,:,h+1]-x[:,:,h+1]
        ec=values(p[:,2:6],a,b)-c[:,:,h]
        loss+=w*(20*em**2+.1*ec**2).sum(1)
        dz[:,:,h+1]+=40*w*em
        g[:,2:6]+=.2*w*np.einsum('mb,mbk->mk',ec,phi)
        dz[:,:,h]+=.2*w*ec*(2*p[:,2,None]*a+2*p[:,3,None]*b)
        for start in (6,10):
            ev=values(p[:,start:start+4],a,b)-targets[:,:,h]
            loss+=.05*w*(ev**2).sum(1)
            g[:,start:start+4]+=.1*w*np.einsum('mb,mbk->mk',ev,phi)
            dz[:,:,h]+=.1*w*ev*(2*p[:,start,None]*a+2*p[:,start+1,None]*b)
    for h in range(H-1,-1,-1):
        adj=dz[:,:,h+1]
        g[:,0]+=(adj*z[:,:,h]).sum(1);g[:,1]+=(adj*u[:,:,h]).sum(1)
        dz[:,:,h]+=p[:,0,None]*adj
    return loss,g,z

def actor_loss_grad(p,z,eps,scale,cfg):
    # Entropy is that of the latent proposal, not of the clipped physical action.
    M,B,H=z.shape;sigma=np.exp(p[:,15,None,None]);raw=-p[:,14,None,None]*z+sigma*eps
    u=np.clip(raw,-cfg.bound,cfg.bound);mask=np.abs(raw)<cfg.bound
    w=(cfg.rho**np.arange(H))[None,None,:]/(B*H)
    q=.5*(p[:,6:10]+p[:,10:14]);phi=features(z,u)
    cost=np.einsum('mk,mbhk->mbh',q,phi)
    loss=(w*cost/scale[:,None,None]).sum((1,2))-cfg.entropy*(p[:,15]+.5*np.log(2*np.pi*np.e))*(cfg.rho**np.arange(H)).mean()
    du=(2*q[:,1,None,None]*z+2*q[:,2,None,None]*u)/scale[:,None,None]*mask
    g=np.zeros_like(p);g[:,14]=(w*du*(-z)).sum((1,2))
    g[:,15]=(w*du*sigma*eps).sum((1,2))-cfg.entropy*(cfg.rho**np.arange(H)).mean()
    return loss,g

class LQLearner:
    def __init__(self,seeds,cfg=LQConfig()):
        self.cfg=cfg;self.seeds=np.asarray(seeds);M=len(seeds)
        self.rng=[]
        for seed in seeds:self.rng.append([np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(4)])
        self.p=np.zeros((M,16));self.p[:,2:14]=np.stack([r[0].normal(0,.01,12) for r in self.rng]);self.p[:,15]=np.log(.5)
        self.target=self.p[:,6:14].copy();self.mean=np.zeros((M,cfg.horizon));self.scale=np.ones(M)
        self.m=np.zeros_like(self.p);self.v=np.zeros_like(self.p)
        self.optimizers = []
        for sl in (slice(0,14), slice(14,16)):
            optimizer = NumpyAdam({'p': self.p[:,sl]}, cfg.lr, maximize=False)
            optimizer.m['p'] = self.m[:,sl]
            optimizer.v['p'] = self.v[:,sl]
            self.optimizers.append(optimizer)

    def noise(self,stream,shape):return np.stack([r[stream].standard_normal(shape) for r in self.rng])

    def prior(self,x,noise):
        return np.clip(-self.p[:,14,None]*x+np.exp(self.p[:,15,None])*noise,-self.cfg.bound,self.cfg.bound)

    def plan(self,x,rngs=None,reset=False,training=False):
        c=self.cfg;M=len(x);rg=rngs if rngs is not None else [r[1] for r in self.rng]
        normal=lambda shape:np.stack([r.standard_normal(shape) for r in rg])
        if reset:self.mean[:]=0
        mean=np.zeros_like(self.mean);mean[:,:-1]=self.mean[:,1:];std=np.full_like(mean,2.)
        prior=np.empty((M,c.prior_candidates,c.horizon));z=np.broadcast_to(x[:,None],(M,c.prior_candidates)).copy()
        for h in range(c.horizon):
            prior[:,:,h]=self.prior(z,normal((c.prior_candidates,)))
            z=self.p[:,0,None]*z+self.p[:,1,None]*prior[:,:,h]
        for _ in range(c.iterations):
            actions=np.clip(mean[:,None,:]+std[:,None,:]*normal((c.candidates,c.horizon)),-c.bound,c.bound)
            actions[:,:c.prior_candidates]=prior
            z=np.broadcast_to(x[:,None],(M,c.candidates)).copy();score=np.zeros_like(z)
            for h in range(c.horizon):
                a=actions[:,:,h];score+=c.gamma**h*values(self.p[:,2:6],z,a)
                z=self.p[:,0,None]*z+self.p[:,1,None]*a
            a=self.prior(z,normal((c.candidates,)))
            score+=c.gamma**c.horizon*values(.5*(self.p[:,6:10]+self.p[:,10:14]),z,a)
            idx=np.argsort(score,axis=1)[:,:c.elites]
            elite=np.take_along_axis(actions,idx[:,:,None],axis=1);s=np.take_along_axis(score,idx,axis=1)
            weights=np.exp(-.5*(s-s.min(1,keepdims=True)));weights/=weights.sum(1,keepdims=True)
            mean=(elite*weights[:,:,None]).sum(1)
            std=np.sqrt(((elite-mean[:,None,:])**2*weights[:,:,None]).sum(1));std=np.clip(std,.05,2.)
        chosen=np.array([r.choice(c.elites,p=w) for r,w in zip(rg,weights)])
        a=elite[np.arange(M),chosen,0]
        if training:a=a+std[:,0]*normal(())
        self.mean[:]=mean
        return np.clip(a,-c.bound,c.bound)

    @property
    def t(self):
        # Preserve the saved model/actor step counts in experiment snapshots.
        return [optimizer.t for optimizer in self.optimizers]

    def _step(self,g,actor=False):
        sl=slice(14,16) if actor else slice(0,14)
        g=g[:,sl];norm=np.linalg.norm(g,axis=1);g*=np.minimum(1,20/(norm+1e-12))[:,None]
        self.optimizers[int(actor)].step({'p': self.p[:,sl]}, {'p': g},
                                         np.ones(len(self.seeds), dtype=bool))

    def update(self,x,u,cost):
        cfg=self.cfg;M,B,H=u.shape
        targets=np.empty_like(cost)
        for h in range(H):
            xp=x[:,:,h+1];up=self.prior(xp,self.noise(2,(B,)))
            targets[:,:,h]=cost[:,:,h]+cfg.gamma*np.maximum(values(self.target[:,:4],xp,up),values(self.target[:,4:],xp,up))
        loss,g,z=model_loss_grad(self.p,x,u,cost,targets,cfg);self._step(g)
        eps=self.noise(2,(B,H+1));zs=z
        probe=self.prior(zs[:,:,0],eps[:,:,0]);q=values(.5*(self.p[:,6:10]+self.p[:,10:14]),zs[:,:,0],probe)
        spread=np.maximum(np.percentile(q,95,axis=1)-np.percentile(q,5,axis=1),1.)
        self.scale=.99*self.scale+.01*spread
        _,g=actor_loss_grad(self.p,zs,eps,self.scale,cfg);self._step(g,actor=True)
        self.target=(1-cfg.tau)*self.target+cfg.tau*self.p[:,6:14]
        return loss


# ================================================================================================
# TD-MPC2-LG planner kernel (numba)
# Compiled numerical kernel for TD-MPC2-LQ. No plant information is used.
#
# Random inputs are supplied by the caller: compiling changes arithmetic only.
# ================================================================================================


@njit(cache=True)
def quad(w, x, u):
    return w[0]*x*x+2*w[1]*x*u+w[2]*u*u+w[3]


@njit(cache=True)
def kernel(p, warm, x, normals, uniform, H, C, E, P, I, gamma, bound, training):
    mean = np.zeros(H)
    mean[:-1] = warm[1:]
    std = np.full(H, 2.)
    prior = np.empty((P, H))
    at = 0
    sigma = np.exp(p[15])
    for j in range(P):
        z = x
        for h in range(H):
            u = min(bound, max(-bound, -p[14]*z+sigma*normals[at])); at += 1
            prior[j,h] = u
            z = p[0]*z+p[1]*u
    q = .5*(p[6:10]+p[10:14])
    actions = np.empty((C,H)); score = np.empty(C)
    elite = np.empty((E,H)); weights = np.empty(E)
    for iteration in range(I):
        for j in range(C):
            z = x; s = 0.
            for h in range(H):
                a = min(bound,max(-bound,mean[h]+std[h]*normals[at])); at += 1
                if j < P: a = prior[j,h]
                actions[j,h] = a
                s += gamma**h*quad(p[2:6],z,a)
                z = p[0]*z+p[1]*a
            a = min(bound,max(-bound,-p[14]*z+sigma*normals[at])); at += 1
            score[j] = s+gamma**H*quad(q,z,a)
        idx = np.argsort(score)[:E]
        smallest = score[idx[0]]
        total = 0.
        for j in range(E):
            elite[j] = actions[idx[j]]
            weights[j] = np.exp(-.5*(score[idx[j]]-smallest))
            total += weights[j]
        weights /= total
        for h in range(H):
            mean[h] = np.sum(elite[:,h]*weights)
            std[h] = min(2., max(.05, np.sqrt(np.sum((elite[:,h]-mean[h])**2*weights))))
    chosen = E-1; acc = 0.
    for j in range(E):
        acc += weights[j]
        if uniform < acc:
            chosen = j; break
    a = elite[chosen,0]
    if training: a += std[0]*normals[at]
    return min(bound,max(-bound,a)), mean


def lq_plan(learner, x, rngs=None, reset=False, training=False):
    c = learner.cfg
    if reset: learner.mean[:] = 0
    rngs = rngs if rngs is not None else [r[1] for r in learner.rng]
    n = c.prior_candidates*c.horizon+c.iterations*c.candidates*(c.horizon+1)+1
    result = np.empty(len(x))
    for j, rng in enumerate(rngs):
        result[j], learner.mean[j] = kernel(
            learner.p[j], learner.mean[j], x[j], rng.standard_normal(n), rng.random(),
            c.horizon,c.candidates,c.elites,c.prior_candidates,c.iterations,
            c.gamma,c.bound,training)
    return result


# ================================================================================================
# TD-MPC2-LG certified evaluation (bounded scalar protocol)
# Certified evaluation for the fixed bounded scalar comparison protocol.
# ================================================================================================
EVAL_SEEDS = (910000, 910001, 910002)
GAMMA = .99
BOUND = 2.
TAIL_TOL = 1e-6

def tail(x, h, gamma=GAMMA, bound=BOUND):
    """Pathwise upper bound: |x_{H+j}| <= |x_H| + bound*j."""
    v = np.abs(x); d = 1-gamma
    return gamma**h*((v*v+bound*bound)/d+2*v*bound*gamma/d**2+
                     bound*bound*gamma*(1+gamma)/d**3)


def evaluate_bounded(policy, count):
    x = np.ones(count); J = np.zeros(count); sxx=np.zeros(count); sxu=np.zeros(count)
    for h in range(5000):
        u = np.asarray(policy(x))
        if not np.isfinite(u).all() or np.max(np.abs(u)) > BOUND+1e-12:
            raise FloatingPointError("Invalid evaluation action")
        J += GAMMA**h*(x*x+u*u)
        sxx += GAMMA**h*x*x; sxu += GAMMA**h*x*u
        x += u
        remainder = tail(x,h+1)
        if np.max(remainder) < TAIL_TOL: break
    else: raise RuntimeError("Tail certificate not reached")
    return dict(cost_lower=J, cost_upper=J+remainder, tail=remainder,
                horizon=h+1, final_state=x, effective_gain=-sxu/sxx)


def score_td(learner):
    before=learner.mean.copy()
    try:
        results=[]
        for seed in EVAL_SEEDS:
            learner.mean[:]=0
            # Same stream suite for every controller; disjoint from training.
            rngs=[np.random.default_rng(seed) for _ in learner.seeds]
            results.append(evaluate_bounded(lambda x:lq_plan(learner,x,rngs=rngs),len(learner.seeds)))
        return {k:np.mean([r[k] for r in results],axis=0) for k in results[0]}
    finally: learner.mean[:]=before


# ================================================================================================
# TD-MPC2-LG training loop
# Structured TD-MPC2 training; persistence belongs to an optional observer.
# ================================================================================================

def run_td(seeds, steps, cfg, n_checkpoints=20, observer=None):
    learner=LQLearner(seeds,cfg);replay=EpisodeReplay(len(seeds),steps,cfg.horizon)
    alive=np.ones(len(seeds),bool);failures=[];history=[];updates=0;parameters=[]
    x=np.ones(len(seeds));clock=time.perf_counter();eval_seconds=0.
    reward_window = RewardWindow(len(seeds))
    checkpoints=set(np.linspace(0,steps,n_checkpoints+1,dtype=int))
    rngs=[r[2] for r in learner.rng]
    def score(step):
        nonlocal eval_seconds
        tic=time.perf_counter();metrics=score_td(learner);eval_seconds+=time.perf_counter()-tic
        # A failure penalty is explicitly separate from a certified policy cost.
        jl=metrics['cost_lower'];ju=metrics['cost_upper'];jstar=scalar_lqr().J_star
        metrics.update(step=step,alive=alive.copy(),updates=updates,
                       gap_lower=np.where(alive,np.maximum(0,1-jstar/jl),1.),
                       gap_upper=np.where(alive,np.maximum(0,1-jstar/ju),1.),
                       elapsed=time.perf_counter()-clock,eval_seconds=eval_seconds)
        reward, count = reward_window.flush()
        metrics.update(training_stage_reward=reward, training_reward_count=count)
        history.append(metrics)
        parameters.append(learner.p.copy())
        if observer is not None:
            observer('checkpoint', step=step, learner=learner, alive=alive,
                     history=history, failures=failures, elapsed=time.perf_counter()-clock)
    def update():
        nonlocal updates
        loss=learner.update(*replay.sample(rngs,cfg.batch));updates+=1
        good=np.isfinite(learner.p).all(1)&np.isfinite(learner.target).all(1)&np.isfinite(loss)
        for j in np.flatnonzero(alive&~good):
            failures.append(dict(seed=int(seeds[j]),step=replay.size,update=updates))
            if observer is not None:
                observer('failure', seed=int(seeds[j]), p=learner.p[j], target=learner.target[j])
        alive[:]&=good
        # Keep failed entries numerically harmless for batching; never count
        # them as successful runs or substitute their fallback rollout costs.
        learner.p[~alive]=0;learner.p[~alive,15]=np.log(.5)
        learner.target[~alive]=0;learner.m[~alive]=0;learner.v[~alive]=0
    score(0)
    for step in range(1,steps+1):
        progress.update(seeds, step - 1, steps, f'updates {updates}')
        if step<=2500:
            u=np.array([r[1].uniform(-BOUND,BOUND) for r in learner.rng])
        else:
            u=lq_plan(learner,x,training=True,reset=(step-1)%500==0)
        cost=x*x+u*u;xp=x+u;replay.add(x,u,cost,xp);x=xp
        reward_window.add((-cost)[None, :], failed=~alive)
        if step%500==0:x=np.ones(len(seeds))
        if step==2500:
            for _ in range(int(np.ceil(2500/cfg.update_every))):update()
        elif step>2500 and (step-2500)%cfg.update_every==0:update()
        if step in checkpoints:score(step)
        elif step%5000==0 and observer is not None:
            observer('progress', step=step, updates=updates, elapsed=time.perf_counter()-clock)
    progress.update(seeds, steps, steps, f'updates {updates}')
    progress.finish(seeds)
    if observer is not None:
        observer('rng', states=[[r.bit_generator.state for r in group] for group in learner.rng])
    return dict(history=history,failures=failures,parameters=np.stack(parameters,axis=1),elapsed=time.perf_counter()-clock,eval_seconds=eval_seconds)


# ================================================================================================
# TD-MPC2-LG runner adapter
# Runner adapter for the colleague's bounded scalar TD-MPC2-LQ implementation.
#
# This is not neural TD-MPC2 and does not support the generated two-state NLQR family.
# The original learner, planner, replay, warmup, and certified evaluator are reused.
# ================================================================================================

@dataclass
class LGConfig(LQConfig):
    # The general runner takes discount and physical bounds from the problem.
    # Inherited gamma is for scalar reproduction; bound also sets unbounded-task warmup range.
    total_steps: int = 1_000_000
    n_checkpoints: int = 20
    warmup: int = 2500
    episode_length: int = 500
    replay_capacity: int = 100_000
    eval_horizon: int = envs.EVAL_HORIZON
    eval_streams: int = 3


def train_lg_scalar(problem, seeds, cfg):
    if not isinstance(problem, BoundedScalarLQR):
        raise ValueError('TD-MPC2-LQ supports only lqr_bounded; use main.py matched-lq')
    if cfg.gamma != problem.gamma or cfg.bound != problem.action_bound:
        raise ValueError('Planner discount and action bound must match the fixed protocol')
    if cfg.total_steps < 1 or cfg.n_checkpoints < 1:
        raise ValueError('Positive training steps and checkpoints required')
    if not (1 <= cfg.horizon <= 500 and 1 <= cfg.elites <= cfg.candidates and
            0 <= cfg.prior_candidates <= cfg.candidates and cfg.update_every > 0 and
            cfg.batch > 0 and cfg.iterations > 0):
        raise ValueError('Invalid planner/replay configuration')
    result = run_td(seeds, cfg.total_steps, cfg, cfg.n_checkpoints)
    history = result['history']
    stack = lambda key: np.stack([row[key] for row in history], axis=1)
    out = dict(steps=np.array([row['step'] for row in history]),
               gaps=stack('gap_upper'), gap_lower=stack('gap_lower'),
               cost_lower=stack('cost_lower'), cost_upper=stack('cost_upper'),
               gains=stack('effective_gain')[..., None],
               final_abs_state=np.abs(stack('final_state')),
               diverged=~stack('alive'),
               training_stage_reward=stack('training_stage_reward'),
               training_reward_count=stack('training_reward_count'),
               config=asdict(cfg),
               evaluation_protocol=dict(action_bound=2., tail_tolerance=1e-6,
                   planner_streams=list(EVAL_SEEDS), score='upper gap bound; mean cost over fixed planner streams'),
               failure_records=result['failures'])
    out['parameters'] = result['parameters']
    return out


class VectorLQLearner:
    """Dimension-independent linear dynamics, quadratic costs/Qs and Gaussian prior.

    Flat per-seed parameters retain the original 16-column layout when n=m=1.
    Autograd differentiates structured equations, not a neural network. Planning
    uses NumPy; parameters and optimizer state remain independent across seeds.
    """
    def __init__(self, problem, seeds, cfg):
        self.cfg, self.seeds = cfg, np.asarray(seeds)
        self.n, self.a = problem.n_state, problem.n_control
        self.gamma = problem.gamma
        self.bound = getattr(problem, 'action_bound', None)
        self.count = len(seeds)
        self.ij = np.triu_indices(self.n+self.a)
        self.weights = np.where(self.ij[0] == self.ij[1], 1., 2.)
        self.f = len(self.weights)+1
        self.model_end = self.n*self.n+self.n*self.a+3*self.f
        self.actor_end = self.model_end+self.a*self.n
        self.rng = [[np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(4)]
                    for seed in seeds]
        self.p = np.zeros((self.count, self.actor_end+self.a))
        start = self.n*self.n+self.n*self.a
        self.p[:, start:self.model_end] = np.stack([r[0].normal(0, .01, 3*self.f) for r in self.rng])
        self.p[:, self.actor_end:] = np.log(.5)
        self.target = self.p[:, self.model_end-2*self.f:self.model_end].copy()
        self.mean = np.zeros((self.count, cfg.horizon, self.a))
        self.scale = np.ones(self.count)
        self.alive = np.ones(self.count, dtype=bool)
        self.updates = np.zeros(self.count, dtype=int)
        self.optimizers = [NumpyAdam({'p': self.p[:, sl]}, cfg.lr)
                           for sl in (slice(0, self.model_end), slice(self.model_end, None))]

    def parts(self, p):
        M, n, a, f = self.count, self.n, self.a, self.f
        end = n*n+n*a
        return (p[:, :n*n].reshape(M,n,n), p[:, n*n:end].reshape(M,n,a),
                p[:, end:end+f], p[:, end+f:end+2*f], p[:, end+2*f:end+3*f],
                p[:, self.model_end:self.actor_end].reshape(M,a,n), p[:, self.actor_end:])

    def phi(self, x, u):
        if isinstance(x, torch.Tensor):
            z = torch.cat((x,u), -1)
            values = z[..., self.ij[0]]*z[..., self.ij[1]]*torch.as_tensor(self.weights)
            return torch.cat((values, torch.ones_like(z[..., :1])), -1)
        z = np.concatenate((x,u), -1)
        return np.concatenate((z[..., self.ij[0]]*z[..., self.ij[1]]*self.weights,
                               np.ones_like(z[..., :1])), -1)

    def q(self, w, x, u):
        return (self.phi(x,u)*w[:,None,:]).sum(-1)

    def prior(self, x, eps, p=None):
        p = self.p if p is None else p
        *_, K, logstd = self.parts(p)
        if isinstance(p, torch.Tensor):
            raw = -torch.einsum('mbn,man->mba', x,K)+logstd[:,None].exp()*eps
            return raw.clamp(-self.bound,self.bound) if self.bound is not None else raw
        raw = -np.einsum('mbn,man->mba',x,K)+np.exp(logstd[:,None])*eps
        return np.clip(raw,-self.bound,self.bound) if self.bound is not None else raw

    def model_loss(self, p, x, u, cost, targets):
        A,B,c,q1,q2,_,_ = self.parts(p)
        H, batch = u.shape[2], u.shape[1]
        z = [x[:,:,0]]
        loss = torch.zeros(self.count, dtype=p.dtype)
        for h in range(H):
            state, action = z[-1], u[:,:,h]
            prediction = torch.einsum('mbn,mkn->mbk',state,A)+torch.einsum('mba,mka->mbk',action,B)
            weight = self.cfg.rho**h/(batch*H)
            loss = loss+weight*(20*(prediction-x[:,:,h+1]).square().sum((1,2))
                +.1*(self.q(c,state,action)-cost[:,:,h]).square().sum(1)
                +.05*sum((self.q(q,state,action)-targets[:,:,h]).square().sum(1) for q in (q1,q2)))
            z.append(prediction)
        return loss, torch.stack(z,2)

    def actor_loss(self, p, z, eps):
        M, batch, H, n = z.shape
        state = z.reshape(M,batch*H,n)
        action = self.prior(state,eps.reshape(M,batch*H,self.a),p)
        _,_,_,q1,q2,_,logstd = self.parts(p)
        weight = self.cfg.rho**torch.arange(H, dtype=p.dtype)/(batch*H)
        cost = self.q((q1+q2)/2,state,action).reshape(M,batch,H)
        entropy = (logstd+.5*np.log(2*np.pi*np.e)).sum(1)
        return (cost*weight).sum((1,2))/torch.as_tensor(self.scale)-self.cfg.entropy*entropy*weight.sum()*batch

    def update(self, x, u, cost):
        x,u,cost = [v.to(torch.float64) for v in (x,u,cost)]
        p = torch.tensor(self.p, requires_grad=True)
        with torch.no_grad():
            xp = x[:,:,1:].reshape(self.count,-1,self.n)
            noise = np.stack([r[2].standard_normal((xp.shape[1],self.a)) for r in self.rng])
            action = self.prior(xp,torch.as_tensor(noise),p)
            target = torch.as_tensor(self.target)
            values = torch.maximum(self.q(target[:,:self.f],xp,action),self.q(target[:,self.f:],xp,action))
            targets = cost+self.gamma*values.reshape(cost.shape)
        loss,z = self.model_loss(p,x,u,cost,targets)
        self._step(p,loss,False)
        p = torch.tensor(self.p, requires_grad=True)
        noise = torch.as_tensor(np.stack([r[2].standard_normal(tuple(z.shape[1:-1])+(self.a,)) for r in self.rng]))
        with torch.no_grad():
            probe = self.prior(z[:,:,0],noise[:,:,0],p)
            _,_,_,q1,q2,_,_ = self.parts(p)
            values = self.q((q1+q2)/2,z[:,:,0],probe).numpy()
            spread = np.maximum(np.percentile(values,95,axis=1)-np.percentile(values,5,axis=1),1.)
            self.scale = np.where(self.alive,.99*self.scale+.01*spread,self.scale)
        self._step(p,self.actor_loss(p,z.detach(),noise),True)
        keep = self.alive[:,None]
        self.target[:] = np.where(keep,(1-self.cfg.tau)*self.target+
            self.cfg.tau*self.p[:,self.model_end-2*self.f:self.model_end],self.target)
        self.updates += self.alive

    def _step(self, p, loss, actor):
        sl = slice(self.model_end,None) if actor else slice(0,self.model_end)
        g = torch.autograd.grad(loss.sum(),p)[0].numpy()[:,sl]
        good = np.isfinite(g).all(1)&np.isfinite(loss.detach().numpy())
        self.alive &= good
        g = np.where(self.alive[:,None],g,0.)
        g *= np.minimum(1,20/(np.linalg.norm(g,axis=1)+1e-12))[:,None]
        optimizer = self.optimizers[int(actor)]
        before = self.p[:,sl].copy(), optimizer.m['p'].copy(), optimizer.v['p'].copy()
        with np.errstate(over='ignore', invalid='ignore'):
            optimizer.step({'p':self.p[:,sl]}, {'p':g},self.alive)
        good = (np.isfinite(self.p[:,sl]).all(1)&np.isfinite(optimizer.m['p']).all(1)
                &np.isfinite(optimizer.v['p']).all(1))
        self.alive &= good
        for destination, previous in zip((self.p[:,sl],optimizer.m['p'],optimizer.v['p']),before):
            destination[~good] = previous[~good]

    def plan(self, x, rngs=None, reset=False, training=False):
        c = self.cfg
        rngs = rngs if rngs is not None else [r[1] for r in self.rng]
        normal = lambda shape: np.stack([r.standard_normal(shape) for r in rngs])
        clip = lambda u: np.clip(u,-self.bound,self.bound) if self.bound is not None else u
        A,B,cost,q1,q2,_,_ = self.parts(self.p)
        dynamics = lambda z,u: np.einsum('mbn,mkn->mbk',z,A)+np.einsum('mba,mka->mbk',u,B)
        if reset:
            self.mean[:] = 0
        mean = np.zeros_like(self.mean)
        mean[:,:-1] = self.mean[:,1:]
        std = np.full_like(mean,2.)
        z = np.broadcast_to(x[:,None],(self.count,c.prior_candidates,self.n)).copy()
        prior = np.empty((self.count,c.prior_candidates,c.horizon,self.a))
        for h in range(c.horizon):
            prior[:,:,h] = self.prior(z,normal((c.prior_candidates,self.a)))
            z = dynamics(z,prior[:,:,h])
        bad = np.zeros(self.count,dtype=bool)
        for _ in range(c.iterations):
            actions = clip(mean[:,None]+std[:,None]*normal((c.candidates,c.horizon,self.a)))
            actions[:,:c.prior_candidates] = prior
            z = np.broadcast_to(x[:,None],(self.count,c.candidates,self.n)).copy()
            score = np.zeros((self.count,c.candidates))
            for h in range(c.horizon):
                score += self.gamma**h*self.q(cost,z,actions[:,:,h])
                z = dynamics(z,actions[:,:,h])
            score += self.gamma**c.horizon*self.q((q1+q2)/2,z,self.prior(z,normal((c.candidates,self.a))))
            bad |= ~np.isfinite(score).all(1)
            score[bad] = 0
            idx = np.argsort(score,axis=1)[:,:c.elites]
            elite = np.take_along_axis(actions,idx[:,:,None,None],axis=1)
            scores = np.take_along_axis(score,idx,axis=1)
            weights = np.exp(-.5*(scores-scores.min(1,keepdims=True)))
            weights /= weights.sum(1,keepdims=True)
            mean = (elite*weights[:,:,None,None]).sum(1)
            std = np.clip(np.sqrt(((elite-mean[:,None])**2*weights[:,:,None,None]).sum(1)),.05,2.)
        chosen = np.array([r.choice(c.elites,p=w) for r,w in zip(rngs,weights)])
        action = elite[np.arange(self.count),chosen,0]
        if training:
            action = action+std[:,0]*normal((self.a,))
        self.mean[:] = mean
        action = clip(action)
        action[bad] = np.nan
        return action


def train_lg(problem, seeds, cfg):
    """Train the structured variant on the supplied environment, of any dimension."""
    if (min(cfg.total_steps,cfg.n_checkpoints,cfg.horizon,cfg.batch,cfg.update_every,
            cfg.episode_length,cfg.replay_capacity,cfg.eval_horizon,cfg.eval_streams) < 1
        or cfg.warmup < cfg.horizon or cfg.episode_length < cfg.horizon
        or cfg.replay_capacity < cfg.horizon or not 1 <= cfg.elites <= cfg.candidates
        or not 0 <= cfg.prior_candidates <= cfg.candidates or cfg.iterations < 1
        or cfg.lr <= 0 or not 0 < cfg.tau <= 1 or not 0 < cfg.rho <= 1
        or cfg.bound <= 0 or cfg.entropy < 0
        or not np.isfinite([cfg.lr,cfg.tau,cfg.rho,cfg.bound,cfg.entropy]).all()):
        raise ValueError('Invalid structured TD-MPC2 configuration')
    learner = VectorLQLearner(problem,seeds,cfg)
    M = len(seeds)
    replay = Replay(min(cfg.replay_capacity,cfg.total_steps),problem.n_state,problem.n_control,seeds=M)
    x = np.broadcast_to(problem.x0,(M,problem.n_state)).copy()
    checkpoints = set(np.linspace(0,cfg.total_steps,cfg.n_checkpoints+1,dtype=int))
    rewards, history = RewardWindow(M), []

    @telemetry.checkpoint()
    def score(step):
        progress.update(seeds,step,cfg.total_steps,'','evaluating')
        before = learner.mean.copy()
        results = []
        try:
            for stream in range(cfg.eval_streams):
                learner.mean[:] = 0
                rngs = [np.random.default_rng(910000+stream) for _ in seeds]
                results.append(envs.Env(problem,M).evaluate(lambda state: learner.plan(state,rngs),cfg.eval_horizon))
                telemetry.observe(results[-1])
        finally:
            learner.mean[:] = before
        costs = np.mean([r['J'] for r in results],axis=0)
        if np.any(costs < problem.J_star*(1-1e-6)):
            raise ValueError('Evaluation cost below exact optimum; increase eval_horizon')
        reward,count = rewards.flush()
        history.append(dict(steps=step,gaps=np.where(learner.alive,np.maximum(0,1-problem.J_star/costs),1.),
            final_abs_state=np.mean([np.abs(r['final_state']).max(1) for r in results],axis=0),
            diverged=~learner.alive.copy(),evaluation_diverged=np.any([r['diverged'] for r in results],axis=0),
            training_stage_reward=reward,training_reward_count=count,parameters=learner.p.copy(),
            updates=learner.updates.copy()))

    score(0)
    for step in range(1,cfg.total_steps+1):
        telemetry.interactions(1,learner.alive)
        progress.update(seeds,step-1,cfg.total_steps,f'updates {learner.updates.max()}')
        if step <= cfg.warmup:
            bound = learner.bound if learner.bound is not None else cfg.bound
            u = np.stack([r[1].uniform(-bound,bound,problem.n_control) for r in learner.rng])
        else:
            u = learner.plan(x,training=True,reset=(step-1)%cfg.episode_length == 0)
        with np.errstate(over='ignore',invalid='ignore'):
            cost, xp = problem.stage_cost(x,u), problem.dynamics(x,u)
        learner.alive &= np.isfinite(cost)&np.isfinite(xp).all(1)&np.isfinite(u).all(1)&(np.abs(xp).max(1)<=envs.BLOWUP)
        telemetry.failure(step,~learner.alive,'nonfinite_or_blowup_transition')
        replay.add(x,u,cost,xp,(step-1)//cfg.episode_length)
        rewards.add((-cost)[None],failed=~learner.alive)
        x = np.where(learner.alive[:,None],xp,0.)
        if learner.alive.any() and step >= cfg.warmup and (step-cfg.warmup)%cfg.update_every == 0:
            repeats = int(np.ceil(cfg.warmup/cfg.update_every)) if step == cfg.warmup else 1
            for _ in range(repeats):
                learner.update(*replay.sample_seeds([r[2] for r in learner.rng],cfg.batch,cfg.horizon,learner.alive))
            rewards.total[~learner.alive] = -np.inf
        telemetry.failure(step,~learner.alive,'nonfinite_training_update')
        if step%cfg.episode_length == 0:
            x[:] = problem.x0
        if step in checkpoints:
            score(step)
    result = {key:np.stack([r[key] for r in history],axis=1) for key in history[0] if key != 'steps'}
    result['steps'] = np.array([r['steps'] for r in history])
    result['config'] = asdict(cfg)
    result['evaluation_protocol'] = dict(planner_streams=list(range(910000,910000+cfg.eval_streams)),
        score='gap of mean cost over fixed planner streams',action_bound=learner.bound,
        implementation='Vector linear dynamics, quadratic cost and twin critics; Gaussian linear prior',
        gamma=problem.gamma,n_state=problem.n_state,n_control=problem.n_control)
    progress.finish(seeds)
    return result
