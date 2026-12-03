"""Neural networks for the algorithms: one independent network per seed, trained together.

The experiments run M seeds in one batch, and a seed's result must not depend on which other seeds
share the batch (``utils.seeds``). So a "network" here is M networks stacked on a leading seed axis:
every weight is a tensor (M, n_in, n_out), every input (M, batch, n_in). Seeds never mix: the loss is
a sum of per-seed losses, gradients are clipped per seed, and Adam acts element by element.

PyTorch is used for differentiation only. All random numbers (initial weights, exploration noise,
minibatch shuffles) come from each seed's own NumPy generator, never from PyTorch's global one.

Shared by PPO's actor and critic and TD-MPC2's encoder, dynamics, actor and value models.
"""

from __future__ import annotations

import numpy as np
import torch

DTYPE = torch.float64  # the same precision as the NumPy environments; the CPU default
PRECISIONS = ('auto', 'float32', 'float64')


def resolve_dtype(device, precision: str = 'auto') -> torch.dtype:
    """Network precision: 'auto' is float32 on CUDA (consumer GPUs run float64 at ~1/64 speed) and
    float64 on CPU. Environments, costs and gaps stay float64 NumPy either way."""
    if precision not in PRECISIONS:
        raise ValueError(f'precision must be one of {PRECISIONS}')
    if precision == 'auto':
        return torch.float32 if torch.device(device).type == 'cuda' else torch.float64
    return getattr(torch, precision)

Params = list[torch.Tensor]  # [W_1, b_1, ..., W_L, b_L], W_l (M, n_in, n_out), b_l (M, n_out)


def _orthogonal(rng: np.random.Generator, n_in: int, n_out: int, gain: float) -> np.ndarray:
    """A (n_in, n_out) matrix with orthonormal rows or columns, scaled by ``gain``."""
    a = rng.standard_normal((max(n_in, n_out), min(n_in, n_out)))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    return gain * (q if n_in >= n_out else q.T)


class MLP(torch.nn.Module):
    """Independent tanh MLPs with a leading seed dimension.

    The same layer implementation serves every learner. Initialization is an
    explicit policy: PPO uses orthogonal weights, TD-MPC2 uses fan-in normal
    weights and zero output heads. No global random state is consumed.
    Inputs have shape (seeds, ..., features).
    """
    def __init__(self, rngs, sizes, *, initialization='orthogonal', out_gain=1.,
                 zero_output=False, device='cpu', dtype=DTYPE):
        super().__init__()
        if len(sizes) < 2 or min(sizes) < 1 or not rngs:
            raise ValueError('An MLP needs seeds and positive input/output widths')
        if initialization not in ('orthogonal', 'normal'):
            raise ValueError(f'Unknown initialization {initialization!r}')
        self.layers = torch.nn.ParameterList()
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            if initialization == 'orthogonal':
                gain = out_gain if i == len(sizes)-2 else np.sqrt(2.)
                weights = np.stack([_orthogonal(r, n_in, n_out, gain).T for r in rngs])
            else:
                weights = np.stack([r.normal(0, 1/np.sqrt(n_in), (n_out, n_in)) for r in rngs])
            if zero_output and i == len(sizes)-2:
                weights.fill(0)
            self.layers.append(torch.nn.Parameter(torch.tensor(weights, dtype=dtype, device=device)))
            self.layers.append(torch.nn.Parameter(torch.zeros((len(rngs), n_out), dtype=dtype, device=device)))

    def forward(self, x):
        return mlp(self.functional_parameters(), x)

    def functional_parameters(self):
        return [p.transpose(-1, -2) if i % 2 == 0 else p for i, p in enumerate(self.layers)]


def init_mlp(rngs, sizes, out_gain=1., device='cpu', dtype=DTYPE) -> Params:
    """Functional compatibility API for independent, orthogonally initialized MLPs."""
    model = MLP(rngs, sizes, out_gain=out_gain, device=device, dtype=dtype)
    return [p.detach().requires_grad_() for p in model.functional_parameters()]


def mlp(params: Params, x: torch.Tensor) -> torch.Tensor:
    """Apply independent networks to (seeds, ..., features), without mixing seeds."""
    shape = x.shape
    h = x.reshape(shape[0], -1, shape[-1])
    for i in range(0, len(params), 2):
        h = torch.baddbmm(params[i + 1][:, None, :], h, params[i])
        if i + 2 < len(params):
            h = torch.tanh(h)
    return h.reshape(*shape[:-1], h.shape[-1])


def as_policy(params: Params):
    """The deterministic policy of the M networks for scoring: observations (M, n) -> actions (M, m)."""

    def policy(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return mlp(params, torch.as_tensor(obs, dtype=params[0].dtype, device=params[0].device)[:, None, :])[:, 0, :].cpu().numpy()

    return policy


def clip_by_seed(grads: list[torch.Tensor], max_norm: float, eps: float = 1e-12) -> list[torch.Tensor]:
    """Scale each seed's gradient (over all tensors given) to norm at most ``max_norm``."""
    sq = sum((g.reshape(g.shape[0], -1) ** 2).sum(dim=1) for g in grads)
    scale = torch.clamp(max_norm / (torch.sqrt(sq) + eps), max=1.0)
    return [g * scale.reshape((-1,) + (1,) * (g.dim() - 1)) for g in grads]


def finite_by_seed(grads: list[torch.Tensor]) -> torch.Tensor:
    """Per seed: every gradient entry is finite. A seed that fails skips the update."""
    ok = torch.ones(grads[0].shape[0], dtype=torch.bool, device=grads[0].device)
    for g in grads:
        ok &= torch.isfinite(g.reshape(g.shape[0], -1)).all(dim=1)
    return ok


class Adam:
    """Adam (descent) over a list of per-seed tensors, with a per-seed mask.

    A masked seed keeps its parameters and its optimizer state, so a seed that has diverged or
    produced a non-finite gradient is frozen without touching the others. Step counts are per seed as well, so temporarily masked updates do not
    change bias correction when that seed resumes.
    """

    def __init__(self, params: Params, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = torch.zeros(params[0].shape[0], dtype=torch.int64, device=params[0].device)

    def step(self, grads: list[torch.Tensor], mask: torch.Tensor) -> None:
        self.t += mask
        t = self.t.to(dtype=self.params[0].dtype).clamp(min=1)
        c1, c2 = 1.0 - self.b1**t, 1.0 - self.b2**t
        with torch.no_grad():
            for i, (p, g) in enumerate(zip(self.params, grads)):
                keep = mask.reshape((-1,) + (1,) * (g.dim() - 1))
                g = torch.where(keep, g, torch.zeros_like(g))
                self.m[i] = torch.where(keep, self.b1 * self.m[i] + (1 - self.b1) * g, self.m[i])
                self.v[i] = torch.where(keep, self.b2 * self.v[i] + (1 - self.b2) * g**2, self.v[i])
                shape = (-1,) + (1,) * (p.dim() - 1)
                step = self.lr * (self.m[i] / c1.reshape(shape)) / (torch.sqrt(self.v[i] / c2.reshape(shape)) + self.eps)
                p -= torch.where(keep, step, torch.zeros_like(step))


# ================================================================================================
# Per-seed reductions
# ================================================================================================


def per_seed_mean(value):
    return value.reshape(value.shape[0], -1).mean(-1)


def finite(value):
    return torch.isfinite(value).reshape(value.shape[0], -1).all(-1)
