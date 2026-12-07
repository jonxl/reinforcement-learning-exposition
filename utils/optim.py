"""Shared per-seed Adam optimizers.

NumPy dictionaries serve the structured algorithms; PyTorch tensor lists serve
all neural variants on CPU/CUDA/ROCm. Algorithm modules choose optimization
direction, parameter groups, clipping and failure masks; optimizer math lives here.
"""

from __future__ import annotations

from functools import lru_cache
import os
from types import FunctionType

import numpy as np
import torch
from torch._inductor import config as compiler_config


class NumpyAdam:
    """Adam over NumPy parameter dictionaries with a leading seed axis.

    Seeds outside ``mask`` keep their parameters and moments. ``maximize=True``
    retains PPO-LG/TD3-LG ascent; ``False`` performs descent for TD-MPC2-LG.
    This backend retains the structured algorithms' shared step counter: their
    masks permanently disable failed seeds. Neural resumable masks use TorchAdam.
    Parameters and moments are updated in place so parameter-group views remain live.
    """

    def __init__(self, params: dict, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8, *, maximize: bool = False):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.maximize = maximize
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, mask: np.ndarray) -> None:
        self.t += 1
        c1, c2 = 1.0 - self.b1**self.t, 1.0 - self.b2**self.t
        everyone = bool(mask.all())  # same numbers as the masked update, without the selects
        for k, g in grads.items():
            m = self.b1 * self.m[k] + (1 - self.b1) * g
            v = self.b2 * self.v[k] + (1 - self.b2) * g**2
            step = self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)
            if everyone:
                self.m[k][...], self.v[k][...] = m, v
                params[k][...] = params[k] + (step if self.maximize else -step)
            else:
                keep = mask.reshape((-1,) + (1,) * (g.ndim - 1))
                self.m[k][...] = np.where(keep, m, self.m[k])
                self.v[k][...] = np.where(keep, v, self.v[k])
                params[k][...] = params[k] + np.where(keep, step if self.maximize else -step, 0.0)


def clip_grad_norm(grads: dict, max_norm: float) -> dict:
    """Scale each seed's gradient (all entries of ``grads`` together) to norm at most ``max_norm``."""
    sq = sum((g.reshape(g.shape[0], -1) ** 2).sum(axis=1) for g in grads.values())
    scale = np.minimum(1.0, max_norm / (np.sqrt(sq) + 1e-12))
    return {k: g * scale.reshape((-1,) + (1,) * (g.ndim - 1)) for k, g in grads.items()}


class TorchAdam:
    """Adam (descent) over a list of per-seed tensors, with a per-seed mask.

    A masked seed keeps its parameters, moments and step counter without touching
    other seeds. Temporarily masked updates do not change bias correction when
    that seed resumes. Linux uses compiled tensor updates; native Windows uses
    the same equations eagerly, without requiring Inductor/Triton.
    """

    def __init__(self, params: list[torch.Tensor], lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        signature = (tuple((tuple(p.shape), p.stride(), p.dtype, p.device, p.requires_grad)
                           for p in params), lr, b1, b2, eps)
        self._tensor_update = _compiled_adam_update(signature)
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = torch.zeros(params[0].shape[0], dtype=torch.int64, device=params[0].device)

    def step(self, grads: list[torch.Tensor], mask: torch.Tensor) -> None:
        _adam_update(self.params, grads, self.m, self.v, self.t, mask,
                     self.lr, self.b1, self.b2, self.eps, self._tensor_update)


def _adam_update(params, grads, moments, variances, counters, mask, lr, b1, b2, eps, tensor_update):
    counters += mask
    t = counters.to(dtype=params[0].dtype).clamp(min=1)
    c1, c2 = 1.0 - b1**t, 1.0 - b2**t
    # Compute powers once per seed, outside the elementwise compiled kernel.
    # Otherwise fusion can repeat float64 exponentiation for every parameter.
    tensor_update(params, grads, moments, variances, mask, c1, c2, lr, b1, b2, eps)


def _adam_tensors(params, grads, moments, variances, mask, c1, c2, lr, b1, b2, eps):
    with torch.no_grad():
        for i, (p, g) in enumerate(zip(params, grads)):
            keep = mask.reshape((-1,) + (1,) * (g.dim() - 1))
            g = torch.where(keep, g, torch.zeros_like(g))
            moments[i] = torch.where(keep, b1 * moments[i] + (1 - b1) * g, moments[i])
            variances[i] = torch.where(keep, b2 * variances[i] + (1 - b2) * g**2, variances[i])
            shape = (-1,) + (1,) * (p.dim() - 1)
            step = lr * (moments[i] / c1.reshape(shape)) / (torch.sqrt(variances[i] / c2.reshape(shape)) + eps)
            p -= torch.where(keep, step, torch.zeros_like(step))


@lru_cache(maxsize=128)
def _compiled_adam_update(signature):
    if os.name == 'nt':
        return _adam_tensors  # Same tensor equations; no unsupported Inductor toolchain.
    # Compilation is lazy: the first update compiles for its tensor shapes.
    # Dynamo caches by code object. Isolate network layouts so a suite of distinct
    # actors/critics does not exhaust one function's recompilation limit.
    function = FunctionType(_adam_tensors.__code__.replace(), _adam_tensors.__globals__)
    return torch.compile(function, fullgraph=True, dynamic=False)


def configure_worker_compilation(threads=1):
    """Bound compilation parallelism inside an already isolated training worker."""
    if threads < 1:
        raise ValueError('Compiler threads must be positive')
    compiler_config.compile_threads = threads
