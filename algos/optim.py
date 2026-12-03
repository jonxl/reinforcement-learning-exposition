"""Optimizers shared by the NumPy actor-critic algorithms (PPO-LG, TD3-LG)."""

from __future__ import annotations

import numpy as np


class Adam:
    """Adam for gradient *ascent*, one independent optimizer state per seed (leading axis).

    Seeds outside ``mask`` keep their parameters and moments. Descent is ascent on the negated gradient.
    """

    def __init__(self, params: dict, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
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
                self.m[k], self.v[k] = m, v
                params[k] = params[k] + step
            else:
                keep = mask.reshape((-1,) + (1,) * (g.ndim - 1))
                self.m[k] = np.where(keep, m, self.m[k])
                self.v[k] = np.where(keep, v, self.v[k])
                params[k] = params[k] + np.where(keep, step, 0.0)


def clip_grad_norm(grads: dict, max_norm: float) -> dict:
    """Scale each seed's gradient (all entries of ``grads`` together) to norm at most ``max_norm``."""
    sq = sum((g.reshape(g.shape[0], -1) ** 2).sum(axis=1) for g in grads.values())
    scale = np.minimum(1.0, max_norm / (np.sqrt(sq) + 1e-12))
    return {k: g * scale.reshape((-1,) + (1,) * (g.ndim - 1)) for k, g in grads.items()}
