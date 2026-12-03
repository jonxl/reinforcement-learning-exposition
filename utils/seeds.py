"""Seeds: the sample space Omega of the notes.

A seed fixes all the randomness of one training run (initial parameters, exploration noise,
environment noise), so a run is a deterministic function of its seed. Seeds are drawn uniformly,
without replacement, from Omega = {0, ..., 2^32 - 1}, so P(omega) = 2^-32 (notes, "Many seeds").

The draw itself is reproducible: a master seed determines the whole list, so an experiment is
identified by (master seed, number of seeds).

Also here: per-seed random streams for batched learners, and the per-seed training reward window.
A seed axis represents independent experiments, never training examples from one experiment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ================================================================================================
# Drawing seeds

# ================================================================================================


OMEGA_SIZE = 2**32  # |Omega|


def draw_seeds(m: int, master_seed: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """Draw ``m`` distinct seeds uniformly from Omega, skipping any seed in ``exclude``.

    Uniform without replacement keeps the M runs independent draws of distinct points of Omega,
    which is what the variance and concentration statements assume.
    """
    if m < 0:
        raise ValueError("m must be nonnegative")
    excluded = set() if exclude is None else {int(s) for s in exclude}
    rng = np.random.default_rng(master_seed)
    seeds: list[int] = []
    seen = set(excluded)
    while len(seeds) < m:
        batch = rng.integers(0, OMEGA_SIZE, size=2 * (m - len(seeds)) + 8, dtype=np.uint64)
        for s in batch.tolist():
            if s not in seen:
                seen.add(s)
                seeds.append(s)
                if len(seeds) == m:
                    break
    return np.asarray(seeds, dtype=np.uint64)


@dataclass(frozen=True)
class SeedSplit:
    """Disjoint tuning and evaluation seeds (notes, "A possible experiment")."""

    tune: np.ndarray
    eval: np.ndarray


def split_seeds(n_tune: int, n_eval: int, master_seed: int) -> SeedSplit:
    """Draw tuning seeds, then evaluation seeds that are guaranteed not to overlap them."""
    tune = draw_seeds(n_tune, master_seed)
    evaluation = draw_seeds(n_eval, master_seed + 1, exclude=tune)
    return SeedSplit(tune=tune, eval=evaluation)


def rng_for(seed: int | np.integer) -> np.random.Generator:
    """The random number generator of one run. Everything random in that run must come from it."""
    return np.random.default_rng(int(seed))


# ================================================================================================
# Per-seed random streams
# ================================================================================================


class SeedStreams:
    def __init__(self, seeds, names):
        self.seeds = np.asarray(seeds)
        self.streams = {name: [] for name in names}
        for seed in seeds:
            for name, stream in zip(names, np.random.SeedSequence(int(seed)).spawn(len(names))):
                self.streams[name].append(np.random.default_rng(stream))

    def __getitem__(self, name):
        return self.streams[name]


def draw(rngs, method, *args, **kwargs):
    """Stack one draw per independent stream; batch order cannot alter a draw."""
    return np.stack([getattr(rng, method)(*args, **kwargs) for rng in rngs])


def choose(values, indices):
    """Select a different set of candidates for each seed."""
    rows = np.arange(values.shape[0])[:, None]
    return values[rows, indices]


# ================================================================================================
# Training reward diagnostics
# Training reward diagnostics, kept separate from deterministic policy evaluation.
# ================================================================================================


class RewardWindow:
    """Per-seed mean stage reward since the previous checkpoint.

    Input is (time, seed[, environment]); counts are environment transitions per
    seed. Empty windows (step zero) are NaN. Failed/nonfinite rollouts are -inf,
    never silently omitted from the across-seed mean.
    """
    def __init__(self, n_seeds):
        self.total = np.zeros(n_seeds)
        self.count = 0

    def add(self, rewards, failed=None):
        rewards = np.asarray(rewards)
        by_seed = np.moveaxis(rewards, 1, 0).reshape(len(self.total), -1)
        sums = by_seed.sum(axis=1)
        invalid = ~np.isfinite(by_seed).all(axis=1)
        if failed is not None:
            invalid |= failed
        self.total += np.where(invalid, -np.inf, sums)
        self.count += by_seed.shape[1]

    def flush(self):
        mean = self.total / self.count if self.count else np.full_like(self.total, np.nan)
        count = np.full(len(self.total), self.count, dtype=np.int64)
        self.total.fill(0)
        self.count = 0
        return mean, count


def reward_metric():
    """Metadata for the shared transition-reward accumulator."""
    return {
        'name': 'training_stage_reward',
        'definition': 'mean observed reward per transition since previous checkpoint',
        'includes_exploration': True, 'step_zero': 'NaN: no training transitions yet',
        'nonfinite_window': '-inf; failed seeds are not dropped', 'higher_is_better': True,
    }
