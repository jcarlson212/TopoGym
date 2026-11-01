"""Seeded parameter jitter for the mission variant builders.

Each builder in :mod:`~topogym.missions.variants` takes a :class:`Jitter`.
The canonical one (no generator) returns every default unchanged: a
delta of exactly ``0.0``, the default choice, the default seed. The
canonical worlds are therefore bit-identical to the published ones,
because a builder writes each jittered coordinate as its published
literal plus a delta. A seeded jitter draws from its generator, in
builder order.
"""

from __future__ import annotations

import numpy as np


class Jitter:
    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng

    @property
    def canonical(self) -> bool:
        return self.rng is None

    def d(self, half: float) -> float:
        """A delta in ``[-half, half]`` (``0.0`` when canonical)."""
        return 0.0 if self.rng is None else float(self.rng.uniform(-half, half))

    def pick(self, n: int, default: int) -> int:
        """An index in ``range(n)`` (``default`` when canonical)."""
        return default if self.rng is None else int(self.rng.integers(n))

    def perm(self, items):
        """A permutation of ``items`` (unchanged when canonical)."""
        items = list(items)
        return items if self.rng is None else [items[i] for i in self.rng.permutation(len(items))]

    def seed(self, default: int) -> int:
        """A generator seed for a clutter field (``default`` when canonical)."""
        return default if self.rng is None else int(self.rng.integers(2**31))


CANON = Jitter()
