"""Seeded worlds: procedural instances of the mission variants, certified per seed.

``variant(name, seed)`` for ``seed >= 1`` draws a new world from the
variant's family; ``seed`` ``None`` or ``0`` is the canonical (published)
world. A draw has two parts, both from a generator seeded by
``(variant, seed, attempt)``:

1. **A symmetry**: one of the four mirror images of the map (none,
   left-right, up-down, both). The map's cell grid is symmetric, so a
   mirror certifies exactly like its original.
2. **Jittered parameters**: each builder in
   :mod:`~topogym.missions.variants` moves its coupled geometry within
   ranges (a module with its goal, a spur with its bridge and gauge),
   chooses which decoy is real, and reseeds its clutter. The two tether
   variants vary by symmetry only, because their laid tether is part of
   the design.

A draw is **accepted** only if every body certifies as it does in the
canonical world: the same goals reached and the same sealed pockets,
the same β₁ (clutter fields, where β₁ counts incidental loops, need
β₁ ≥ 1 where the canonical has loops), the margin rule, and the
variant's extended checks (the fixed-wing's turning certificate agrees
with its footprint, ForestCorridor stays irreversible for it, IceDrift
seals in its last phase, a current or wind keeps the return slower).
Otherwise the next attempt is drawn. So the declared topology of the
variant holds for every seed, and the seed's own certificate is what
the env reports.
"""

from __future__ import annotations

import json
import math
import zlib
from dataclasses import replace
from functools import cache
from importlib import resources

import numpy as np

from topogym.missions import certify
from topogym.missions import variants as V
from topogym.missions.jitter import Jitter

#: Variants whose beta1 counts incidental loops in a clutter field.
CLUTTER = frozenset({"RubbleVoids", "RubbleThermal3", "RubbleWind", "OrbitDebrisBand"})
#: Draws tried per seed before giving up (a variant whose ranges are too wide).
MAX_ATTEMPTS = 64


# -- symmetry ---------------------------------------------------------------------


def mirrored(v: V.Variant, mx: bool, my: bool) -> V.Variant:
    """``v`` reflected left-right (``mx``) and/or up-down (``my``)."""
    if not (mx or my):
        return v
    W, H = v.world.w, v.world.h
    sx, sy = (-1.0 if mx else 1.0), (-1.0 if my else 1.0)

    def pt(p):
        x, y = p[0], p[1]
        return ((W - x) if mx else x, (H - y) if my else y)

    def field(f):
        return lambda px, py: f(*pt((px, py)))

    def heading(th):
        return math.atan2(sy * math.sin(th), sx * math.cos(th))

    world = replace(v.world, shapes=[field(f) for f in v.world.shapes])
    bodies = [b if b.footprint is None else
              replace(b, footprint=(lambda fp: lambda d, px, py: fp(d, *pt((px, py))))(b.footprint))
              for b in v.bodies]
    flow = None
    if v.flow is not None:
        def flow(px, py, f=v.flow):
            fx, fy = f(*pt((px, py)))
            return sx * np.asarray(fx, float), sy * np.asarray(fy, float)
    tether = None
    if v.tether is not None:
        tether = V.Tether(v.tether.length, pt(v.tether.anchor),
                          tuple(pt(p) for p in v.tether.path))
    return replace(
        v, world=world, bodies=bodies,
        start=pt(v.start) + (heading(v.start[2]),),
        goals=[pt(g) for g in v.goals],
        hazards=[field(f) for f in v.hazards],
        level2=None if v.level2 is None else field(v.level2),
        portals=[pt(p) for p in v.portals],
        tether=tether,
        phases=[[field(f) for f in shapes] for shapes in v.phases],
        flow=flow)


# -- drawing and acceptance ----------------------------------------------------------


def draw(name: str, seed: int, attempt: int) -> V.Variant:
    """One candidate world for ``(name, seed)``: uncertified."""
    rng = np.random.default_rng([zlib.crc32(name.encode()), int(seed), int(attempt)])
    o = int(rng.integers(4))
    v = V.variant(name)
    if v.tether is None:
        built = V._BUILDERS[v.mission](Jitter(rng))
        v = next(c for c in built if c.name == name)
    return mirrored(v, bool(o & 1), bool(o & 2))


@cache
def _canonical(name):
    v = V.variant(name)
    return {b.name: certify.reach(v, b) for b in v.bodies}


def accepts(name: str, v: V.Variant) -> bool:
    """Whether ``v`` keeps every certified property of variant ``name``."""
    canon = _canonical(name)
    for b in v.bodies:
        got, want = certify.reach(v, b), canon[b.name]
        if got[:2] != want[:2] or got[3] != want[3]:
            return False
        if name in CLUTTER:
            if (got[2] >= 1) != (want[2] >= 1):
                return False
        elif got[2] != want[2]:
            return False
    for b in v.bodies:
        if certify.margin(v, b):
            return False
    for b in v.bodies:
        if b.kind == "fixedwing":
            t = certify.turning(v, b)
            if t["strict"][:2] != t["loose"][:2] or t["strict"][0] != canon[b.name][0]:
                return False
    if name == "ForestCorridor":
        b = v.body("fixedwing")
        t = certify.turning(v, b, start_th=v.start[2])
        if t["strict"][0] != 1 or min(t["strict"][2], t["loose"][2]) <= 0.5:
            return False
    if v.phases:
        want = [{k: c[0] for k, c in p.items()} for p in certify.phases(V.variant(name))]
        if [{k: c[0] for k, c in p.items()} for p in certify.phases(v)] != want:
            return False
    if v.flow is not None:
        for b in v.bodies:
            there, back, still = certify.directed(v, b)
            if there is None or back is None or back / there <= 1.5 or there >= still:
                return False
    return True


@cache
def attempt_of(name: str, seed: int) -> int:
    """The first accepted attempt for ``(name, seed)``."""
    for a in range(MAX_ATTEMPTS):
        if accepts(name, draw(name, seed, a)):
            return a
    raise RuntimeError(f"{name}: no accepted world for seed {seed} in {MAX_ATTEMPTS} draws")


@cache
def _table():
    """The published seed table: ``{variant: {seed: accepted attempt}}``
    (``scripts/generate_mission_seeds.py``)."""
    try:
        text = resources.files("topogym.missions").joinpath("seeds.json").read_text()
    except FileNotFoundError:
        return {}
    return {k: {int(s): a for s, a in v.items()} for k, v in json.loads(text).items()}


@cache
def instance(name: str, seed: int) -> V.Variant:
    """The certified world for ``(name, seed)``. A seed in the published
    table loads its recorded draw (the tests re-certify every one); any
    other seed is searched and certified here, which takes seconds."""
    if not seed:
        return V.variant(name)
    a = _table().get(name, {}).get(int(seed))
    return draw(name, seed, attempt_of(name, seed) if a is None else a)
