"""Seeded worlds: canonical worlds untouched, every published seed certified.

- The canonical worlds (seed ``None``/``0``) are the ones 0.9.0
  published: ``canonical_variants.json`` fingerprints each variant's
  grids (world, hazards, second level, phases, footprints, flow: their
  occupancy and their values to 1e-6) and its data.
- A mirror certifies exactly like its original.
- Every seed in the published table reproduces the certificate its split
  row records, and the first test seed of every variant passes the full
  acceptance (certificate, margin rule, extended checks) again.
- Draws are deterministic, and the env builds the seeded world.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import pathlib

import numpy as np
import pytest

from topogym.missions import certify as C
from topogym.missions import procedural as P
from topogym.missions import variants as V
from topogym.missions.env import MissionEnv
from topogym.missions.grid import grid_points

HERE = pathlib.Path(__file__).resolve().parent
SPLITS = HERE.parents[1] / "docs" / "missions" / "splits"
NAMES = [v.name for v in V.all_variants()]


def _grid_bytes(a, xs):
    """A grid as the env uses it: the occupancy sign, and the values to 1e-6
    (numpy's hypot/sin/cos differ across platforms in the last bit)."""
    a = np.broadcast_to(np.asarray(a, float), xs.shape)
    return (a >= 0).tobytes() + np.round(a, 6).tobytes()


def _fingerprint(v):
    h = hashlib.sha256()
    xs, ys = grid_points(v.world.w, v.world.h, 0.05)
    world = v.world.sdf(xs, ys)
    grids = [world] + [f(xs, ys) for f in v.hazards]
    if v.level2:
        grids.append(v.level2(xs, ys))
    grids += [f(xs, ys) for shapes in v.phases for f in shapes]
    grids += [b.footprint(world, xs, ys) for b in v.bodies if b.footprint]
    if v.flow:
        grids += list(v.flow(xs, ys))
    for g in grids:
        h.update(_grid_bytes(g, xs))
    meta = [v.start, v.goals, v.goal_layers, v.goal_tol, v.portals, v.phase_time, v.props,
            v.world.wrap, v.world.border,
            [repr(dataclasses.replace(b, footprint=None)) for b in v.bodies],
            None if v.tether is None else (v.tether.length, v.tether.anchor, v.tether.path)]
    h.update(repr(meta).encode())
    return h.hexdigest()[:16]


def _rows():
    out = {}
    for split in ("tune", "train", "val", "test"):
        with open(SPLITS / f"{split}.csv") as f:
            for r in csv.DictReader(f):
                key = (r["variant"], int(r["seed"]), r["body"])
                out[key] = (int(r["goals_reached"]), int(r["goals"]), int(r["beta1"]),
                            int(r["sealed_pockets"]))
    return out


ROWS = _rows()


def test_canonical_worlds_are_unchanged():
    want = json.loads((HERE / "canonical_variants.json").read_text())
    got = {v.name: _fingerprint(v) for v in V.all_variants()}
    assert got == want
    assert all(V.variant(n, 0) is V.variant(n) for n in NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_mirrors_certify_like_the_original(name):
    v = V.variant(name)
    want = [C.reach(v, b) for b in v.bodies]
    for mx, my in ((True, False), (False, True), (True, True)):
        m = P.mirrored(v, mx, my)
        assert [C.reach(m, b) for b in m.bodies] == want, (mx, my)


def test_table_and_splits_agree():
    table = P._table()
    assert sorted(table) == sorted(NAMES)
    seeds = {(n, s) for n, s, _ in ROWS}
    assert seeds == {(n, s) for n, d in table.items() for s in d}
    for split, (first, n) in {"tune": (1000, 3), "train": (2000, 6), "val": (3000, 3),
                              "test": (4000, 3)}.items():
        for name in NAMES:
            assert {s for (v, s) in seeds if v == name and first <= s < first + 1000} == \
                set(range(first, first + n)), (split, name)


@pytest.mark.parametrize("name", NAMES)
def test_published_seeds_reproduce_their_certificates(name):
    for seed, a in P._table()[name].items():
        v = P.draw(name, seed, a)
        for b in v.bodies:
            assert C.reach(v, b) == ROWS[(name, seed, b.name)], (seed, b.name)


@pytest.mark.parametrize("name", NAMES)
def test_first_test_seed_passes_acceptance(name):
    """The full acceptance again (margin rule, extended checks), for one
    seed per variant; every seed's certificate is re-checked above."""
    assert P.accepts(name, P.draw(name, 4000, P._table()[name][4000]))


def test_draws_are_deterministic():
    for name in ("OrbitDecoys4", "RubbleVoids", "IceDrift", "MineTether"):
        assert _fingerprint(P.draw(name, 7, 0)) == _fingerprint(P.draw(name, 7, 0))
        assert _fingerprint(P.draw(name, 7, 0)) != _fingerprint(P.draw(name, 8, 0)) or \
            V.variant(name).tether is not None


def test_env_builds_the_seeded_world():
    env = MissionEnv("LavaStubs4", "rover", seed=4000)
    assert env.layout_seed == 4000
    assert env.certificate() == ROWS[("LavaStubs4", 4000, "rover")]
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    canon = MissionEnv("LavaStubs4", "rover")
    assert canon.layout_seed is None and canon.baked is not env.baked


@pytest.mark.parametrize("seed", [1.7, 1.0, True, False, "1"])
def test_non_integer_seed_is_rejected(seed):
    with pytest.raises(TypeError, match="seed must be an int"):
        MissionEnv("LavaStubs4", "rover", seed=seed)


def test_negative_seed_is_rejected():
    with pytest.raises(ValueError, match=">= 1"):
        MissionEnv("LavaStubs4", "rover", seed=-1)


def test_zero_and_numpy_seeds():
    assert MissionEnv("LavaStubs4", "rover", seed=0).layout_seed is None
    assert MissionEnv("LavaStubs4", "rover", seed=np.int64(4000)).layout_seed == 4000
