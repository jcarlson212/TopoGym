"""Conformance: the optional physics backends against ``ref``.

``ref`` is the benchmark of record; every other backend must agree with
it to a tolerance that depends on how it is built (see each backend's
module docstring). Skipped where a backend's extra is not installed.
The invariants every backend shares (never inside a wall, never off the
certified space) are in ``test_env.py``.

- ``jax`` is ``ref``'s equations compiled by XLA: positions agree to
  rounding (1e-9 m over 300 decisions), except the fixed-wing among
  obstacles, whose constant airspeed and hard contacts amplify rounding
  (held to 0.25 m), and every event (termination, truncation, level,
  hazard, goal) agrees. Batched steps equal single steps.
- ``mujoco`` integrates with MuJoCo and resolves contacts with its own
  solver, so it agrees with ``ref`` in free flight (until the first
  contact of either) and differs after.
"""

from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

from topogym.missions import variants as V
from topogym.missions.env import MissionEnv
from topogym.missions.physics import backend

PAIRS = [(v.name, b.name) for v in V.all_variants() for b in v.bodies]


def _available(name):
    try:
        backend(name)
        return True
    except ImportError:
        return False


needs_jax = pytest.mark.skipif(not _available("jax"), reason='needs "topogym[jax]"')
needs_mujoco = pytest.mark.skipif(not _available("mujoco"), reason='needs "topogym[mujoco]"')


def _actions(name, body, env, n):
    rng = np.random.default_rng(zlib.crc32(f"{name}-{body}".encode()))
    return rng.uniform(-1.0, 1.0, (n,) + env.action_space.shape).astype(np.float32)


def _events(info, term, trunc):
    return (term, trunc, info["level"], info["hazard"], info["goals_found"], info["phase"])


def test_unknown_backend():
    with pytest.raises(ValueError, match="unknown physics backend"):
        backend("bullet")


@needs_jax
@pytest.mark.parametrize("name,body", PAIRS)
def test_jax_follows_ref(name, body):
    ref = MissionEnv(name, body, obs_mode="vector")
    jx = MissionEnv(name, body, obs_mode="vector", physics="jax")
    ref.reset(), jx.reset()
    tol = 0.25 if ref.body.kind == "fixedwing" else 1e-9
    for a in _actions(name, body, ref, 300):
        _, r1, t1, u1, i1 = ref.step(a)
        _, r2, t2, u2, i2 = jx.step(a)
        dev = math.hypot(ref._state[0] - jx._state[0], ref._state[1] - jx._state[1])
        assert dev <= tol, (dev, ref.steps)
        assert r1 == r2 and _events(i1, t1, u1) == _events(i2, t2, u2), ref.steps
        if t1 or u1:
            break


@needs_jax
def test_jax_batch_matches_single_steps():
    env = MissionEnv("IceCurrent", "auv", physics="jax")
    env.reset()
    sim, wall = env.sim, env._wall()
    rng = np.random.default_rng(0)
    states = np.tile(np.asarray(env._state), (16, 1))
    states[:, 0] += rng.uniform(-0.3, 0.3, 16)
    acts = rng.uniform(-1, 1, (16, 2))
    got, contacts = sim.batch_step(states, acts, wall, env._flow)
    for i in range(16):
        want, c = sim.step(list(states[i]), list(acts[i]), wall, env._flow)
        np.testing.assert_allclose(np.asarray(got[i]), want, rtol=0, atol=1e-12)
        assert int(contacts[i]) == c


@needs_mujoco
@pytest.mark.parametrize("name,body", PAIRS)
def test_mujoco_follows_ref_in_free_flight(name, body):
    ref = MissionEnv(name, body, obs_mode="vector")
    mj = MissionEnv(name, body, obs_mode="vector", physics="mujoco")
    ref.reset(), mj.reset()
    steps = 0
    for a in _actions(name, body, ref, 300):
        ref.step(a)
        mj.step(a)
        if ref.contacts or mj.contacts or ref.taut or mj.taut or ref.level != mj.level:
            break
        steps += 1
        dev = math.hypot(ref._state[0] - mj._state[0], ref._state[1] - mj._state[1])
        assert dev <= 1e-9, (dev, steps)
        assert abs(ref._state[2] - mj._state[2]) <= 1e-9
