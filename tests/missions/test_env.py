"""MissionEnv and the ref physics: the physics agrees with the certificates.

- Kinematics per body kind (top speed, drift with the flow, no wheel
  slip, the fixed-wing's speed band and turning radius).
- Contact: a body never sinks into a wall, and never leaves the space
  its certificate says it can reach.
- Route replay: for every (variant, body) pair, a path planned on the
  certified reachable cells, driven by a plain controller, finds every
  goal the certificate counts (the fixed-wing is covered by the
  (x, y, theta) certificate instead).
- Mechanics: levels via portals, the glued seam, hazards, the dynamic
  phases of IceDrift, and the tether (the unwinding route reaches the
  goal; the naive one is held back).
- Determinism and spaces.
"""

from __future__ import annotations

import hashlib
import math
import zlib

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from routes import control, drive, plan

from topogym.missions import bodies as B
from topogym.missions import certify as C
from topogym.missions import variants as V
from topogym.missions.env import DISCRETE, MissionEnv
from topogym.missions.physics import BACKENDS, backend
from topogym.missions.physics.ref import Grid, RefBackend, sincos, wrap_angle

PAIRS = [(v.name, b.name) for v in V.all_variants() for b in v.bodies]


# -- trig ---------------------------------------------------------------------------


def test_sincos_matches_libm():
    xs = np.linspace(-60, 60, 20001)
    for x in xs:
        s, c = sincos(float(x))
        assert abs(s - math.sin(x)) < 4e-16 and abs(c - math.cos(x)) < 4e-16


def test_sincos_frozen_bits():
    """Bitwise values: a change here changes every ref trajectory."""
    out = b"".join(np.array(sincos(x * 0.37 - 20.0)).tobytes() for x in range(1000))
    assert hashlib.sha256(out).hexdigest()[:16] == SINCOS_DIGEST


SINCOS_DIGEST = "3ad72fb805e4f42f"


def test_wrap_angle():
    for th in (-7.0, -math.pi, 0.0, 3.0, math.pi, 9.5):
        w = wrap_angle(th)
        assert -math.pi <= w < math.pi and abs(math.sin(w) - math.sin(th)) < 1e-12


# -- kinematics (an empty, unbounded world) ------------------------------------------


def _free_run(body, action, n, flow=(0.0, 0.0), th=0.0):
    """``n`` decisions of ``action`` in open space; returns every state."""
    sim = RefBackend(body, 1e6, 1e6, False)
    open_ = Grid(np.full((4, 4), 1e3), 0.05, False)
    fl = (Grid(np.full((4, 4), flow[0]), 0.05, False), Grid(np.full((4, 4), flow[1]), 0.05, False))
    st = sim.reset_state(5e5, 5e5, th)
    out = []
    for _ in range(n):
        st, hit = sim.step(st, list(action), open_, fl)
        assert hit == 0
        out.append(st)
    return out


@pytest.mark.parametrize("body", [B.ROV, B.AUV, B.QUAD, B.DRONE, B.ROBOT, B.TRUCK, B.SCOUT,
                                  B.ROVER, B.HOPPER])
def test_full_thrust_settles_at_top_speed(body):
    act = [1.0] + [0.0] * (2 if body.kind == "thrusters" else 1)
    st = _free_run(body, act, 150)[-1]
    assert math.hypot(st[3], st[4]) == pytest.approx(body.speed, rel=1e-3)


@pytest.mark.parametrize("body", [B.RCS, B.TUG])
def test_vacuum_speed_cap(body):
    for st in _free_run(body, [1.0, 1.0, 0.0], 300):
        assert math.hypot(st[3], st[4]) <= body.speed * (1 + 1e-12)
    assert math.hypot(st[3], st[4]) == pytest.approx(body.speed)


@pytest.mark.parametrize("body", [B.ROV, B.AUV, B.QUAD])
def test_a_drifting_body_moves_with_the_flow(body):
    act = [0.0] * (3 if body.kind == "thrusters" else 2)
    st = _free_run(body, act, 200, flow=(0.7, -0.3), th=0.4)[-1]
    assert st[3] == pytest.approx(0.7, abs=2e-3) and st[4] == pytest.approx(-0.3, abs=2e-3)


def test_wheels_ignore_the_flow_and_do_not_slip():
    for st in _free_run(B.ROBOT, [1.0, 0.7], 100, flow=(0.7, 0.0)):
        x, y, th, vx, vy = st[:5]
        assert abs(-math.sin(th) * vx + math.cos(th) * vy) < 1e-12


def test_yaw_rate_limit():
    st = _free_run(B.ROBOT, [0.0, 1.0], 100)[-1]
    assert st[5] == pytest.approx(B.ROBOT.yaw_rate, rel=1e-3)


def test_fixedwing_speed_band_and_turn_radius():
    b = B.FIXEDWING
    rng = np.random.default_rng(0)
    xy, hd = [], []
    sim = RefBackend(b, 1e6, 1e6, False)
    open_ = Grid(np.full((4, 4), 1e3), 0.05, False)
    st = sim.reset_state(5e5, 5e5, 0.0)
    for _ in range(400):
        st, _ = sim.step(st, list(rng.uniform(-1, 1, 2)), open_)
        assert b.min_speed - 1e-9 <= st[6] <= b.speed + 1e-9
        xy.append(st[:2])
        hd.append(st[2])
    assert C.path_curvature(np.array(xy), np.unwrap(hd)) <= 1.01 / b.turn_radius   # chord error
    hard = _free_run(b, [-1.0, 1.0], 200)
    xs = np.array([s[0] for s in hard[100:]])
    radius = (xs.max() - xs.min()) / 2
    assert radius == pytest.approx(b.turn_radius, rel=0.02)


# -- contact and certified space ------------------------------------------------------


def _physics(name):
    """``name``, skipped where its extra is not installed."""
    marks = []
    if name != "ref":
        try:
            backend(name)
        except ImportError:
            marks = [pytest.mark.skip(reason=f"physics={name!r}: extra not installed")]
    return pytest.param(name, marks=marks, id=name)


@pytest.mark.parametrize("physics", [_physics(p) for p in BACKENDS])
@pytest.mark.parametrize("name,body", PAIRS)
def test_random_walk_stays_in_certified_space(name, body, physics):
    """Random actions for 600 decisions, on every backend: never inside a
    wall, never off the certified reachable space (one cell of
    rasterisation slack)."""
    env = MissionEnv(name, body, physics=physics)
    env.reset(seed=0)
    rng = np.random.default_rng(zlib.crc32((name + body).encode()))
    if not env._layer().reach.any():
        pytest.skip("the body cannot start here (certified: nothing reachable)")
    pad = [np.zeros_like(lay.reach) for lay in env.baked.phases[0]]
    for i, lay in enumerate(env.baked.phases[0]):
        m = lay.reach.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                m |= np.roll(np.roll(lay.reach, dy, 0), dx, 1)
        pad[i] = m
    hold = rng.uniform(-1, 1, env.action_space.shape)
    for t in range(600):
        if t % 8 == 0:
            hold = rng.uniform(-1, 1, env.action_space.shape)
        _, _, term, trunc, info = env.step(hold.astype(np.float32))
        x, y = info["position"]
        assert env._wall().sample(x, y) > env.body.r, (t, x, y)
        if not env.v.phases:
            iy, ix = int(y / 0.05), int(x / 0.05) % pad[0].shape[1]
            iy = min(iy, pad[0].shape[0] - 1)
            assert pad[env.level][iy, ix], (t, x, y, env.level)
        if term or trunc:
            break


# -- route replay -------------------------------------------------------------------


def _route_pairs():
    out = []
    for name, body in PAIRS:
        v = V.variant(name)
        if v.body(body).kind == "fixedwing" or v.tether is not None or v.phases:
            continue
        out.append((name, body))
    return out


@pytest.mark.parametrize("name,body", _route_pairs())
def test_routes_find_certified_goals(name, body):
    """Every goal the certificate counts is found by driving a planned route."""
    v = V.variant(name)
    reached, total, _, _ = C.reach(v, v.body(body))
    env = MissionEnv(name, body, reward_mode="none")
    env.reset()
    layers = list(v.goal_layers) + [0] * (total - len(v.goal_layers))
    found = 0
    for gi, (g, gl) in enumerate(zip(v.goals, layers)):
        gl = min(gl, env.levels - 1)
        if env.found[gi]:
            found += 1
            continue
        path = plan(env, env._state[:2], g, gl, env.level)
        if path is None:
            continue
        info = drive(env, path, 3000, stop=lambda i, gi=gi: env.found[gi])
        assert env.found[gi], (gi, info)
        found += 1
    assert found == reached


def test_seam_route_crosses_the_seam():
    env = MissionEnv("OrbitDebrisBand", "rcs", reward_mode="none")
    env.reset()
    path = plan(env, env._state[:2], env.v.goals[0])
    drive(env, path, 4000, stop=lambda i: env.found[0])
    assert env.found[0]
    xs = [p[0] for p in env.trail]
    assert any(abs(b - a) > env.baked.w / 2 for a, b in zip(xs[:-1], xs[1:]))


def test_level_switch_at_portal():
    env = MissionEnv("LavaLevels2", "rover", reward_mode="none")
    env.reset()
    path = plan(env, env._state[:2], env.v.goals[0], 1, 0)
    assert path is not None and {p[2] for p in path} == {0, 1}
    drive(env, path, 3000, stop=lambda i: env.found[0])
    assert env.found[0] and env.level == 1


def test_hazard_ends_the_episode():
    env = MissionEnv("LavaPits", "rover")
    env.reset()
    for _ in range(400):           # drive the first pit's way
        _, _, term, _, info = env.step(control(env, (5.2, 1.45)))
        if term:
            break
    assert info["hazard"] and term


# -- dynamic phases -----------------------------------------------------------------


@pytest.mark.parametrize("body", ["auv", "rov"])
def test_icedrift_open_then_sealed(body):
    env = MissionEnv("IceDrift", body, reward_mode="none")
    env.reset()
    path = plan(env, env._state[:2], env.v.goals[0])
    drive(env, path, 250, stop=lambda i: env.found[0])
    assert env.found[0] and env.phase == 0
    env.reset()
    for _ in range(int(2 * env.v.phase_time * 10) + 1):    # wait for the seal
        env.step(np.zeros(env.action_space.shape, np.float32))
    assert env.phase == 2
    assert plan(env, env._state[:2], env.v.goals[0], phase=2) is None


# -- tether -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["MineTether", "IceTether"])
def test_tether_start_is_legal(name):
    env = MissionEnv(name, V.variant(name).bodies[0].name)
    env.reset()
    assert 0 < env.tether_slack() < env.v.tether.length


@pytest.mark.parametrize("name", ["MineTether", "IceTether"])
def test_tether_naive_route_binds(name):
    """Driving the shortest route to the goal (the certificate's "naive"
    class) drags the tether round the wrong side: it binds short of the goal."""
    env = MissionEnv(name, V.variant(name).bodies[0].name, reward_mode="none")
    env.reset()
    path = plan(env, env._state[:2], env.v.goals[0], keep_clear=False)
    info = drive(env, path, 1500, stop=lambda i: env.found[0])
    assert not env.found[0] and info["tether_taut"]


@pytest.mark.parametrize("name", ["MineTether", "IceTether"])
def test_tether_unwinding_route_reaches(name):
    """Back along the laid tether to the anchor (it unwinds), then out:
    the goal is reached."""
    env = MissionEnv(name, V.variant(name).bodies[0].name, reward_mode="none")
    env.reset()
    t = env.v.tether
    back = []
    for a, b in zip(t.path[::-1][:-1], t.path[::-1][1:]):    # retrace the laid tether
        back += plan(env, a, b)
    drive(env, back, 2500, stop=lambda i: math.hypot(env._state[0] - t.anchor[0],
                                                     env._state[1] - t.anchor[1]) < 0.5)
    assert env.tether_slack() > 0.5 * t.length
    out = plan(env, env._state[:2], env.v.goals[0])
    drive(env, out, 2500, stop=lambda i: env.found[0])
    assert env.found[0]


# -- determinism and spaces ------------------------------------------------------------


def _rollout_digest(name, body, obs="lidar", actions="native", n=200):
    env = MissionEnv(name, body, obs_mode=obs, actions=actions)
    o, _ = env.reset(seed=0)
    h = hashlib.sha256(o.tobytes())
    rng = np.random.default_rng(1)
    for _ in range(n):
        o, r, term, trunc, _ = env.step(env.action_space.sample() if actions == "discrete"
                                        else rng.uniform(-1, 1, env.action_space.shape)
                                        .astype(np.float32))
        h.update(o.tobytes())
        h.update(np.array(env._state).tobytes())
        if term or trunc:
            o, _ = env.reset()
    return h.hexdigest()


def test_rollouts_repeat():
    assert _rollout_digest("MineGrid4", "robot") == _rollout_digest("MineGrid4", "robot")


@pytest.mark.parametrize("obs", ["lidar", "vector", "rgb"])
@pytest.mark.parametrize("actions", ["native", "discrete"])
def test_check_env(obs, actions):
    check_env(MissionEnv("CatwalkLevels2", "scout", obs_mode=obs, actions=actions),
              skip_render_check=True)


@pytest.mark.parametrize("name,body", PAIRS)
def test_observations_in_space(name, body):
    for obs in ("lidar", "vector", "rgb"):
        env = MissionEnv(name, body, obs_mode=obs)
        o, _ = env.reset()
        assert env.observation_space.contains(o), obs


def test_discrete_tables_match_native_dims():
    from topogym.missions.env import NATIVE_DIM
    for kind, table in DISCRETE.items():
        assert all(len(a) == NATIVE_DIM[kind] for a in table)


def _lidar_reference(env):
    """The lidar as first written (one numpy step for every ray at once):
    the optimised :meth:`MissionEnv.lidar` must match it bit for bit."""
    from topogym.missions import bake as bake_mod

    x, y, th = env._state[0], env._state[1], env._state[2]
    s, c = sincos(th)
    dx = env._ray_cs[:, 0] * c - env._ray_cs[:, 1] * s
    dy = env._ray_cs[:, 0] * s + env._ray_cs[:, 1] * c
    sense = env._layer().sense
    res = bake_mod.RES
    Hc, Wc = sense.shape
    tmax = np.full(env.n_rays, env.lidar_range)
    if not env.baked.wrap:
        with np.errstate(divide="ignore"):
            tx = np.where(dx > 0, (env.baked.w - x) / dx, np.where(dx < 0, -x / dx, np.inf))
        tmax = np.minimum(tmax, tx)
    with np.errstate(divide="ignore"):
        ty = np.where(dy > 0, (env.baked.h - y) / dy, np.where(dy < 0, -y / dy, np.inf))
    tmax = np.maximum(np.minimum(tmax, ty), 0.0)
    t = np.zeros(env.n_rays)
    live = np.ones(env.n_rays, bool)
    for _ in range(96):
        px, py = x + t * dx, y + t * dy
        ix = (px / res).astype(np.int64)
        ix = ix % Wc if env.baked.wrap else np.clip(ix, 0, Wc - 1)
        iy = np.clip((py / res).astype(np.int64), 0, Hc - 1)
        d = sense[iy, ix]
        live &= ~(d < res) & (t < tmax)
        if not live.any():
            break
        t = np.where(live, t + np.maximum(d - res, 0.5 * res), t)
    return np.minimum(t, tmax)


@pytest.mark.parametrize("name,body", PAIRS)
def test_lidar_matches_reference(name, body):
    """Random poses on every level and phase, near walls and in the open."""
    env = MissionEnv(name, body)
    env.reset()
    rng = np.random.default_rng(zlib.crc32(f"{name}-{body}".encode()))
    for _ in range(120):
        env.phase = int(rng.integers(len(env.baked.phases)))
        env.level = int(rng.integers(env.levels))
        env._state[0] = float(rng.uniform(0.0, env.baked.w))
        env._state[1] = float(rng.uniform(0.0, env.baked.h))
        env._state[2] = float(rng.uniform(-math.pi, math.pi))
        assert np.array_equal(env.lidar(), _lidar_reference(env))
