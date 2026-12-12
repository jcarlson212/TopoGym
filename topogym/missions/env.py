"""MissionEnv: one (variant, body) of 2DContinuousMissions as a gymnasium env.

Everything that makes a mission lives here, shared by every physics
backend: levels and portals, the glued seam, dynamic phases, hazards,
the tether, the flow field, goals, rewards and observations. A backend
only integrates the body against the current layer's walls.

Clock: one decision is 1/10 s (``spec.DECISION_FPS``) of physics.

Actions (``actions=``):

- ``"native"`` (default): ``Box([-1, 1]^k)`` per body kind; thrusters
  ``(surge, sway, yaw)``, torpedo and wheels ``(surge, yaw)``,
  fixed-wing ``(throttle, turn)``.
- ``"discrete"``: ``Discrete(n)``, a fixed table of motor primitives per
  kind (:data:`DISCRETE`).

Observations (``obs_mode=``):

- ``"lidar"`` (default): ``n_rays`` ranges (m, up to ``lidar_range``)
  to the boundary of the body's free space on its level (walls, drop-offs,
  hazards, the map edge), evenly spaced from straight ahead
  anticlockwise; then the body-frame velocity ``(u, v, w)``, the level,
  and the tether slack (m; -1 without a tether). Egocentric, no pose.
- ``"vector"``: ``(x, y, cos th, sin th, vx, vy, w, level, slack)``.
- ``"rgb"``: a ``64 x 64`` north-up top-down crop at 8 px/m centred on
  the body.

Rewards (``reward_mode=``): ``"sparse"`` (+1 per goal found; the
episode ends when all are found), ``"coverage"`` (+1 per new 0.25 m
cell of the certified reachable space), ``"none"``. Entering a hazard
ends the episode with no reward.

Worlds (``seed=``): ``None`` or ``0`` (default) is the variant's
canonical world; ``seed >= 1`` is a procedural instance of it, mirrored
and jittered, certified to keep every property of the variant (see
:mod:`topogym.missions.procedural`). :meth:`MissionEnv.certificate`
returns the world's certificate for the body.

Mechanics:

- **Levels.** The body starts on level 0. Within ``PORTAL_R`` of a
  portal, it switches level at the first point where it fits on the
  other level (the certificate's portal rule); it must leave the portal
  (``PORTAL_EXIT``) before switching back. Bodies with ``levels=False``
  stay on level 0.
- **Phases.** Phase ``k`` holds from ``k * phase_time`` seconds; the last
  one stays. A body caught by moving geometry is pushed out.
- **Tether.** See :mod:`topogym.missions.rope`.
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from topogym.missions import bake as bake_mod
from topogym.missions import certify
from topogym.missions.physics import backend as get_backend
from topogym.missions.physics.ref import DT, SUBSTEPS, Grid, sincos
from topogym.missions.rope import Rope
from topogym.missions.variants import variant as get_variant

OBS_MODES = ("lidar", "vector", "rgb")
ACTION_MODES = ("native", "discrete")
REWARD_MODES = ("sparse", "coverage", "none")
PORTAL_R, PORTAL_EXIT = certify.PORTAL_R, 0.6
#: Decision horizon per mission (decisions of 0.1 s).
HORIZON = {"orbital": 2000}
DEFAULT_HORIZON = 1000

#: Discrete motor primitives per body kind (native action vectors).
DISCRETE = {
    "thrusters": ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1),
                  (0, 0, -1)),
    "torpedo": ((0, 0), (1, 0), (-1, 0), (1, 1), (1, -1), (0, 1), (0, -1)),
    "wheels": ((0, 0), (1, 0), (-1, 0), (1, 1), (1, -1), (0, 1), (0, -1)),
    "fixedwing": ((-1, 0), (1, 0), (-1, 1), (-1, -1), (1, 1), (1, -1)),
}
NATIVE_DIM = {"thrusters": 3, "torpedo": 2, "wheels": 2, "fixedwing": 2}

#: Lidar sphere-tracing step cap, and the live-ray count below which the
#: remaining rays are finished one at a time.
LIDAR_ITERS, LIDAR_TAIL = 96, 12

RGB_SIZE, RGB_PPM = 64, 8.0
_COL = {"free": (232, 228, 218), "wall": (52, 56, 66), "hazard": (196, 72, 40),
        "goal": (40, 160, 90), "found": (150, 200, 160), "body": (30, 110, 220),
        "rope": (220, 170, 40), "trail": (120, 160, 230)}

_GRIDS: dict = {}


def _check_seed(seed: object) -> int | None:
    """The world seed as an ``int`` (``None`` for the canonical world).

    ``None`` and ``0`` mean the canonical world and ``n >= 1`` a
    procedural one. Anything else is rejected rather than coerced: a
    float or bool seed from a config file would otherwise land silently
    on a different world than the one meant.
    """
    if seed is None:
        return None
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int (None or 0 for the canonical world, "
                        f">= 1 for a procedural one); got {seed!r}")
    if seed < 0:
        raise ValueError(f"seed must be None, 0 (the canonical world) or >= 1 "
                         f"(a procedural one); got {seed}")
    return int(seed) or None


def _grid(baked: Any, key: object, a: np.ndarray) -> Grid:
    k = (baked.name, baked.body.name, baked.seed, key)
    if k not in _GRIDS:
        _GRIDS[k] = Grid(a, bake_mod.RES, baked.wrap)
    return _GRIDS[k]


class MissionEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, variant: str, body: str, obs_mode: str = "lidar", actions: str = "native",
                 reward_mode: str = "sparse", physics: str = "ref", n_rays: int = 64,
                 lidar_range: float = 6.0, max_steps: int | None = None,
                 render_mode: str | None = None, seed: int | None = None):
        if obs_mode not in OBS_MODES:
            raise ValueError(f"unknown obs_mode {obs_mode!r}; expected one of {OBS_MODES}")
        if actions not in ACTION_MODES:
            raise ValueError(f"unknown actions {actions!r}; expected one of {ACTION_MODES}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"unknown reward_mode {reward_mode!r}; expected one of "
                             f"{REWARD_MODES}")
        self.layout_seed = _check_seed(seed)
        self.v = get_variant(variant, self.layout_seed)
        self.baked = bake_mod.bake(variant, body, self.layout_seed)
        self.body = self.baked.body
        self.obs_mode, self.action_mode, self.reward_mode = obs_mode, actions, reward_mode
        self.physics = physics
        self.sim = get_backend(physics)(self.body, self.baked.w, self.baked.h, self.baked.wrap)
        self.n_rays, self.lidar_range = int(n_rays), float(lidar_range)
        self.max_steps = max_steps or HORIZON.get(self.v.mission, DEFAULT_HORIZON)
        self.render_mode = render_mode
        self.levels = len(self.baked.phases[0])
        if hasattr(self.sim, "bind"):    # backends that build their own model of the walls
            self.sim.bind(self.baked, {(p, lv): self._wall(p, lv)
                                       for p in range(len(self.baked.phases))
                                       for lv in range(self.levels)})
        self._flow = None
        if self.baked.flow is not None:
            self._flow = (_grid(self.baked, "fx", self.baked.flow[0]),
                          _grid(self.baked, "fy", self.baked.flow[1]))
        ang = [2.0 * math.pi * i / self.n_rays for i in range(self.n_rays)]
        self._ray_cs = np.array([sincos(a)[::-1] for a in ang])        # (cos, sin) per ray

        kind = self.body.kind
        if actions == "native":
            self.action_space = spaces.Box(-1.0, 1.0, (NATIVE_DIM[kind],), np.float32)
        else:
            self.action_space = spaces.Discrete(len(DISCRETE[kind]))
        top = max(self.levels - 1, 1)   # a [0, 0] level bound trips gymnasium's checker
        if obs_mode == "lidar":
            n = self.n_rays
            low = np.r_[np.zeros(n), np.full(3, -np.inf), 0.0, -1.0].astype(np.float32)
            high = np.r_[np.full(n, self.lidar_range), np.full(3, np.inf),
                         top, np.inf].astype(np.float32)
            self.observation_space = spaces.Box(low, high, dtype=np.float32)
        elif obs_mode == "vector":
            low = np.array([0, 0, -1, -1, -np.inf, -np.inf, -np.inf, 0, -1], np.float32)
            high = np.array([self.baked.w, self.baked.h, 1, 1, np.inf, np.inf, np.inf,
                             top, np.inf], np.float32)
            self.observation_space = spaces.Box(low, high, dtype=np.float32)
        else:
            self.observation_space = spaces.Box(0, 255, (RGB_SIZE, RGB_SIZE, 3), np.uint8)
        self._state: Any = None  # (x, y, th, vx, vy, w, level) after reset()

    def certificate(self) -> tuple[int, int, int, int]:
        """``(goals reached, goals, beta1, sealed pockets)`` of this world for this body."""
        return certify.reach(self.v, self.body)

    # -- layers ---------------------------------------------------------------------

    def _layer(self) -> Any:
        return self.baked.phases[self.phase][self.level]

    def _wall(self, phase: int | None = None, level: int | None = None) -> Grid:
        p = self.phase if phase is None else phase
        lv = self.level if level is None else level
        return _grid(self.baked, ("wall", p, lv), self.baked.phases[p][lv].wall)

    def _hazard(self) -> Grid | None:
        hz = self.baked.phases[self.phase][0].hazard
        return None if hz is None or self.level else _grid(self.baked, ("hz", self.phase), hz)

    # -- gym API --------------------------------------------------------------------

    def reset(self, *, seed: int | None = None,
              options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        x, y, th = self.v.start
        self._state = self.sim.reset_state(x, y, th)
        self.level, self.phase, self.steps = 0, 0, 0
        self._in_portal = self._near_portal(x, y)
        self.found = [False] * len(self.v.goals)
        self.contacts, self.taut, self.hazard = 0, False, False
        self.rope = None
        if self.v.tether is not None:
            t = self.v.tether
            self.rope = Rope(self.baked.rope, bake_mod.RES, t.anchor, t.length, bake_mod.ROPE_CLEAR)
            self.rope.lay(list(t.path))
        self._visited = [np.zeros(c.shape, bool) for c in self.baked.cover]
        self._cover_total = int(sum(c.sum() for c in self.baked.cover))
        self._visit()
        self.trail = [(x, y)]
        return self._obs(), self._info()

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        act = self._native(action)
        x0, y0 = self._state[0], self._state[1]
        st, self.contacts = self.sim.step(self._state, act, self._wall(), self._flow)
        self.steps += 1
        self.taut = False
        if self.rope is not None:
            self.rope.move((x0, y0), (st[0], st[1]))
            x, y, vx, vy, self.taut = self.rope.constrain(st[0], st[1], st[3], st[4])
            if self.taut:
                x, y, vx, vy, hit = self.sim.contact(x, y, vx, vy, self._wall())
                st[0], st[1], st[3], st[4] = x, y, vx, vy
        if self.v.phases:
            phase = min(int(self.steps * SUBSTEPS * DT / self.v.phase_time + 1e-9),
                        len(self.v.phases) - 1)
            if phase != self.phase:
                self.phase = phase
                x, y, vx, vy, _ = self.sim.contact(st[0], st[1], st[3], st[4], self._wall())
                st[0], st[1], st[3], st[4] = x, y, vx, vy
        self._state = st
        self._portal()
        self.trail.append((st[0], st[1]))

        reward, terminated = 0.0, False
        hz = self._hazard()
        if hz is not None and hz.sample(st[0], st[1]) < self.body.r:
            self.hazard, terminated = True, True
        new_cells = self._visit()
        if not terminated:
            new_goals = self._goals()
            if self.reward_mode == "sparse":
                reward = float(new_goals)
                terminated = all(self.found)
            elif self.reward_mode == "coverage":
                reward = float(new_cells)
        truncated = self.steps >= self.max_steps and not terminated
        return self._obs(), reward, terminated, truncated, self._info()

    # -- mechanics ------------------------------------------------------------------

    def _native(self, action: Any) -> list[float]:
        kind = self.body.kind
        if self.action_mode == "discrete":
            return [float(a) for a in DISCRETE[kind][int(action)]]
        a = np.asarray(action, np.float64).reshape(-1)
        if a.shape != (NATIVE_DIM[kind],):
            raise ValueError(f"expected an action of shape ({NATIVE_DIM[kind]},), got {a.shape}")
        return [min(max(float(c), -1.0), 1.0) for c in a]

    def _near_portal(self, x: float, y: float, radius: float = PORTAL_R) -> bool:
        return any((x - px) ** 2 + (y - py) ** 2 <= radius * radius
                   for px, py in self.v.portals)

    def _portal(self) -> None:
        """Switch level once per portal visit, at the first point within
        ``PORTAL_R`` where the body fits on the other level."""
        if self.levels < 2:
            return
        x, y = self._state[0], self._state[1]
        if self._in_portal:
            self._in_portal = self._near_portal(x, y, PORTAL_EXIT)
            return
        if self._near_portal(x, y):
            other = 1 - self.level
            if self._wall(level=other).sample(x, y) > self.body.r:
                self.level = other
                self._state[3] = self._state[4] = 0.0
                self._in_portal = True

    def _goals(self) -> int:
        x, y = self._state[0], self._state[1]
        layers = list(self.v.goal_layers) + [0] * (len(self.v.goals) - len(self.v.goal_layers))
        tol2 = self.v.goal_tol * self.v.goal_tol
        new = 0
        for i, ((gx, gy), gl) in enumerate(zip(self.v.goals, layers)):
            if self.found[i] or min(gl, self.levels - 1) != self.level:
                continue
            dx = gx - x
            if self.baked.wrap:
                dx -= self.baked.w * math.floor(dx / self.baked.w + 0.5)
            if dx * dx + (gy - y) ** 2 <= tol2:
                self.found[i] = True
                new += 1
        return new

    def _visit(self) -> int:
        k = bake_mod.RES * bake_mod.COVER_CELLS
        cover = self.baked.cover[self.level]
        i = min(int(self._state[1] / k), cover.shape[0] - 1)
        j = min(int(self._state[0] / k), cover.shape[1] - 1)
        seen = self._visited[self.level]
        if cover[i, j] and not seen[i, j]:
            seen[i, j] = True
            return 1
        return 0

    def tether_slack(self) -> float:
        if self.rope is None:
            return -1.0
        return self.rope.L - self.rope.length((self._state[0], self._state[1]))

    # -- observations ----------------------------------------------------------------

    def lidar(self) -> np.ndarray:
        """Ranges (m) along the rays, by sphere tracing the sense grid."""
        x, y, th = self._state[0], self._state[1], self._state[2]
        s, c = sincos(th)
        dx = self._ray_cs[:, 0] * c - self._ray_cs[:, 1] * s
        dy = self._ray_cs[:, 0] * s + self._ray_cs[:, 1] * c
        sense = self._layer().sense
        res = bake_mod.RES
        Hc, Wc = sense.shape
        rng = self.lidar_range
        tmax = np.full(self.n_rays, rng)
        if not self.baked.wrap:
            with np.errstate(divide="ignore"):
                tx = np.where(dx > 0, (self.baked.w - x) / dx, np.where(dx < 0, -x / dx, np.inf))
            tmax = np.minimum(tmax, tx)
        with np.errstate(divide="ignore"):
            ty = np.where(dy > 0, (self.baked.h - y) / dy, np.where(dy < 0, -y / dy, np.inf))
        tmax = np.maximum(np.minimum(tmax, ty), 0.0)
        # Each ray marches t <- t + max(d - res, res / 2) until it hits (d < res), passes
        # tmax, or has taken LIDAR_ITERS steps. Finished rays are dropped from the
        # arrays, and the last few are finished one at a time in plain floats: the
        # same IEEE operations in the same order, so the ranges are bit-identical.
        t = np.zeros(self.n_rays)
        idx = np.arange(self.n_rays)
        tl, dxl, dyl, tml = t, dx, dy, tmax
        wrap, half = self.baked.wrap, 0.5 * res
        k = 0
        while k < LIDAR_ITERS and len(idx) > LIDAR_TAIL:
            ix = ((x + tl * dxl) / res).astype(np.int64)
            ix = ix % Wc if wrap else np.minimum(np.maximum(ix, 0), Wc - 1)
            iy = np.minimum(np.maximum(((y + tl * dyl) / res).astype(np.int64), 0), Hc - 1)
            d = sense[iy, ix]
            live = (d >= res) & (tl < tml)
            k += 1
            if not live.all():
                t[idx] = tl
                idx, tl, dxl, dyl, tml, d = (idx[live], tl[live], dxl[live], dyl[live],
                                            tml[live], d[live])
            tl = tl + np.maximum(d - res, half)
        t[idx] = tl
        if k < LIDAR_ITERS:
            rows = self._layer_rows()
            for j in idx.tolist():
                tj, dxj, dyj, tm = float(t[j]), float(dx[j]), float(dy[j]), float(tmax[j])
                for _ in range(k, LIDAR_ITERS):
                    ix = int((x + tj * dxj) / res)
                    ix = ix % Wc if wrap else min(max(ix, 0), Wc - 1)
                    iy = min(max(int((y + tj * dyj) / res), 0), Hc - 1)
                    d = rows[iy][ix]
                    if not (d >= res and tj < tm):
                        break
                    tj = tj + max(d - res, half)
                t[j] = tj
        return np.minimum(t, tmax)

    def _layer_rows(self) -> list:
        """The current layer's sense grid as nested lists (fast scalar lookups)."""
        key = (self.baked.name, self.baked.body.name, self.baked.seed, "rows", self.phase,
               self.level)
        if key not in _GRIDS:
            _GRIDS[key] = self._layer().sense.tolist()
        return _GRIDS[key]

    def _obs(self) -> np.ndarray:
        x, y, th, vx, vy, w, _ = self._state
        level = float(self.level)
        slack = self.tether_slack()
        if self.obs_mode == "rgb":
            return self._rgb_crop()
        s, c = sincos(th)
        if self.obs_mode == "vector":
            return np.array([x, y, c, s, vx, vy, w, level, slack], np.float32)
        u, v = c * vx + s * vy, -s * vx + c * vy
        return np.r_[self.lidar(), u, v, w, level, slack].astype(np.float32)

    def _info(self) -> dict:
        x, y, th = self._state[0], self._state[1], self._state[2]
        return {
            "position": (x, y), "heading": th, "level": self.level, "phase": self.phase,
            "steps": self.steps, "contact": self.contacts, "hazard": self.hazard,
            "goals_found": int(sum(self.found)), "goals": len(self.found),
            "coverage": sum(int(m.sum()) for m in self._visited) / max(1, self._cover_total),
            "tether_slack": self.tether_slack(), "tether_taut": self.taut,
            "physics_backend": self.physics,
        }

    # -- rendering --------------------------------------------------------------------

    def _paint(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Colours of world points (arrays) on the body's current layer."""
        layer = self._layer()
        res = bake_mod.RES
        Hc, Wc = layer.wall.shape
        ix = (px / res).astype(np.int64)
        ix = ix % Wc if self.baked.wrap else ix
        iy = (py / res).astype(np.int64)
        inside = (iy >= 0) & (iy < Hc) & (ix >= 0) & (ix < Wc)
        ixc, iyc = np.clip(ix, 0, Wc - 1), np.clip(iy, 0, Hc - 1)
        img = np.empty(px.shape + (3,), np.uint8)
        img[:] = _COL["wall"]
        free = inside & (layer.wall[iyc, ixc] > 0)
        img[free] = _COL["free"]
        if layer.hazard is not None and self.level == 0:
            img[inside & (layer.hazard[iyc, ixc] < 0)] = _COL["hazard"]
        layers = list(self.v.goal_layers) + [0] * (len(self.v.goals) - len(self.v.goal_layers))
        for (gx, gy), gl, f in zip(self.v.goals, layers, self.found):
            if min(gl, self.levels - 1) == self.level:
                g = (px - gx) ** 2 + (py - gy) ** 2 <= self.v.goal_tol ** 2
                img[g] = _COL["found" if f else "goal"]
        return img

    def _rgb_crop(self) -> np.ndarray:
        x, y = self._state[0], self._state[1]
        k = (np.arange(RGB_SIZE) + 0.5 - RGB_SIZE / 2) / RGB_PPM
        py, px = np.meshgrid(y + k, x + k, indexing="ij")
        img = self._paint(px, py)
        body = (px - x) ** 2 + (py - y) ** 2 <= self.body.r ** 2
        img[body] = _COL["body"]
        return img

    def render(self) -> np.ndarray | None:  # type: ignore[override, unused-ignore]
        if self.render_mode != "rgb_array" or self._state is None:
            return None
        ppm = 40.0
        Wp, Hp = int(self.baked.w * ppm), int(self.baked.h * ppm)
        py, px = np.meshgrid((np.arange(Hp) + 0.5) / ppm, (np.arange(Wp) + 0.5) / ppm,
                             indexing="ij")
        img = self._paint(px, py)
        for tx, ty in self.trail[::2]:
            i, j = int(ty * ppm), int(tx * ppm)
            img[max(0, i - 1):i + 1, max(0, j - 1):j + 1] = _COL["trail"]
        if self.rope is not None:
            pts = list(self.rope.verts) + [(self._state[0], self._state[1])]
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                n = max(2, int(math.sqrt((bx - ax) ** 2 + (by - ay) ** 2) * ppm))
                t = np.linspace(0, 1, n)
                ii = np.clip(((ay + t * (by - ay)) * ppm).astype(int), 0, Hp - 1)
                jj = np.clip(((ax + t * (bx - ax)) * ppm).astype(int), 0, Wp - 1)
                img[ii, jj] = _COL["rope"]
        x, y, th = self._state[0], self._state[1], self._state[2]
        body = (px - x) ** 2 + (py - y) ** 2 <= self.body.r ** 2
        img[body] = _COL["body"]
        s, c = sincos(th)
        t = np.linspace(0, self.body.r * 1.6, 12)
        ii = np.clip(((y + t * s) * ppm).astype(int), 0, Hp - 1)
        jj = np.clip(((x + t * c) * ppm).astype(int), 0, Wp - 1)
        img[ii, jj] = (255, 255, 255)
        return img
