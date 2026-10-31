"""Route replay for the mission env tests: plan on the certified grid, drive the body.

``plan`` finds a path on the body's certified reachable cells (both
levels, joined at portals, across the glued seam), preferring cells
away from walls. ``drive`` follows it with a simple controller per body
kind and returns the env's final info. These are test tools, not
baselines: they exist to show that the physics lets a body reach what
its certificate says it can.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from topogym.missions import bake as bake_mod
from topogym.missions.env import PORTAL_R

RES = bake_mod.RES
_N8 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]


def _cell(x, y):
    return int(y / RES), int(x / RES)


def _nearest(mask, x, y, tol):
    yy, xx = np.nonzero(mask)
    if not len(yy):
        return None
    d = ((xx + 0.5) * RES - x) ** 2 + ((yy + 0.5) * RES - y) ** 2
    k = int(np.argmin(d))
    return (int(yy[k]), int(xx[k])) if d[k] <= tol * tol else None


def plan(env, src, goal, goal_level=0, src_level=0, phase=0, keep_clear=True):
    """Waypoints ``[(x, y, level)]`` from ``src`` to ``goal``, or None.
    ``keep_clear`` prefers cells away from walls; without it the path is
    the plain shortest one."""
    k = env.baked
    layers = k.phases[phase]
    r = env.body.r
    reach = [lay.reach for lay in layers]
    clear = [lay.sense for lay in layers]       # walls and hazards
    Hc, Wc = reach[0].shape
    s = _nearest(reach[src_level], src[0], src[1], 1.0)
    g = _nearest(reach[goal_level], goal[0], goal[1], env.v.goal_tol)
    if s is None or g is None:
        return None
    portals = set()      # cells near a portal where the body fits on both levels
    if len(layers) > 1:
        both = reach[0] & reach[1]
        for px, py in env.v.portals:
            yy, xx = np.nonzero(both)
            d = ((xx + 0.5) * RES - px) ** 2 + ((yy + 0.5) * RES - py) ** 2
            near = d <= (0.8 * PORTAL_R) ** 2
            portals |= {(int(y), int(x)) for y, x in zip(yy[near], xx[near])}
    start, target = (src_level,) + s, (goal_level,) + g
    dist, prev, pq = {start: 0.0}, {}, [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == target:
            break
        if d > dist[u]:
            continue
        lv, y, x = u
        nbrs = []
        for dy, dx in _N8:
            yy, xx = y + dy, x + dx
            if k.wrap:
                xx %= Wc
            if 0 <= yy < Hc and 0 <= xx < Wc and reach[lv][yy, xx]:
                c = clear[lv][yy, xx]
                pen = 1.0 + 4.0 * max(0.0, (r + 0.3 - c) / 0.3) if keep_clear else 1.0
                nbrs.append(((lv, yy, xx), RES * math.hypot(dy, dx) * pen))
        if (y, x) in portals:
            nbrs.append(((1 - lv, y, x), 0.0))
        for v, c in nbrs:
            nd = d + c
            if nd < dist.get(v, 1e18):
                dist[v], prev[v] = nd, u
                heapq.heappush(pq, (nd, v))
    if target not in dist:
        return None
    path = [target]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return [((x + 0.5) * RES, (y + 0.5) * RES, lv) for lv, y, x in reversed(path)]


def _wrap_dx(env, dx):
    if env.baked.wrap:
        dx -= env.baked.w * math.floor(dx / env.baked.w + 0.5)
    return dx


def control(env, target, frac=0.6):
    """A native action steering the body towards ``target`` (x, y)."""
    b = env.body
    x, y, th, vx, vy, w, _ = env._state
    dx, dy = _wrap_dx(env, target[0] - x), target[1] - y
    dist = math.hypot(dx, dy)
    c, s = math.cos(th), math.sin(th)
    if b.kind == "thrusters":
        v_cap = frac * b.speed
        vdx, vdy = (dx, dy) if dist < 1e-9 else (v_cap * dx / dist, v_cap * dy / dist)
        fx = fy = 0.0
        if env._flow is not None:
            fx, fy = env._flow[0].sample(x, y), env._flow[1].sample(x, y)
        k = 0.0 if b.medium == "vacuum" else b.accel / b.speed
        ax = k * (vdx - fx) + 2.0 * (vdx - vx)
        ay = k * (vdy - fy) + 2.0 * (vdy - vy)
        au, av = (c * ax + s * ay) / b.accel, (-s * ax + c * ay) / b.accel
        return np.clip([au, av, -0.5 * w / b.yaw_rate], -1, 1)
    aim = math.atan2(dy, dx)
    if b.kind == "torpedo" and env._flow is not None and dist > 1e-9:
        # crab: point the nose along the water-relative velocity needed
        fx, fy = env._flow[0].sample(x, y), env._flow[1].sample(x, y)
        ex, ey = dx / dist, dy / dist
        g = max(frac * b.speed, fx * ex + fy * ey)      # ride a helpful current
        wx, wy = g * ex - fx, g * ey - fy
        aim = math.atan2(wy, wx)
        err = (aim - th + math.pi) % (2 * math.pi) - math.pi
        surge = min(1.0, math.hypot(wx, wy) / b.speed) * max(0.0, math.cos(err))
        return np.array([surge, float(np.clip(2.5 * err / b.yaw_rate, -1, 1))])
    err = aim - th
    err = (err + math.pi) % (2 * math.pi) - math.pi
    if b.kind == "fixedwing":
        return np.array([-1.0, float(np.clip(3.0 * err, -1, 1))])
    turn = float(np.clip(2.5 * err / b.yaw_rate, -1, 1))
    surge = frac * max(0.0, math.cos(err)) if abs(err) < 0.8 else 0.0
    return np.array([surge, turn])


def drive(env, path, budget, lookahead=0.45, stop=None):
    """Follow ``path`` until ``stop(info)`` or the budget; returns the last info."""
    i = 0
    info = env._info()
    for _ in range(budget):
        x, y = env._state[0], env._state[1]
        lv = env.level
        # the closest waypoint on this level, searching forward only
        while i < len(path) - 1 and path[i][2] != lv and any(p[2] == lv for p in path[i:]):
            i += 1
        best = None
        for k in range(i, min(len(path), i + 80)):
            px, py, pl = path[k]
            if pl != lv:
                break
            d = math.hypot(_wrap_dx(env, px - x), py - y)
            if best is None or d < best[0]:
                best = (d, k)
        if best is not None:
            i = best[1]
        j = i
        while j < len(path) - 1 and path[j][2] == lv and \
                math.hypot(_wrap_dx(env, path[j][0] - x), path[j][1] - y) < lookahead:
            j += 1
        _, _, terminated, truncated, info = env.step(control(env, path[j][:2]))
        if (stop and stop(info)) or terminated or truncated:
            break
    return info
