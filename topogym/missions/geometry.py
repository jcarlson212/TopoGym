"""Signed-distance geometry for the continuous missions.

A world is a ``w x h`` metre rectangle (x right, y down) plus obstacle
shapes, each a callable ``(px, py) -> d`` that is negative inside the
obstacle. Only the sign is trusted downstream: certificates and physics
rasterise occupancy and take exact clearance from
:func:`topogym.missions.grid.edt`.

``wrap[0]`` glues the left and right edges (the orbital debris band's
along-track cylinder). ``border`` closes the map edges with walls unless
that axis wraps; open water and open space have no border, so obstacles
that run off the map close the gap there instead.

Primitives use numpy's ``hypot``/``sin``/``cos``. A cell whose centre
sits within rounding error of a boundary could rasterise differently on
another platform, which is why every certificate must hold under the
margin rule (see ``certify``): one cell's flip cannot change it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def sd_box(px, py, cx, cy, hw, hh, ang=0.0):
    c, s = np.cos(ang), np.sin(ang)
    x, y = (px - cx) * c + (py - cy) * s, -(px - cx) * s + (py - cy) * c
    qx, qy = np.abs(x) - hw, np.abs(y) - hh
    out = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    return out + np.minimum(np.maximum(qx, qy), 0)


def sd_disc(px, py, cx, cy, r):
    return np.hypot(px - cx, py - cy) - r


def sd_ring(px, py, cx, cy, r, w):
    return np.abs(np.hypot(px - cx, py - cy) - r) - w


def sd_segment(px, py, ax, ay, bx, by, r):
    abx, aby = bx - ax, by - ay
    t = np.clip(((px - ax) * abx + (py - ay) * aby) / (abx**2 + aby**2), 0, 1)
    return np.hypot(px - ax - t * abx, py - ay - t * aby) - r


@dataclass
class World:
    w: float
    h: float
    shapes: list = field(default_factory=list)   # obstacles: (px, py) -> d
    wrap: tuple = (False, False)                 # glued edges (x, y)
    border: bool = True

    def sdf(self, px, py):
        d = np.full(np.shape(px), 1e3, np.float64)
        if self.border:
            if not self.wrap[0]:
                d = np.minimum(d, np.minimum(px, self.w - px))
            if not self.wrap[1]:
                d = np.minimum(d, np.minimum(py, self.h - py))
        for f in self.shapes:
            if self.wrap[0] or self.wrap[1]:
                for ox in ((-self.w, 0, self.w) if self.wrap[0] else (0,)):
                    for oy in ((-self.h, 0, self.h) if self.wrap[1] else (0,)):
                        d = np.minimum(d, f(px + ox, py + oy))
            else:
                d = np.minimum(d, f(px, py))
        return d


# -- composite shapes ---------------------------------------------------------


def free_space(*fs):
    """Obstacle = everything outside the union of free-space shapes."""
    return lambda px, py: -np.minimum.reduce([f(px, py) for f in fs])


def capsule(ax, ay, bx, by, r):
    return lambda px, py: sd_segment(px, py, ax, ay, bx, by, r)


def blob(cx, cy, r, seed, amp=0.25):
    """A disc with a smooth angular wobble (ice keels, rubble islands)."""
    def f(px, py):
        ang = np.arctan2(py - cy, px - cx)
        wob = amp * r * (np.sin(3 * ang + seed) * 0.6 + np.sin(5 * ang + 2 * seed) * 0.4)
        return np.hypot(px - cx, py - cy) - (r + wob)
    return f


def value_noise(px, py, scale, seed):
    """Smooth value noise in world coordinates (lava-tube wall roughness)."""
    rng = np.random.default_rng(seed)
    g = rng.random((257, 257))
    x, y = px / scale, py / scale
    xi, yi = np.floor(x).astype(int) % 256, np.floor(y).astype(int) % 256
    fx, fy = x - np.floor(x), y - np.floor(y)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = g[yi, xi], g[yi, xi + 1]
    c, d = g[yi + 1, xi], g[yi + 1, xi + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def ring_gate(cx, cy, r, w, gate_ang, gate_w):
    """A ring of half-width ``w`` with one gate of radius ``gate_w``."""
    return lambda px, py: np.maximum(
        sd_ring(px, py, cx, cy, r, w),
        -sd_disc(px, py, cx + r * np.cos(gate_ang), cy + r * np.sin(gate_ang), gate_w))


def bay_module(x, y, open_=True, ang=0.0):
    """A 1.8 x 1.3 m station module; ``open_`` recesses a 0.66 m bay facing
    ``ang`` (the 0.22 m inspector fits, the 0.4 m tug does not)."""
    def f(px, py):
        m = sd_box(px, py, x, y, 0.9, 0.65, ang)
        if open_:
            c, s = np.cos(ang), np.sin(ang)
            m = np.maximum(m, -sd_box(px, py, x + 0.35 * c, y + 0.35 * s, 0.62, 0.33, ang))
        return m
    return f


def keel_cavity(cx, cy, r, seed, ent_ang=np.pi, open_=True):
    """An ice keel with a cavity; the entrance faces ``ent_ang``, or the
    cavity is a sealed pocket when not ``open_``."""
    def f(px, py):
        k = blob(cx, cy, r, seed, 0.12)(px, py)
        if not open_:
            return np.maximum(k, -sd_disc(px, py, cx, cy, r * 0.55))
        ex, ey = cx + r * 1.35 * np.cos(ent_ang), cy + r * 1.35 * np.sin(ent_ang)
        return np.maximum(k, -np.minimum(sd_disc(px, py, cx, cy, r * 0.58),
                                         sd_segment(px, py, cx, cy, ex, ey, 0.33)))
    return f


# -- clutter placement with margin ---------------------------------------------

#: Gaps between clutter pieces must avoid [0.8, 1.25] x a body's diameter,
#: padded by GAP_PAD for the 5 cm certificate grid: a passage that wide
#: would flip the certificate under a few cm of body size or resolution.
GAP_BAND, GAP_PAD = (0.8, 1.25), 0.08


def box_outline(x, y, hw, hh, a, step=0.01):
    """Points along a rotated box's boundary (where its gaps are measured)."""
    c, s_ = np.cos(a), np.sin(a)
    pts = []
    for (ux, uy), (vx, vy), n_ in (((-hw, -hh), (hw, -hh), hw), ((hw, -hh), (hw, hh), hh),
                                   ((hw, hh), (-hw, hh), hw), ((-hw, hh), (-hw, -hh), hh)):
        t = np.linspace(0, 1, max(2, int(2 * n_ / step)))
        lx, ly = ux + (vx - ux) * t, uy + (vy - uy) * t
        pts.append(np.c_[x + lx * c - ly * s_, y + lx * s_ + ly * c])
    return np.vstack(pts)


def border_walls(w):
    """The map-edge walls of ``w`` as distance functions."""
    out = []
    if w.border and not w.wrap[0]:
        out += [lambda px, py: px, lambda px, py, W_=w.w: W_ - px]
    if w.border and not w.wrap[1]:
        out += [lambda px, py: py, lambda px, py, H_=w.h: H_ - py]
    return out


def gaps_clear(pts, obstacles, radii, wrap_w=None):
    """True unless the gap from the outline ``pts`` to some obstacle lies in
    ``GAP_BAND x 2r`` for some body radius (touching pieces merge: fine)."""
    for f in obstacles:
        offs = (-wrap_w, 0.0, wrap_w) if wrap_w else (0.0,)
        g = min(float(np.min(f(pts[:, 0] + o, pts[:, 1]))) for o in offs)
        lo, hi = GAP_BAND
        if g > 0 and any(lo * 2 * r - GAP_PAD <= g <= hi * 2 * r + GAP_PAD for r in radii):
            return False
    return True


def rubble_field(w, rng, box, n, keep=(), radii=()):
    """``n`` rubble slabs in ``box``; each slot retries (up to 30 draws)
    until no gap to a wall or slab sits near a body's diameter."""
    x0, y0, x1, y1 = box
    for _ in range(n):
        for _try in range(30):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            a, s = rng.uniform(0, 3), rng.uniform(0.2, 0.42)
            if any(np.hypot(x - kx, y - ky) < kr for kx, ky, kr in keep):
                continue
            obstacles = border_walls(w) + list(w.shapes)
            if gaps_clear(box_outline(x, y, s, s * 0.6, a), obstacles, radii):
                w.shapes.append(lambda px, py, x=x, y=y, a=a, s=s:
                                sd_box(px, py, x, y, s, s * 0.6, a))
                break
