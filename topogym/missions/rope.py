"""The tether: a taut rope from the anchor to the body, with a fixed length.

The rope is a polyline ``anchor, v1, ..., vk`` plus the body. Each
vertex is a free cell touching an obstacle (the "ring") where the rope
bends; every segment is tested against the obstacles directly. When
the body moves from ``p`` to ``q``:

- **Unwrap.** While ``v(k-1) -> q`` is free and the triangle
  ``v(k-1), vk, q`` holds no obstacle (so dropping ``vk`` cannot move
  the rope across one), drop ``vk``.
- **Wrap.** While the last free segment ``vk -> q`` crosses an obstacle,
  the rope has caught on the first ring cell swept by the segment
  turning from ``vk -> p`` to ``vk -> q`` (after an unwrap, from the
  line through the released vertex): that cell becomes a new vertex.

This keeps the rope in the homotopy class of the body's path and pulls
it taut within that class, which is the length ``certify.tether``
computes in the universal cover. The env then enforces the length: if
the rope is longer than ``L``, the body is pulled back onto the circle
round the last vertex, and its outward velocity is removed.

Vertices sit at cell centres just off the obstacles, so a rope is a
little longer than the true taut tether, by a few cm per bend. The certificates keep
at least 0.6 m of margin over that error.
"""

from __future__ import annotations

import math

import numpy as np

#: Samples per metre when testing a segment against the rope grid.
_SAMPLES = 40
_MAX_WRAPS = 8
#: Longest body move (m) handled in one rope update.
STEP = 0.05


def _dist(ax, ay, bx, by):
    return math.sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay))


class Rope:
    """``clear`` is the tether's clearance grid (m, cell-centred, ``res``
    cells); the tether passes where it exceeds ``thin``."""

    def __init__(self, clear, res, anchor, length, thin):
        clear = np.asarray(clear, float)
        self.res = float(res)
        self.free = clear > thin
        # where the rope bends: free cells touching an obstacle
        self.ring = self.free & (clear <= thin + 1.5 * self.res)
        # obstacle cells touching free space: an obstacle meets a triangle
        # with free edges only if one of these lies inside it
        occ = ~self.free
        edge = np.zeros_like(occ)
        edge[:-1] |= self.free[1:]
        edge[1:] |= self.free[:-1]
        edge[:, :-1] |= self.free[:, 1:]
        edge[:, 1:] |= self.free[:, :-1]
        yy, xx = np.nonzero(occ & edge)
        self._bx, self._by = (xx + 0.5) * self.res, (yy + 0.5) * self.res
        self.L = float(length)
        self.verts = [(float(anchor[0]), float(anchor[1]))]

    # -- geometry -----------------------------------------------------------------

    def _blocked(self, a, b):
        """True if segment a -> b crosses an obstacle cell."""
        L = _dist(a[0], a[1], b[0], b[1])
        n = max(2, int(L * _SAMPLES) + 1)
        t = np.arange(n) * (1.0 / (n - 1))
        px, py = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        Hc, Wc = self.free.shape
        ix = np.clip((px / self.res).astype(np.int64), 0, Wc - 1)
        iy = np.clip((py / self.res).astype(np.int64), 0, Hc - 1)
        return not bool(self.free[iy, ix].all())

    def _empty(self, a, b, c):
        """True if no obstacle lies inside triangle a, b, c (its edges are
        assumed free)."""
        x0, x1 = min(a[0], b[0], c[0]), max(a[0], b[0], c[0])
        y0, y1 = min(a[1], b[1], c[1]), max(a[1], b[1], c[1])
        m = (self._bx >= x0) & (self._bx <= x1) & (self._by >= y0) & (self._by <= y1)
        if not m.any():
            return True
        px, py = self._bx[m], self._by[m]
        d1 = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])
        d2 = (c[0] - b[0]) * (py - b[1]) - (c[1] - b[1]) * (px - b[0])
        d3 = (a[0] - c[0]) * (py - c[1]) - (a[1] - c[1]) * (px - c[0])
        inside = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
        return not bool(inside.any())

    def _catch(self, o, p, q):
        """The first ring cell swept by o->p turning to o->q, or None."""
        r = self.res
        xs = (p[0], q[0], o[0])
        ys = (p[1], q[1], o[1])
        Hc, Wc = self.free.shape
        x0, x1 = max(0, int(min(xs) / r) - 1), min(Wc, int(max(xs) / r) + 2)
        y0, y1 = max(0, int(min(ys) / r) - 1), min(Hc, int(max(ys) / r) + 2)
        yy, xx = np.nonzero(self.ring[y0:y1, x0:x1])
        if not len(yy):
            return None
        cx, cy = (xx + x0 + 0.5) * r, (yy + y0 + 0.5) * r
        ux, uy = cx - o[0], cy - o[1]
        d0x, d0y = p[0] - o[0], p[1] - o[1]
        d1x, d1y = q[0] - o[0], q[1] - o[1]
        sg = 1.0 if d0x * d1y - d0y * d1x >= 0 else -1.0
        c0 = sg * (d0x * uy - d0y * ux)            # u is past o->p (towards q)
        c1 = sg * (ux * d1y - uy * d1x)            # u is not past o->q
        near = ux * ux + uy * uy
        reach = max(d0x * d0x + d0y * d0y, d1x * d1x + d1y * d1y)
        inside = (c0 >= 0) & (c1 >= -1e-12) & (near > (0.5 * r) ** 2) & (near <= reach)
        if not inside.any():
            return None
        nu = np.sqrt(near[inside])
        # sweep order: the angle from o->p, as its sine (each sweep is small)
        key = c0[inside] / nu
        k = np.lexsort((nu, key))[0]
        return float(cx[inside][k]), float(cy[inside][k])

    # -- updates ------------------------------------------------------------------

    def move(self, p, q):
        """The body moved from ``p`` to ``q``: in steps of at most
        ``STEP`` m, unwrap, then wrap."""
        n = max(1, int(_dist(p[0], p[1], q[0], q[1]) / STEP) + 1)
        for i in range(1, n + 1):
            a = (p[0] + (i - 1) / n * (q[0] - p[0]), p[1] + (i - 1) / n * (q[1] - p[1]))
            b = (p[0] + i / n * (q[0] - p[0]), p[1] + i / n * (q[1] - p[1]))
            self._move(a, b)

    def _move(self, p, q):
        # The sweep that finds a new contact starts along the rope's last
        # free direction: from the body's old position, or, after an
        # unwrap, through the vertex just released.
        start = p
        while len(self.verts) > 1:
            a, b = self.verts[-2], self.verts[-1]
            if self._blocked(a, q) or not self._empty(a, b, q):
                break
            self.verts.pop()          # a -> q is homotopic to a -> b -> q: unwrap
            start = (b[0], b[1])
        for _ in range(_MAX_WRAPS):
            o = self.verts[-1]
            if not self._blocked(o, q):
                break
            c = self._catch(o, start, q)
            if c is None:
                break
            self.verts.append((c[0], c[1]))
            start = (2 * c[0] - o[0], 2 * c[1] - o[1])       # the rope's line through c

    def lay(self, path, step=0.05):
        """Initialise by dragging the end along ``path`` (anchor first)."""
        p = path[0]
        for q in path[1:]:
            n = max(1, int(_dist(p[0], p[1], q[0], q[1]) / step))
            for i in range(1, n + 1):
                t = i / n
                r = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
                prev = (p[0] + (i - 1) / n * (q[0] - p[0]), p[1] + (i - 1) / n * (q[1] - p[1]))
                self.move(prev, r)
            p = q

    def fixed(self):
        """Length (m) of the rope up to the last vertex."""
        v = self.verts
        return sum(_dist(a[0], a[1], b[0], b[1]) for a, b in zip(v[:-1], v[1:]))

    def length(self, q):
        o = self.verts[-1]
        return self.fixed() + _dist(o[0], o[1], q[0], q[1])

    def constrain(self, x, y, vx, vy):
        """Hold the body within the rope: ``(x, y, vx, vy, taut)``."""
        o = self.verts[-1]
        free = self.L - self.fixed()
        dx, dy = x - o[0], y - o[1]
        d = math.sqrt(dx * dx + dy * dy)
        if d <= free or d < 1e-12:
            return x, y, vx, vy, False
        ux, uy = dx / d, dy / d
        x, y = o[0] + ux * max(free, 0.0), o[1] + uy * max(free, 0.0)
        vo = vx * ux + vy * uy
        if vo > 0:
            vx, vy = vx - vo * ux, vy - vo * uy
        return x, y, vx, vy, True
