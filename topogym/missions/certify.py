"""Certificates for the continuous missions, per (variant, body).

``reach``
    What a variant promises a body: goals reachable from the start (of
    total), beta1 of the reachable free space, and sealed pockets
    (unreachable regions of at least ``min_pocket`` m^2). Free space is
    clearance > r on a raster (default 5 cm); clearance is an exact
    distance transform of the occupancy, never an SDF magnitude. With a
    second level, each level is labelled separately and portals join
    them: beta1 = sum of per-level beta1 + (portal edges - components + 1).
    A portal joins two components when some cell within ``PORTAL_R`` of
    it is free on both levels (the env switches level there).
``euler_b1``
    An independent beta1: the Euler characteristic V - E + F of the
    reachable cells (no GUDHI). Must equal ``reach``'s beta1 on
    single-level worlds.
``margin``
    The certificate must not change for any body radius in
    ``r * [0.9, 1.1]``, nor at half the grid spacing, so a solver
    tolerance, a slightly different collision shape or one rasterised
    cell cannot change the topology a body sees.
``turning``
    For curvature-limited bodies: reachability in (x, y, theta) on a
    lattice of forward motion primitives with curvature <= 1/R. Snapping
    to the grid is the only approximation, so the answer is bracketed
    ("strict" inflates the body by ``DELTA`` and R by 10%, "loose"
    deflates and loosens); equal answers certify. Also reports the trap
    share: reachable states from which no goal is reachable any more.
``phases``
    ``reach`` on each phase's geometry of a dynamic variant.
``tether``
    Taut-tether lengths in the universal cover of the tether's free
    space (shortest paths over (cell, reduced crossing word)). The goal
    is reachable with tether L iff L >= ``d_min``; the tether forces
    unwinding iff L < ``naive``, the shortest tether over the classes the
    body ends in by driving any near-shortest route (within 15% of the
    shortest; two near-tied routes can leave the tether in different
    classes); the start is legal iff L >= ``taut0``.
``directed``
    Travel time A -> B against B -> A in the variant's flow field, with
    still-water speed U: ground speed along e is f.e + sqrt(U^2 -
    |f x e|^2), impassable if that is <= 0. A measured statistic, not a
    certificate.
"""

from __future__ import annotations

import copy
import heapq
import math

import gudhi
import numpy as np

from topogym.missions.grid import edt, grid_points, label

RES = 0.05
MIN_POCKET = 0.5
#: A body within this distance (m) of a portal, free on both levels, can switch level.
PORTAL_R = 0.35
#: The margin rule: the certificate holds over r * [MARGIN_LO, MARGIN_HI].
MARGIN_LO, MARGIN_HI = 0.9, 1.1


# -- rasterising ----------------------------------------------------------------


def signed(v, body, res=RES, world=None):
    """The world's signed distance for ``body`` on the grid (hazards are
    obstacles; the body's footprint override applies)."""
    w = world or v.world
    xs, ys = grid_points(w.w, w.h, res)
    d = w.sdf(xs, ys)
    for hz in v.hazards:
        d = np.minimum(d, hz(xs, ys))
    if body is not None and body.footprint is not None:
        d = body.footprint(d, xs, ys)
    return d, xs, ys


def edge_clearance(w, shape, res=RES):
    """Clearance (m) to a bordered world's map edge, as if a ring of
    occupied cells lay just outside the raster (no cell centre sits on
    the edge, so the raster alone never sees the border wall)."""
    Hc, Wc = shape
    out = np.full(shape, np.inf)
    if not w.border:
        return out
    rows = np.arange(Hc)[:, None]
    out = np.minimum(out, np.minimum(rows + 1, Hc - rows) * res)
    if not w.wrap[0]:
        cols = np.arange(Wc)[None, :]
        out = np.minimum(out, np.minimum(cols + 1, Wc - cols) * res)
    return out


def clearance(v, body, res=RES, world=None):
    """Exact clearance (m) for ``body``, with grid coordinates. A bordered
    world's map edge is a wall."""
    w = world or v.world
    d, xs, ys = signed(v, body, res, world)
    clear = np.minimum(edt(d >= 0, wrap=w.wrap[0], res=res), edge_clearance(w, d.shape, res))
    return clear, xs, ys


# -- reach ----------------------------------------------------------------------


def _portal_links(v, labs, xs, ys):
    """``[((0, a), (1, b))]``: component pairs joined at a portal (one
    edge per portal and pair), from cells within ``PORTAL_R`` free on both."""
    out = []
    for px, py in v.portals:
        near = (xs - px) ** 2 + (ys - py) ** 2 <= PORTAL_R * PORTAL_R
        both = near & (labs[0] > 0) & (labs[1] > 0)
        for a, b in sorted(set(zip(labs[0][both].tolist(), labs[1][both].tolist()))):
            out.append(((0, a), (1, b)))
    return out


def _cubical_b1(mask, wrap):
    f = 1.0 - mask.astype(float)
    cc = (gudhi.PeriodicCubicalComplex(top_dimensional_cells=f, periodic_dimensions=[False, True])
          if wrap else gudhi.CubicalComplex(top_dimensional_cells=f))
    cc.compute_persistence()
    return int(cc.persistent_betti_numbers(0.5, 0.5)[1])


def reach(v, body, res=RES, min_pocket=MIN_POCKET, world=None):
    """``(goals reached, goals, beta1, sealed pockets)`` for ``body``."""
    w = world or v.world
    wrap = w.wrap[0]
    clear, xs, ys = clearance(v, body, res, world)
    layers = [clear > body.r]
    if v.level2 is not None and body.levels:
        layers.append(edt(v.level2(xs, ys) >= 0, wrap=wrap, res=res) > body.r)
    labs = [label(free, wrap=wrap)[0] for free in layers]

    parent = {}

    def find(n):
        while parent.setdefault(n, n) != n:
            n = parent[n]
        return n

    def node(layer, x, y, tol):
        yy, xx = np.nonzero(labs[layer])
        if not len(yy):
            return None
        k = np.argmin((xs[yy, xx] - x) ** 2 + (ys[yy, xx] - y) ** 2)
        if math.hypot(xs[yy[k], xx[k]] - x, ys[yy[k], xx[k]] - y) > tol:
            return None
        return (layer, int(labs[layer][yy[k], xx[k]]))

    edges = _portal_links(v, labs, xs, ys) if len(layers) > 1 else []
    for a, b in edges:
        parent[find(a)] = find(b)
    home = node(0, v.start[0], v.start[1], 1.0)
    sizes = {(li, c): int(n) for li, lab in enumerate(labs)
             for c, n in enumerate(np.bincount(lab.ravel())) if c and n}
    if home is None:  # the body does not fit at the start: nothing is reachable
        return 0, len(v.goals), 0, sum(1 for n in sizes.values() if n * res * res >= min_pocket)
    root = find(home)
    layer_of = list(v.goal_layers) + [0] * (len(v.goals) - len(v.goal_layers))
    reached = 0
    for (gx, gy), gl in zip(v.goals, layer_of):
        g = node(min(gl, len(layers) - 1), gx, gy, v.goal_tol)
        reached += int(g is not None and find(g) == root)
    mine = [c for c in sizes if find(c) == root]
    b1 = 0
    for li, lab in enumerate(labs):
        ids = [c for l_, c in mine if l_ == li]
        if ids:
            b1 += _cubical_b1(np.isin(lab, ids), wrap)
    b1 += sum(1 for a, _ in edges if find(a) == root) - len(mine) + 1
    pockets = sum(1 for c, n in sizes.items() if find(c) != root and n * res * res >= min_pocket)
    return reached, len(v.goals), b1, pockets


def reachable(v, body, res=RES, world=None):
    """The reachable free space per level (a list of bool masks), joined
    at portals exactly as in ``reach``; all False if the body cannot start."""
    w = world or v.world
    wrap = w.wrap[0]
    clear, xs, ys = clearance(v, body, res, world)
    layers = [clear > body.r]
    if v.level2 is not None and body.levels:
        layers.append(edt(v.level2(xs, ys) >= 0, wrap=wrap, res=res) > body.r)
    labs = [label(free, wrap=wrap)[0] for free in layers]

    def node(layer, x, y, tol):
        yy, xx = np.nonzero(labs[layer])
        if not len(yy):
            return None
        k = np.argmin((xs[yy, xx] - x) ** 2 + (ys[yy, xx] - y) ** 2)
        if math.hypot(xs[yy[k], xx[k]] - x, ys[yy[k], xx[k]] - y) > tol:
            return None
        return (layer, int(labs[layer][yy[k], xx[k]]))

    home = node(0, v.start[0], v.start[1], 1.0)
    if home is None:
        return [np.zeros(lab.shape, bool) for lab in labs]
    links = _portal_links(v, labs, xs, ys) if len(layers) > 1 else []
    mine, grew = {home}, True
    while grew:  # portals join components across levels until nothing new joins
        grew = False
        for a, b in links:
            if (a in mine) != (b in mine):
                mine |= {a, b}
                grew = True
    return [np.isin(lab, [c for l_, c in mine if l_ == li]) for li, lab in enumerate(labs)]


# -- independent beta1 -------------------------------------------------------------


def euler_b1(mask, wrap=False):
    """beta1 of the union of closed free cells (8-connected), from
    chi = V - E + F and beta0 (beta2 = 0 in the plane and on the cylinder)."""
    m = np.asarray(mask, bool)
    Hc, Wc = m.shape
    F = int(m.sum())
    if wrap:  # vertex/edge column Wc is column 0
        vert = np.zeros((Hc + 1, Wc), bool)
        for dy in (0, 1):
            for dx in (0, 1):
                vert[dy:dy + Hc] |= np.roll(m, dx, axis=1)
        ver = m | np.roll(m, 1, axis=1)
    else:
        vert = np.zeros((Hc + 1, Wc + 1), bool)
        for dy in (0, 1):
            for dx in (0, 1):
                vert[dy:dy + Hc, dx:dx + Wc] |= m
        ver = np.zeros((Hc, Wc + 1), bool)
        ver[:, :Wc] |= m
        ver[:, 1:] |= m
    hor = np.zeros((Hc + 1, Wc), bool)
    hor[:Hc] |= m
    hor[1:] |= m
    chi = int(vert.sum()) - int(hor.sum()) - int(ver.sum()) + F
    return label(m, wrap=wrap)[1] - chi


def reachable_mask(v, body, res=RES):
    """The single-level reachable free space (empty if the body cannot start)."""
    clear, xs, ys = clearance(v, body, res)
    lab, _ = label(clear > body.r, wrap=v.world.wrap[0])
    yy, xx = np.nonzero(lab)
    if not len(yy):
        return np.zeros(lab.shape, bool)
    dist = (xs[yy, xx] - v.start[0]) ** 2 + (ys[yy, xx] - v.start[1]) ** 2
    k = np.argmin(dist)
    if dist[k] > 1.0:
        return np.zeros(lab.shape, bool)
    return lab == lab[yy[k], xx[k]]


# -- margin --------------------------------------------------------------------------


def margin(v, body, step=0.02, lo=MARGIN_LO, hi=MARGIN_HI):
    """Scales in ``[lo, hi]`` (and half the grid spacing) where the
    certificate differs from the base one; empty means it holds."""
    base = reach(v, body)
    bad = []
    for s in np.round(np.arange(lo, hi + 1e-9, step), 4):
        if s != 1.0 and reach(v, body.scaled(float(s))) != base:
            bad.append(float(s))
    if reach(v, body, res=RES / 2) != base:
        bad.append("res/2")
    return bad


# -- turning radius (x, y, theta) -------------------------------------------------

NTH = 72           # heading bins
NTURN = 3          # bins turned per arc primitive (15 deg)
DELTA = 0.05       # bracket inflation (m): covers position snapping and EDT cell error


def _cell(x, y, res=RES):
    return int(y / res), int(x / res)


def _primitives(R, res=RES):
    """Per heading bin: (new bin, end offset (dy, dx) in cells, swept cell offsets)."""
    dth = 2 * np.pi / NTH
    s_arc = R * NTURN * dth
    prims = []
    for b in range(NTH):
        th0 = b * dth
        row = []
        for turn in (-1, 0, 1):
            ts = np.linspace(0, s_arc, max(4, int(s_arc / (res * 0.7)) + 1))
            if turn == 0:
                px, py = ts * np.cos(th0), ts * np.sin(th0)
            else:
                k = turn / R
                px = (np.sin(th0 + k * ts) - np.sin(th0)) / k
                py = -(np.cos(th0 + k * ts) - np.cos(th0)) / k
            off = np.unique(np.c_[np.round(py / res), np.round(px / res)].astype(int), axis=0)
            end = (int(round(py[-1] / res)), int(round(px[-1] / res)))
            row.append(((b + turn * NTURN) % NTH, end, off))
        prims.append(row)
    return prims


def _shift(a, dy, dx, fill=False):
    """out[y, x] = a[y + dy, x + dx] (out of range -> fill)."""
    out = np.full_like(a, fill)
    Hc, Wc = a.shape
    y0, y1 = max(0, -dy), min(Hc, Hc - dy)
    x0, x1 = max(0, -dx), min(Wc, Wc - dx)
    if y0 < y1 and x0 < x1:
        out[y0:y1, x0:x1] = a[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return out


def _lattice(clear, r, R, res=RES):
    free = clear > r
    valid = []
    for row in _primitives(R, res):
        vb = []
        for nb, end, off in row:
            ok = free.copy()
            for dy, dx in off:
                ok &= _shift(free, dy, dx)
            vb.append((nb, end, off, ok))
        valid.append(vb)
    return free, valid


def _turn_reach(lat, start, start_th, res=RES):
    free, valid = lat
    out = np.zeros((NTH,) + free.shape, bool)
    sy, sx = _cell(start[0], start[1], res)
    yy, xx = np.nonzero(free)
    if not len(yy):
        return out
    k = np.argmin((yy - sy) ** 2 + (xx - sx) ** 2)
    if (yy[k] - sy) ** 2 + (xx[k] - sx) ** 2 > (1.0 / res) ** 2:
        return out
    sy, sx = yy[k], xx[k]
    if start_th is None:
        out[:, sy, sx] = True
    else:
        out[int(round(start_th / (2 * np.pi / NTH))) % NTH, sy, sx] = True
    frontier = out.copy()
    while frontier.any():
        new = np.zeros_like(out)
        for b in np.nonzero(frontier.reshape(NTH, -1).any(1))[0]:
            for nb, (dy, dx), _, ok in valid[b]:
                src = frontier[b] & ok
                if src.any():
                    new[nb] |= _shift(src, -dy, -dx)
        frontier = new & ~out
        out |= frontier
    return out


def _swept(states, valid):
    out = np.zeros(states.shape[1:], bool)
    for b in range(NTH):
        if states[b].any():
            for _, _, off, ok in valid[b]:
                src = states[b] & ok
                for dy, dx in off:
                    out |= _shift(src, -dy, -dx)
    return out | states.any(0)


def _coreach(valid, target):
    co = target.copy()
    frontier = co.copy()
    while frontier.any():
        new = np.zeros_like(co)
        for b in range(NTH):
            for nb, (dy, dx), _, ok in valid[b]:
                if frontier[nb].any():
                    new[b] |= _shift(frontier[nb], dy, dx) & ok
        frontier = new & ~co
        co |= frontier
    return co


def _goal_disc(shape, goal, tol, res=RES):
    gy, gx = _cell(goal[0], goal[1], res)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return (yy - gy) ** 2 + (xx - gx) ** 2 <= (tol / res) ** 2


def turning(v, body, start_th=None):
    """Per bracket ("strict", "loose"): (goals reached, goals, trap share)."""
    R = body.turn_radius
    clear, _, _ = clearance(v, body)
    out = {}
    for mode, dr, fR in (("strict", DELTA, 1.1), ("loose", -DELTA, 0.9)):
        lat = _lattice(clear, body.r + dr, R * fR)
        states = _turn_reach(lat, v.start, start_th)
        xy = _swept(states, lat[1])
        hit = sum(bool((xy & _goal_disc(xy.shape, g, v.goal_tol)).any()) for g in v.goals)
        tgt = np.zeros_like(states)
        for g in v.goals:
            tgt |= _goal_disc(xy.shape, g, v.goal_tol)[None]
        co = _coreach(lat[1], tgt & states)
        trap = float((states & ~co).sum() / max(1, states.sum()))
        out[mode] = (hit, len(v.goals), round(trap, 3))
    return out


def path_curvature(xy, heading):
    """Max |d heading / ds| along a sampled pose sequence."""
    ds = np.hypot(*np.diff(np.asarray(xy, float), axis=0).T)
    dth = np.diff(np.unwrap(heading))
    ok = ds > 1e-6
    return float(np.max(np.abs(dth[ok] / ds[ok])))


# -- dynamic phases ---------------------------------------------------------------


def phases(v):
    """``reach`` per phase and body: ``[{body: certificate}, ...]``."""
    out = []
    for shapes in v.phases:
        w = copy.copy(v.world)
        w.shapes = list(shapes)
        out.append({b.name: reach(v, b, world=w) for b in v.bodies})
    return out


# -- tether (universal cover) ------------------------------------------------------

_MOVES = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)
          if (dy, dx) != (0, 0) and math.gcd(abs(dy), abs(dx)) == 1]


def _ray_cuts(world, ang=1.4, res=0.1):
    """From each obstacle a ray in one shared direction, stopped at the
    first other obstacle (or past the map edge). Parallel rays never
    cross, so obstacles plus cuts form a tree touching the boundary: the
    complement is simply connected and the reduced word of cut crossings
    is the homotopy class (a free group, one letter per obstacle)."""
    xs, ys = grid_points(world.w, world.h, res)
    c, s = np.cos(ang), np.sin(ang)
    cuts = []
    for i, f in enumerate(world.shapes):
        m = f(xs, ys) < 0
        cx, cy = float(xs[m].mean()), float(ys[m].mean())
        t = np.arange(0, 40, 0.01)
        px, py = cx + c * t, cy + s * t
        inb = (px >= 0) & (px <= world.w) & (py >= 0) & (py <= world.h)
        tmax = float(t[inb][-1]) + 1.0
        first_out = np.argmax(~(f(px, py) < 0))
        for j, g in enumerate(world.shapes):
            if j != i:
                hit = np.nonzero((g(px[first_out:], py[first_out:]) < 0) & inb[first_out:])[0]
                if len(hit):
                    tmax = min(tmax, float(t[first_out + hit[0]]))
        cuts.append((cx, cy, tmax))
    return cuts, (c, s)


def _crossings(ax, ay, bx, by, cuts, dirn):
    """Letters (+-(i+1)) for the cuts a segment crosses, in order along it."""
    c, s = dirn
    out = []
    for i, (ox, oy, tmax) in enumerate(cuts):
        ex, ey = bx - ax, by - ay
        den = ex * s - ey * c
        if abs(den) < 1e-12:
            continue
        u = ((ox - ax) * s - (oy - ay) * c) / den
        t = ((ox - ax) * ey - (oy - ay) * ex) / den
        if 0 <= u < 1 and 0 <= t <= tmax:
            out.append((u, (i + 1) * (1 if den > 0 else -1)))
    return [l for _, l in sorted(out)]


def _push(word, letters):
    w = list(word)
    for l in letters:
        if w and w[-1] == -l:
            w.pop()
        else:
            w.append(l)
    return tuple(w)


def _word(pts, cuts, dirn):
    w = ()
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        w = _push(w, _crossings(ax, ay, bx, by, cuts, dirn))
    return w


def _step_ok(free, u, dy, dx):
    """A 16-connected step; a knight move needs both straddled cells free."""
    if abs(dy) == 2 or abs(dx) == 2:
        return free[u[0] + (dy > 0) - (dy < 0), u[1]] and free[u[0], u[1] + (dx > 0) - (dx < 0)]
    return True


def _grid_path(free, a, b, res):
    """Shortest 16-connected path a -> b on free cells: (points, length)."""
    Hc, Wc = free.shape
    s, g = _cell(a[0], a[1], res), _cell(b[0], b[1], res)
    dist, prev, pq = {s: 0.0}, {}, [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == g:
            break
        if d > dist[u]:
            continue
        for dy, dx in _MOVES:
            y, x = u[0] + dy, u[1] + dx
            if 0 <= y < Hc and 0 <= x < Wc and free[y, x]:
                nd = d + res * math.hypot(dy, dx)
                if nd < dist.get((y, x), 1e18):
                    dist[(y, x)], prev[(y, x)] = nd, u
                    heapq.heappush(pq, (nd, (y, x)))
    if g not in dist:
        return None, None
    p = [g]
    while p[-1] != s:
        p.append(prev[p[-1]])
    return [((c[1] + .5) * res, (c[0] + .5) * res) for c in reversed(p)], dist[g]


def _cover_astar(free, cuts, dirn, anchor, target, word, res, bound=60.0):
    """Taut-tether length anchor -> target in the homotopy class ``word``."""
    Hc, Wc = free.shape
    a, g = _cell(anchor[0], anchor[1], res), _cell(target[0], target[1], res)
    h = lambda c: res * math.hypot(c[0] - g[0], c[1] - g[1])  # noqa: E731
    dist = {(a, ()): 0.0}
    pq = [(h(a), 0.0, a, ())]
    letters = {}
    while pq:
        f, d, u, w = heapq.heappop(pq)
        if u == g and w == word:
            return d
        if d > dist.get((u, w), 1e18) or f > bound:
            continue
        for dy, dx in _MOVES:
            y, x = u[0] + dy, u[1] + dx
            if not (0 <= y < Hc and 0 <= x < Wc) or not free[y, x] or not _step_ok(free, u, dy, dx):
                continue
            key = (u, dy, dx)
            if key not in letters:
                letters[key] = _crossings((u[1] + .5) * res, (u[0] + .5) * res,
                                          (x + .5) * res, (y + .5) * res, cuts, dirn)
            nw = _push(w, letters[key])
            nd = d + res * math.hypot(dy, dx)
            if nd < dist.get(((y, x), nw), 1e18):
                dist[((y, x), nw)] = nd
                heapq.heappush(pq, (nd + h((y, x)), nd, (y, x), nw))
    return None


#: Routes within this factor of the shortest body route count as "naive".
NEAR_SHORTEST = 1.15
#: Spacing (m) of the via points that enumerate near-shortest routes.
VIA_STEP = 1.1


def _tree(free, src, res):
    """16-connected shortest-path tree from ``src``: (dist, prev) by cell."""
    Hc, Wc = free.shape
    s = _cell(src[0], src[1], res)
    dist, prev, pq = {s: 0.0}, {}, [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for dy, dx in _MOVES:
            y, x = u[0] + dy, u[1] + dx
            if 0 <= y < Hc and 0 <= x < Wc and free[y, x]:
                nd = d + res * math.hypot(dy, dx)
                if nd < dist.get((y, x), 1e18):
                    dist[(y, x)], prev[(y, x)] = nd, u
                    heapq.heappush(pq, (nd, (y, x)))
    return dist, prev


def _branch(prev, c, res):
    out = [c]
    while out[-1] in prev:
        out.append(prev[out[-1]])
    return [((q[1] + .5) * res, (q[0] + .5) * res) for q in out]   # c back to the root


def route_words(v, body, h0, cuts, dirn, res=0.1):
    """The tether classes a body ends in by driving any near-shortest route
    start -> first goal: shortest paths through via points on a
    ``VIA_STEP`` lattice, kept if within ``NEAR_SHORTEST`` of the shortest."""
    clear, _, _ = clearance(v, body, res)
    free = clear > body.r
    goal = v.goals[0]
    ds, ps = _tree(free, v.start[:2], res)
    dg, pg = _tree(free, goal, res)
    g = _cell(goal[0], goal[1], res)
    if g not in ds:
        return set()
    words = set()
    w = v.world
    for vy in np.arange(VIA_STEP / 2, w.h, VIA_STEP):
        for vx in np.arange(VIA_STEP / 2, w.w, VIA_STEP):
            c = _cell(vx, vy, res)
            if c in ds and c in dg and ds[c] + dg[c] <= NEAR_SHORTEST * ds[g]:
                pts = _branch(ps, c, res)[::-1] + _branch(pg, c, res)[1:]
                words.add(_push(h0, _word(pts, cuts, dirn)))
    words.add(_push(h0, _word(_branch(ps, g, res)[::-1], cuts, dirn)))
    return words


def tether(v, body=None, res=RES):
    """Tether lengths (m) for the variant's first goal; see the module
    docstring. ``naive`` is the shortest taut tether over every class a
    near-shortest route ends in (``naive_classes`` of them), so the tether
    binds whichever of those routes the body drives."""
    t = v.tether
    body = body or v.bodies[0]
    world = v.world
    xs, ys = grid_points(world.w, world.h, res)
    clear = edt(world.sdf(xs, ys) >= 0, wrap=world.wrap[0], res=res)
    tfree = clear > 0.02                                    # the tether is thin
    cuts, dirn = _ray_cuts(world)
    goal = v.goals[0]
    _, d_min = _grid_path(tfree, t.anchor, goal, res)
    h0 = _word(list(t.path), cuts, dirn)
    taut0 = _cover_astar(tfree, cuts, dirn, t.anchor, v.start[:2], h0, res)
    words = route_words(v, body, h0, cuts, dirn)
    lengths = [_cover_astar(tfree, cuts, dirn, t.anchor, goal, w, res) for w in sorted(words)]
    lengths = [x for x in lengths if x is not None]
    naive = min(lengths) if lengths else None
    return dict(L=t.length, taut0=taut0, d_min=d_min, naive=naive, naive_classes=len(words),
                start_margin=None if taut0 is None else t.length - taut0,
                reach_margin=None if d_min is None else t.length - d_min,
                binds_margin=None if naive is None else naive - t.length)


# -- directed (measured) --------------------------------------------------------------


def _flow_time(free, field, U, a, b, res):
    Hc, Wc = free.shape
    s, g = _cell(a[0], a[1], res), _cell(b[0], b[1], res)
    dist, pq = {s: 0.0}, [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == g:
            return d
        if d > dist[u]:
            continue
        for dy, dx in _MOVES:
            y, x = u[0] + dy, u[1] + dx
            if not (0 <= y < Hc and 0 <= x < Wc and free[y, x]):
                continue
            L = res * math.hypot(dy, dx)
            ex, ey = dx * res / L, dy * res / L
            mx, my = ((u[1] + x) / 2 + .5) * res, ((u[0] + y) / 2 + .5) * res
            fx, fy = (float(c) for c in field(mx, my))
            par, perp = fx * ex + fy * ey, fx * ey - fy * ex
            if U * U <= perp * perp:
                continue
            gs = par + math.sqrt(U * U - perp * perp)
            if gs <= 1e-6:
                continue
            nd = d + L / gs
            if nd < dist.get((y, x), 1e18):
                dist[(y, x)] = nd
                heapq.heappush(pq, (nd, (y, x)))
    return None


def directed(v, body, res=0.1):
    """``(there, back, still)``: travel times start -> first goal, back, and in still water."""
    clear, _, _ = clearance(v, body, res)
    free = clear > body.r
    a, b = v.start[:2], v.goals[0]
    still = lambda x, y: (0.0, 0.0)  # noqa: E731
    return (_flow_time(free, v.flow, body.speed, a, b, res),
            _flow_time(free, v.flow, body.speed, b, a, res),
            _flow_time(free, still, body.speed, a, b, res))
