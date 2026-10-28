"""Grid primitives for the continuous missions: exact clearance and labelling.

Certificates are computed on a raster of the world (5 cm cells by
default), never from signed-distance magnitudes. Composed SDFs keep the
right sign under ``min``/``max`` but underestimate distance at carve-out
junctions, which falsely pinches doorways. So occupancy comes from the
sign and clearance from an exact Euclidean distance transform.

Both pieces are plain numpy so the core install needs no scipy. The
results match ``scipy.ndimage.distance_transform_edt`` and
``scipy.ndimage.label`` (8-connectivity) exactly; the tests check this
when scipy is installed.

Glued axes: ``wrap=True`` glues the left and right edges (a cylinder).
Distance is measured across the seam, and components that meet at the
seam (including diagonally) share a label.
"""

from __future__ import annotations

import numpy as np

#: Rows per chunk in the distance transform's row pass (bounds memory).
_CHUNK = 32


def _col_dist(occ):
    """Per column, cells to the nearest occupied cell (inf if none)."""
    H, W = occ.shape
    inf = float(H + W) * 4
    f = np.full((H, W), inf)
    run = np.full(W, inf)
    for i in range(H):
        run = np.where(occ[i], 0.0, run + 1)
        f[i] = run
    run = np.full(W, inf)
    for i in range(H - 1, -1, -1):
        run = np.where(occ[i], 0.0, run + 1)
        f[i] = np.minimum(f[i], run)
    return f


def edt(free, wrap=False, res=1.0):
    """Exact Euclidean distance from each cell centre to the nearest
    occupied cell centre, in units of ``res``. Occupied cells get 0.

    Separable: a column pass gives the vertical distance ``g``, then each
    row takes ``min_j (x - j)^2 + g_j^2`` over all columns ``j`` (with the
    column offset measured round the seam when ``wrap``). The row pass is
    brute force over columns, O(H W^2), chunked; at the default 5 cm
    grid a 14 x 9 m world takes well under a second.

    A world with no occupied cell has no finite distance; it returns
    ``inf`` everywhere.
    """
    free = np.asarray(free, bool)
    occ = ~free
    if not occ.any():
        return np.full(free.shape, np.inf)
    H, W = occ.shape
    g2 = _col_dist(occ) ** 2
    j = np.arange(W)
    dx = np.abs(j[:, None] - j[None, :]).astype(float)
    if wrap:
        dx = np.minimum(dx, W - dx)
    dx2 = dx * dx                                        # [x, j]
    out = np.empty((H, W))
    for r0 in range(0, H, _CHUNK):
        g = g2[r0:r0 + _CHUNK]                           # [r, j]
        out[r0:r0 + _CHUNK] = np.min(g[:, None, :] + dx2[None], axis=2)
    return np.sqrt(out) * res


def label(free, wrap=False):
    """8-connected components of ``free``. Returns ``(labels, n)``:
    background 0, components numbered 1..n in raster order of their first
    cell (the same numbering as ``scipy.ndimage.label``).

    Union-find by min-label hooking with pointer jumping, vectorised over
    all edges, so each round is a few array ops; rounds grow with the
    log of component size, not with its diameter.
    """
    free = np.asarray(free, bool)
    H, W = free.shape
    idx = np.arange(H * W).reshape(H, W)
    pairs = []

    def link(a_mask, a, b):
        pairs.append(np.stack([a[a_mask], b[a_mask]]))

    link(free[:, :-1] & free[:, 1:], idx[:, :-1], idx[:, 1:])          # right
    link(free[:-1, :] & free[1:, :], idx[:-1, :], idx[1:, :])          # down
    link(free[:-1, :-1] & free[1:, 1:], idx[:-1, :-1], idx[1:, 1:])    # down-right
    link(free[:-1, 1:] & free[1:, :-1], idx[:-1, 1:], idx[1:, :-1])    # down-left
    if wrap and W > 2:  # the seam: last column meets column 0, diagonals too
        rows = np.arange(H)
        for dy in (-1, 0, 1):
            i = rows[(rows + dy >= 0) & (rows + dy < H)]
            link(free[i, W - 1] & free[i + dy, 0], idx[i, W - 1], idx[i + dy, 0])
    e = np.concatenate(pairs, axis=1) if pairs else np.zeros((2, 0), int)
    parent = idx.reshape(-1).copy()
    while True:
        ra, rb = parent[e[0]], parent[e[1]]
        m = np.minimum(ra, rb)
        before = parent.copy()
        np.minimum.at(parent, ra, m)
        np.minimum.at(parent, rb, m)
        while True:  # pointer jumping to the root
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt
        if np.array_equal(parent, before):
            break
    roots = parent.reshape(H, W)
    out = np.zeros((H, W), np.int64)
    r = roots[free]
    uniq, inv = np.unique(r, return_inverse=True)  # roots are min indices: raster order
    out[free] = inv.reshape(-1) + 1
    return out, len(uniq)


def grid_points(w, h, res):
    """Cell-centre coordinates ``(xs, ys)`` of a ``w x h`` metre world."""
    ys, xs = np.mgrid[0:int(round(h / res)), 0:int(round(w / res))] * res + res / 2
    return xs, ys
