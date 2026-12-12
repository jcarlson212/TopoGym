"""Baked grids: what the physics and the sensors read for one (variant, body).

The env never evaluates SDFs at run time. Everything is rasterised once
on the certificate's grid (5 cm cells) from the same occupancy the
certificate uses, so a body cannot reach a place its certificate says
it cannot (up to the sub-cell interpolation the margin rule absorbs).

Per phase and per level, a :class:`Layer` holds:

- ``wall``: signed clearance (m) of the body's walls: the world, the
  body's footprint override and the map border. Positive in free
  space, negative inside obstacles. Contact keeps ``wall > r``.
- ``sense``: clearance (m) of the certificate's occupancy, which also
  counts hazards as obstacles. The lidar marches on it.
- ``hazard``: clearance (m) to the hazards (terminal), or None.
- ``reach``: the certified reachable cells, joined across levels.

Signed clearance is two exact distance transforms (free to occupied,
occupied to free), so its magnitude is exact at cell centres and the
contact normal is its bilinear gradient.

Flow fields (currents, wind) are sampled at cell centres and rounded to
1e-9 m/s, so platforms whose libm differ in the last bit bake the same
grid; the occupancy itself comes from SDF signs only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import cache

import numpy as np

from topogym.missions import certify
from topogym.missions.bodies import Body
from topogym.missions.grid import edt, grid_points
from topogym.missions.variants import variant

RES = certify.RES
#: Clearance standing in for "no obstacle anywhere" (edt returns inf).
FAR = 1.0e3
#: Coverage is measured on a fixed 0.25 m grid (5 x 5 certificate cells),
#: so coverage numbers are comparable across bodies.
COVER_CELLS = 5
#: The tether is thin: it passes wherever clearance exceeds this (m).
ROPE_CLEAR = 0.02


def _signed(free, world, edges=True):
    """Signed clearance; with ``edges``, a bordered world's map edge is a wall."""
    wrap = world.wrap[0]
    out = np.where(free, edt(free, wrap=wrap, res=RES), -edt(~free, wrap=wrap, res=RES))
    if edges:
        out = np.where(free, np.minimum(out, certify.edge_clearance(world, free.shape, RES)), out)
    return np.where(np.isfinite(out), out, np.where(free, FAR, -FAR))


@dataclass(frozen=True)
class Layer:
    wall: np.ndarray
    sense: np.ndarray
    hazard: np.ndarray | None
    reach: np.ndarray


@dataclass(frozen=True)
class Baked:
    name: str
    body: Body
    w: float
    h: float
    wrap: bool
    border: bool
    phases: tuple            # [phase][level] -> Layer
    flow: tuple | None       # (fx, fy) grids, m/s
    rope: np.ndarray | None  # the tether's clearance (m); it passes above ROPE_CLEAR
    cover: tuple             # per level: bool coarse grid of reachable 0.25 m cells
    seed: int | None = None  # the procedural instance (None: the canonical world)


def _wall_free(v, body, world, xs, ys):
    d = world.sdf(xs, ys)
    if body.footprint is not None:
        d = body.footprint(d, xs, ys)
    return d >= 0


def _layers(v, body, world):
    xs, ys = grid_points(world.w, world.h, RES)
    sense_free = certify.signed(v, body, RES, world)[0] >= 0
    wall_free = _wall_free(v, body, world, xs, ys)
    hazard = None
    if v.hazards:
        hz = np.minimum.reduce([h(xs, ys) for h in v.hazards])
        hazard = _signed(hz >= 0, world, edges=False)
    reach = certify.reachable(v, body, RES, world)
    out = [Layer(_signed(wall_free, world), _signed(sense_free, world), hazard, reach[0])]
    if len(reach) > 1:
        free2 = v.level2(xs, ys) >= 0
        s2 = _signed(free2, world)
        out.append(Layer(s2, s2, None, reach[1]))
    return tuple(out)


def _coarse(mask):
    Hc, Wc = mask.shape
    k = COVER_CELLS
    return mask[:Hc // k * k, :Wc // k * k].reshape(Hc // k, k, Wc // k, k).any(axis=(1, 3))


def bake(name: str, body: str, seed: int | None = None) -> Baked:
    """The baked grids for variant ``name`` (its procedural instance
    ``seed``, if given) and body ``body`` (cached)."""
    return _bake(name, body, int(seed) if seed else None)


@cache
def _bake(name, body, seed):
    v = variant(name, seed)
    b = v.body(body)
    worlds = [v.world]
    for shapes in v.phases:
        w = copy.copy(v.world)
        w.shapes = list(shapes)
        worlds.append(w)
    if v.phases:
        worlds = worlds[1:]
    phases = tuple(_layers(v, b, w) for w in worlds)
    flow = None
    if v.flow is not None:
        xs, ys = grid_points(v.world.w, v.world.h, RES)
        fx, fy = v.flow(xs, ys)
        flow = tuple(np.round(np.broadcast_to(np.asarray(f, float), xs.shape), 9).copy()
                     for f in (fx, fy))
    rope = None
    if v.tether is not None:
        xs, ys = grid_points(v.world.w, v.world.h, RES)
        clear = edt(v.world.sdf(xs, ys) >= 0, wrap=v.world.wrap[0], res=RES)
        rope = clear
    cover = tuple(_coarse(layer.reach) for layer in phases[0])
    return Baked(name, b, v.world.w, v.world.h, v.world.wrap[0], v.world.border, phases,
                 flow, rope, cover, seed)
