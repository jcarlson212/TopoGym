"""The 36 mission variants of 2DContinuousMissions, as geometry and data.

Six missions (orbital operations, lava tubes, a subterranean mine,
under-ice ocean, UAV search and rescue, industrial inspection), six
variants each. Every variant declares the topological properties it is
built to exhibit (``props``); ``certify`` measures them per body.

A variant is pure data plus SDF callables: the world, the bodies it is
certified for, the start pose, the goals, and the mechanics that apply
(hazards, a second level with portals, a tether, dynamic phases, a flow
field). Rendering is separate.

The maps are 14 x 9 m. Gaps in hand-built geometry are sized clear of
every body's diameter, and clutter is placed with
:func:`topogym.missions.geometry.rubble_field`, so each certificate
holds with margin (see ``certify.margin``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache

import numpy as np

from topogym.missions import bodies as B
from topogym.missions.bodies import Body
from topogym.missions.geometry import (
    World,
    bay_module,
    blob,
    box_outline,
    capsule,
    free_space,
    gaps_clear,
    keel_cavity,
    ring_gate,
    rubble_field,
    sd_box,
    sd_disc,
    sd_ring,
    sd_segment,
    value_noise,
)
from topogym.missions.jitter import CANON, Jitter

W, H = 14.0, 9.0

# property tags
CH, DC, NE, BN, LP, GL, DR, TH, LV, DY, EB, HZ = (
    "chamber", "decoys", "nesting", "bottleneck", "loops", "glued",
    "directed", "tether", "levels", "dynamic", "embodiment", "hazard")
PROPS = (CH, DC, NE, BN, LP, GL, DR, TH, LV, DY, EB, HZ)
MISSIONS = ("orbital", "lava", "mine", "underice", "uav", "plant")


@dataclass(frozen=True)
class Tether:
    length: float              # declared length (m)
    anchor: tuple              # (x, y) where it is paid out
    path: tuple                # the tether as laid at the start, anchor first


@dataclass
class Variant:
    mission: str
    name: str
    props: tuple
    world: World
    bodies: list
    start: tuple                 # (x, y, heading)
    goals: list                  # [(x, y)]
    goal_layers: tuple = ()      # level index per goal (default 0)
    goal_tol: float = 0.35       # a goal is reached within this distance
    hazards: list = field(default_factory=list)  # terminal: obstacles to the certificate
    level2: Callable | None = None               # signed distance of a second level
    portals: list = field(default_factory=list)  # (x, y) where the levels connect
    tether: Tether | None = None
    phases: list = field(default_factory=list)   # DY: world.shapes per phase, in order
    phase_time: float = 0.0                      # DY: seconds per phase; the last one stays
    flow: Callable | None = None                 # current or wind (x, y) -> (fx, fy), m/s

    def body(self, name: str) -> Body:
        return next(b for b in self.bodies if b.name == name)


def _box(x, y, hw, hh, a=0.0):
    return lambda px, py: sd_box(px, py, x, y, hw, hh, a)


def _disc(x, y, r):
    return lambda px, py: sd_disc(px, py, x, y, r)


# =============================================================================
# 1. Orbital operations
# =============================================================================

ORB_BODIES = [B.RCS, B.TUG]
_ORB_RADII = [b.r for b in ORB_BODIES]


def _orb_world(wrap=False):
    return World(W, H, border=False, wrap=(wrap, False))


def _bands():
    """Reentry below the debris band, a higher orbit above it (terminal)."""
    return [lambda px, py: py - 1.2, lambda px, py: (H - 1.2) - py]


def debris_frags(n=16, seed=4):
    """The debris band's fragments ``(x, y, angle)``; ``frags[5]`` is the
    capture target. Each is redrawn until its gaps (to fragments, across
    the seam, and to the hazard bands) clear both craft with margin."""
    rng = np.random.default_rng(seed)
    frags, shapes = [], []
    while len(frags) < n:
        x, y, a = rng.uniform(0, W), rng.uniform(2.6, 6.4), rng.uniform(0, 3)
        outline = box_outline(x, y, 0.32, 0.18, a)
        if gaps_clear(outline, _bands() + shapes, _ORB_RADII, wrap_w=W):
            frags.append((x, y, a))
            shapes.append(_box(x, y, 0.32, 0.18, a))
    return frags


def orbital(j: Jitter = CANON):
    out = []
    # O1 dock: a refuelling bay behind a keep-out ring with one approach gate;
    # the side box sits 0.6 m from the ring (the rcs circles it, the tug cannot)
    dx, dy, sy = j.d(1.4), j.d(0.9), j.d(2.5)
    w = _orb_world()
    w.shapes += [bay_module(7.0 + dx, 4.5 + dy), _box(5.69 + dx, 4.5 + dy, 0.45, 0.45)]
    keep = ring_gate(7.0 + dx, 4.5 + dy, 2.6, 0.18, 0.0, 0.55)
    out.append(Variant("orbital", "OrbitDock", (CH, BN), w, ORB_BODIES,
                       (12.2, 4.5 + sy, np.pi + j.d(0.5)), [(7.35 + dx, 4.5 + dy)], hazards=[keep]))

    # O2 decoys: four identical modules; only one has an open bay
    w = _orb_world()
    pos = [(3.2 + j.d(0.4), 2.4 + j.d(0.3), 0.0), (10.8 + j.d(0.4), 2.4 + j.d(0.3), np.pi),
           (3.2 + j.d(0.4), 6.6 + j.d(0.3), 0.0), (10.8 + j.d(0.4), 6.6 + j.d(0.3), np.pi)]
    real = j.pick(4, 3)
    rx, ry = j.d(0.5), j.d(0.4)
    for k, (x, y, a) in enumerate(pos):
        w.shapes.append(bay_module(x, y, open_=(k == real), ang=a))
    w.shapes.append(lambda px, py: sd_ring(px, py, 7.0 + rx, 4.5 + ry, 1.0, 0.08))
    gx, gy, ga = pos[real]
    goal = (10.45, 6.6) if j.canonical else (gx - 0.35 if ga else gx + 0.35, gy)
    out.append(Variant("orbital", "OrbitDecoys4", (DC, CH), w, ORB_BODIES,
                       (7.0 + j.d(2.0), 0.8, 1.57), [goal]))

    # O3 truss: three truss frames (loops) with inspection points
    w = _orb_world()
    frames = [(3.4 + j.d(0.3), 4.5 + j.d(0.6)), (7.0 + j.d(0.3), 4.5 + j.d(0.6)),
              (10.6 + j.d(0.3), 4.5 + j.d(0.6))]
    for cx, cy in frames:
        w.shapes.append(_box(cx, cy, 1.2, 1.2))
    (x1, y1), (x2, y2), (x3, y3) = frames
    out.append(Variant("orbital", "OrbitTruss3", (LP,), w, ORB_BODIES,
                       (1.0 + j.d(0.3), 1.0 + j.d(0.3), 0.5),
                       [(x1, y1 - 1.5), (x2, y2 + 1.5), (x3, y3 - 1.5)]))

    # O4 debris band on a cylinder: along-track wraps; one capturable fragment among look-alikes
    w = _orb_world(wrap=True)
    frags = debris_frags(seed=j.seed(4))
    for x, y, a in frags:
        w.shapes.append(_box(x, y, 0.32, 0.18, a))
    out.append(Variant("orbital", "OrbitDebrisBand", (GL, DC), w, ORB_BODIES,
                       (1.0 + j.d(1.0), 4.5 + j.d(0.3), 0.0),
                       [frags[5][:2]], goal_tol=0.8, hazards=_bands()))

    # O5 nested: a dock inside a module inside two keep-out rings, gates on opposite sides
    dx, dy, psi = j.d(0.8), j.d(0.25), j.d(0.6)
    w = _orb_world()
    w.shapes.append(bay_module(7.0 + dx, 4.5 + dy, ang=np.pi + psi))
    k1 = ring_gate(7.0 + dx, 4.5 + dy, 2.2, 0.14, 0.0 + psi, 0.62)
    k2 = ring_gate(7.0 + dx, 4.5 + dy, 3.6, 0.14, np.pi + psi, 0.62)
    if j.canonical:
        goal = (6.65, 4.5)
    else:
        goal = (7.0 + dx - 0.35 * np.cos(psi), 4.5 + dy - 0.35 * np.sin(psi))
    out.append(Variant("orbital", "OrbitNested2", (NE, BN), w, ORB_BODIES,
                       (13.0, 8.2 + j.d(0.3), 3.6), [goal], hazards=[k1, k2]))

    # O6 a narrow bay only the small craft fits (same station, different topology)
    dx, dy = j.d(1.0), j.d(1.4)
    w = _orb_world()
    w.shapes.append(lambda px, py: np.maximum(sd_box(px, py, 7.0 + dx, 4.5 + dy, 2.4, 1.6),
                                              -sd_box(px, py, 7.6 + dx, 4.5 + dy, 1.9, 0.33)))
    out.append(Variant("orbital", "OrbitNarrowBay", (EB, BN, CH), w, ORB_BODIES,
                       (12.0, 4.5 + dy + j.d(1.5), np.pi), [(6.2 + dx, 4.5 + dy)]))
    return out


# =============================================================================
# 2. Lava tubes and planetary surface
# =============================================================================

LAVA_BODIES = [B.ROVER, B.HOPPER]


def _lava_world(tubes):
    w = World(W, H)
    rough = lambda px, py: 0.06 * (value_noise(px, py, 0.5, 2) - 0.5)  # noqa: E731
    w.shapes.append(lambda px, py: free_space(*tubes)(px, py) + rough(px, py))
    return w


def lava(j: Jitter = CANON):
    out = []
    # L1 braid: three loops in the tube network
    tubes = [capsule(0.6, 4.5, 3.0, 4.5, 0.6)]
    for x0 in (3.0, 6.4, 9.8):
        x1, xm = x0 + 3.4, x0 + 1.7 + j.d(0.35)
        ya, yb = 2.2 + j.d(0.35), 6.8 + j.d(0.35)
        tubes += [capsule(x0, 4.5, xm, ya, 0.55), capsule(xm, ya, x1, 4.5, 0.55),
                  capsule(x0, 4.5, xm, yb, 0.55), capsule(xm, yb, x1, 4.5, 0.55)]
    out.append(Variant("lava", "LavaBraid3", (LP,), _lava_world(tubes), LAVA_BODIES,
                       (1.4, 4.5, 0.0), [(13.0, 4.5)]))

    # L2 constriction: a chamber behind a neck only the hopper fits
    dn, ds = j.d(0.8), j.d(1.0)
    tubes = [capsule(0.6, 4.5, 8.4 + dn, 4.5, 0.7), capsule(8.4 + dn, 4.5, 10.8, 4.5, 0.27),
             _disc(11.6, 4.5, 1.5), capsule(4.0 + ds, 4.5, 5.0 + ds, 1.4, 0.55)]
    out.append(Variant("lava", "LavaConstriction", (CH, BN, EB), _lava_world(tubes),
                       LAVA_BODIES, (6.8 + j.d(1.0), 4.5, 0.0), [(11.8, 4.5)]))

    # L3 stubs: four side branches; three end in collapses (decoys), one opens to a chamber
    tubes = [capsule(0.6, 4.5, 13.4, 4.5, 0.6)]
    real = j.pick(4, 2)
    goal = None
    for k, x in enumerate((2.8 + j.d(0.3), 5.6 + j.d(0.3), 8.4 + j.d(0.3), 11.2 + j.d(0.3))):
        up = k % 2 == 0
        tubes.append(capsule(x, 4.5, x, 1.4 if up else 7.6, 0.45))
        if k == real:
            goal = (x, 1.2 if up else 7.8)
            tubes.append(_disc(*goal, 0.9))
    out.append(Variant("lava", "LavaStubs4", (DC, CH), _lava_world(tubes), LAVA_BODIES,
                       (1.2, 4.5, 0.0), [goal]))

    # L4 pits: a loop whose upper side is lined with collapse pits (terminal); about
    # 1 m stays open beside them, so both bodies keep the loop but must skirt the pits
    tubes = [capsule(1.0, 4.5, 4.0, 2.0, 0.85), capsule(4.0, 2.0, 10.0, 2.0, 0.95),
             capsule(10.0, 2.0, 13.0, 4.5, 0.85), capsule(1.0, 4.5, 4.0, 7.0, 0.85),
             capsule(4.0, 7.0, 10.0, 7.0, 0.85), capsule(10.0, 7.0, 13.0, 4.5, 0.85)]
    pits = [blob(x, 1.45, 0.32, j.seed(k), 0.1)
            for k, x in enumerate((5.2 + j.d(0.4), 7.0 + j.d(0.4), 8.8 + j.d(0.4)))]
    pit_zone = lambda px, py: np.minimum.reduce([p(px, py) - 0.05 for p in pits])  # noqa: E731
    out.append(Variant("lava", "LavaPits", (HZ, LP), _lava_world(tubes), LAVA_BODIES,
                       (1.4, 4.5, -0.8), [(12.6, 4.5)], hazards=[pit_zone]))

    # L5 levels: an upper tube crosses over the lower one; a collapse joins them (portal)
    px_ = 10.5 + j.d(1.5)
    tubes = [capsule(0.6, 4.5, 13.4, 4.5, 0.6), _disc(px_, 4.5, 0.9)]
    upper = lambda px, py: np.minimum(sd_segment(px, py, 2.6, 1.0, px_, 1.0, 0.55),  # noqa: E731
                                      sd_segment(px, py, px_, 1.0, px_, 4.5, 0.55))
    out.append(Variant("lava", "LavaLevels2", (LV,), _lava_world(tubes), LAVA_BODIES,
                       (2.0, 4.5, 0.0), [(3.2 + j.d(0.4), 1.0)], goal_layers=(1,),
                       level2=lambda px, py: -upper(px, py), portals=[(px_, 4.4)]))

    # L6 craters on the surface: rims are walls for the rover; the hopper clears them
    w = World(W, H)
    craters = [(3.4 + j.d(0.4), 4.5 + j.d(0.4), 2.0, 0.6 + j.d(0.5)),
               (9.6 + j.d(0.3), 3.0 + j.d(0.3), 1.6, 2.2 + j.d(0.5)),
               (10.0 + j.d(0.3), 6.6 + j.d(0.2), 1.2, 4.0 + j.d(0.5))]
    for cx, cy, r, gap in craters:
        w.shapes.append(ring_gate(cx, cy, r, 0.22, gap, 0.45))
    hopper = replace(B.HOPPER, footprint=lambda d, px, py: np.maximum(d, 0.5))
    out.append(Variant("lava", "CraterRims", (EB, NE), w, [B.ROVER, hopper],
                       (6.5 + j.d(0.5), 8.0, -1.2), [craters[0][:2]]))
    return out


# =============================================================================
# 3. Subterranean mine
# =============================================================================

MINE_BODIES = [B.ROBOT, B.TRUCK]

#: The room-and-pillar tether as laid at the start, anchor first (a drivable path).
MINE_TETHER = ((0.6, 4.5), (1.6, 3.4), (3.3, 3.4), (5.5, 3.4), (5.5, 5.6), (8.8, 5.6),
               (9.9, 5.6), (9.9, 3.4))


def _mine_world(drifts, rubble=()):
    w = World(W, H)
    w.shapes.append(free_space(*drifts))
    w.shapes += list(rubble)
    return w


def mine(j: Jitter = CANON):
    out = []
    # M1 grid: 1.4 m drifts and crosscuts make loops (the 1.1 m truck has margin)
    ys = (1.6 + j.d(0.3), 4.5 + j.d(0.4), 7.4 + j.d(0.3))
    xs = (2.0 + j.d(0.6), 7.0 + j.d(0.8), 12.0 + j.d(0.6))
    drifts = [capsule(0.6, y, 13.4, y, 0.7) for y in ys] + \
             [capsule(x, ys[0], x, ys[2], 0.7) for x in xs]
    out.append(Variant("mine", "MineGrid4", (LP,), _mine_world(drifts), MINE_BODIES,
                       (1.0, ys[0], 0.0), [(xs[2], ys[2])]))

    # M2 raise: a stope reached by a raise too narrow for the truck
    rx, ax = 9.0 + j.d(1.5), 3.0 + j.d(0.8)
    drifts = [capsule(0.6, 7.4, 13.4, 7.4, 0.7), capsule(rx, 7.4, rx, 2.4, 0.3),
              _box(rx, 2.2, 1.6, 1.0), capsule(ax, 7.4, ax, 2.0, 0.7)]
    out.append(Variant("mine", "MineRaise", (BN, EB, CH), _mine_world(drifts), MINE_BODIES,
                       (rx - 0.4, 7.4, 0.0), [(rx, 2.0)]))

    # M3 collapse: four stopes; three sealed by rubble (decoys); 0.8 m accesses keep
    # the truck out, and the stopes stay >= 0.5 m^2 pockets for it
    drifts = [capsule(0.6, 4.5, 13.4, 4.5, 0.7)]
    rubble = []
    real = j.pick(4, 1)
    goal = None
    for k, x in enumerate((2.6 + j.d(0.3), 5.6 + j.d(0.3), 8.6 + j.d(0.3), 11.6 + j.d(0.3))):
        y = 1.6 if k % 2 == 0 else 7.4
        drifts += [capsule(x, 4.5, x, y, 0.4), _box(x, y, 1.2, 0.95)]
        if k != real:
            rubble.append(_box(x, 3.0 if y < 4.5 else 6.0, 0.65, 0.25, 0.25))
        else:
            goal = (x, y)
    out.append(Variant("mine", "MineCollapse3", (DC, CH), _mine_world(drifts, rubble),
                       MINE_BODIES, (1.0, 4.5, 0.0), [goal]))

    # M4 room and pillar with a tether: many loops; the tether limits winding
    w = World(W, H)
    for x in np.arange(2.2, 13.0, 2.2):
        for y in (2.25, 4.5, 6.75):
            w.shapes.append(_box(x, y, 0.55, 0.45))
    out.append(Variant("mine", "MineTether", (TH, LP), w, MINE_BODIES[:1], (9.9, 3.4, -1.2),
                       [(12.0, 1.0)], tether=Tether(13.25, MINE_TETHER[0], MINE_TETHER)))

    # M5 levels: two levels drawn over each other, joined by a ramp at each end
    drifts = [capsule(0.8, 3.0, 13.2, 3.0, 0.7), capsule(0.8, 3.0, 0.8, 6.0, 0.7),
              capsule(13.2, 3.0, 13.2, 6.0, 0.7)]
    gx = 7.0 + j.d(2.5)
    lower = lambda px, py: np.minimum(sd_segment(px, py, 0.8, 6.0, 13.2, 6.0, 0.7),  # noqa: E731
                                      sd_box(px, py, gx, 7.4, 1.4, 0.9))
    edges = lambda px, py: np.minimum(np.minimum(px, W - px), np.minimum(py, H - py))  # noqa: E731
    out.append(Variant("mine", "MineLevels2", (LV, LP), _mine_world(drifts), MINE_BODIES,
                       (3.0 + j.d(1.5), 3.0, 0.0), [(gx, 7.6)], goal_layers=(1,),
                       level2=lambda px, py: np.minimum(-lower(px, py), edges(px, py)),
                       portals=[(0.8, 6.0), (13.2, 6.0)]))

    # M6 nested: a stope inside a panel inside the level; the 1.4 m outer drift
    # lets the truck patrol, the 0.8 m accesses admit only the robot
    yl, yr = 4.5 + j.d(1.2), 4.5 + j.d(0.08)
    drifts = [lambda px, py: np.maximum(sd_box(px, py, 7, 4.5, 6.2, 3.9),
                                        -sd_box(px, py, 7, 4.5, 4.8, 2.5)),
              lambda px, py: np.maximum(sd_box(px, py, 7, 4.5, 4.2, 1.9),
                                        -sd_box(px, py, 7, 4.5, 3.2, 1.1)),
              _box(7, 4.5, 1.6, 0.5),
              capsule(1.3, yl, 3.3, yl, 0.4), capsule(10.6, yr, 8.2, yr, 0.4)]
    out.append(Variant("mine", "MineNested2", (NE,), _mine_world(drifts), MINE_BODIES,
                       (7.0 + j.d(4.0), 0.9, 0.0), [(7.0 + j.d(1.0), 4.5)]))
    return out


# =============================================================================
# 4. Under-ice ocean
# =============================================================================

ICE_BODIES = [B.AUV, B.ROV]

#: The under-ice tether as laid at the start, launch hole first.
ICE_TETHER = ((1.0, 1.0), (3.2, 2.8), (4.6, 2.5), (6.2, 3.4), (7.4, 4.8), (11.2, 5.0),
              (12.2, 3.0))


def _ice_world():
    return World(W, H, border=False)


def _current(x, y):
    return 0.9 + 0.3 * np.sin(y * 0.8), 0.25 * np.cos(x * 0.5)


def _channel(x, y, dx=0.0):
    """A 2.6 m/s jet through the channel between the keels, 0.4 m/s elsewhere."""
    jet = (np.abs(y - 4.5) < 1.3) & (x > 4.6 + dx) & (x < 9.4 + dx)
    return np.where(jet, 2.6, 0.4), np.zeros_like(np.asarray(x, float))


def underice(j: Jitter = CANON):
    out = []
    # I1 a cavity in a keel; the current makes the return slow (directed)
    kx, ky = 9.6 + j.d(0.6), 4.5 + j.d(0.8)
    w = _ice_world()
    w.shapes += [keel_cavity(kx, ky, 2.4, j.seed(1)),
                 blob(3.0 + j.d(0.5), 2.4 + j.d(0.4), 1.2, j.seed(2)),
                 blob(3.4 + j.d(0.5), 7.0 + j.d(0.4), 1.0, j.seed(3))]
    out.append(Variant("underice", "IceKeelCavity", (CH, BN, DR), w, ICE_BODIES,
                       (5.6 + j.d(0.4), 4.5 + j.d(0.8), 0.0), [(kx, ky)], flow=_current))

    # I2 sealed brine pockets: three keels look like the cavity, one is real
    w = _ice_world()
    real = j.pick(4, 2)
    goal = None
    keels = [(3.0 + j.d(0.4), 2.6 + j.d(0.3)), (10.8 + j.d(0.4), 2.6 + j.d(0.3)),
             (3.0 + j.d(0.4), 6.6 + j.d(0.3)), (10.8 + j.d(0.4), 6.6 + j.d(0.3))]
    for k, (x, y) in enumerate(keels):
        w.shapes.append(keel_cavity(x, y, 1.5, j.seed(k + 4), ent_ang=0.0 if x < 7 else np.pi,
                                    open_=(k == real)))
        if k == real:
            goal = (x, y)
    out.append(Variant("underice", "IcePockets3", (DC, CH), w, ICE_BODIES, (7.0, 4.5, 1.57),
                       [goal]))

    # I3 a strong channel between keels; the return goes round the outside in
    # slack water (the keels stop about 1 m short of the map edge)
    cx = j.d(0.8)
    w = _ice_world()
    w.shapes += [blob(7.0 + cx, 2.2, 1.2, j.seed(7), 0.1), blob(7.0 + cx, 6.8, 1.2, j.seed(8), 0.1),
                 blob(2.0 + j.d(0.3), 4.5 + j.d(0.4), 0.8, j.seed(9)),
                 blob(12.0 + j.d(0.3), 4.5 + j.d(0.4), 0.8, j.seed(10))]
    flow = _channel if j.canonical else (lambda x, y: _channel(x, y, cx))
    out.append(Variant("underice", "IceCurrent", (DR, LP), w, ICE_BODIES, (4.2 + cx, 4.5, 0.0),
                       [(10.6 + cx, 4.5)], flow=flow))

    # I4 a tethered ROV: the tether from the launch hole winds round keels
    w = _ice_world()
    w.shapes += [blob(4.6, 4.5, 1.2, 11), blob(9.4, 3.0, 1.1, 12), blob(9.6, 6.8, 1.0, 13)]
    out.append(Variant("underice", "IceTether", (TH, LP), w, ICE_BODIES[1:], (12.2, 3.0, -1.2),
                       [(9.4, 8.6)], tether=Tether(13.0, ICE_TETHER[0], ICE_TETHER)))

    # I5 drift: the floe rotates on a schedule, then seals the cavity
    kx, ky, ks = 8.0 + j.d(0.8), 4.5 + j.d(0.8), j.seed(14)
    w = _ice_world()
    w.shapes += [keel_cavity(kx, ky, 2.4, ks, ent_ang=np.pi),
                 blob(2.6 + j.d(0.5), 2.0 + j.d(0.5), 1.0, j.seed(15))]
    rest = list(w.shapes[1:])
    phases = [[keel_cavity(kx, ky, 2.4, ks, ent_ang=np.pi)] + rest,
              [keel_cavity(kx, ky, 2.4, ks, ent_ang=3 * np.pi / 4)] + rest,
              [keel_cavity(kx, ky, 2.4, ks, open_=False)] + rest]
    out.append(Variant("underice", "IceDrift", (DY, CH), w, ICE_BODIES,
                       (4.4 + j.d(0.4), 4.5 + j.d(1.0), 0.0), [(kx, ky)],
                       phases=phases, phase_time=30.0))

    # I6 a pressure ridge with gaps of 0.51, 0.52, 0.85 and 0.95 m: the ROV (0.44 m)
    # fits all four, the AUV (0.6 m) only the last two; the end keels run past
    # the map edge, so neither body slips round the ends
    w = _ice_world()
    if j.canonical:
        xs = (1.08, 3.85, 6.63, 9.74, 12.95)
    else:   # the same four gaps, in a seeded order
        xs = [1.08]
        for g in j.perm((0.51, 0.52, 0.85, 0.95)):
            xs.append(xs[-1] + 2.26 + g)
    for x in xs:
        w.shapes.append(_disc(x, 4.5, 1.13))
    out.append(Variant("underice", "IceRidgeGaps", (BN, EB, LP), w, ICE_BODIES,
                       (6.7 + j.d(2.5), 8.0, 0.0), [(6.7 + j.d(2.5), 1.2)]))
    return out


# =============================================================================
# 5. UAV search and rescue
# =============================================================================

UAV_BODIES = [B.QUAD, B.FIXEDWING]
_UAV_RADII = [b.r for b in UAV_BODIES]


def _wind(x, y):
    return -1.0 + 0 * np.asarray(x, float), 0.25 + 0 * np.asarray(y, float)


def uav(j: Jitter = CANON):
    out = []
    # U1 voids in a rubble field
    gx, gy = 7.0 + j.d(2.0), 4.5 + j.d(1.5)
    w = World(W, H)
    rubble_field(w, np.random.default_rng(j.seed(31)), (1, 1, 13, 8), 70,
                 keep=[(gx, gy, 1.0), (1.2, 8.0, 1.0)], radii=_UAV_RADII)
    out.append(Variant("uav", "RubbleVoids", (CH, LP), w, UAV_BODIES, (1.2, 8.0, 0.0),
                       [(gx, gy)]))

    # U2 thermal decoys: warm machinery reads like a person
    w = World(W, H)
    keep = [(3, 2.4, 0.9), (11, 2.4, 0.9), (3, 6.6, 0.9), (11, 6.6, 0.9), (7, 4.5, 0.8)]
    rubble_field(w, np.random.default_rng(j.seed(32)), (1, 1, 13, 8), 40, keep=keep,
                 radii=_UAV_RADII)
    real = keep[j.pick(4, 2)]
    out.append(Variant("uav", "RubbleThermal3", (DC,), w, UAV_BODIES, (7.0, 4.5, 0.0),
                       [(float(real[0]), real[1])]))

    # U3 a steady crosswind makes upwind legs expensive (directed)
    gy = 4.5 + j.d(1.5)
    w = World(W, H)
    rubble_field(w, np.random.default_rng(j.seed(33)), (4, 1, 10, 8), 26, keep=[(7, gy, 0.9)],
                 radii=_UAV_RADII)
    out.append(Variant("uav", "RubbleWind", (DR,), w, UAV_BODIES, (12.8, 4.5 + j.d(1.5), np.pi),
                       [(7.0, gy)], flow=_wind))

    # U4 a forest corridor: the fixed-wing cannot U-turn inside it (it can take the side gap)
    cy, sx = 4.5 + j.d(1.0), 11.0 + j.d(1.5)
    w = World(W, H)
    rng = np.random.default_rng(j.seed(34))
    trees = [(x, y) for x in np.arange(0.8, 13.4, 0.75) for y in np.arange(0.8, 8.4, 0.75)
             if not (abs(y - cy) < 1.0 or (abs(x - sx) < 1.2 and y < cy))]
    for x, y in trees:
        w.shapes.append(_disc(x + rng.uniform(-0.1, 0.1), y + rng.uniform(-0.1, 0.1), 0.3))
    out.append(Variant("uav", "ForestCorridor", (BN, EB), w, UAV_BODIES, (1.6, cy, 0.0),
                       [(sx, 1.2)]))

    # U5 a person in a courtyard inside a building inside a fence; the 0.66 m
    # passage admits the quad, not the fixed-wing; the fence gate is 1.3 m
    fy, by = 4.5 + j.d(2.5), 4.5 + j.d(0.5)
    w = World(W, H)
    fence = lambda px, py: np.maximum(  # noqa: E731
        np.maximum(sd_box(px, py, 7, 4.5, 6.4, 4.0), -sd_box(px, py, 7, 4.5, 6.25, 3.85)),
        -sd_box(px, py, 0.6, fy, 0.4, 0.65))
    building = lambda px, py: np.maximum(  # noqa: E731
        np.maximum(sd_box(px, py, 7, 4.5, 3.6, 2.4), -sd_box(px, py, 7, 4.5, 1.6, 1.0)),
        -sd_box(px, py, 9.6, by, 1.25, 0.33))
    w.shapes += [fence, building]
    out.append(Variant("uav", "Courtyard", (NE, CH), w, UAV_BODIES,
                       (1.6 + j.d(0.5), 1.2 + j.d(0.3), 0.0), [(7.0 + j.d(0.8), 4.5 + j.d(0.4))]))

    # U6 city blocks: several people spread over a block grid (loops, several goals)
    w = World(W, H)
    for x in (2.6, 7.0, 11.4):
        for y in (2.4, 6.6):
            w.shapes.append(_box(x + j.d(0.25), y + j.d(0.25), 1.5, 1.1))
    out.append(Variant("uav", "CityBlocks6", (LP,), w, UAV_BODIES, (0.8, 4.5 + j.d(0.4), 0.0),
                       [(4.8 + j.d(0.2), 1.0), (9.2 + j.d(0.2), 4.5 + j.d(0.3)),
                        (13.3, 8.0)]))
    return out


# =============================================================================
# 6. Industrial inspection
# =============================================================================


def _plant(name, props, walks, solids, gauges, start, levels=None):
    """A plant floor: the scout walks catwalks only, the drone flies over everything."""
    w = World(W, H, border=False)
    walk_d = lambda px, py: np.minimum.reduce([f(px, py) for f in walks])  # noqa: E731
    w.shapes += solids
    scout = replace(B.SCOUT, footprint=lambda d, px, py: np.minimum(d, -walk_d(px, py)))
    v = Variant("plant", name, props, w, [scout, B.DRONE], start, list(gauges))
    if levels is not None:
        v.level2 = lambda px, py: -levels(px, py)
        v.portals = [(1.3, 7.6), (12.7, 7.6)]
        v.goal_layers = (1,)
    return v


def _walk(x, y, hw, hh):
    return _box(x, y, max(hw, 0.4), max(hh, 0.4))


def _ring(x, y, r):
    return lambda px, py: sd_ring(px, py, x, y, r, 0.4)


def _on_ring(x, y, r, ang):
    return (x + r * float(np.cos(ang)), y + r * float(np.sin(ang)))


def plant(j: Jitter = CANON):
    # P1 two ring catwalks round tanks, joined by a walk; a gauge on each ring
    x1, x2, y = 3.6 + j.d(0.4), 10.4 + j.d(0.4), 4.5 + j.d(0.3)
    a1, a2 = j.d(1.0), j.d(1.0)
    if j.canonical:
        link, gauges = _walk(7.0, 4.5, 2.0, 0.4), [(3.6, 2.5), (10.4, 6.5)]
    else:
        link = _walk(0.5 * (x1 + x2), y, 0.5 * (x2 - x1) - 1.4, 0.4)
        gauges = [_on_ring(x1, y, 2.0, -np.pi / 2 + a1), _on_ring(x2, y, 2.0, np.pi / 2 + a2)]
    ring2 = _plant("CatwalkRing2", (LP,), [_ring(x1, y, 2.0), _ring(x2, y, 2.0), link],
                   [_disc(x1, y, 1.2), _disc(x2, y, 1.2)], gauges, (1.6, y, 1.57))

    # P2 a spur up to a bridge over a tank: a chamber behind a bottleneck
    ds = j.d(0.8)
    spur = _plant("CatwalkSpur", (CH, BN),
                  [_walk(7.0, 7.4, 6.2, 0.32), _walk(11.6 + ds, 4.4, 0.3, 3.0),
                   _walk(10.2 + ds, 1.4, 1.7, 0.3)],
                  [_disc(12.8 + ds, 2.6, 0.9), _box(5.0, 3.0, 3.0, 1.2)],
                  [(8.6 + ds, 1.4)], (1.4, 7.4, 0.0))

    # P3 two levels joined by ladders at each end; the gauge is on the lower level
    levels = _plant("CatwalkLevels2", (LV,),
                    [_walk(7.0, 2.4, 6.0, 0.4), _walk(1.3, 5.0, 0.4, 2.9),
                     _walk(12.7, 5.0, 0.4, 2.9)],
                    [_disc(7.0 + j.d(1.0), 5.0, 1.2)], [(7.0 + j.d(3.0), 7.6)],
                    (3.0 + j.d(1.5), 2.4, 0.0), levels=_box(7.0, 7.6, 6.1, 0.4))

    # P4 four branches to four tanks; one tank has a gauge
    bx = (5.0 + j.d(0.4), 9.0 + j.d(0.4))
    real = j.pick(4, 3)
    branches = [(x, yb) for x in bx for yb in (3.4, 5.6)]
    gx, gyb = branches[real]
    decoys = _plant("CatwalkDecoys3", (DC,),
                    [_walk(7.0, 4.5, 6.2, 0.4)] + [_walk(x, yb, 0.4, 1.0) for x, yb in branches],
                    [_disc(x, yt, 0.95) for x in bx for yt in (1.4, 7.6)],
                    [(gx, gyb - 0.7 if gyb < 4.5 else gyb + 0.7)], (1.2, 4.5, 0.0))

    # P5 catwalk graph vs open air: the scout must go round, the drone flies over
    d1, d2 = j.d(1.0), j.d(1.0)
    dual = _plant("PlantDual", (EB, LP),
                  [_walk(7.0, 4.5, 6.0, 0.32), _walk(4.0 + d1, 2.4, 0.3, 2.1),
                   _walk(10.0 + d2, 6.6, 0.3, 2.1)],
                  [_disc(4.0 + d1, 6.4, 1.3), _disc(10.0 + d2, 2.4, 1.3),
                   _box(7.0, 8.8, 6.5, 0.25)],                       # the wall meets the map edge
                  [(4.0 + d1, 0.8), (10.0 + d2, 8.2)], (1.4, 4.5, 0.0))

    # P6 nested rings round a tank; the gauge is on the inner ring
    ag = j.d(1.2)
    gauge = (7.0, 2.5) if j.canonical else _on_ring(7.0, 4.5, 2.0, -np.pi / 2 + ag)
    nested = _plant("PlantNested2", (NE,),
                    [_ring(7.0, 4.5, 3.6), _ring(7.0, 4.5, 2.0),
                     _walk(12.0, 4.5, 1.4, 0.4), _walk(4.2, 4.5, 0.9, 0.4)],
                    [_disc(7.0, 4.5, 1.1)], [gauge], (12.8, 4.5, np.pi))
    return [ring2, spur, levels, decoys, dual, nested]


_BUILDERS = {"orbital": orbital, "lava": lava, "mine": mine, "underice": underice,
             "uav": uav, "plant": plant}


@cache
def _mission(m):
    return tuple(_BUILDERS[m]())


def mission(m: str) -> list:
    """The six variants of mission ``m``, in roster order."""
    return list(_mission(m))


def all_variants() -> list:
    return [v for m in MISSIONS for v in _mission(m)]


def variant(name: str, seed: int | None = None) -> Variant:
    """Variant ``name``: the canonical world, or for ``seed >= 1`` its
    certified procedural instance (see :mod:`~topogym.missions.procedural`)."""
    if seed:
        from topogym.missions.procedural import instance

        return instance(name, int(seed))
    return next(v for v in all_variants() if v.name == name)
