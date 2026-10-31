"""2DContinuousMissions certificates: frozen values, cross-checks, margins.

Every (variant, body) pair must:
- certify to its frozen value (a change here changes a benchmark env);
- agree with an independent beta1 (Euler characteristic, no GUDHI);
- hold under the margin rule (body radius x [0.9, 1.1], half grid).
The extended certificates (turning radius, phases, tether, directed
cost) are checked against their declared design, and the methods
themselves against synthetic worlds with known answers.
"""

import math

import numpy as np
import pytest

from topogym.missions import certify as C
from topogym.missions import variants as V
from topogym.missions.bodies import Body
from topogym.missions.geometry import World, sd_box, sd_disc

#: (goals reached, goals, beta1, sealed pockets) per variant and body.
EXPECTED = {
    "OrbitDock": {"rcs": (1, 1, 2, 0), "tug": (0, 1, 1, 0)},
    "OrbitDecoys4": {"rcs": (1, 1, 5, 1), "tug": (0, 1, 5, 1)},
    "OrbitTruss3": {"rcs": (3, 3, 3, 0), "tug": (3, 3, 3, 0)},
    "OrbitDebrisBand": {"rcs": (1, 1, 11, 0), "tug": (1, 1, 11, 0)},
    "OrbitNested2": {"rcs": (1, 1, 3, 0), "tug": (0, 1, 3, 0)},
    "OrbitNarrowBay": {"rcs": (1, 1, 1, 0), "tug": (0, 1, 1, 0)},
    "LavaBraid3": {"rover": (1, 1, 3, 0), "hopper": (1, 1, 3, 0)},
    "LavaConstriction": {"rover": (0, 1, 0, 1), "hopper": (1, 1, 0, 0)},
    "LavaStubs4": {"rover": (1, 1, 0, 0), "hopper": (1, 1, 0, 0)},
    "LavaPits": {"rover": (1, 1, 1, 0), "hopper": (1, 1, 1, 0)},
    "LavaLevels2": {"rover": (1, 1, 0, 0), "hopper": (1, 1, 0, 0)},
    "CraterRims": {"rover": (1, 1, 2, 0), "hopper": (1, 1, 0, 0)},
    "MineGrid4": {"robot": (1, 1, 4, 0), "truck": (1, 1, 4, 0)},
    "MineRaise": {"robot": (1, 1, 0, 0), "truck": (0, 1, 0, 1)},
    "MineCollapse3": {"robot": (1, 1, 0, 3), "truck": (0, 1, 0, 4)},
    "MineTether": {"robot": (1, 1, 15, 0)},
    "MineLevels2": {"robot": (1, 1, 1, 0), "truck": (1, 1, 1, 0)},
    "MineNested2": {"robot": (1, 1, 2, 0), "truck": (0, 1, 1, 0)},
    "IceKeelCavity": {"auv": (1, 1, 3, 0), "rov": (1, 1, 3, 0)},
    "IcePockets3": {"auv": (1, 1, 4, 3), "rov": (1, 1, 4, 3)},
    "IceCurrent": {"auv": (1, 1, 4, 0), "rov": (1, 1, 4, 0)},
    "IceTether": {"rov": (1, 1, 3, 0)},
    "IceDrift": {"auv": (1, 1, 2, 0), "rov": (1, 1, 2, 0)},
    "IceRidgeGaps": {"auv": (1, 1, 1, 0), "rov": (1, 1, 3, 0)},
    "RubbleVoids": {"quad": (1, 1, 16, 0), "fixedwing": (1, 1, 11, 0)},
    "RubbleThermal3": {"quad": (1, 1, 13, 0), "fixedwing": (1, 1, 12, 0)},
    "RubbleWind": {"quad": (1, 1, 8, 0), "fixedwing": (1, 1, 8, 0)},
    "ForestCorridor": {"quad": (1, 1, 2, 0), "fixedwing": (1, 1, 0, 0)},
    "Courtyard": {"quad": (1, 1, 2, 0), "fixedwing": (0, 1, 1, 1)},
    "CityBlocks6": {"quad": (3, 3, 6, 0), "fixedwing": (3, 3, 6, 0)},
    "CatwalkRing2": {"scout": (2, 2, 2, 0), "drone": (2, 2, 2, 0)},
    "CatwalkSpur": {"scout": (1, 1, 0, 0), "drone": (1, 1, 2, 0)},
    "CatwalkLevels2": {"scout": (1, 1, 1, 0), "drone": (1, 1, 1, 0)},
    "CatwalkDecoys3": {"scout": (1, 1, 0, 0), "drone": (1, 1, 4, 0)},
    "PlantDual": {"scout": (2, 2, 0, 0), "drone": (2, 2, 2, 0)},
    "PlantNested2": {"scout": (1, 1, 2, 0), "drone": (1, 1, 1, 0)},
}

PAIRS = [(n, b) for n, bs in EXPECTED.items() for b in bs]


# -- roster ------------------------------------------------------------------------


def test_roster():
    vs = V.all_variants()
    assert len(vs) == 36 and len({v.name for v in vs}) == 36
    for m in V.MISSIONS:
        assert len(V.mission(m)) == 6
    assert {v.name for v in vs} == set(EXPECTED)
    assert {(v.name, b.name) for v in vs for b in v.bodies} == set(PAIRS)


def test_props_match_mechanics():
    """A tag is a claim: each mechanic tag needs its mechanic, and back."""
    for v in V.all_variants():
        assert set(v.props) <= set(V.PROPS), v.name
        assert (V.TH in v.props) == (v.tether is not None), v.name
        assert (V.DY in v.props) == bool(v.phases), v.name
        assert (V.LV in v.props) == (v.level2 is not None), v.name
        assert (V.DR in v.props) == (v.flow is not None), v.name
        assert (V.GL in v.props) == bool(v.world.wrap[0]), v.name
        if V.HZ in v.props:
            assert v.hazards, v.name


# -- reach -------------------------------------------------------------------------


@pytest.mark.parametrize("name,body", PAIRS)
def test_certificate(name, body):
    v = V.variant(name)
    assert C.reach(v, v.body(body)) == EXPECTED[name][body]


@pytest.mark.parametrize("name,body", PAIRS)
def test_euler_cross_check(name, body):
    v = V.variant(name)
    b = v.body(body)
    if v.level2 is not None and b.levels:
        pytest.skip("two levels: beta1 includes the portal graph")
    assert C.euler_b1(C.reachable_mask(v, b), v.world.wrap[0]) == EXPECTED[name][body][2]


@pytest.mark.parametrize("name,body", PAIRS)
def test_margin_rule(name, body):
    v = V.variant(name)
    assert C.margin(v, v.body(body)) == []


def test_body_that_cannot_start_reaches_nothing():
    w = World(4.0, 4.0)
    w.shapes.append(lambda px, py: sd_box(px, py, 2.0, 2.0, 1.0, 1.0))
    v = V.Variant("test", "Blocked", (), w, [Body("b", 0.2)], (2.0, 2.0, 0.0), [(0.5, 0.5)])
    # no loop is reported for an empty reachable set; the free ring is a sealed pocket
    assert C.reach(v, v.bodies[0]) == (0, 1, 0, 1)


def test_euler_b1_known_shapes():
    yy, xx = np.mgrid[0:60, 0:60]
    rr = (yy - 30) ** 2 + (xx - 30) ** 2
    assert C.euler_b1((rr < 25 ** 2) & (rr > 10 ** 2)) == 1
    two = np.ones((40, 80), bool)
    two[15:25, 10:20] = two[15:25, 50:60] = False
    assert C.euler_b1(two) == 2
    band = np.zeros((20, 50), bool)
    band[5:15] = True
    assert C.euler_b1(band) == 0 and C.euler_b1(band, wrap=True) == 1


# -- turning radius ------------------------------------------------------------------


@pytest.mark.parametrize("name", [v.name for v in V.mission("uav")])
def test_turning_agrees_with_footprint(name):
    """Both brackets agree (certified) and match the footprint certificate."""
    v = V.variant(name)
    b = v.body("fixedwing")
    t = C.turning(v, b)
    assert t["strict"][:2] == t["loose"][:2]
    assert t["strict"][0] == EXPECTED[name]["fixedwing"][0]


def test_forest_corridor_is_irreversible_for_the_fixed_wing():
    v = V.variant("ForestCorridor")
    t = C.turning(v, v.body("fixedwing"), start_th=0.0)
    assert t["strict"][0] == 1 and min(t["strict"][2], t["loose"][2]) > 0.5


@pytest.mark.parametrize("width,ok", [(3.0, False), (3.9, False), (4.4, True), (5.0, True)])
def test_u_turn_needs_the_turning_circle(width, ok):
    """A dead-end corridor: the goal beside the start is reachable iff the
    free band (width - 2r) holds a turning circle (2R)."""
    top = 4.5 - width / 2
    w = World(14.0, 9.0, border=False)
    w.shapes.append(lambda px, py: np.maximum(sd_box(px, py, 7.0, 4.5, 7.5, 5.0),
                                              -sd_box(px, py, 7.0, 4.5, 6.5, width / 2)))
    v = V.Variant("test", "UTurn", (), w, [], (2.0, top + 0.6, 0.0), [(2.0, top + width - 0.6)],
                  goal_tol=0.3)
    clear, _, _ = C.clearance(v, None)
    states = C._turn_reach(C._lattice(clear, 0.45, 1.6), v.start[:2], 0.0)
    assert bool((states.any(0) & C._goal_disc(clear.shape, v.goals[0], 0.3)).any()) == ok


def test_path_curvature():
    t = np.linspace(0, np.pi / 2, 200)
    xy = np.c_[2.0 * np.sin(t), 2.0 * (1 - np.cos(t))]
    assert C.path_curvature(xy, t) == pytest.approx(0.5, rel=1e-3)


# -- phases, tether, directed --------------------------------------------------------


def test_ice_drift_seals_in_its_last_phase():
    got = C.phases(V.variant("IceDrift"))
    assert [p["auv"][0] for p in got] == [1, 1, 0]
    assert [p["rov"][0] for p in got] == [1, 1, 0]


@pytest.mark.parametrize("name", ["MineTether", "IceTether"])
def test_tether_binds_with_margin(name):
    """The declared length leaves the start legal, the goal reachable, and
    still forces unwinding, each by more than the ~3% grid error."""
    r = C.tether(V.variant(name))
    tol = 0.04 * r["L"]
    assert r["start_margin"] > tol and r["reach_margin"] > tol and r["binds_margin"] > tol


@pytest.mark.parametrize("name", ["MineTether", "IceTether"])
def test_tether_is_laid_on_a_drivable_path(name):
    """The body laid the tether, so its path keeps clear of the walls."""
    v = V.variant(name)
    b = v.bodies[0]
    clear, _, _ = C.clearance(v, b)
    for a, c in zip(v.tether.path[:-1], v.tether.path[1:]):
        t = np.linspace(0, 1, 400)
        px, py = a[0] + t * (c[0] - a[0]), a[1] + t * (c[1] - a[1])
        assert clear[(py / C.RES).astype(int), (px / C.RES).astype(int)].min() > b.r, (a, c)
    assert tuple(v.tether.path[-1]) == tuple(v.start[:2])


def test_tether_detour_round_a_wall():
    w = World(14.0, 9.0, border=False)
    # a wall with a gap above it
    w.shapes.append(lambda px, py: sd_box(px, py, 7.0, 3.5, 0.15, 3.5))
    v = V.Variant("test", "Wall", (), w, [Body("b", 0.1)], (5.0, 2.0, 0.0), [(9.0, 2.0)],
                  tether=V.Tether(30.0, (5.0, 2.0), ((5.0, 2.0),)))
    expect = math.dist((5, 2), (7, 7.15)) + math.dist((7, 7.15), (9, 2))
    assert C.tether(v)["d_min"] == pytest.approx(expect, abs=0.4)


def test_tether_classes_round_a_disc():
    w = World(14.0, 9.0, border=False)
    w.shapes.append(lambda px, py: sd_disc(px, py, 7.0, 4.5, 1.0))
    from topogym.missions.grid import edt, grid_points
    xs, ys = grid_points(14.0, 9.0, 0.1)
    free = edt(w.sdf(xs, ys) >= 0, res=0.1) > 0.02
    cuts, dirn = C._ray_cuts(w)
    over = C._word([(3.0, 4.5), (7.0, 6.0), (11.0, 4.5)], cuts, dirn)
    under = C._word([(3.0, 4.5), (7.0, 3.0), (11.0, 4.5)], cuts, dirn)
    assert over != under
    tangent = 2 * math.sqrt(15) + 2 * math.asin(1 / 4)
    a, b = (3.0, 4.5), (11.0, 4.5)
    for word in (over, under):
        assert C._cover_astar(free, cuts, dirn, a, b, word, 0.1) == pytest.approx(tangent, abs=0.3)
    loop = C._push(over, [-x for x in reversed(under)])          # once round the disc
    expect = 2 * math.sqrt(15) + 2 * math.pi - 2 * math.acos(1 / 4)
    assert C._cover_astar(free, cuts, dirn, a, a, loop, 0.1) == pytest.approx(expect, abs=0.5)


@pytest.mark.parametrize("name", [v.name for v in V.all_variants() if v.flow is not None])
def test_directed_return_is_slower(name):
    v = V.variant(name)
    for b in v.bodies:
        there, back, still = C.directed(v, b)
        assert there is not None and back is not None, (name, b.name)
        assert back / there > 1.5 and there < still, (name, b.name)


def test_flow_times_in_a_uniform_current():
    free = np.ones((90, 140), bool)
    current = lambda x, y: (1.0, 0.0)  # noqa: E731
    a, b = (3.0, 4.5), (11.0, 4.5)
    assert C._flow_time(free, current, 2.0, a, b, 0.1) == pytest.approx(8 / 3, abs=0.05)
    assert C._flow_time(free, current, 2.0, b, a, 0.1) == pytest.approx(8.0, abs=0.1)
    torrent = lambda x, y: (3.0, 0.0)  # noqa: E731
    assert C._flow_time(free, torrent, 2.0, b, a, 0.1) is None
