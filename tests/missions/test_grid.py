"""Exact clearance and labelling for the continuous missions (numpy only)."""

import numpy as np
import pytest

from topogym.missions.grid import edt, label


def test_edt_known_distances():
    free = np.ones((5, 7), bool)
    free[2, 3] = False
    d = edt(free)
    assert d[2, 3] == 0
    assert d[2, 0] == 3
    assert d[0, 0] == pytest.approx(np.hypot(2, 3))
    assert edt(free, res=0.05)[2, 0] == pytest.approx(0.15)


def test_edt_wraps_across_the_seam():
    free = np.ones((3, 10), bool)
    free[1, 0] = False
    assert edt(free)[1, 9] == 9
    assert edt(free, wrap=True)[1, 9] == 1


def test_edt_without_obstacles_is_infinite():
    assert np.isinf(edt(np.ones((4, 4), bool))).all()


def test_label_counts_diagonal_contact_as_connected():
    free = np.zeros((4, 4), bool)
    free[0, 0] = free[1, 1] = free[3, 3] = True
    lab, n = label(free)
    assert n == 2
    assert lab[0, 0] == lab[1, 1] == 1 and lab[3, 3] == 2


def test_label_joins_across_the_seam_only_when_glued():
    free = np.zeros((3, 6), bool)
    free[1, 0] = free[0, 5] = True        # diagonal neighbours across the seam
    assert label(free)[1] == 2
    assert label(free, wrap=True)[1] == 1


def test_matches_scipy_on_random_grids():
    nd = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(0)
    for _ in range(40):
        h, w = rng.integers(3, 40, size=2)
        free = rng.random((h, w)) < rng.uniform(0.3, 0.95)
        free[0, 0] = False
        assert np.allclose(edt(free), nd.distance_transform_edt(free))
        tiled = nd.distance_transform_edt(np.concatenate([free] * 3, axis=1))[:, w:2 * w]
        assert np.allclose(edt(free, wrap=True), tiled)
        a, na = label(free)
        b, nb = nd.label(free, structure=np.ones((3, 3), bool))
        assert na == nb and np.array_equal(a, b)
