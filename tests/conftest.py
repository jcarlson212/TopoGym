"""Suite-wide test configuration: which tests are slow.

``make test-fast`` (``pytest -m "not slow"``) skips the tests marked
slow; ``make test``, the pre-push hook and CI run everything. (Collecting
them first was tried and doubled the ``-n auto`` wall time: xdist's
initial batches then hand one worker several of them.)

A test is slow if it carries ``@pytest.mark.slow`` itself (real training
loops) or is listed in :data:`SLOW` below: tests that build several
large certified worlds, measured at over 8 s each on a 12-core laptop
(2026-12-12). Refresh the list from ``pytest -n auto --durations=50``.
"""

from __future__ import annotations

import pytest

#: Test functions (``file::name``, every parametrization) that build
#: large worlds or train for real.
SLOW = frozenset({
    "tests/baselines/gridworld2dv1/test_baselines.py::test_contiguous_exposure_keeps_one_world_for_a_run",
    "tests/baselines/gridworld2dv1/test_baselines.py::test_curves_are_fractions_so_sizes_are_comparable",
    "tests/baselines/gridworld2dv1/test_parallel.py::test_parallel_and_serial_agree_exactly",
    "tests/canonical/test_canonical.py::test_multi_goal_placement",
    "tests/envs/test_envs.py::test_registry_goal_is_reachable_with_buffer",
    "tests/envs/test_envs.py::test_standalone_family_puts_its_goal_beyond_one_episode",
    "tests/generation/test_door_separation.py::test_seeds_move_the_achieved_separation_too",
    "tests/generation/test_door_separation.py::test_seeds_move_the_chambers",
    "tests/generation/test_open_field_ring.py::test_an_oversized_radius_clamps_instead_of_escaping",
    "tests/generation/test_open_field_ring.py::test_growing_the_world_leaves_the_ring_alone",
    "tests/generation/test_open_field_ring.py::test_open_floor_lies_beyond_the_ring",
    "tests/generation/test_open_field_ring.py::test_the_ring_sits_at_the_requested_radius",
    "tests/generation/test_open_field_ring.py::test_zero_radius_keeps_the_old_ring",
    "tests/generation/test_placement.py::test_chamber_count_rings_the_perimeter",
    "tests/missions/test_certify.py::test_tether_binds_with_margin",
    "tests/missions/test_procedural.py::test_first_test_seed_passes_acceptance",
    "tests/missions/test_procedural.py::test_published_seeds_reproduce_their_certificates",
    "tests/registry/test_registry.py::test_min_sep_override_and_packing_check",
})


def _function_id(item: pytest.Item) -> str:
    return item.nodeid.split("[", 1)[0]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    slow_mark = pytest.mark.slow
    for item in items:
        if _function_id(item) in SLOW:
            item.add_marker(slow_mark)


def pytest_configure(config: pytest.Config) -> None:
    rootdir = config.rootpath
    missing = [n for n in SLOW if not (rootdir / n.split("::", 1)[0]).exists()]
    if missing:
        raise pytest.UsageError(f"tests/conftest.py SLOW names missing files: {missing}")
