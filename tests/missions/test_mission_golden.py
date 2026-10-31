"""Every mission id behaves exactly as recorded in ``golden.json``.

See ``mission_golden.py`` for what is recorded. Mission rollouts are cheap, so
unlike the gridworld golden suite this runs on every test run.
"""

from __future__ import annotations

import json

import mission_golden as G
import pytest

import topogym

RECORDED = json.loads(G.FIXTURE.read_text())


def test_every_id_is_recorded():
    assert sorted(RECORDED) == sorted(topogym.missions.env_ids())


@pytest.mark.parametrize("env_id", sorted(RECORDED))
def test_golden(env_id):
    want = RECORDED[env_id]
    assert G.spec_digest(env_id) == want["spec"], f"{env_id}: registered entry point or kwargs"
    for key, exp in want["rollouts"].items():
        got = G.rollout(env_id, *key.split("|"))
        for field in ("spaces", "reset", "resets", "steps"):
            assert got[field] == exp[field], f"{env_id} {key}: {field}"
