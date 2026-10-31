"""Golden rollouts for the 2DContinuousMissions ids under ``ref`` physics.

``golden.json`` records, per registered mission id, a digest of the
registered configuration, and for every (observation mode, action mode)
combination a digest of the spaces, the reset observation and info,
and ``STEPS`` steps of observation, reward, terminated, truncated and
info under a fixed action sequence (episodes that end are reset and the
rollout continues). ``ref`` is pure floats with its own trig, so these
digests hold on every platform.

As with the gridworld fixtures (COMPATIBILITY.md), a mismatch means an
id changed behaviour; record only for a *new* id::

    python tests/missions/mission_golden.py --write [--only ID ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import zlib

import numpy as np

FIXTURE = pathlib.Path(__file__).resolve().parent / "golden.json"
OBS_MODES = ("lidar", "vector", "rgb")
ACTION_MODES = ("native", "discrete")
STEPS = 100


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "shape": list(value.shape),
                "data": _plain(value.tolist())}
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return repr(value)  # shortest round-trip repr: exact
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return repr(value)


def _feed(h, obs=None, data=None):
    if obs is not None:
        arr = np.ascontiguousarray(obs)
        h.update(f"{arr.dtype.str}{arr.shape}".encode())
        h.update(arr.tobytes())
    if data is not None:
        h.update(json.dumps(_plain(data), sort_keys=True).encode())


def _digest(h):
    return h.hexdigest()[:32]


def actions(env_id, space, n=STEPS):
    """A fixed action sequence per id (seeded by a stable hash)."""
    rng = np.random.default_rng(zlib.crc32(env_id.encode()))
    if hasattr(space, "n"):
        return [int(a) for a in rng.integers(0, space.n, n)]
    return list(rng.uniform(-1.0, 1.0, (n,) + space.shape).astype(np.float32))


def spec_digest(env_id):
    import gymnasium as gym

    spec = gym.spec(env_id)
    h = hashlib.sha256()
    _feed(h, data={"entry_point": str(spec.entry_point), "kwargs": spec.kwargs,
                   "max_episode_steps": spec.max_episode_steps})
    return _digest(h)


def rollout(env_id, obs_mode, action_mode):
    import gymnasium as gym

    env = gym.make(env_id, obs_mode=obs_mode, actions=action_mode)
    try:
        spaces = hashlib.sha256()
        spaces.update(repr(env.observation_space).encode())
        spaces.update(repr(env.action_space).encode())
        obs, info = env.reset(seed=0)
        reset = hashlib.sha256()
        _feed(reset, obs, info)
        steps = hashlib.sha256()
        resets = 0
        for a in actions(env_id, env.action_space):
            obs, reward, term, trunc, info = env.step(a)
            _feed(steps, obs, [reward, term, trunc, info])
            if term or trunc:
                resets += 1
                obs, info = env.reset()
                _feed(steps, obs, info)
        return {"spaces": _digest(spaces), "reset": _digest(reset), "steps": _digest(steps),
                "resets": resets}
    finally:
        env.close()


def record(env_id):
    return {"spec": spec_digest(env_id),
            "rollouts": {f"{o}|{a}": rollout(env_id, o, a)
                         for o in OBS_MODES for a in ACTION_MODES}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="record fixtures (never to fix a failure)")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these ids")
    args = ap.parse_args(argv)
    if not args.write:
        ap.error("checking runs under pytest (tests/missions); pass --write to record")
    import topogym

    data = json.loads(FIXTURE.read_text()) if FIXTURE.exists() else {}
    for env_id in args.only or topogym.missions.env_ids():
        data[env_id] = record(env_id)
        print(env_id, flush=True)
    FIXTURE.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
