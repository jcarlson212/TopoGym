"""Profile the mission physics backends on this machine.

Two measurements, written to one JSON per machine (the docs table and the
paper's backend table are built from these files):

- ``single``: for each installed backend, over a sample of (variant,
  body) pairs, decisions per second per observation mode for one env in
  one process, the reset cost, and the one-off grid bake.
- ``parallel``: aggregate decisions per second with N independent envs
  in N worker processes (one env each, lidar observations), for each N in
  ``--procs``; shows how throughput scales with cores.

    python scripts/profile_backends.py [--procs 1 2 4 8] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import time

import numpy as np

PAIRS = [("MineGrid4", "robot"), ("IceCurrent", "auv"), ("OrbitDebrisBand", "rcs"),
         ("RubbleVoids", "quad"), ("CatwalkLevels2", "scout"), ("MineTether", "robot")]
OBS = ("lidar", "vector", "rgb")


def _rate(env, n, seed=0):
    rng = np.random.default_rng(seed)
    acts = rng.uniform(-1, 1, (n,) + env.action_space.shape).astype(np.float32)
    env.reset(seed=seed)
    t = time.perf_counter()
    for a in acts:
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            env.reset()
    return n / (time.perf_counter() - t)


def single(steps):
    from topogym.missions import bake as bake_mod
    from topogym.missions.env import MissionEnv
    from topogym.missions.physics import BACKENDS, backend

    rows = []
    for physics in BACKENDS:
        try:
            backend(physics)
        except ImportError:
            print(f"{physics}: extra not installed, skipped", flush=True)
            continue
        for name, body in PAIRS:
            bake_mod._bake.cache_clear()
            t = time.perf_counter()
            bake_mod.bake(name, body)
            bake_s = time.perf_counter() - t
            for obs in OBS:
                env = MissionEnv(name, body, obs_mode=obs, physics=physics)
                t = time.perf_counter()
                for _ in range(20):
                    env.reset()
                reset_ms = (time.perf_counter() - t) / 20 * 1e3
                rows.append(dict(physics=physics, variant=name, body=body, obs_mode=obs,
                                 steps_per_s=round(_rate(env, steps), 1),
                                 reset_ms=round(reset_ms, 3), bake_s=round(bake_s, 3)))
                print(f"{physics:5s} {name:16s} {body:9s} {obs:6s} "
                      f"{rows[-1]['steps_per_s']:9.0f} steps/s  reset {reset_ms:6.2f} ms",
                      flush=True)
    return rows


def _worker(args):
    name, body, physics, steps, seed, start = args
    from topogym.missions.env import MissionEnv

    env = MissionEnv(name, body, physics=physics)
    env.reset(seed=seed)
    while time.time() < start:        # all workers start together
        time.sleep(0.001)
    return _rate(env, steps, seed)


def parallel(procs, steps, physics="ref"):
    rows = []
    ctx = mp.get_context("spawn")
    for name, body in PAIRS[:2]:
        for n in procs:
            with ctx.Pool(n) as pool:
                start = time.time() + 2.0 + 0.05 * n
                rates = pool.map(_worker, [(name, body, physics, steps, i, start)
                                           for i in range(n)])
            rows.append(dict(physics=physics, variant=name, body=body, procs=n,
                             total_steps_per_s=round(sum(rates), 1),
                             per_proc_steps_per_s=round(sum(rates) / n, 1)))
            print(f"{physics:5s} {name:16s} {body:9s} procs={n:4d} "
                  f"{sum(rates):10.0f} steps/s total, {sum(rates) / n:8.0f} per process",
                  flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--procs", type=int, nargs="*", default=[])
    ap.add_argument("--skip-single", action="store_true")
    args = ap.parse_args()
    out = dict(machine=platform.machine(), system=platform.system(),
               python=platform.python_version(), cpus=os.cpu_count(),
               single=[] if args.skip_single else single(args.steps),
               parallel=parallel(args.procs, args.steps) if args.procs else [])
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
