# Project status

Last reviewed: 2026-12-12 (package version 0.10.0).

This page is updated with each release. For the detail behind any line,
see [CHANGELOG.md](../CHANGELOG.md), [COMPATIBILITY.md](../COMPATIBILITY.md)
and [BENCHMARKS.md](../BENCHMARKS.md). Where the project may head next
is under [Direction](#direction).

## At a glance

| part | status | notes |
|---|---|---|
| GridWorld2D slice | Live, beta | in TopoGym-v1; ids frozen |
| Texture slice | Live, beta | in TopoGym-v1; ids frozen |
| Top slice | Live, beta | in TopoGym-v1; ids frozen |
| TopoGym-v1 benchmark (`gridworld2d-v1` roster) | Published, frozen | splits, protocol and results published |
| Standalone grid families (`EpicChase`, `EnlargedChamberCount`, `OpenFieldChamberCount` and their `…Doors` twins) | Registered, outside any benchmark | listed under `standalone` in `topogym/benchmarks.json` with the reason |
| `TopoGym/Grid2D-v0` sandbox and the spec API (`topogym.spec`) | Available | for building custom worlds; not part of the benchmark |
| Canonical (vision-language) layer | Available, opt-in | schema versioned by `CANONICAL_SPEC_VERSION`; additive changes only |
| Rendering themes `classic`, `hd` | Available | `classic` pixels are frozen; `hd` is what the docs use |
| 2DContinuousMissions | Preview | not in TopoGym-v1; see below |
| Mission physics `ref` | Frozen | the benchmark of record for missions |
| Mission physics `jax`, `mujoco` | Available, not frozen | held to `ref` by conformance tests; may improve |
| Reference baselines (grid) | Published | `random`, `ppo`, `icm-ppo`, `rnd-ppo`, `go-explore-phase1` in the repo (`go-explore-phase1and2` is implemented, results not published); TopoExplore results are published, its implementation is not in the public tree |
| Mission baselines | Not published | |

## Frozen and stable

### The compatibility promise

An environment id is a promise: the same id, seed and actions give the
same episode in every later release. For every registered `-v0` id this
covers the world (layout and certified topology), the registration and
default kwargs, every observation and action mode, rewards, termination,
truncation and the episode horizon, and the `info` keys and values.

Change is introduced by addition. New keys, kwargs, modes and ids may be
added; opt-in features never change what an env does when not
requested. A behavior change to an existing id ships as a new id version
(`-v1`) next to the old one. Package versions follow semantic
versioning: minor releases are additive, and anything that would break
the promise needs a major release (none is planned). Deprecations get a
`DeprecationWarning` for at least one minor release and are only
removed in a major release; nothing is currently deprecated.

Full policy: [COMPATIBILITY.md](../COMPATIBILITY.md).

### How it is enforced

- **Grid golden fixtures** (`tests/compat/`): a digest of every id,
  three seeds, every observation and action mode, over 50 steps. A
  golden failure means compatibility broke; the fix is never to
  re-record the fixture.
- **Mission golden fixtures** (`tests/missions/golden.json`): every
  mission id under `physics="ref"`, reset plus 100 steps per mode,
  bit-for-bit on every platform. The canonical mission worlds are
  fingerprinted in `tests/missions/canonical_variants.json`, and every
  published mission seed in `topogym/missions/seeds.json` is frozen.
- **Benchmark roster** (`topogym/benchmarks.json`): `gridworld2d-v1` is
  marked frozen and must keep matching the split CSVs in `docs/splits/`
  (checked both ways by `tests/test_splits.py`).
- **Determinism**: a cross-process test (`tests/test_determinism.py`)
  checks that (config, seed) fixes the layout byte for byte.

### Published benchmark

TopoGym-v1: 63 family-size units across the three grid slices, with
`tune`/`train`/`val`/`test` splits plus size-extrapolation and
family-holdout views. Every reference baseline has run on all 189
`test` worlds under the per-world protocol (hyperparameters on `tune`,
1,000,000 environment steps per world, then a frozen evaluation).
Results and caveats are in [BENCHMARKS.md](../BENCHMARKS.md); note the
early-stopping caveat for the gradient methods described there.

## Preview: 2DContinuousMissions

Added in 0.9.0, seeded worlds and two more physics backends in 0.10.0.

Frozen already:

- the 70 ids `TopoGym/Mission{Variant}-{body}-v0` (36 variants, 12
  bodies), their observations and actions, rewards and info;
- `ref` dynamics, bit for bit;
- the canonical worlds (`seed=None` or `0`) and every published seed.

New and still settling:

- seeded procedural worlds (`seed >= 1`) and the mission splits in
  `docs/missions/splits/`;
- the `jax` and `mujoco` backends (checked against `ref` within a
  tolerance, not frozen).

Not yet available:

- missions are not part of TopoGym-v1;
- no baseline results are published for missions;
- `topogym-play` does not drive mission ids.

See [docs/missions/README.md](missions/README.md) for the full roster.

## Planned and open

These are open items, in no particular order. None is scheduled to a
release.

- **Mission baselines.** Run and publish reference baselines on the
  mission splits, as was done for TopoGym-v1.
- **A `renderer=` backend option for missions.** Today missions render
  top-down in numpy. The Isaac Sim (RTX) look in the README and
  `docs/missions/` is pre-rendered showcase media, not something an env
  can produce.
- **Go-Explore / TopoExplore phase-2 study.** An end-to-end study that
  includes phase 2 (robustifying a policy from phase-1 trajectories),
  with GIFs of policy rollouts rather than archive replays.
- **Hybrid baselines.** A learned policy on top of an archive (for
  example ICM + Go-Explore), and a policy that learns how to use the
  archive. The README's Benchmarks section explains the motivation.
- **`play.py` for missions.** Keyboard play for mission ids.

If you want to pick one up, raise it on Discord or open an issue first
so work is not duplicated.

## Direction

This section describes where the project may go. It is an evolving
direction, still an undecided mix of ideas. Nothing here is shipped,
scheduled or committed, and items may change or be dropped.

The working headline: an open-source library of long-horizon
manipulation and locomotion tasks with complex bottleneck structures
along the way, where topology is measured as a first-class citizen,
both as a measure of complexity and as a tool for procedural content
generation.

Ideas being explored:

- **Problem setting.** Goal-conditioned RL as the framing, with
  progress measured through topology.
- **Throughput.** A high-throughput, vectorized 2D/3D suite, after a
  ramp-up refactor.
- **3D industrial inspection.**
- **Long-horizon kitchen and manipulation tasks.** In the spirit of
  OGBench's Scene tasks, but cheaper to run and grounded in measured
  graph-like features.
- **Space settings.** ISS interiors, debris inspection, rendezvous and
  low gravity, combined with basic manipulation.
- **Braid and knot environments** in 2D and 3D.
- **Upgraded RGB graphics.**
- **Dynamic semantic worlds.** For example, roaming characters that
  make spatial coverage alone insufficient, with a refactored
  verification engine to certify them.
- **Bottlenecks beyond geometry.** Spatial first, later semantic (a
  code or puzzle that opens a door).
- **Baselines.** Standardized multi-seed RL and VLA baselines.
- **A public leaderboard.**
- **A paper** for the NeurIPS 2027 Datasets and Benchmarks track.

If one of these matches your interests, say so on Discord or in an
issue. Early input shapes which ones go ahead.
