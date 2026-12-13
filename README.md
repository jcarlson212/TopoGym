# TopoGym

[![CI](https://github.com/jcarlson212/TopoGym/actions/workflows/ci.yml/badge.svg)](https://github.com/jcarlson212/TopoGym/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/topogym.svg)](https://pypi.org/project/topogym/) [![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) [![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml) [![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](.pre-commit-config.yaml) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![Discord](https://img.shields.io/badge/discord-join-5865F2.svg?logo=discord&logoColor=white)](https://discord.gg/2Sn6cTYbbw)

**Sparse reward environments with certified topology, for exploration research.**

**New here?** [Start here](docs/start-here.md) · [Website](https://jcarlson212.github.io/TopoGym/) · [Status & direction](docs/status.md) · [Glossary](docs/glossary.md) · [Architecture](docs/architecture.md)

TopoGym is a [Gymnasium](https://gymnasium.farama.org) environment library where the shape of every world — its chambers (sort of like rooms), decoys (filled rooms, large icebergs, or other blatant & large obstructions), and identifications (going in a circle or going in a circle while twisting in space) — is known exactly: computed from the free-space cell complex by [GUDHI](https://gudhi.inria.fr/) and cross-checked against the analytic expectation at generation time. Everything is **deterministic up to seeds**, end to end. We provide benchmarks for reinforcement learning researchers to test how good their agents are at exploring complex environment shapes.

<table>
<tr>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/missions/orbital-debris-band.gif" width="180" height="116"/><br><sub><b>OrbitDebrisBand</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/missions/orbital-dock.gif" width="180" height="116"/><br><sub><b>OrbitDock</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/missions/lava-braid.gif" width="180" height="116"/><br><sub><b>LavaBraid3</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/missions/mine-raise.gif" width="180" height="116"/><br><sub><b>MineRaise</b></sub></td>
</tr>
<tr>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/missions/underice-cavity.gif" width="180" height="116"/><br><sub><b>IceKeelCavity</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/missions/uav-rubble.gif" width="180" height="116"/><br><sub><b>RubbleVoids</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/missions/uav-forest.gif" width="180" height="116"/><br><sub><b>ForestCorridor</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/missions/plant-catwalk.gif" width="180" height="116"/><br><sub><b>CatwalkRing2</b></sub></td>
</tr>
</table>

*2DContinuousMissions (preview): continuous 2D missions with physical bodies, rendered with Isaac Sim (RTX). See [`docs/missions/`](docs/missions/README.md).*

<table>
<tr>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/envs/EnvironmentalIceShip.gif" width="180" height="180"/><br><sub><b>EnvironmentalIceShip</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/envs/ClownChase.gif" width="180" height="180"/><br><sub><b>ClownChase</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/envs/SpaceWarp.gif" width="180" height="180"/><br><sub><b>SpaceWarp</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/envs/DontFall.gif" width="180" height="180"/><br><sub><b>DontFall</b></sub></td>
</tr>
<tr>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/envs/SearchRescue.gif" width="180" height="180"/><br><sub><b>SearchRescue</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/envs/BankRobber.gif" width="180" height="180"/><br><sub><b>BankRobber</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/envs/Nested3-50.gif" width="180" height="180"/><br><sub><b>Nested3-50</b></sub></td>
<td align="center"><img src="https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/envs/TopTorus-50.gif" width="180" height="180"/><br><sub><b>TopTorus-50</b></sub></td>
</tr>
</table>

*Drawn in the opt-in `hd` [rendering theme](#rendering). Full gallery and per-environment documentation: [`docs/envs/`](docs/envs/README.md) · [`docs/environments/`](docs/environments/README.md).*

## Environments

One benchmark, **TopoGym-v1**, in three slices (plus the **2DContinuousMissions** preview, last row) under a universal interface (egocentric `Discrete(3)` turn-left / turn-right / forward actions with an occluded egocentric view by default — the rendered agent is a MiniGrid-style arrow, so its heading is always visible; `actions="fourway"` opts into `Discrete(4)` screen-direction actions with the universal `(x, y)` + 16-slot texture vector):

| slice | families | axis | status |
|---|---|---|---|
| **GridWorld2D** | `Dilution`, `Chambers2`, `ChamberCount`, `EnlargedChamberCount`, `OpenFieldChamberCount`, `EpicChase`, `Decoys`, `Shape{Sq,Ci,Tr,St}`, `Nested`, `GiveUp`, `Bottleneck`, `Maze`; `…Doors` twins of `EnlargedChamberCount`, `OpenFieldChamberCount` and `EpicChase` | world size, chamber/decoy count, shape, nesting depth, corridor length, braiding, open-field search | 🟢 Live; Beta |
| **Texture** | `IceShip`, `EnvironmentalIceShip`, `Ladders`, `BankRobber`, `DontFall`, `SpaceWarp`, `ClownChase`, `SearchRescue` | semantic local signals — and exactly where they fail | 🟢 Live; Beta |
| **Top** | `TopPlane`, `TopCylinder`, `TopMobius`, `TopTorus`, `TopKlein`, `TopRP2` | global topology with zero local signal | 🟢 Live; Beta |
| **2DContinuousMissions** | 36 variants across `Orbit*`, `Lava*`, `Mine*`, `Ice*`, UAV (`Rubble*`, `ForestCorridor`, `Courtyard`, `CityBlocks6`) and plant (`Catwalk*`, `Plant*`) missions, 12 bodies | continuous physics and embodiment: chambers, decoys, nesting, bottlenecks, loops, a glued world, levels, tethers, currents, scheduled change; topology certified per body and per seed | 🟡 Preview (not yet in TopoGym-v1) |

Every id is stable: `gym.make("TopoGym/{Family}-{size}-v0", seed=n)`. Details per family: [docs/environments/](docs/environments/README.md). Mission ids are `TopoGym/Mission{Variant}-{body}-v0` (70 of them, continuous `Box` actions and lidar by default): [docs/missions/](docs/missions/README.md). Outside the benchmark, `TopoGym/Grid2D-v0` is an unpinned sandbox that builds any base space and hole count from keyword arguments, e.g. `gym.make("TopoGym/Grid2D-v0", base="torus", n_holes=3, layout_seed=7)`.

### Actions

Both spaces are named, so a policy says what it does rather than passing bare integers. The members are `IntEnum`s, so they go straight to `env.step`:

```python
from topogym import ActionMode, EgocentricAction, FourwayAction

env.step(EgocentricAction.FORWARD)          # default Discrete(3): TURN_LEFT, TURN_RIGHT, FORWARD
env.step(FourwayAction.UP)                  # actions="fourway": UP, DOWN, LEFT, RIGHT (screen directions)

ActionMode.FOURWAY.actions                  # -> FourwayAction, for code generic over the mode
```

The bare names — `FORWARD`, `TURN_LEFT`, `MOVE_UP`, … — remain importable from `topogym` and are defined *from* the enums, so `FORWARD == EgocentricAction.FORWARD` holds by construction.

### Canonical observations for vision-language agents

Any id can also be driven the way vision-language(-action) policies
expect: an egocentric RGB image, a language instruction, a named ego
pose, a text rendering of the view, word or waypoint actions, optional
multi-goal instructions, and a manifest declaring every stream. It is
opt-in and leaves every native mode untouched.

```python
env = gym.make("TopoGym/Dilution-50-v0", obs_mode="canonical", actions="words")
obs, info = env.reset(seed=0)
obs["observation.language.instruction"]  # 'Go to the treasure in the room with one door.'
env.step("move_forward")
```

See [docs/canonical.md](docs/canonical.md), including per-episode export
in the LeRobot dataset v3.0 layout.

### Rendering

`render_mode="rgb_array"` draws the world as procedural pixel-art tiles,
generated in numpy with no asset files. Two themes draw the same tiles:

```python
env = gym.make("TopoGym/SpaceWarp-v0", render_mode="rgb_array")              # theme="classic" (default)
env = gym.make("TopoGym/SpaceWarp-v0", render_mode="rgb_array", theme="hd")  # 32-px tiles, lighting, soft shadows
```

`classic` is the default and its pixels never change, so anything trained
on rendered frames or canonical images keeps seeing the same input. `hd`
is what the docs use. A theme changes pixels only: the world, dynamics,
rewards and symbolic observations are identical under both (see
[COMPATIBILITY.md](COMPATIBILITY.md#rendering)).

## Install

```bash
pip install topogym              # deps: gymnasium, numpy, gudhi
pip install "topogym[play]"      # + pygame, for keyboard play
pip install "topogym[export]"    # + pyarrow, for LeRobot-layout episode export
pip install "topogym[jax]"       # + jax, the vmappable mission physics backend
pip install "topogym[mujoco]"    # + mujoco, the MuJoCo mission physics backend
```

Development: `git clone`, then `make setup` (a `.venv` with every dev extra and the git hooks; `make help` lists the rest). See [CONTRIBUTING.md](CONTRIBUTING.md); contributors are credited in [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Quick start

```python
import gymnasium as gym
import topogym  # registers the TopoGym/* ids

env = gym.make("TopoGym/Decoys4-50-v0", seed=3)
obs, info = env.reset(seed=0)
info["topology"]["betti_z2"]         # [1, 4, 0] — doors walkable
info["topology"]["betti_z2_sealed"]  # [2, 5, 0] — doors count as walls
```

Episodes truncate after a pre-determined horizon — the larger of `1.2 * max(W, H)` and 3x the turn-aware optimal route, so the goal is always reachable with room to wander; the goal pays +1 terminal reward by default (`reward_mode="sparse"`) and sits inside a designated chamber. `reward_mode="none"` for pure exploration, `"coverage"`, `"deceptive"`; `goal=False` removes the goal; `p_slip=0.1` for sticky-action noise; `complex="rips"` swaps the homology backend to a Vietoris–Rips complex on the quotient metric.

Compose custom worlds with the fluent spec API:

```python
from topogym.spec import Torus

env = Torus(15).holes(3).chambers(1).compile(seed=7)
```

Measure what an agent actually discovered — from its own trajectory:

```python
from topogym.tda import ExplorationTracker
from topogym.stats import StatsRecorder

env = StatsRecorder(gym.make("TopoGym/Nested3-50-v0", seed=1))
tracker = ExplorationTracker(env)
tracker.reset(seed=0)
# ... run your policy ...
tracker.summary()      # discovery-time persistence: real vs transient loops
env.episodes           # per-episode rows: return, coverage, chamber entries
```

Archive-style (Go-Explore) resets are built in:

```python
from topogym import FORWARD

env = gym.make("TopoGym/Maze-100-v0", seed=1, teleport=True)
obs, info = env.reset(seed=0)
for _ in range(50):                        # stand-in for your policy
    obs, r, term, trunc, info = env.step(FORWARD)
cell = info["position"]                    # a cell this episode reached
env.reset(options={"teleport": cell})      # restart there next episode
```

A teleport target must have been visited in an earlier episode on the same layout (or be passed in `demonstration=`); anything else raises `ValueError`, so an archive can only return you where you have been.

## Benchmarks

| benchmark | what it tests | manifest | splits | RND+PPO | ICM+PPO | Go-Explore | TopoExplore | status |
|---|---|---|---|---|---|---|---|---|
| **TopoGym-v1** | topological navigation against decoys, chambers, distractions, and orientation in 2D space | [`croissant.json`](croissant.json) · [`docs/manifest.csv`](docs/manifest.csv) | [`tune`](docs/splits/tune.csv) · [`train`](docs/splits/train.csv) · [`val`](docs/splits/val.csv) · [`test`](docs/splits/test.csv) · [size-extrapolation](docs/splits/size-extrapolation-test.csv) · [family-holdout](docs/splits/family-holdout-test.csv) | 7 / 189 | 15 / 189 | 152 / 189 | **169 / 189** | ✅ published |

Worlds whose goal each method reached, of the 189 hold-out instances.
Go-Explore and TopoExplore are read on the training side, where their
archive is live; RND and ICM are read on the frozen evaluation, which
discards an archive by construction and so scores every archive method
zero. Paired world by world, every TopoExplore arm beats Go-Explore
(19 worlds won against 2 lost for the strongest, sign test p < 0.001).
The numbers, the per-arm sign tests and the frozen-evaluation table are
in [BENCHMARKS.md](BENCHMARKS.md).

The random floor: across all 189 hold-out instances (50 episodes each, 9,450 episodes) a uniform-random policy reaches the goal **0% of the time** and uncovers **11.0%** of the reachable space. Nothing in this benchmark falls out of undirected exploration, and coverage — not steps-to-goal — is what separates methods until one of them solves something.

The published numbers are **per-world exploration results**: hyperparameters are chosen on the `tune` split, then every `test` world is its own experiment — one million environment steps of learning in it, followed by a frozen evaluation. They measure how much of a world a method uncovers given a budget in it, not whether a trained policy transfers; every method learns in the world it is scored on, under the same step budget. Full metrics, per-slice breakdowns, and the discovery-curve figures live in [BENCHMARKS.md](BENCHMARKS.md).

The transfer question — hyperparameters on `tune`, gradients on `train`, early stopping on `val`, and `test` read once at the end — remains fully posed by the published splits and enforced in-repo by `Baseline.run()`; we publish the splits so that benchmark can be run rather than exercising it ourselves. The algorithms themselves are Ray RLlib's; TopoGym does not reimplement PPO. A variant such as RND or ICM subclasses `PPOBaseline` and overrides one hook, and an algorithm that never uses PPO (Go-Explore explores randomly by default) implements the same small interface.

A framing worth keeping in mind when reading the numbers: the current baselines are deliberately *unintelligent* users of powerful primitives. The archive methods pair an exploration primitive that is strong on its own — remember every cell reached, restart from the frontier — with a policy that is essentially random; the curiosity methods (RND, ICM) learn a policy but explore without any archive at all. Neither half is the ceiling. Pairing them — a learned policy on top of an archive, trained with shared experience across the `train` split — should do far better than either: ICM + Go-Explore is the obvious first hybrid, and a PPO policy that learns *how to use* the archive (when to return to a frontier, which frontier to extend) is the more interesting one. Such a hybrid would not be compute-efficient on a handful of worlds — the pure primitive wins any single-world race — but it is the version that could learn to explore *in general*, and with transfer, amortize its training into a compute efficiency of its own. The interface above is small precisely so that these combinations are cheap to try.

`--group` decides what one policy is trained on, and therefore what is being measured. `all` (the default) asks for a single general explorer across every family at once. The others are diagnostics: `slice` trains one policy per slice, `family` one per family across its sizes and seeds (in the spirit of Procgen's train-on-levels, test-on-held-out-levels design), and `unit` is the strictest per-world version.

```bash
pip install topogym[benchmarks]
python scripts/benchmarks/run_baselines_gridworld_v1_benchmark.py \
    --baselines random,ppo --group family --num-env-runners 16
python scripts/benchmarks/run_baselines_gridworld_v1_benchmark.py --smoke   # pipeline check
```

Environment stepping is the bottleneck — the policy is a small MLP over a 49-dimensional vector — so throughput comes from `--num-env-runners` and `--envs-per-runner`, not from an accelerator. `--gpus-per-learner` is there for CUDA machines; Apple MPS is not a Ray GPU resource.

Published summaries and figures land in [`benchmarks/`](benchmarks/README.md) and are committed; raw per-world output (results, telemetry, plots, GIFs) goes to a release asset (`make bench-fetch` restores it); Ray logs, checkpoints, and per-step traces land in `runs/` and are not kept.

**All three slices are in every split** — GridWorld2D, Texture, and Top — across 63 family-size units. The splits differ only in *which seeds* they draw, never in which environments they contain: every unit appears in all four, so tune, train, val, and test are samples of the same task rather than different ones.

| | units | instances per split |
|---|---|---|
| GridWorld2D | 49 | 294 train · 147 each eval |
| Texture | 8 | 48 train · 24 each eval |
| Top | 6 | 36 train · 18 each eval |

Seeds come from disjoint bands — tune 1000+, train 2000+, val 3000+, test 4000+, with the canonical seed 0 in none of them — and each instance carries size-scaled placement jitter, so no two are the same world. Every row records its canonical config, certified topology, turn-aware optimal route, and horizon, making a split's difficulty distribution auditable rather than asserted. Every split, and the extrapolation views, are published in `croissant.json` as their own Croissant record sets.

GridWorld2D dominates by unit count, so report **per slice** rather than pooling: a single mean over all instances is mostly a GridWorld2D score. Scenario mechanics stay live at benchmark defaults — including ClownChase's depleting reward trickle toward the wrong target, which is deception the benchmark is meant to contain.

```python
import csv, gymnasium as gym, topogym

with open("docs/splits/train.csv") as f:
    for row in csv.DictReader(f):
        env = gym.make(row["template_id"], seed=int(row["seed"]),
                       placement_jitter=int(row["placement_jitter"]),
                       size=int(row["size"]))
        obs, info = env.reset(seed=0)
        # ... train; row["optimal_actions"] is the turn-aware optimum
```

Regenerate with `python scripts/benchmarks/generate_splits.py`; browse any split visually with `topogym-browse --all --split test -n 4`.

## Play any environment yourself

```bash
topogym-play --list
topogym-play TopoGym/SpaceWarp-v0
topogym-play TopoGym/SpaceWarp-v0 --theme classic   # the envs' default look (play uses hd)
```

`play.py` drives the grid ids (GridWorld2D, Texture, Top); mission ids are not playable yet. Arrow keys move; `Tab` reveals hidden structure; `r` resets; `Backspace` regenerates the layout. Rendering dims everything outside the agent's current line of sight (reveal mode shows all). Set `TOPOGYM_DEBUG=1` to stream everything the env computes each step to the console, and `TOPOGYM_OVERLAY=1` (alias `OVERLAY_ENABLED=1`) for the live H1 overlay: every step, the known region's holes are drawn on the grid — representative cycles in yellow, enclosed-wall rims in green (a yellow cycle with no green rim is a transient belief), with a legend and live H1 count top-right.

## Determinism, certification, and stats

- **Determinism up to seeds is a guarantee, not an accident**:
  (config, seed) fixes the layout and its metadata byte-for-byte —
  including everything computed through GUDHI — and (env, reset seed,
  actions) fixes the episode, `p_slip` included. Iteration orders are
  sorted so nothing depends on interpreter hash state; a cross-process
  test enforces it.
- **Certified metadata on every env** (`info["topology"]`): Betti
  numbers in both door conventions, integral homology, Euler
  characteristic, orientability, genus, bottleneck descriptors, and
  the world's composition (chambers, decoys, holes). The canonical
  config string (`TG-GridWorld2D-S50-C1-D4-...`), the run-log key,
  comes from `StatsRecorder.run_key()`; `topogym.registry.manifest()`
  emits it for every pinned id, with the validity manifest.
- **Stats built in**: `info` tracks within-episode coverage, lifetime
  (cross-episode) coverage, chamber entries, and return;
  `StatsRecorder` accumulates pandas-ready rows.

## Learning from the topology w/ a map

Agents can choose to consume TopoGym's topology through [`VisitedComplex`](docs/reference.md#visitedcomplex-build-your-own-topological-algorithms): feed it the states you have visited and read back the shape of what you know: a map of the holes you have found and the loops enclosing them. The representative cycles are closed walks through archive-restorable states, so an agent can treat them as places to return to, frontiers to push, or features to encode. The certified metadata stays the answer key for scoring; this is the signal.

```python
from topogym.tda import VisitedComplex

vc = VisitedComplex.from_env(env)   # seeded with lifetime visits
vc.add(new_cells)                   # feed states as you explore
vc.betti()                          # (b0, b1) over the chosen ring
vc.representatives()                # a closed loop of cells per hole
vc.rims(observed=seen)              # where each loop can still tighten
```

Backends: `cubical` (movement-consistent on the env's own grid), `vr` (Vietoris–Rips at any `epsilon`, over cells or your encoder's vectors), and `witness` (de Silva–Carlsson landmarks, with the admit/evict policy yours to override). Coefficients: any prime or `Z`.

Cost — lazy and cached but not incremental, so query once an episode rather than once a step. Measured over F₂ on a dense square archive, calling in this order and timing each with the previous already cached: `add` fills the archive, then the build (triggered by the first query), then `betti()`, then `representatives()`, then `rims()`. `add` is negligible throughout (0.03s at 100k).

**`vr`, ε = 1.5** — the general-purpose choice, and the one to assume for non-voxel spaces:

| cells | build | betti | representatives |
|---|---|---|---|
| 1k | 0.02s | 0.01s | 0.07s |
| 10k | 0.20s | 0.45s | 2.7s |
| 50k | 1.13s | 3.09s | 47s |

**`cubical`** — for grid environments, where it matches movement:

| cells | build | betti | representatives | rims |
|---|---|---|---|---|
| 1k | 0.02s | 0.01s | 0.02s | ~0 |
| 10k | 0.26s | 0.23s | 0.81s | ~0 |
| 50k | 1.48s | 1.53s | 12.5s | ~0 |
| 100k | 3.00s | 5.30s | 44.1s | 0.01s |

Builds and rims are linear and `betti` near-linear in both backends; `representatives` is the superlinear one — comfortable to ~20k cells, expensive past 50k. Costs are sequential, so cycles from a 100k-cell cubical archive cost the build plus the extraction (~47s), while a 50-grid archive is ~2.5k cells, where it is hundredths of a second. Use `witness` to hold a large point cloud at a fixed landmark budget. `torsion()` runs an integer Smith normal form and is an offline diagnostic, not an online signal.

## Env Step Profile

How fast the environment steps under random actions, and how that scales across `gymnasium.vector.AsyncVectorEnv`:

![Step throughput vs parallelism](https://raw.githubusercontent.com/jcarlson212/TopoGym/main/docs/env_step_profile.png)

A 50×50 world with `actions="egocentric"`. `obs_mode` is the observation — a separate axis from the action space:

| `obs_mode` | what the agent sees |
|---|---|
| `local` (default) | the occluded 7×7 egocentric patch of symbolic codes |
| `dict` | that patch, plus per-cell textures and absolute position |
| `vector` | position plus the texture block of the current cell |
| `global` | the whole grid, unoccluded |

Measured on an M5 Mac (18 cores) with 2–10% user/system usage.

```bash
python scripts/benchmarks/profiles/step_throughput.py
```

## Documentation

The same pages, browsable: **[jcarlson212.github.io/TopoGym](https://jcarlson212.github.io/TopoGym/)**.

- [docs/start-here.md](docs/start-here.md) — the ten-minute path, and
  where to go next for robotics, RL and contributing.
- [docs/status.md](docs/status.md) — what is stable, what is preview,
  what is planned, and where the project is heading.
- [docs/glossary.md](docs/glossary.md) — the topology vocabulary in
  plain words (with robotics analogies);
  [docs/architecture.md](docs/architecture.md) — a map of the package.
- [docs/missions/quickstart.md](docs/missions/quickstart.md) — a
  robotics-first tutorial for the continuous missions.
- **[`docs/specs/topo_gym_overview.pdf`](docs/specs/topo_gym_overview.pdf)**
  — the detailed environment specification: world model, registry,
  generator schema, modes, reward semantics, complex backends, and the
  Texture/Top constructions. The authority on the benchmark.
- [docs/environments/](docs/environments/README.md) — per-environment
  pages (spaces, rewards, registered configurations).
- [docs/missions/](docs/missions/README.md) — 2DContinuousMissions:
  the missions, bodies, mechanics, ids and per-body certificates.
- [docs/canonical.md](docs/canonical.md) — the opt-in canonical
  layer: image, instruction, ego pose and text observations; word and
  waypoint actions; multi-goal instructions; manifest; episode export.
- [COMPATIBILITY.md](COMPATIBILITY.md) — what is frozen across
  releases, how ids are versioned, and the deprecation policy.
- [docs/reference.md](docs/reference.md) — library internals: the cell
  complex, the generator, TDA, the metrics interface, and
  `VisitedComplex` — the incremental visited-state topology structure
  (cubical / Vietoris–Rips / witness backends, F_p or Z coefficients,
  representative cycles) for building custom topological agents.
- [`croissant.json`](croissant.json) +
  [`docs/manifest.csv`](docs/manifest.csv) — MLCommons Croissant
  metadata over the pinned registry (one record per environment id
  with its canonical config and certified topology) and the missions
  ([`docs/missions/manifest.csv`](docs/missions/manifest.csv) and their
  splits), auto-generated by `scripts/generate_croissant.py`.

## Contributing 🤝

- **Discord**: [join us](https://discord.gg/2Sn6cTYbbw).
- Add an environment without writing code:
  [`scripts/new_env.py`](scripts/new_env.py) — walkthrough in
  [docs/contributing_environments.md](docs/contributing_environments.md).
- Extend the framework (new families, shapes, mechanics):
  [CONTRIBUTING.md](CONTRIBUTING.md). All new topology ships with
  certified tests — the homology engine is the referee.

## Citation

If you use TopoGym in your research, please cite:

```bibtex
@software{carlson2026topogym,
  author  = {Carlson, Jason and Riviere, Benjamin},
  title   = {TopoGym: Environments and Benchmarks for Topological
             Exploration in Reinforcement Learning},
  year    = {2026},
  url     = {https://github.com/jcarlson212/TopoGym},
  version = {0.10.0}
}
```

## Acknowledgements

This work was supported in part through the NYU IT High Performance
Computing resources, services, and staff expertise.

[MIT](LICENSE). See also [`CITATION.cff`](CITATION.cff).
