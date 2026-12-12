# Architecture

A map of the `topogym/` package: what each part does, how data flows
from a configuration to a running environment, where to make common
changes, and which automated checks guard them.

The package has two environment stacks that share almost no code:

- the **grid stack** (GridWorld2D, Texture, Top; the TopoGym-v1
  benchmark), built on a cell complex and GUDHI;
- the **missions stack** (`topogym/missions/`, 2DContinuousMissions),
  built on rasterized signed-distance geometry and per-body
  certificates.

Both register Gymnasium ids when you `import topogym`.

## Data flow

```mermaid
flowchart TD
    subgraph grid["Grid stack"]
        CFG["TopoGenConfig2D + layout seed<br/>generation/config.py"]
        GEN["generate_2d<br/>generation/generator.py<br/>(shapes, rooms, partitions, modes, controls)"]
        SCN["bespoke builders<br/>generation/scenarios/ (Texture)<br/>generation/top.py (Top)"]
        BASE["base map + gluing<br/>core/basemap.py"]
        CC["cell complex<br/>complexes/cell_complex.py"]
        GUDHI["GUDHI homology<br/>complexes/gudhi_backend.py<br/>core/homology.py"]
        LAY["certified Layout + TopologyMetadata<br/>generation/layout.py, core/metadata.py"]
        CACHE["layout cache<br/>generation/cache.py"]
        ENV["envs: TopoEnvCore → TopoGrid2DEnv<br/>→ TextureGrid2DEnv, TopGrid2DEnv"]
        REG["registry.py<br/>TopoGym/{Family}-{size}-v0"]
        SPEC["spec.py<br/>Torus(15).holes(3).compile()"]
        ROSTER["benchmarks.json + benchmarks.py<br/>→ docs/splits/*.csv"]
        CFG --> GEN
        GEN --> BASE --> CC --> GUDHI
        SCN --> CC
        GUDHI -->|"computed = expected?<br/>else retry"| LAY
        LAY --> CACHE --> ENV
        REG -->|frozen config| ENV
        SPEC --> ENV
        ROSTER -.->|which ids and seeds| REG
    end

    subgraph consumers["Built on a grid env"]
        TDA["tda/: ExplorationTracker,<br/>VisitedComplex, point clouds"]
        STATS["stats.py: StatsRecorder"]
        REND["rendering/: classic + hd themes,<br/>SVG, H1 overlay"]
        CAN["canonical/: VLA observations,<br/>word actions, LeRobot export"]
        BL["baselines/gridworld2dv1/<br/>(Ray RLlib, optional)"]
    end
    ENV --> TDA
    ENV --> STATS
    ENV --> REND
    ENV --> CAN
    ENV --> BL

    subgraph missions["Missions stack (topogym/missions/)"]
        VAR["variants.py (36 variants as data)<br/>geometry.py SDFs, jitter.py"]
        BOD["bodies.py (12 bodies)"]
        PROC["procedural.py<br/>seed ≥ 1: mirror + jitter, retry until certified"]
        CERT["certify.py<br/>grid.py exact clearance, GUDHI cubical,<br/>Euler cross-check, margin rule"]
        BAKE["bake.py<br/>wall / sense / hazard / reach grids"]
        PHYS["physics/: ref | jax | mujoco"]
        MENV["env.py: MissionEnv<br/>levels, portals, tether (rope.py),<br/>phases, flow, rewards, lidar"]
        MREG["missions.register_all()<br/>TopoGym/Mission{Variant}-{body}-v0"]
        VAR --> PROC
        BOD --> CERT
        PROC --> CERT
        VAR --> CERT
        CERT --> BAKE --> MENV
        PHYS --> MENV
        MREG --> MENV
    end
```

## The grid stack, module by module

### `core/`

- `basemap.py`: base manifolds. A rectangle plus a gluing rule per axis
  (wall, wrap, flip) gives the square, cylinder, torus, Möbius band,
  Klein bottle and RP². It also moves the agent across seams with
  parallel transport, so crossing a flip seam mirrors the agent's frame.
- `homology.py`: computes the certified homology of a set of free cells
  over Z/2 via GUDHI, plus Euler characteristic, orientability,
  boundary circles and genus.
- `metadata.py`: `TopologyMetadata`, the certified record attached to
  every layout (`env.unwrapped.topology`, and `info["topology"]` at
  reset).
- `constants.py`: cell codes, action enums (`EgocentricAction`,
  `FourwayAction`), texture slot layout.

### `complexes/`

- `cell_complex.py`: `CellComplex2D`, the single geometric source of
  truth. Movement, homology and surface structure are all derived from
  it.
- `gudhi_backend.py`: feeds the complex to GUDHI and reads Betti
  numbers over Z/p.
- `rips.py`: the optional Vietoris–Rips backend (`complex="rips"`).

### `generation/`

- `config.py`: `TopoGenConfig2D`. A config plus a seed fully determines
  a layout.
- `generator.py`: `generate_2d(config, seed)`. Places holes, chambers,
  decoys and partitions, computes the homology, and retries until it
  matches the analytic expectation. Raises `GenerationError` if it
  cannot.
- `shapes.py`, `rooms.py`, `partitions.py`: hole shapes, chamber and
  decoy rooms with doors, dividing lines with bridge gaps.
- `modes.py`: structured styles (nested shells, corridor trees, spiral,
  braided mazes). `controls.py`: hard-to-explore worlds with no loops.
- `top.py`: the Top slice layouts (corner chambers on each glued
  surface).
- `scenarios/`: the Texture slice builders (IceShip, DontFall,
  SpaceWarp, ClownChase, SearchRescue, ...). Each returns a certified
  `Layout` whose `extras` carry textures, hazards, wormholes, NPCs.
- `graph.py`: bridges and articulation points of the free-cell graph
  (the `connectivity` block of the metadata).
- `layout.py`: the `Layout` data model. `cache.py`: a process-wide LRU
  so N copies of one id generate the layout once.

### `envs/`

- `core.py`: `TopoEnvCore`, shared mechanics: layout acquisition, doors,
  rewards, horizon, teleport (archive) resets, observed-region
  tracking, `info` construction.
- `topo2d.py`: `TopoGrid2DEnv`, observation and action modes
  (`local`, `dict`, `vector`, `global`; `egocentric`, `fourway`).
- `texture2d.py`: `TextureGrid2DEnv`, adds the live texture block and
  scenario mechanics (hazards, wormholes, the clown).
- `top2d.py`: `TopGrid2DEnv`, the Top slice.

### `registry.py`, `spec.py`, `benchmarks.py`

- `registry.py`: the named, pinned environments. Each entry is a frozen
  `TopoGenConfig2D`, registered as `TopoGym/{Family}-{size}-v0`
  (`TOP_TOPOLOGIES` and `TEXTURE_SCENARIOS` add the other slices).
  Also `canonical_string()` (the run-log key) and `manifest()`.
- `spec.py`: a fluent API for custom worlds, e.g.
  `Torus(15).holes(3).chambers(1).compile(seed=7)`.
- `benchmarks.json` + `benchmarks.py`: the roster. `benchmarks.json`
  is the only authority on which families and sizes a benchmark
  contains; `benchmarks.py` defines the seed bands (tune 1000+,
  train 2000+, val 3000+, test 4000+) and placement jitter.
  `scripts/benchmarks/generate_splits.py` turns these into
  `docs/splits/*.csv`.

### Consumers of a grid env

- `tda/`: measures what an agent has discovered from its own trajectory.
  `ExplorationTracker` (persistence of the discovery filtration),
  `VisitedComplex` (Betti numbers, torsion, representative loops and
  rims of the visited set; `cubical`, `vr`, `witness` backends),
  `chains.py` (homology over any prime or Z), `pointcloud.py`
  (Rips persistence on embeddings).
- `stats.py`: `StatsRecorder`, a wrapper that accumulates per-episode
  (and optionally per-step) rows; `run_key()` returns the canonical
  config string.
- `curvature.py`: Ollivier–Ricci curvature of the free-cell graph
  (negative at corridors and doorways), used by
  `env.ollivier_ricci()` and stats.
- `rendering/`: `rgb.py` (numpy renderer), `tiles.py` (the frozen
  `classic` theme), `tiles_hd.py` (the `hd` theme), `svg.py` (docs
  gallery), `overlay.py` (the live H1 overlay), `window.py` (pygame
  window for `render_mode="human"`).
- `canonical/`: the opt-in layer for vision-language(-action) agents.
  `adapter.py` builds image, instruction, ego-pose and text
  observations and word/waypoint actions; `spec.py` is the versioned
  schema; `export.py` and `reader.py` write and read episodes in the
  LeRobot v3.0 layout. Turned on by `obs_mode="canonical"` or
  `actions="words"`, or by `canonical.wrap(env)`. See
  [canonical.md](canonical.md).
- `baselines/`: reference baselines, one package per benchmark version
  (`gridworld2dv1/`). `protocol.py` defines the `Baseline` interface and
  how each split may be used; concrete methods (random, PPO, ICM, RND,
  Go-Explore phase 1 and phases 1+2) live in `concrete_baselines/`.
  The PPO-family methods use Ray RLlib. Needs `pip install
  "topogym[benchmarks]"`; nothing here is imported by `import topogym`.
  Modules named `concrete_baselines/_private_*.py` are gitignored and
  folded in only when present, which is how unpublished methods run
  under the same protocol.

## The missions stack, module by module

- `variants.py`: the 36 variants as data: world geometry, certified
  bodies, start pose, goals, and mechanics (hazards, levels and portals,
  tether, phases, flow field). Maps are 14 x 9 m.
- `geometry.py`: signed-distance shapes. Only the sign is trusted;
  clearance always comes from an exact distance transform.
- `bodies.py`: the 12 bodies (radius, actuation kind, medium, speed,
  acceleration, turn radius). Frozen once an id ships.
- `grid.py`: exact Euclidean distance transform and connected-component
  labelling in plain numpy (no scipy needed), with cylinder gluing.
- `certify.py`: per-body certificates: goals reachable, β₁ of the
  reachable space (GUDHI cubical complex), sealed pockets; an
  independent Euler-characteristic cross-check; the margin rule
  (radius × [0.9, 1.1], half grid spacing); and the extended checks
  (fixed-wing turning, phases, tether, directed flow).
- `procedural.py` + `jitter.py`: seeded worlds. A seed ≥ 1 picks a
  mirror image and jitters the geometry; the draw is kept only if every
  body certifies as in the canonical world. Published seeds are cached
  in `seeds.json` so they load without searching.
- `bake.py`: rasterizes a (variant, body, seed) once onto 5 cm grids:
  `wall` (what physics collides with), `sense` (what lidar sees,
  hazards included), `hazard`, `reach`. The env never evaluates an SDF
  at run time.
- `physics/`: backends move one body against the current walls.
  `ref.py` is plain Python floats with its own trigonometry (bit
  identical everywhere, the benchmark of record); `jax_backend.py`
  compiles the same equations with XLA and adds `batch_step`;
  `mujoco_backend.py` uses a MuJoCo rigid body against heightfield
  walls. `physics.backend(name)` loads them lazily.
- `rope.py`: the tether, kept taut in the homotopy class of the path.
- `env.py`: `MissionEnv`. Everything that makes a mission (levels,
  portals, the glued seam, phases, hazards, tether, flow, goals,
  rewards, lidar/vector/rgb observations, rendering) lives here, so
  every backend sees the same mission.
- `__init__.py`: `env_ids()`, `env_id()`, `register_all()`.

## Where do I change X?

| I want to... | Change | Also |
|---|---|---|
| add a gridworld environment from existing parts | a registry entry in `topogym/registry.py` | follow [contributing_environments.md](contributing_environments.md); `scripts/new_env.py` previews a config |
| add a hole or room shape | `generation/shapes.py`, `generation/rooms.py` | certified-topology tests |
| add a Texture scenario | a builder in `generation/scenarios/` + `registry.TEXTURE_SCENARIOS` | tiles in `rendering/tiles.py` and `tiles_hd.py` |
| add a cell mechanic (hazard, wormhole style) | `core/constants.py` + hooks in `envs/texture2d.py` | a tile in both themes |
| add a generation style | `generation/modes.py` | |
| add a base manifold | subclass `BaseMap2D` in `core/basemap.py` | homology works unchanged |
| add a metadata field | `core/metadata.py` | its own field plus a `certified` entry |
| put a family in a benchmark | `topogym/benchmarks.json` | a frozen roster cannot change; add a new version instead, then regenerate splits |
| change observations or rewards of a grid id | don't: ship a new id version (`-v1`) | [COMPATIBILITY.md](../COMPATIBILITY.md) |
| add a mission variant | `missions/variants.py` | certificates, `tests/missions/golden.json` entry, `docs/missions/README.md` roster |
| add a body | `missions/bodies.py`, and list it on the variants it plays | it gets a certificate per variant |
| change mission physics | `missions/physics/ref.py` changes frozen ids, so don't; improve `jax` or `mujoco` instead | `tests/missions/test_backends.py` |
| add a physics backend | a module in `missions/physics/` + `BACKENDS` in `physics/__init__.py` | conformance tests against `ref` |
| add a baseline | a `Baseline` subclass in `baselines/gridworld2dv1/concrete_baselines/` + `BASELINES` | see [reference.md](reference.md#baselines) |
| add a rendering look | a new theme name in `rendering/` | never edit a released theme's pixels |
| add canonical keys or vocabulary | `canonical/spec.py` | additive only; bump `CANONICAL_SPEC_VERSION` |

## Gates

Several automated checks guard the promises above. Run them locally
before you push; CI workflows run on demand.

### Pre-commit hooks

Install once with `pip install pre-commit && pre-commit install`. Every
commit then runs (from `.pre-commit-config.yaml`):

| hook | what it checks | when |
|---|---|---|
| `ruff` | lint | always |
| `version-sync` | the version in `pyproject.toml` matches `CITATION.cff`, `topogym/__init__.py`, the README citation and `croissant.json` | always |
| `test-gate` | the full test suite, every test must pass | when the change can affect tests |
| `missions-tests` | `tests/missions` only (about 30 s) | when the change is confined to missions |
| `benchmark-roster` | `tests/test_splits.py`: roster matches the split CSVs | when the roster or splits change |
| `croissant` | `croissant.json` and the manifests are current | when the change can alter registry metadata |

### `scripts/change_scope.py`

Decides which expensive checks a change needs, line by line, so docs
edits and version-only release commits skip the test suite. The hooks
and CI both call it, so they agree. To see what your commit will run:

```bash
python scripts/change_scope.py --staged
```

### Golden fixtures

- `tests/compat/golden/`: digests of every grid id (three seeds, every
  observation and action mode, 50 steps). Slow; run with
  `TOPOGYM_GOLDEN=1 pytest -n auto tests/compat` or the `Golden`
  workflow. Run before a release and after any change to env behavior.
- `tests/missions/golden.json`: every mission id under `ref`, reset
  plus 100 steps per mode. Part of the ordinary suite.

A golden failure means compatibility broke. Fix the code, never the
fixture. Fixtures are only written when a new id ships.

### Croissant metadata

`croissant.json`, `docs/manifest.csv` and `docs/missions/manifest.csv`
are generated from the registry by `scripts/generate_croissant.py`
(MLCommons Croissant 1.0). They describe every pinned id with its
canonical config and certified topology, plus every split. Regenerate
with `python scripts/generate_croissant.py`; the hook runs `--check`.

### Determinism

- (config, seed) fixes a grid layout and its metadata byte for byte,
  including everything computed through GUDHI. (env, reset seed,
  actions) fixes the episode, `p_slip` included. Iteration orders are
  sorted so nothing depends on hash order; `tests/test_determinism.py`
  checks this across two fresh interpreters.
- Mission rollouts under `ref` are bit identical on every platform
  (plain floats, own trigonometry, flow fields rounded at bake time).
- Generation never uses unseeded randomness. Keep it that way.
