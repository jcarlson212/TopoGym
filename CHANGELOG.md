# Changelog

Releases follow [COMPATIBILITY.md](COMPATIBILITY.md): minor versions
are additive, and no existing id changes behaviour.

## Unreleased

### Changed

- **Python 3.10 or newer** (3.9 reached end of life in October 2025).
- Benchmark raw output (per-world results, telemetry, plots, GIFs) moved
  out of git into `benchmark-data` release assets, one tarball per study,
  described by `benchmarks/ARTIFACTS.json`;
  `scripts/benchmarks/artifacts.py` fetches, packs and publishes them.
- `scripts/play.py` and `scripts/browse.py` are now installed commands,
  `topogym-play` and `topogym-browse` (the script paths still work).
- `single_layout` figures/GIFs/SUMMARY.md moved to `single_layout_report`,
  and `canonical.export`'s `assemble` and video encoding to
  `canonical.assemble` and `canonical.video`; every old import path still
  works.

### Added

- `make` targets for setup, tests, lint, types, docs and benchmark data;
  a `dev` extra; mypy (strict on the public API) and a `py.typed` marker.
- A website built from `docs/` (MkDocs Material) published to GitHub
  Pages, with new onboarding pages: start here, status & direction,
  glossary, architecture, and a missions quickstart.
- CI on every push to `main` and every pull request; slow checks moved
  from the commit hook to a pre-push hook; `CODEOWNERS`.

## 0.10.0 (2026-11-02)

Seeded mission worlds and splits, and two more mission physics backends.
Additive: no existing id, observation or dynamic changes, and the
canonical mission worlds are those 0.9.0 published.

### Added

- **Mission physics backends** `physics="jax"` and `physics="mujoco"`
  (extras `topogym[jax]`, `topogym[mujoco]`). `jax` is `ref`'s
  equations compiled by XLA, with `batch_step` for many bodies at once;
  `mujoco` moves the body as a MuJoCo rigid body against heightfield
  walls. Both are held to `ref` by conformance tests
  (`tests/missions/test_backends.py`) and keep every invariant `ref`
  does; benchmark numbers still use `ref`.
- `scripts/profile_backends.py` (added in 0.9.0) now profiles every
  installed backend, `jax` and `mujoco` included.
- **Seeded mission worlds**: `gym.make(id, seed=n)` with `n >= 1` builds
  a procedural instance of the variant (mirrored, its geometry moved
  within ranges, decoys and clutter redrawn), kept only if every body
  certifies as in the canonical world and the margin rule and extended
  checks hold. `seed=None`/`0` stays the canonical world, unchanged.
  `MissionEnv.certificate()` returns a world's certificate.
- **Mission splits** in `docs/missions/splits/` (tune 1000+, train
  2000+, val 3000+, test 4000+), with each seed's certificate, and the
  seed table `topogym/missions/seeds.json`
  (`scripts/generate_mission_seeds.py`).

### Changed

- The mission lidar is 3-4x faster, with bit-identical ranges (golden
  fixtures unchanged).
- TopoGym is described as sparse reward environments with certified
  topology (README, PyPI summary, package docstring), since the
  missions are continuous.
- The commit gates are faster: the slowest test is split per id, the
  croissant check builds its worlds on every core, and a change confined
  to the missions runs only `tests/missions`. CI's Python 3.9 job runs
  on ubuntu-24.04.

## 0.9.0 (2026-10-31)

2DContinuousMissions, as a preview. Additive: no existing id,
observation or dynamic changes.

### Added

- **70 new ids, `TopoGym/Mission{Variant}-{body}-v0`**: 36 variants
  of six exploration missions (orbital operations, lava tubes, a mine,
  under ice, UAV search and rescue, plant inspection), each played by
  one or two of 12 physical bodies (thrusters, wheels, a torpedo AUV, a
  fixed-wing). Variants exhibit chambers, decoys, nesting, bottlenecks,
  loops, a glued world, levels joined by portals, tethers, currents and
  wind, hazards, and topology that changes on a schedule.
- **Per-body certificates**: goals reachable, β₁ of the reachable space
  and sealed pockets, cross-checked by an independent Euler count and a
  margin rule; the fixed-wing is also certified in (x, y, heading).
- `topogym.missions.MissionEnv`: lidar, vector and rgb observations;
  native `Box` or discrete actions; sparse, coverage or no reward.
- The `ref` physics backend (`physics="ref"`, the default): pure
  floating point with its own trigonometry, so rollouts are identical
  on every platform. `tests/missions/golden.json` freezes every
  mission id (see COMPATIBILITY.md).
- `topogym.missions.env_ids()`, `env_id()` and `register_all()`.
- `scripts/profile_backends.py`: single-env and multi-process
  throughput per backend.

### Docs

- `docs/missions/`: the missions, bodies, mechanics, ids and
  certificates, with Isaac Sim showcase renders; a README row of them.

## 0.8.0 (2026-10-25)

Rendering themes. Additive: `classic` stays the default and renders
byte-for-byte as before, and no id, observation or dynamic changes
(golden suite green). The canonical spec is now 1.4.0.

### Added

- **`theme="hd"`** on every env: 32-px procedural tiles with
  hue-shifted colour ramps, one light from the top left, outlined
  sprites, wall front faces and soft drop shadows, and night-blue
  line-of-sight fog. It applies to `render()` and the canonical
  `observation.images.head`. Small tiles are area-averaged rather than
  pixel-dropped. Still pure numpy, no asset files.
- `tiles.THEMES`, `tiles.check_theme`, and a `theme=` argument on
  `tiles.tile` and `render_rgb_2d`.
- The canonical manifest records the theme as `cameras.head.theme`
  (spec 1.4.0: an optional `theme` on rendered cameras).
- `--theme` on `scripts/generate_assets.py` and `scripts/play.py`
  (both default to `hd`).
- `COMPATIBILITY.md` gains a "Rendering" section: `classic` pixels are
  frozen, and a released theme never changes.

### Docs

- The README GIFs, gallery stills and per-env pages are redrawn in
  `hd`.
- README images use absolute `raw.githubusercontent.com` URLs, so they
  display on PyPI (relative paths never resolved there) and follow
  `main` without a release.

## 0.7.0 (2026-10-01)

Follow-ups from migrating a continuous-world producer onto the dataset
layer. Additive: every default is unchanged, and datasets written by
0.6.0 read back exactly as before. The canonical spec is now 1.3.0.

### Fixed

- The reader returns 2-D array features (depth, segmentation) in their
  declared shape: `(H, W, 1)` no longer loses its channel axis.
- Missing depth can read back as observed. A producer declares its live
  "no return" value (`info={spec.DEPTH_INVALID_VALUE_KEY: 0.0}`), and
  the reader returns it instead of NaN. `codecs.decode_depth` takes the
  same `invalid=` value.
- `EpisodeWriter.close()` is atomic. It builds in a temporary directory
  and swaps it into place, so a failure leaves no partial dataset and
  keeps an existing one.

### Added

- `EpisodeWriter.abandon()`, and a writer that refuses frames once
  closed or abandoned.
- `clock="decision"|"physical"`, recorded in `meta/topo.json`, with
  `spec.DECISION_FPS` (10, the writer's default) as the nominal rate for
  decision datasets.
- `video_codec` and `video_options` select the MP4 encoder.
  `quiet_video` (on by default) silences encoder stderr such as
  SVT-AV1's banner.
- `manifest(features, producer=..., ...)` and `manifest_from_features`
  build a manifest from a feature list, with no TopoGym env needed.
- **Spec 1.3.0 additions:**
  - `GOTO_NAMES_2D`/`GOTO_NAMES_3D` and `GOTO_UNITS` for `action.goto`;
  - `STATE_VELOCITY_NAMES_2D`/`STATE_VELOCITY_NAMES_3D` and units;
  - `NEXT_NATIVE_PREFIX` for env-specific decision outcomes;
  - the headingless-goal convention: yaw `GOAL_YAW_NONE` plus a
    `has_yaw` mask, via `goal_pose_3d`;
  - `CLOCKS`/`DECISION_FPS` and `DEPTH_INVALID_VALUE_KEY`.
- **Docs:** `next.native.*`, and the fact that LeRobot's loader does
  not read side streams.

## 0.6.0 (2026-09-30)

Additive: every existing id, mode and 0.5 export API behaves as before
(golden suite green). The canonical spec is now version 1.2.0.

### Added

- **A feature-driven dataset writer.** `EpisodeWriter(root,
  features: list[FeatureSpec], ...)` is independent of any
  environment. It supports:
  - arbitrary and variable-length shapes;
  - per-feature image storage (PNG, JPEG via the new `[jpeg]` extra,
    or MP4);
  - depth, segmentation and other 2-D arrays stored as 16-bit PNG;
  - per-tick side streams (`native/<stream>/`);
  - `privileged.ext.<producer>.*` fields.

  A licence profile is required. The extension points are public
  attributes and hooks. `EpisodeWriter(root, env)` still records a grid
  env, now as the `GridEpisodeWriter` subclass.
- **A reader.** `read_episode` and `read_dataset` are the inverse of
  the writer and of `assemble`.
- **Public metadata writers.** `write_tasks` (indexed by task, as
  LeRobot reads it) and `write_episodes`.
- **Dataset conventions** in the spec, validated by the writer:
  - one row per decision;
  - a regular clock (`timestamp = frame_index / fps`);
  - NaN for missing floats, declared sentinels for missing integers,
    null in JSON;
  - depth as 16-bit PNG in 2 mm units, capped at 65.534 m, with
    `codecs.encode_depth`/`decode_depth`;
  - segmentation as 16-bit instance ids with a per-episode table;
  - one privileged extension namespace.
- **3D conventions.** `STATE_NAMES_3D`, pose7, and 3D world and goal
  poses in metres (REP-103, z up), with float `d_goal` and
  `region_id = -1` for none.
- **`topogym.canonical.transforms`** (numpy only): REP-103 ↔ OpenCV,
  quaternions, pose7 composition, pinhole intrinsics from a field of
  view, and depth back-projection.
- **Spec keys and vocabulary:**
  - keys `observation.depth.<cam>`, `observation.segmentation.<cam>`,
    `observation.language.chat`, `observation.map_pose` and
    `action.goto`;
  - the optional word `attack` (appended);
  - the categories cave and body of water;
  - `vocabulary()` and `word_id()`.
- **Runtime registries.** `register_category` and `register_templates`,
  namespaced per producer and append-only.
- **Grammar:**
  - a water terrain, and obstacles named by their category ("a sofa
    ahead");
  - covered and underground tags;
  - `units="metres"` for continuous views.
- **The manifest** accepts `ext.<producer>` privileged entries
  (`manifest(env, ext=...)`).

### Changed

- `assemble` refuses to merge episodes whose features differ in dtype,
  shape or storage, not only in name, and names the feature. It keeps
  each episode's licence, `ext` records and (where it differs)
  manifest, and copies side-stream files.
- **Grid exports:**
  - Image features declare `info.storage`, and `privileged.d_goal`
    declares its `-1` sentinel and units (additive keys).
  - `topo.json`'s licence gains the profile fields, keeping the 0.5
    keys.
  - Stats fixes: the index columns' stats count every frame; all-NaN
    dimensions (e.g. the goal pose of a goal-less world) report null
    instead of 0.

## 0.5.1 (2026-09-29)

### Fixed

- Exported datasets record the episode's real split in
  `meta/info.json`. 0.5.0 wrote `"train"` for every episode, whatever
  its seed band; now a one-episode dataset lists its seed band's split
  (`train`, `val`, `test`, `tune`), or no split for a world outside
  every band, and `assemble` writes one range per split.
- `assemble` now groups episodes by split by default, so each split is
  one contiguous range (a correctness fix: 0.5.0 labelled mixed
  datasets entirely `train`). It warns when this changes the order, and
  each episode's record keeps its original `source_position`.
  `group_by_split=False` keeps the given order and leaves out, with a
  warning, any split whose episodes are not contiguous. Nothing that
  assembled under 0.5.0 fails now.
- `topogym.canonical.manifest(env)` failed with "'module' object is
  not callable" on every call after the first (or after anything
  imported `topogym.canonical.manifest`): importing the submodule
  rebound the package's name to it. The function is now bound when the
  package is imported.

## 0.5.0 (2026-09-29)

### Added

- **Canonical observations and actions** (opt-in, `topogym.canonical`).
  `obs_mode="canonical"` presents any id as an egocentric RGB image
  (`observation.images.head`, 256x256 by default), a language
  instruction present every step, a named ego pose (`ego.x`, `ego.y` in
  cells, `ego.yaw` in radians, relative to the episode start), and a
  templated text rendering of the view (`observation.text`, with the
  same content as JSON in `observation.structured`). An optional
  `observation.images.topdown` renders the observed map.
- **Word and waypoint actions.** `actions="words"`: `turn_left`,
  `turn_right`, `move_forward`, `stop`, by name or id.
  `actions="waypoint"`: an ego-frame target `(dx, dy, dz, dyaw)`
  executed by a planner that uses only cells the agent has observed.
  Each step records the words executed and the realized waypoint.
- **Stop semantics.** The goal still pays on arrival by default;
  `stop_to_succeed=True` requires `stop` within one cell of the goal.
- **Multi-goal instructions.** `n_goals=K` places K goals of distinct
  categories per world (fixed per world, always reachable); each
  episode's instruction names one, and only that one pays. `n_goals=1`
  is exactly the native env. Instructions use fixed templates, with
  paraphrases selected by `phrasing` and recorded per episode.
- **`describe_goal(env, cell)`** phrases any place with the same
  templates, for hindsight relabelling.
- **Privileged record** in `info["privileged"]`, never observed: world
  pose, active goal, graph distance to it, whether it is visible, the
  region id every step, and per episode the certified topology, the
  region table (chambers, rooms, doorways, hallways) and every goal.
- **`manifest(env)`**: keys, shapes, dtypes, units and frames of every
  stream; the privileged schema; the body; the action vocabulary and
  semantics; goal categories with WordNet synsets; instruction
  templates; and the split (seed bands as they are, holdouts as tags).
- **`topogym.canonical.spec`**: the specification as a
  standard-library-only module, versioned `CANONICAL_SPEC_VERSION`
  (1.1.0), usable by other simulators to emit the same format.
- **Episode export** (`[export]` extra, pyarrow): a per-episode writer
  in the LeRobot dataset v3.0 layout with embedded PNG frames and a
  `meta/topo.json` extension, and `assemble` to merge episodes into one
  dataset without re-encoding. MP4 frames via the `[video]` extra
  (PyAV). Validated against lerobot 0.4.4.
- **Golden compatibility suite**: every published id, three seeds,
  every observation and action mode, pinned to its 0.4.2 behaviour;
  run in CI.
- **COMPATIBILITY.md**: what is frozen, how ids are versioned, and the
  deprecation policy.

### Unchanged

Every existing id, kwarg default, observation and action mode, shape,
dtype, reward, info key and seed-to-world mapping. New kwargs are
rejected unless the canonical layer is on.
