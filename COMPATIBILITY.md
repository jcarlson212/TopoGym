# Compatibility policy

TopoGym is used to produce published numbers, so an environment id is a
promise: the same id, seed and actions give the same episode in every
later release. This file says exactly what is frozen, how change is
introduced instead, and how anything is ever retired.

## What is frozen

For every registered environment id (`TopoGym/*-v0` today):

- **The world.** The mapping from `(id, seed)` to the generated layout:
  cells, doors, start, goal, features and certified topology.
- **The registration.** Entry point, registered kwargs (including the
  frozen generator configuration) and every constructor kwarg's
  default.
- **Observation modes** (`dict`, `local`, `vector`, `global`): the
  observation space, shape, dtype and every value, including the
  texture block width. Existing ids keep **16 texture slots**; a slot
  added later widens the block only for ids that declare it.
- **Action modes** (`egocentric`, `fourway`): the space and what each
  action does, including slip.
- **Rewards, termination and truncation** for every `reward_mode`,
  including the derived episode horizon.
- **Info keys and values** returned by `reset` and `step`.

New keys, kwargs, modes and ids may be *added*. Opt-in features
(for example `obs_mode="canonical"`) never change what an env does when
they are not requested.

## How this is enforced

`tests/compat/` holds golden fixtures recorded at the 0.4.2 tag: for
every id, three layout seeds, and every observation and action mode, a
digest of the registration, the reset observation and info, and 50
steps of observation, reward, terminated, truncated and info under a
fixed action sequence. The `Golden` workflow replays them all on Python
3.13. It runs on demand (from the Actions tab, or
`gh workflow run golden.yml`), and should be run before a release and
after any change to env behaviour. Locally,
`TOPOGYM_GOLDEN=1 pytest -n auto tests/compat` runs the same replay on
every core (about 40 minutes serially).

A golden failure means the change broke compatibility. It is never
fixed by re-recording the fixture. The only time a fixture is written is
when a new id ships (`python tests/compat/golden_harness.py --write
--only <id>`).

## 2DContinuousMissions ids

The mission ids (`TopoGym/Mission{Variant}-{body}-v0`, 0.9.0) are
frozen the same way under `physics="ref"`: the world and certificate,
the registration, every observation and action mode, rewards,
termination, truncation and info. `tests/missions/golden.json` holds a
digest of each id's registration and, for every observation and action
mode, its reset and 100 steps under a fixed action sequence. These
replay in the ordinary test suite (about 15 s), and `ref` is pure
floating point with its own trigonometry, so they hold bit for bit on
every platform. Other physics backends are not frozen: they are
checked for agreement with `ref`, within a tolerance, and may improve.
The canonical worlds (`seed=None` or `0`) are fingerprinted in
`tests/missions/canonical_variants.json`. A published seed (one in
`topogym/missions/seeds.json`) is frozen the same way: its world and
certificate never change.

## Versioning ids

A behaviour change to an existing id is released as a **new id version**
(`-v1`) alongside the old one, never as an edit to `-v0`. The old id
keeps working, unchanged, under this policy.

Package versions follow semantic versioning. Minor releases are
additive. Anything that would break the guarantees above requires a
major release, and none is planned.

## Rendering

Rendered pixels (`render_mode="rgb_array"`/`"human"` and the canonical
`observation.images.*`) come from a **theme**, chosen with the `theme`
kwarg (0.8.0):

- `classic` is the default, and its pixels are frozen like an
  observation: the same id, seed and actions render the same frames in
  every later release, so policies trained on rendered frames or
  canonical images keep seeing the same input.
- A released theme's pixels are fixed too. A new look ships as a new
  theme name, never as an edit to an existing one.
- A theme changes pixels only. The world, dynamics, rewards, info and
  every symbolic observation mode are identical under all themes.
- The canonical manifest records the theme
  (`cameras.head.theme`), so a dataset says how its images were drawn.

The docs (README GIFs, the gallery, per-env pages) are drawn in `hd` and
may be regenerated at any time; they are illustrations, not fixtures.

## Deprecation

A public name, kwarg, mode or id is deprecated with a `DeprecationWarning`
for at least one minor release before it can be removed, and removal
only happens in a major release. Nothing is currently deprecated or
scheduled for removal.

## Dependencies and Python

The core install is `gymnasium`, `numpy` and `gudhi`, and supports
Python 3.10 and later (3.9 was dropped in 0.11.0, after its end of life
in October 2025; the supported range follows CPython's). Features that need anything else live in extras
(`[export]`, `[graph]`, `[play]`, ...) and fail with an install hint
when the extra is missing, never at import time.

## The canonical layer

`obs_mode="canonical"` and `actions="words"`/`"waypoint"` (0.5.0) are
additive: they exist only when asked for, their kwargs (`n_goals`,
`stop_to_succeed`, `image_size`, `topdown`, `phrasing`) are rejected
unless the layer is on, and at their defaults the native env is
unchanged (the golden suite checks it). Under the layer, single-goal
dynamics, rewards and native info are those of the native env; the
layer only adds keys (`instruction`, `privileged`, `canonical`,
`success`, and `stopped` after `stop`).

`topogym.canonical.spec` versions the schema as
`CANONICAL_SPEC_VERSION`. It changes only in minor releases and only
additively: new optional keys, new vocabulary, new categories and
paraphrase templates appended. Existing keys keep their names, shapes,
units and frames; existing template indices keep their wording.

Producers extend the goal categories and instruction templates at
runtime (`register_category`, `register_templates`). Their entries are
namespaced `<producer>:<key>` and append-only per producer; unprefixed
keys belong to TopoGym and follow the rule above.

Other embodiments may reuse keys with a different sensor behind them
(`observation.images.head` is a rendered occupancy view here and a
perspective camera elsewhere); the manifest's `cameras` entry is what
says which, so consumers must read it rather than assume.

The export format follows the LeRobot dataset v3.0 layout; the version
it was validated against is recorded in
[docs/canonical.md](docs/canonical.md).
