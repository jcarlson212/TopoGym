# 2DContinuousMissions (preview)

Continuous 2D analogues of six real exploration missions: orbital
operations, lava tubes, a subterranean mine, the ocean under ice, UAV
search and rescue, and industrial plant inspection. Each mission has six
variants, built to exhibit the topological properties that matter to
that mission: chambers, decoys, nesting, bottlenecks, loops, a glued
(cylinder) world, levels, a tether, currents and wind, and topology that
changes on a schedule.

Each variant is played by one or two physical bodies, and its topology
is **certified per body**: the same map can have a different reachable
space for a small craft and a large one (the `embodiment` property).

<table>
<tr>
<td align="center"><img src="orbital-debris-band.gif" width="215" height="138"/><br><sub><b>OrbitDebrisBand</b></sub></td>
<td align="center"><img src="orbital-dock.gif" width="215" height="138"/><br><sub><b>OrbitDock</b></sub></td>
<td align="center"><img src="lava-braid.gif" width="215" height="138"/><br><sub><b>LavaBraid3</b></sub></td>
<td align="center"><img src="mine-raise.gif" width="215" height="138"/><br><sub><b>MineRaise</b></sub></td>
</tr>
<tr>
<td align="center"><img src="underice-cavity.gif" width="215" height="138"/><br><sub><b>IceKeelCavity</b></sub></td>
<td align="center"><img src="uav-rubble.gif" width="215" height="138"/><br><sub><b>RubbleVoids</b></sub></td>
<td align="center"><img src="uav-forest.gif" width="215" height="138"/><br><sub><b>ForestCorridor</b></sub></td>
<td align="center"><img src="plant-catwalk.gif" width="215" height="138"/><br><sub><b>CatwalkRing2</b></sub></td>
</tr>
</table>

*Showcase renders made with Isaac Sim (RTX). The bodies are drawn larger
than their certified footprint so they read at this size; the envs
themselves run on the `ref` physics backend and render top-down in numpy.*

## Quick start

```python
import gymnasium as gym
import topogym

env = gym.make("TopoGym/MissionOrbitDock-rcs-v0")    # lidar observations, native actions
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Every id is `TopoGym/Mission{Variant}-{body}-v0`; `topogym.missions.env_ids()`
lists all 70.

| option | values |
|---|---|
| `obs_mode` | `"lidar"` (default): 64 ranges to the boundary of the body's free space, then body-frame velocity, level and tether slack. `"vector"`: pose, velocity, level, slack. `"rgb"`: a 64×64 top-down crop centred on the body. |
| `actions` | `"native"` (default): `Box([-1, 1]^k)` per body kind: thrusters `(surge, sway, yaw)`, torpedo and wheels `(surge, yaw)`, fixed-wing `(throttle, turn)`. `"discrete"`: a fixed table of motor primitives. |
| `reward_mode` | `"sparse"` (default; +1 per goal, ends when all are found), `"coverage"` (+1 per new 0.25 m cell of the certified reachable space), `"none"`. Entering a hazard ends the episode. |
| `physics` | `"ref"` (default), the reference backend and the benchmark of record; `"jax"` or `"mujoco"` with their extras (see [Physics backends](#physics-backends)). |
| `n_rays` | lidar rays in `obs_mode="lidar"` (default `64`), evenly spaced anticlockwise from straight ahead. |
| `lidar_range` | lidar range in metres (default `6.0`); longer rays read as this value. |
| `max_steps` | episode horizon in decisions (default: `2000` for orbital missions, `1000` for the rest). |
| `render_mode` | `"rgb_array"`: the full map, top-down. |
| `seed` | `None`/`0` (default): the variant's canonical world. `>= 1`: a procedural instance, certified per seed (see [Seeds and splits](#seeds-and-splits)). |

One decision is 0.1 s of physics (six 1/60 s frames). Episodes truncate
after 2000 decisions (orbital) or 1000 (everything else).

## Mechanics

- **Physics.** Thrust and yaw from the action, linear drag relative to
  the medium (water and air move: currents and wind), no drag but a
  speed cap in vacuum. Wheels do not slip sideways; a torpedo resists
  sway; a fixed-wing keeps its airspeed within a band and turns no
  tighter than its radius. A body never overlaps a wall and never
  squeezes through a gap its certificate closes.
- **Levels.** Two-level variants join their levels at portals (ladders,
  ramps). A body switches level at a portal where it fits on the other
  level. The `drone` flies over the plant and ignores levels.
- **Glued world.** OrbitDebrisBand's left and right edges are glued, so
  the world is a cylinder.
- **Tether.** MineTether and IceTether pay out a rope of fixed length
  from the start. The rope wraps around obstacles, so the goal is
  reachable only by a route that does not use up the rope on the wrong
  side of a pillar.
- **Phases.** IceDrift's ice moves on a 30 s schedule: open, rotated,
  then sealed.

`ref` is plain Python floats with its own trigonometry, so rollouts are
identical on every platform; `tests/missions/golden.json` freezes them.

## Seeds and splits

Each variant is a family of worlds. `gym.make(id, seed=n)` with `n >= 1`
builds a procedural instance: one of the four mirror images of the map,
with the variant's geometry moved within ranges (a module with its goal,
a spur with its bridge and gauge), the real decoy chosen afresh, and its
clutter reseeded. MineTether and IceTether vary by mirroring only, since
their laid tether is part of the design.

Every instance is **certified per seed**: it is kept only if each body
certifies as it does in the canonical world (the same goals reached,
sealed pockets and β₁; clutter fields keep their loops), the margin rule
holds, and the variant's extended checks pass (the fixed-wing's turning
certificate, ForestCorridor's irreversibility, IceDrift's sealing,
slower returns against a current). Otherwise the next draw is tried, so
a seed always gives the same world. `env.unwrapped.certificate()`
returns the instance's certificate.

```python
env = gym.make("TopoGym/MissionLavaStubs4-rover-v0", seed=4000)
env.unwrapped.certificate()     # (1, 1, 0, 0): the same as the canonical world
```

The splits follow TopoGym-v1: disjoint seed bands, the canonical world
in none of them, every (variant, body) pair in all four.

| split | seeds | per variant | rows |
|---|---|---|---|
| [`tune`](splits/tune.csv) | 1000+ | 3 | 210 |
| [`train`](splits/train.csv) | 2000+ | 6 | 420 |
| [`val`](splits/val.csv) | 3000+ | 3 | 210 |
| [`test`](splits/test.csv) | 4000+ | 3 | 210 |

Each row records the env id, variant, mission, body, seed and the
seed's certificate. Filter on `mission` or `body` for held-out-mission
or held-out-body evaluations. The accepted draw of every published seed
is recorded in `topogym/missions/seeds.json`, so those seeds load
without searching; any other seed is searched and certified when the
env is built (a few seconds). Regenerate with
`python scripts/generate_mission_seeds.py`.

## Physics backends

Every backend sees the same mission: levels, portals, phases, hazards,
the tether, currents and wind, rewards and observations all live in the
shared env, and a backend only moves the body against the walls. No
backend lets a body end a frame at clearance `<= r`, so none passes a
gap its certificate closes.

| `physics` | install | what it is | agreement with `ref` |
|---|---|---|---|
| `"ref"` | core | plain Python floats with its own trigonometry; identical on every platform | itself; frozen by golden fixtures |
| `"jax"` | `pip install "topogym[jax]"` | `ref`'s equations compiled by XLA (float64), vmappable: `env.sim.batch_step(states, actions, wall)` advances thousands of bodies at once | to rounding (1e-9 m over 300 decisions), except the fixed-wing among obstacles (cm); identical events |
| `"mujoco"` | `pip install "topogym[mujoco]"` | a MuJoCo rigid body against heightfield walls built from the same clearance grid; MuJoCo integrates and resolves contacts | identical in free flight; contacts follow MuJoCo's solver |

Benchmark numbers use `ref`; every episode's `info["physics_backend"]`
says which ran. On one laptop core, an env steps at roughly 4–9k
decisions/s with lidar under `ref`, 2–5k under `jax` and `mujoco`, and
10–30k with vector observations; `jax`'s `batch_step` reaches about a
million body-steps per second (physics only).

## Bodies

| body | kind | medium | radius (m) | top speed (m/s) | uses levels |
|---|---|---|---|---|---|
| `rcs` | thrusters | vacuum | 0.22 | 0.5 | yes |
| `tug` | thrusters | vacuum | 0.4 | 0.4 | yes |
| `rover` | wheels | ground | 0.32 | 0.8 | yes |
| `hopper` | wheels | ground | 0.2 | 0.8 | yes |
| `robot` | wheels | ground | 0.25 | 1.0 | yes |
| `truck` | wheels | ground | 0.55 | 0.8 | yes |
| `auv` | torpedo | water | 0.3 | 1.5 | yes |
| `rov` | thrusters | water | 0.22 | 1.0 | yes |
| `quad` | thrusters | air | 0.18 | 3.0 | yes |
| `fixedwing` | fixedwing | air | 0.45 | 4.0 (min 2.5, turn radius 1.6 m) | yes |
| `scout` | wheels | ground | 0.25 | 1.0 | yes |
| `drone` | thrusters | air | 0.2 | 2.0 | no |

## Roster and certificates

For each (variant, body) pair: goals reachable from the start, β₁ of
the reachable space (independent loops), and sealed pockets (unreachable
regions of at least 0.5 m²). Each certificate is cross-checked by an
independent Euler-characteristic count, and holds for body radii ×
[0.9, 1.1] and at half the grid spacing. The fixed-wing is also
certified in (x, y, heading), honouring its turning radius.

| mission | variant | properties | body | id | goals reachable | β₁ | sealed pockets |
|---|---|---|---|---|---|---|---|
| orbital | **OrbitDock** | chamber, bottleneck | `rcs` | `TopoGym/MissionOrbitDock-rcs-v0` | 1 / 1 | 2 | 0 |
| orbital | **OrbitDock** | chamber, bottleneck | `tug` | `TopoGym/MissionOrbitDock-tug-v0` | 0 / 1 | 1 | 0 |
| orbital | **OrbitDecoys4** | decoys, chamber | `rcs` | `TopoGym/MissionOrbitDecoys4-rcs-v0` | 1 / 1 | 5 | 1 |
| orbital | **OrbitDecoys4** | decoys, chamber | `tug` | `TopoGym/MissionOrbitDecoys4-tug-v0` | 0 / 1 | 5 | 1 |
| orbital | **OrbitTruss3** | loops | `rcs` | `TopoGym/MissionOrbitTruss3-rcs-v0` | 3 / 3 | 3 | 0 |
| orbital | **OrbitTruss3** | loops | `tug` | `TopoGym/MissionOrbitTruss3-tug-v0` | 3 / 3 | 3 | 0 |
| orbital | **OrbitDebrisBand** | glued, decoys | `rcs` | `TopoGym/MissionOrbitDebrisBand-rcs-v0` | 1 / 1 | 11 | 0 |
| orbital | **OrbitDebrisBand** | glued, decoys | `tug` | `TopoGym/MissionOrbitDebrisBand-tug-v0` | 1 / 1 | 11 | 0 |
| orbital | **OrbitNested2** | nesting, bottleneck | `rcs` | `TopoGym/MissionOrbitNested2-rcs-v0` | 1 / 1 | 3 | 0 |
| orbital | **OrbitNested2** | nesting, bottleneck | `tug` | `TopoGym/MissionOrbitNested2-tug-v0` | 0 / 1 | 3 | 0 |
| orbital | **OrbitNarrowBay** | embodiment, bottleneck, chamber | `rcs` | `TopoGym/MissionOrbitNarrowBay-rcs-v0` | 1 / 1 | 1 | 0 |
| orbital | **OrbitNarrowBay** | embodiment, bottleneck, chamber | `tug` | `TopoGym/MissionOrbitNarrowBay-tug-v0` | 0 / 1 | 1 | 0 |
| lava | **LavaBraid3** | loops | `rover` | `TopoGym/MissionLavaBraid3-rover-v0` | 1 / 1 | 3 | 0 |
| lava | **LavaBraid3** | loops | `hopper` | `TopoGym/MissionLavaBraid3-hopper-v0` | 1 / 1 | 3 | 0 |
| lava | **LavaConstriction** | chamber, bottleneck, embodiment | `rover` | `TopoGym/MissionLavaConstriction-rover-v0` | 0 / 1 | 0 | 1 |
| lava | **LavaConstriction** | chamber, bottleneck, embodiment | `hopper` | `TopoGym/MissionLavaConstriction-hopper-v0` | 1 / 1 | 0 | 0 |
| lava | **LavaStubs4** | decoys, chamber | `rover` | `TopoGym/MissionLavaStubs4-rover-v0` | 1 / 1 | 0 | 0 |
| lava | **LavaStubs4** | decoys, chamber | `hopper` | `TopoGym/MissionLavaStubs4-hopper-v0` | 1 / 1 | 0 | 0 |
| lava | **LavaPits** | hazard, loops | `rover` | `TopoGym/MissionLavaPits-rover-v0` | 1 / 1 | 1 | 0 |
| lava | **LavaPits** | hazard, loops | `hopper` | `TopoGym/MissionLavaPits-hopper-v0` | 1 / 1 | 1 | 0 |
| lava | **LavaLevels2** | levels | `rover` | `TopoGym/MissionLavaLevels2-rover-v0` | 1 / 1 | 0 | 0 |
| lava | **LavaLevels2** | levels | `hopper` | `TopoGym/MissionLavaLevels2-hopper-v0` | 1 / 1 | 0 | 0 |
| lava | **CraterRims** | embodiment, nesting | `rover` | `TopoGym/MissionCraterRims-rover-v0` | 1 / 1 | 2 | 0 |
| lava | **CraterRims** | embodiment, nesting | `hopper` | `TopoGym/MissionCraterRims-hopper-v0` | 1 / 1 | 0 | 0 |
| mine | **MineGrid4** | loops | `robot` | `TopoGym/MissionMineGrid4-robot-v0` | 1 / 1 | 4 | 0 |
| mine | **MineGrid4** | loops | `truck` | `TopoGym/MissionMineGrid4-truck-v0` | 1 / 1 | 4 | 0 |
| mine | **MineRaise** | bottleneck, embodiment, chamber | `robot` | `TopoGym/MissionMineRaise-robot-v0` | 1 / 1 | 0 | 0 |
| mine | **MineRaise** | bottleneck, embodiment, chamber | `truck` | `TopoGym/MissionMineRaise-truck-v0` | 0 / 1 | 0 | 1 |
| mine | **MineCollapse3** | decoys, chamber | `robot` | `TopoGym/MissionMineCollapse3-robot-v0` | 1 / 1 | 0 | 3 |
| mine | **MineCollapse3** | decoys, chamber | `truck` | `TopoGym/MissionMineCollapse3-truck-v0` | 0 / 1 | 0 | 4 |
| mine | **MineTether** | tether, loops | `robot` | `TopoGym/MissionMineTether-robot-v0` | 1 / 1 | 15 | 0 |
| mine | **MineLevels2** | levels, loops | `robot` | `TopoGym/MissionMineLevels2-robot-v0` | 1 / 1 | 1 | 0 |
| mine | **MineLevels2** | levels, loops | `truck` | `TopoGym/MissionMineLevels2-truck-v0` | 1 / 1 | 1 | 0 |
| mine | **MineNested2** | nesting | `robot` | `TopoGym/MissionMineNested2-robot-v0` | 1 / 1 | 2 | 0 |
| mine | **MineNested2** | nesting | `truck` | `TopoGym/MissionMineNested2-truck-v0` | 0 / 1 | 1 | 0 |
| underice | **IceKeelCavity** | chamber, bottleneck, directed | `auv` | `TopoGym/MissionIceKeelCavity-auv-v0` | 1 / 1 | 3 | 0 |
| underice | **IceKeelCavity** | chamber, bottleneck, directed | `rov` | `TopoGym/MissionIceKeelCavity-rov-v0` | 1 / 1 | 3 | 0 |
| underice | **IcePockets3** | decoys, chamber | `auv` | `TopoGym/MissionIcePockets3-auv-v0` | 1 / 1 | 4 | 3 |
| underice | **IcePockets3** | decoys, chamber | `rov` | `TopoGym/MissionIcePockets3-rov-v0` | 1 / 1 | 4 | 3 |
| underice | **IceCurrent** | directed, loops | `auv` | `TopoGym/MissionIceCurrent-auv-v0` | 1 / 1 | 4 | 0 |
| underice | **IceCurrent** | directed, loops | `rov` | `TopoGym/MissionIceCurrent-rov-v0` | 1 / 1 | 4 | 0 |
| underice | **IceTether** | tether, loops | `rov` | `TopoGym/MissionIceTether-rov-v0` | 1 / 1 | 3 | 0 |
| underice | **IceDrift** | dynamic, chamber | `auv` | `TopoGym/MissionIceDrift-auv-v0` | 1 / 1 | 2 | 0 |
| underice | **IceDrift** | dynamic, chamber | `rov` | `TopoGym/MissionIceDrift-rov-v0` | 1 / 1 | 2 | 0 |
| underice | **IceRidgeGaps** | bottleneck, embodiment, loops | `auv` | `TopoGym/MissionIceRidgeGaps-auv-v0` | 1 / 1 | 1 | 0 |
| underice | **IceRidgeGaps** | bottleneck, embodiment, loops | `rov` | `TopoGym/MissionIceRidgeGaps-rov-v0` | 1 / 1 | 3 | 0 |
| uav | **RubbleVoids** | chamber, loops | `quad` | `TopoGym/MissionRubbleVoids-quad-v0` | 1 / 1 | 16 | 0 |
| uav | **RubbleVoids** | chamber, loops | `fixedwing` | `TopoGym/MissionRubbleVoids-fixedwing-v0` | 1 / 1 | 11 | 0 |
| uav | **RubbleThermal3** | decoys | `quad` | `TopoGym/MissionRubbleThermal3-quad-v0` | 1 / 1 | 13 | 0 |
| uav | **RubbleThermal3** | decoys | `fixedwing` | `TopoGym/MissionRubbleThermal3-fixedwing-v0` | 1 / 1 | 12 | 0 |
| uav | **RubbleWind** | directed | `quad` | `TopoGym/MissionRubbleWind-quad-v0` | 1 / 1 | 8 | 0 |
| uav | **RubbleWind** | directed | `fixedwing` | `TopoGym/MissionRubbleWind-fixedwing-v0` | 1 / 1 | 8 | 0 |
| uav | **ForestCorridor** | bottleneck, embodiment | `quad` | `TopoGym/MissionForestCorridor-quad-v0` | 1 / 1 | 2 | 0 |
| uav | **ForestCorridor** | bottleneck, embodiment | `fixedwing` | `TopoGym/MissionForestCorridor-fixedwing-v0` | 1 / 1 | 0 | 0 |
| uav | **Courtyard** | nesting, chamber | `quad` | `TopoGym/MissionCourtyard-quad-v0` | 1 / 1 | 2 | 0 |
| uav | **Courtyard** | nesting, chamber | `fixedwing` | `TopoGym/MissionCourtyard-fixedwing-v0` | 0 / 1 | 1 | 1 |
| uav | **CityBlocks6** | loops | `quad` | `TopoGym/MissionCityBlocks6-quad-v0` | 3 / 3 | 6 | 0 |
| uav | **CityBlocks6** | loops | `fixedwing` | `TopoGym/MissionCityBlocks6-fixedwing-v0` | 3 / 3 | 6 | 0 |
| plant | **CatwalkRing2** | loops | `scout` | `TopoGym/MissionCatwalkRing2-scout-v0` | 2 / 2 | 2 | 0 |
| plant | **CatwalkRing2** | loops | `drone` | `TopoGym/MissionCatwalkRing2-drone-v0` | 2 / 2 | 2 | 0 |
| plant | **CatwalkSpur** | chamber, bottleneck | `scout` | `TopoGym/MissionCatwalkSpur-scout-v0` | 1 / 1 | 0 | 0 |
| plant | **CatwalkSpur** | chamber, bottleneck | `drone` | `TopoGym/MissionCatwalkSpur-drone-v0` | 1 / 1 | 2 | 0 |
| plant | **CatwalkLevels2** | levels | `scout` | `TopoGym/MissionCatwalkLevels2-scout-v0` | 1 / 1 | 1 | 0 |
| plant | **CatwalkLevels2** | levels | `drone` | `TopoGym/MissionCatwalkLevels2-drone-v0` | 1 / 1 | 1 | 0 |
| plant | **CatwalkDecoys3** | decoys | `scout` | `TopoGym/MissionCatwalkDecoys3-scout-v0` | 1 / 1 | 0 | 0 |
| plant | **CatwalkDecoys3** | decoys | `drone` | `TopoGym/MissionCatwalkDecoys3-drone-v0` | 1 / 1 | 4 | 0 |
| plant | **PlantDual** | embodiment, loops | `scout` | `TopoGym/MissionPlantDual-scout-v0` | 2 / 2 | 0 | 0 |
| plant | **PlantDual** | embodiment, loops | `drone` | `TopoGym/MissionPlantDual-drone-v0` | 2 / 2 | 2 | 0 |
| plant | **PlantNested2** | nesting | `scout` | `TopoGym/MissionPlantNested2-scout-v0` | 1 / 1 | 2 | 0 |
| plant | **PlantNested2** | nesting | `drone` | `TopoGym/MissionPlantNested2-drone-v0` | 1 / 1 | 1 | 0 |

## Status

Preview: the ids, observations, `ref` dynamics and the canonical worlds
are frozen and covered by the [compatibility policy](../../COMPATIBILITY.md).
The seeded worlds and splits are new; baseline results are not
published yet.
