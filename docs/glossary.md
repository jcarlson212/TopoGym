# Glossary

Plain-language definitions of the terms used across TopoGym's code and
docs. Robotics analogies are given where they help. Terms are grouped
by theme; within a group, later entries build on earlier ones.

## Shape of a world

**Free space.** The set of places the agent can be. In a gridworld it
is the set of free (walkable) cells. In a mission it is every point
where the body's center has clearance greater than its radius `r` from
the walls, so a bigger body has a smaller free space. *Robotics:* this
is the free configuration space of a disc robot, obstacles inflated by
the robot radius.

**Cell complex.** A shape built from pieces glued along their edges:
grid squares (2-cells), their sides (1-cells) and corners (0-cells). The
grid stack builds one from the free cells (`CellComplex2D`) and derives
both movement and topology from it, so what the agent walks on and what
is measured are the same object. *Robotics:* an occupancy grid treated
as a geometric object rather than an array.

**Homology.** A way of counting holes of each dimension in a shape,
computed by linear algebra on the cell complex. TopoGym computes it
with the GUDHI library. You never need to compute it yourself; you read
the results as Betti numbers.

**Betti numbers (β0, β1, β2).** The hole counts homology produces.
Reported as a list `[β0, β1, β2]`, e.g. `info["topology"]["betti_z2"]`.

| number | counts | in a map |
|---|---|---|
| β0 | connected pieces | regions you cannot drive between are separate pieces |
| β1 | independent loops | each solid obstacle you can drive all the way around adds one |
| β2 | enclosed voids | 0 in almost every world; 1 for a fully free closed surface such as a torus or Klein bottle |

A world with one region and four pillars has `[1, 4, 0]`.

**H1, loops.** H1 is the "loop" part of homology; its size is β1. Two
loops count as the same if one can be slid into the other without
crossing an obstacle. *Robotics:* β1 is the number of distinct ways to
circle around obstacles, which is exactly what makes a map ambiguous
for a robot doing loop closure.

**Torsion.** A loop that is not trivial, but becomes trivial if you
traverse it twice. It only appears on non-orientable glued worlds such
as the Klein bottle and RP². Because of it, the count of loops depends
on the arithmetic used: on a fully free Klein bottle `betti_z2` reports
β1 = 2 while `betti_q` reports β1 = 1, and `h1_torsion` is `("Z/2",)`.
TopoGym computes over Z/2 by default because Z/2 sees these classes.

**Euler characteristic.** One number summarizing the shape: β0 − β1 +
β2 (for example 1 − 4 + 0 = −3). Missions use an independent Euler
count as a cross-check on β1.

## Certification

**Certified, certificate.** The world's topology was computed from its
actual free space and checked against what the design promised, before
the world is handed out. In the grid stack, the generator retries until
the computed homology matches the analytic expectation for the features
it placed; a world whose metadata does not match is never shipped. The
`certified` dict in `info["topology"]` marks which fields are
certified. In missions, a certificate is per body: `(goals reachable,
goals, β1, sealed pockets)`, read with `env.unwrapped.certificate()`,
cross-checked by an independent Euler count and required to be stable
under the margin rule (body radius × [0.9, 1.1], and half the grid
spacing).

**Canonical world, canonical specimen.** The reference instance of an
id: grid ids built without a seed use seed 0; mission ids built with
`seed=None` or `0`. This is the world the docs picture and the
manifest certifies. (Unrelated to the canonical observation layer and
the canonical config string, below.)

**Canonical config string.** A string that serializes a grid
environment's full generator configuration and layout seed, e.g.
`TG-GridWorld2D-S50-C1-D4-cs8-ds8-sep2-shpSq-ctr-ring-bl-open-slip0-seed3`.
It is the key for run logs and manifest rows. Get it from
`StatsRecorder(env).run_key()`, `topogym.registry.canonical_string(cfg,
seed)`, `topogym.registry.manifest()`, or the `canonical_config` column
of the split CSVs.

## Features in a world

**Chamber.** A room with a wall and at least one door; the goal sits
inside a designated chamber. *Robotics:* a room off a corridor that you
must find the doorway to.

**Decoy.** A chamber look-alike with a completely filled interior. From
outside it looks the same as a chamber; there is nothing inside. It
punishes an explorer that circles every structure. Topologically it is
a solid obstacle, so it adds one loop.

**Door.** A one-cell gap in a chamber wall. Registry doors are `open`:
visible and always walkable. The generator also supports hidden `bump`
doors, which look like wall until the agent bumps into them enough
times. Doors gate coverage, not homology: opening one does not change
the topology numbers.

**The two door conventions.** Every grid world reports Betti numbers
twice:

| field | doors are | what β1 counts |
|---|---|---|
| `betti_z2` | walkable | only sealed structure: decoys, doorless chambers, solid obstacles. A doored chamber is an enterable room, not a hole. |
| `betti_z2_sealed` | walls | every wall component; each doored interior becomes its own piece (β0 + 1) |

`Decoys4-50` has one chamber and four decoys: `[1, 4, 0]` walkable and
`[2, 5, 0]` sealed.

**Nesting.** Rooms inside rooms: concentric shells around an innermost
chamber, one door per shell, doors on different sides so they must be
passed in order (the `Nested` family; the `nesting` property in
missions). *Robotics:* a building, a room in it, a closet in the room.

**Bottleneck.** A narrow passage that every route between two regions
must use. The grid metadata's `connectivity` block reports graph
bridges, articulation points and related descriptors as certified
difficulty measures. The `Bottleneck` family has zero loops and is pure
bottleneck. In missions, a bottleneck is often a gap that one body fits
through and another does not (see embodiment). *Robotics:* a doorway or
a narrow corridor in a planner's roadmap.

**Sealed pocket.** (Missions.) A region of free space of at least
0.5 m² that the body cannot reach from its start. A large body may have
sealed pockets where a small body has none.

## Glued worlds

**Identification, glued world.** A world whose edges are joined, so
walking off one side brings you back on another. Reported as the base
map; the Top slice uses one per family.

| surface | left/right edges | top/bottom edges | family |
|---|---|---|---|
| plane (square) | wall | wall | `TopPlane` |
| cylinder | wrap | wall | `TopCylinder`; the mission `OrbitDebrisBand` |
| Möbius band | flip | wall | `TopMobius` |
| torus | wrap | wrap | `TopTorus` |
| Klein bottle | flip | wrap | `TopKlein` |
| RP² (real projective plane) | flip | flip | `TopRP2` |

*Wrap* rejoins an edge straight across (like an orbit track that wraps
around). *Flip* rejoins it mirrored: you come back on the opposite edge
at the mirrored position, with left and right swapped. These worlds are
locally flat everywhere, so no single cell tells you which one you are
in.

**Orientability.** Whether "clockwise" means the same thing everywhere.
A world with a flip seam is non-orientable: walk across it and your
sense of left and right is reversed relative to where you started. In
egocentric mode the agent's frame is carried across the seam, so the
agent actually experiences the mirror. Reported as
`info["topology"]["orientable"]`.

## Seeds, splits and episodes

**Layout seed vs reset seed.** Two different seeds:

- The **layout seed** chooses the world. Pass it to `gym.make(id,
  seed=n)`. Grid ids: omitted means the canonical seed 0. Mission ids:
  `None` or `0` is the canonical world, an int `n >= 1` is a certified
  procedural instance; negative numbers and non-integers raise.
- The **reset seed**, `env.reset(seed=...)`, seeds the episode's random
  number generator (for example action slip). It never changes the
  world.

**Split bands.** Benchmark splits draw layout seeds from disjoint
ranges so no world appears in two splits:

| split | seeds | used for |
|---|---|---|
| `tune` | 1000+ | choosing hyperparameters |
| `train` | 2000+ | training |
| `val` | 3000+ | model selection, early stopping |
| `test` | 4000+ | held-out evaluation, reported once |

The canonical seed 0 is in none of them. Grid splits are in
`docs/splits/`, mission splits in `docs/missions/splits/`.

**Horizon.** The number of steps after which an episode is truncated.
Grid default: the larger of `1.2 * max(W, H)` and three times the
shortest turn-aware route to the goal, so the goal is always reachable
with room to wander (some families, such as `EnlargedChamberCount`, fix
their own). Missions: 2000 decisions for orbital missions and 1000 for
the rest, one decision being 0.1 s; `max_steps=` overrides.

**Sparse reward.** The default `reward_mode`: +1 when the goal is
reached (missions: +1 per goal, ending when all are found) and 0
otherwise. There is no shaping that points toward the goal, so an
agent has to explore to find it. Other modes: `"coverage"` (reward for
new ground) and `"none"`.

**Lidar.** (Missions.) The default observation: `n_rays` (default 64)
distances in meters to the edge of the body's free space (walls,
drop-offs, hazards, the map edge), evenly spaced anticlockwise starting
straight ahead, capped at `lidar_range` (default 6 m); then body-frame
velocity, level and tether slack. Egocentric, with no pose.
*Robotics:* a 2D planar laser scanner whose ranges already account for
the robot radius.

## Agents and evaluation

**Egocentric vs fourway actions.** (Grid.) `egocentric` (default):
`Discrete(3)`, turn left, turn right, step forward, relative to the
agent's heading. `fourway`: `Discrete(4)`, up, down, left, right in
screen directions. *Robotics:* a differential-drive robot vs a
holonomic one commanded in the world frame.

**Body, embodiment.** (Missions.) The physical agent that plays a
variant: radius, actuation kind (`thrusters`, `torpedo`, `wheels`,
`fixedwing`), medium (vacuum, ground, water, air), top speed,
acceleration, turning radius. The same map can have different topology
for different bodies; variants marked `embodiment` are built so that it
does (for example `LavaConstriction`: the `hopper` reaches the goal,
the larger `rover` does not).

**Physics backend.** (Missions.) The code that moves the body against
the walls: `ref` (default, plain Python floats, identical on every
platform, the benchmark of record), `jax` (the same equations compiled
by XLA, with batched stepping) or `mujoco` (a MuJoCo rigid body).
Chosen with `physics=`; everything else about the mission is shared.

**Archive, Go-Explore.** Go-Explore is an exploration method that keeps
an archive of states it has reached, repeatedly returns to a promising
one, and explores from there. TopoGym supports the "return" step
directly for grid envs: build with `teleport=True` and call
`env.reset(options={"teleport": cell})` to start at a cell reached in an
earlier episode. Only previously visited cells are allowed, so an
archive cannot teleport somewhere it has never been.

**Phase 1 / phase 2.** The two stages of Go-Explore. Phase 1 explores
with the archive and usually ends with trajectories that reach the
goal. Phase 2 robustifies: it trains a policy (here with the Backward
Algorithm, which starts near the end of a phase-1 trajectory and moves
the start back) so the goal is reached without the archive. Not to be
confused with mission *phases*, the scheduled geometry changes in
`IceDrift`.

**Frozen evaluation.** After a method's training budget is spent, the
learned policy runs fixed evaluation episodes in a fresh copy of the
same world, with learning off. An archive does not carry over, so
archive methods are scored on the training side instead (see
[BENCHMARKS.md](../BENCHMARKS.md)).
