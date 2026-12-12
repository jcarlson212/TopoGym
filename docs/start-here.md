# Start here

TopoGym is a [Gymnasium](https://gymnasium.farama.org) library of
sparse-reward environments for research on exploration. Each world has a
known shape: how many rooms it has, how many dead-end look-alikes, how
many loops, and whether its edges are glued together. That shape is
computed exactly from the world's free space (with the
[GUDHI](https://gudhi.inria.fr/) library) and checked against what the
generator meant to build before the world is handed out. So when an
agent fails to find the goal, you know exactly what kind of structure
it failed to explore. Everything is deterministic given the seeds.

There are two kinds of environment:

- **Gridworlds** (GridWorld2D, Texture and Top slices): discrete cells,
  three actions, the published benchmark **TopoGym-v1**.
- **2DContinuousMissions** (preview): continuous 2D worlds modeled on
  real missions (orbital, lava tubes, mines, under ice, UAV, plant
  inspection), driven by physical bodies (thrusters, wheels, a torpedo
  AUV, a fixed-wing) with lidar and `Box` actions.

**Where it may be heading.** The direction is still evolving and
undecided; none of this is shipped or committed. The working idea is an
open-source library of long-horizon manipulation and locomotion tasks
with complex bottleneck structures along the way, with topology
measured as a first-class citizen for both complexity and procedural
content generation. Ideas under exploration include goal-conditioned
RL, a vectorized 2D/3D suite, 3D inspection, kitchen-style
manipulation, space settings and standardized baselines. See
[Status: Direction](status.md#direction).

## Who this is for

- **Robotics people** who want structured exploration problems with
  physical bodies, lidar and a ground-truth map of what is reachable.
- **RL researchers** who want a benchmark where exploration difficulty
  is controlled and measured rather than guessed.
- **Contributors** who want to add environments, bodies, mechanics or
  baselines.

You do not need to know algebraic topology to use it. The
[glossary](glossary.md) explains every term in plain words.

## The 10-minute path

### 1. Install

```bash
pip install topogym                 # core: gymnasium, numpy, gudhi
```

Python 3.10 or later. For development from a clone:

```bash
git clone https://github.com/jcarlson212/TopoGym.git
cd TopoGym
make setup      # set up the development environment
make test       # the full test suite
```

### 2. Run one gridworld

```python
import gymnasium as gym
import topogym  # registers the TopoGym/* ids

env = gym.make("TopoGym/Decoys4-50-v0", seed=3)   # seed picks the world (layout)
obs, info = env.reset(seed=0)                     # reset seed drives episode randomness only
print(obs.shape, env.action_space)                # (7, 7) Discrete(3): turn left, turn right, forward

for _ in range(500):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        break
print(info["steps"], info["coverage"], info["goal_reached"])
```

The observation is a 7x7 egocentric patch of cell codes, with walls
blocking the view. Reward is +1 for reaching the goal and 0 otherwise;
random actions almost never get it. The episode truncates at a fixed
horizon (180 steps here).

### 3. Run one mission

```python
import gymnasium as gym
import topogym

env = gym.make("TopoGym/MissionOrbitDock-rcs-v0")      # lidar observations, Box actions
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(obs.shape, env.action_space, info["goals_found"], info["physics_backend"])
```

`obs` is 64 lidar ranges plus body-frame velocity, level and tether
slack (69 numbers). The `rcs` body is a thruster craft, so the action is
`(surge, sway, yaw)` in `[-1, 1]`. The
[missions quickstart](missions/quickstart.md) walks through a full
scripted controller.

### 4. Look at the certified topology

```python
import gymnasium as gym
import topogym

env = gym.make("TopoGym/Decoys4-50-v0", seed=3)
obs, info = env.reset(seed=0)
topo = info["topology"]
print(topo["betti_z2"])          # [1, 4, 0]: one connected piece, four loops (the decoys)
print(topo["betti_z2_sealed"])   # [2, 5, 0]: the same world with the door counted as wall
print(topo["orientable"], topo["euler_characteristic"])   # True -3

klein = gym.make("TopoGym/TopKlein-50-v0")
_, info = klein.reset(seed=0)
print(info["topology"]["base"]["name"], info["topology"]["orientable"], info["topology"]["h1_torsion"])

mission = gym.make("TopoGym/MissionOrbitDock-rcs-v0")
print(mission.unwrapped.certificate())   # (1, 1, 2, 0): goals reached, goals, beta1, sealed pockets
```

Grid worlds report their topology in `info["topology"]` at reset (also
`env.unwrapped.topology`). Missions report a per-body certificate from
`env.unwrapped.certificate()`. Note the `.unwrapped`: `gym.make` wraps
the env, and Gymnasium wrappers do not forward custom methods.

## Where to go next

### Robotics: I want the missions

1. [Missions quickstart](missions/quickstart.md): bodies, lidar, a
   scripted controller, seeds, physics backends, rendering.
2. [docs/missions/README.md](missions/README.md): every variant, body,
   mechanic and certificate.
3. [Glossary](glossary.md): body, lidar, sealed pocket, physics backend.
4. [Status](status.md): what is frozen and what is still preview
   (mission baselines are not published yet).

### RL research: I want the benchmark

1. [README.md](../README.md): the environment table, actions,
   observation modes, archive (teleport) resets.
2. [BENCHMARKS.md](../BENCHMARKS.md): the protocol and the published
   results.
3. [docs/environments/README.md](environments/README.md): one page per
   family.
4. [docs/reference.md](reference.md): the generator, certified
   metadata, `VisitedComplex`, baselines.
5. [docs/canonical.md](canonical.md): image, instruction and word-action
   observations for vision-language agents.
6. [COMPATIBILITY.md](../COMPATIBILITY.md): what will never change under
   your published numbers.

### Contributing: I want to add an environment

1. [Architecture](architecture.md): a map of the package and where to
   change things.
2. [docs/contributing_environments.md](contributing_environments.md):
   add a gridworld environment, usually without code.
3. [CONTRIBUTING.md](../CONTRIBUTING.md): dev setup, commit gates,
   PR workflow.
4. [COMPATIBILITY.md](../COMPATIBILITY.md): read this before changing
   any existing env's behavior.

Other useful commands once you have a clone:

```bash
topogym-play TopoGym/SpaceWarp-v0            # play a grid env with the keyboard ([play] extra)
topogym-browse --all --split test -n 4       # look at benchmark worlds
```
