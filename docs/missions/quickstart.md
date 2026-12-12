# Missions quickstart

A hands-on tour of 2DContinuousMissions for people who know robots:
choose a world and a body, read lidar, drive a scripted controller,
check the certificate, use seeds, switch physics backends, and render.

Missions are a preview (see [status](../status.md)). For the full
roster of variants, bodies and certificates see [README.md](README.md);
for terms see the [glossary](../glossary.md).

Every block below runs as is with `pip install topogym`, except the
physics-backend block, which needs the `jax` and `mujoco` extras.

## 1. Pick a variant and a body

A **variant** is a map with a purpose (for example `LavaBraid3`, three
braided lava tubes). Each variant is certified for one or two
**bodies**, and every (variant, body) pair is its own id:
`TopoGym/Mission{Variant}-{body}-v0`.

```python
from topogym import missions

print(len(missions.env_ids()))                 # 70
for v in missions.mission("lava"):
    print(v.name, v.props, [b.name for b in v.bodies])

rover = missions.variant("LavaBraid3").bodies[0]
print(rover.name, rover.kind, rover.medium, rover.r, rover.speed)
print(missions.env_id("LavaBraid3", "rover"))  # TopoGym/MissionLavaBraid3-rover-v0
```

The missions are `orbital`, `lava`, `mine`, `underice`, `uav` and
`plant`. `props` names the structure a variant is built to have
(`loops`, `chamber`, `decoys`, `bottleneck`, `embodiment`, `levels`,
...). A body's `kind` decides its action space:

| kind | bodies | native action |
|---|---|---|
| `thrusters` | `rcs`, `tug`, `rov`, `quad`, `drone` | `(surge, sway, yaw)` |
| `wheels` | `rover`, `hopper`, `robot`, `truck`, `scout` | `(surge, yaw)` |
| `torpedo` | `auv` | `(surge, yaw)` |
| `fixedwing` | `fixedwing` | `(throttle, turn)` |

All native actions are `Box([-1, 1]^k)`; values outside are clipped.

## 2. Make the env and read lidar

```python
import gymnasium as gym
import topogym  # registers every TopoGym/* id

env = gym.make("TopoGym/MissionLavaBraid3-rover-v0")   # obs_mode="lidar", actions="native"
print(env.observation_space.shape)   # (69,): 64 ranges + (u, v, w) + level + tether slack
print(env.action_space)              # Box(-1.0, 1.0, (2,), float32): (surge, yaw) for wheels

obs, info = env.reset(seed=0)
ranges = obs[:64]                    # metres; ray 0 straight ahead, ray i at +i * 360/64 degrees
u, v, w, level, slack = obs[64:]     # body-frame velocity, level index, slack (-1: no tether)
print(f"0 deg {ranges[0]:.2f} m, +90 deg {ranges[16]:.2f} m, "
      f"180 deg {ranges[32]:.2f} m, -90 deg {ranges[48]:.2f} m")
print(info["position"], info["heading"], info["goals"])
```

Lidar ranges are measured to the edge of the body's *free space*, not
to the raw wall: the body radius is already accounted for, and hazards
and drop-offs read as obstacles. Rays beyond `lidar_range` (default
6 m) read as 6. The observation contains no pose; use
`obs_mode="vector"` for `(x, y, cos θ, sin θ, vx, vy, ω, level, slack)`.

Other options at `gym.make`:

| option | values |
|---|---|
| `obs_mode` | `"lidar"` (default), `"vector"`, `"rgb"` (64x64 top-down crop) |
| `actions` | `"native"` (default, `Box`), `"discrete"` (a fixed table of motor primitives) |
| `reward_mode` | `"sparse"` (default, +1 per goal), `"coverage"`, `"none"` |
| `physics` | `"ref"` (default), `"jax"`, `"mujoco"` |
| `n_rays`, `lidar_range` | lidar resolution and range (64, 6.0 m) |
| `max_steps` | horizon in decisions (2000 orbital, 1000 otherwise) |
| `render_mode` | `"rgb_array"` |
| `seed` | the world: `None`/`0` canonical, `>= 1` procedural |

One `step` is one decision: 0.1 s of physics with the action held.

## 3. Drive a scripted controller

A reactive wanderer: go forward, steer towards the more open side, and
back off when something is close ahead. Positive yaw turns the heading
towards ray +90°.

```python
import gymnasium as gym
import numpy as np
import topogym

env = gym.make("TopoGym/MissionLavaBraid3-rover-v0")
obs, info = env.reset(seed=0)

def wander(obs, n_rays=64):
    """Drive forward, steer towards the more open side, back off when blocked."""
    ranges = obs[:n_rays]
    ahead = ranges[np.r_[-4:5]].min()                    # the 9 rays around straight ahead
    plus = ranges[n_rays // 8 : 3 * n_rays // 8].mean()  # rays around +90 degrees
    minus = ranges[5 * n_rays // 8 : 7 * n_rays // 8].mean()
    turn = 1.0 if plus > minus else -1.0                 # positive yaw turns towards +90
    if ahead < 0.6:
        return np.array([-0.3, turn], np.float32)        # reverse while turning
    return np.array([1.0, 0.4 * turn], np.float32)

total = 0.0
for t in range(1000):
    obs, reward, terminated, truncated, info = env.step(wander(obs))
    total += reward
    if terminated or truncated:
        break

print(f"steps {info['steps']}  return {total}  goals {info['goals_found']}/{info['goals']}")
print(f"coverage {info['coverage']:.1%}  contact {info['contact']}  "
      f"hazard {info['hazard']}  backend {info['physics_backend']}")
```

Expect it to time out without finding the goal and with a few percent
coverage. That is the point of the benchmark: reward is sparse, and a
local reactive policy does not explore a braided tube network.

What `info` holds after every step:

| key | meaning |
|---|---|
| `position`, `heading` | pose (m, rad); privileged, not in the lidar observation |
| `level`, `phase` | current level (two-level variants) and geometry phase (`IceDrift`) |
| `steps` | decisions so far |
| `contact` | wall contacts in the last decision |
| `hazard` | the body entered a hazard (this ends the episode) |
| `goals_found`, `goals` | goals reached so far, of total |
| `coverage` | share of the certified reachable space visited (0.25 m cells) |
| `tether_slack`, `tether_taut` | tether state (`-1.0` and `False` without a tether) |
| `physics_backend` | which backend ran |

Episodes end (`terminated`) when every goal is found or a hazard is
entered, and truncate at `max_steps`.

## 4. Check the certificate

Each (world, body) pair has a certificate: `(goals reachable from the
start, goals, β1 of the reachable space, sealed pockets)`. It is the
answer key: what an ideal explorer with this body could reach.

```python
import gymnasium as gym
import topogym

env = gym.make("TopoGym/MissionLavaConstriction-rover-v0")
print(env.unwrapped.certificate())   # (0, 1, 0, 1): goal unreachable, one sealed pocket

env = gym.make("TopoGym/MissionLavaConstriction-hopper-v0")
print(env.unwrapped.certificate())   # (1, 1, 0, 0): the smaller hopper fits through
```

Use `env.unwrapped.certificate()`. `gym.make` returns a wrapped env,
and `env.certificate()` on the wrapper raises `AttributeError`.

Some ids certify the goal as unreachable for their body on purpose
(here, the rover is too wide for the constriction). An agent that
"fails" there is behaving correctly; report against the certificate.

## 5. Seeds: canonical and procedural worlds

The layout seed is passed to `gym.make`, not to `reset`:

- `seed=None` or `seed=0`: the variant's canonical world (the one in
  the docs).
- `seed=n` with an int `n >= 1`: a procedural instance (mirrored, its
  geometry moved, decoys and clutter redrawn) that is kept only if
  every body certifies as in the canonical world.
- Anything else (negative numbers, floats, bools) raises.

```python
import gymnasium as gym
import topogym

canon = gym.make("TopoGym/MissionLavaStubs4-rover-v0")             # seed None/0: canonical
world = gym.make("TopoGym/MissionLavaStubs4-rover-v0", seed=4000)  # a test-split world
print(canon.unwrapped.certificate(), world.unwrapped.certificate())  # same certificate

# env.reset(seed=...) only seeds the episode's RNG; it never changes the world.
obs_a, info_a = world.reset(seed=0)
obs_b, info_b = world.reset(seed=123)
print(info_a["position"] == info_b["position"])   # True: same world, same start

for bad in (-1, 2.0):
    try:
        gym.make("TopoGym/MissionLavaStubs4-rover-v0", seed=bad)
    except (TypeError, ValueError) as e:
        print(type(e).__name__, e)
```

Published seeds load instantly from `topogym/missions/seeds.json`. Any
other seed is searched and certified when the env is built, which takes
a few seconds.

The splits use disjoint seed bands (tune 1000+, train 2000+, val 3000+,
test 4000+). Each CSV row has the id, variant, mission, body, seed and
that seed's certificate. Run this from the repository root:

```python
import csv
import gymnasium as gym
import topogym

with open("docs/missions/splits/test.csv") as f:
    rows = [r for r in csv.DictReader(f) if r["body"] == "rover"]

row = rows[0]
env = gym.make(row["env_id"], seed=int(row["seed"]))
cert = env.unwrapped.certificate()
assert cert == tuple(int(row[k]) for k in ("goals_reached", "goals", "beta1", "sealed_pockets"))
print(row["env_id"], row["seed"], cert)
```

Filter on `mission` or `body` for held-out-mission or held-out-body
evaluations.

## 6. Switch physics backends

The backend only moves the body against the walls; levels, tether,
currents, rewards and observations are shared. `ref` is the default
and the benchmark of record.

```bash
pip install "topogym[jax]"       # physics="jax"
pip install "topogym[mujoco]"    # physics="mujoco"
```

```python
import gymnasium as gym
import numpy as np
import topogym

actions = [np.array([1.0, 0.2], np.float32)] * 50
for physics in ("ref", "jax", "mujoco"):     # jax and mujoco need their extras
    env = gym.make("TopoGym/MissionLavaBraid3-rover-v0", obs_mode="vector", physics=physics)
    obs, info = env.reset(seed=0)
    for a in actions:
        obs, reward, terminated, truncated, info = env.step(a)
    print(physics, info["physics_backend"], np.round(obs[:2], 3))
```

`ref` and `jax` agree to rounding here. `mujoco` agrees in free motion
and diverges after contact, because MuJoCo resolves contacts with its
own solver. No backend lets a body through a gap its certificate
closes. `jax` also offers `env.unwrapped.sim.batch_step(states,
actions, wall)` for stepping many bodies at once. Without the extra,
`physics="jax"` raises an `ImportError` that names the install command.

## 7. Render

```python
import gymnasium as gym
import topogym

env = gym.make("TopoGym/MissionCatwalkRing2-drone-v0", render_mode="rgb_array")
obs, info = env.reset(seed=0)
for _ in range(20):
    obs, *_ = env.step(env.action_space.sample())
frame = env.render()
print(frame.shape, frame.dtype)      # (360, 560, 3) uint8: the whole 14 x 9 m map at 40 px/m

env = gym.make("TopoGym/MissionCatwalkRing2-drone-v0", obs_mode="rgb", actions="discrete")
obs, info = env.reset(seed=0)
print(obs.shape, env.action_space)   # (64, 64, 3) Discrete(7): a crop centred on the body
```

`render()` draws the full map top-down in numpy: walls, hazards, goals
(green, paler once found), the body and its heading, its trail, and
the tether. The Isaac Sim images in the README are pre-rendered
showcase media; the envs do not produce them.

## Where next

- [README.md](README.md): mechanics (levels, tether, currents, phases),
  the body table and every certificate.
- [Architecture](../architecture.md#the-missions-stack-module-by-module):
  how a mission is built, certified and baked.
- [Status](../status.md): what is frozen and what is still open.
