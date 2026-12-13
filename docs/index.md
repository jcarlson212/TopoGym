---
hide:
  - navigation
---

# TopoGym

**Long-horizon exploration benchmarks where the structure of every world is known exactly.**

TopoGym is an open-source [Gymnasium](https://gymnasium.farama.org) library of
sparse-reward environments for reinforcement-learning research on exploration.
Every world's chambers, decoys, loops and glued edges are computed from its free
space with [GUDHI](https://gudhi.inria.fr/) and checked against what the
generator meant to build, so when an agent fails you know exactly what kind of
structure it failed to explore. Everything is deterministic given the seeds.

<div class="grid cards" markdown>

- **New here?** Read [Start here](start-here.md): install, run a gridworld and a
  mission, and read the certified topology in ten minutes.
- **Where things stand.** [Status & direction](status.md): what is stable, what
  is in preview, and where the project is heading.
- **Robotics background?** The [missions quickstart](missions/quickstart.md)
  drives physical bodies with lidar; the [glossary](glossary.md) translates
  the topology.
- **Contributing?** The [architecture map](architecture.md) and
  [adding an environment](contributing_environments.md).

</div>

```bash
pip install topogym
```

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


*2DContinuousMissions (preview): continuous 2D missions with physical bodies, rendered with Isaac Sim (RTX). See [`docs/missions/`](missions/README.md).*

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

## Where it is heading

The goal is an open-source library of **long-horizon manipulation and
locomotion tasks with complex bottleneck structures along the way**, with
topology measured as a first-class citizen, both to quantify how complex a
task's solution space is and to drive procedural generation. Today's gridworlds
and continuous 2D missions are the first step; the direction is still being
shaped. See [Status & direction](status.md#direction).

## Cite

```bibtex
@software{carlson2026topogym,
  author  = {Carlson, Jason and Riviere, Benjamin},
  title   = {TopoGym: Environments and Benchmarks for Topological
             Exploration in Reinforcement Learning},
  year    = {2026},
  url     = {https://github.com/jcarlson212/TopoGym}
}
```
