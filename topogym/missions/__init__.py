"""2DContinuousMissions: continuous 2D analogues of real exploration missions.

Six missions (orbital operations, lava tubes, a subterranean mine,
under-ice ocean, UAV search and rescue, industrial inspection), each with
six variants built to exhibit the topological properties that matter to
that mission: chambers, decoys, nesting, bottlenecks, loops, a glued
(cylinder) world, levels, tethers, currents and topology that changes on
a schedule. Every variant is certified per body, so the same map can have
different reachable topology for a small craft and a large one.

Every (variant, body) pair is a gymnasium id::

    import gymnasium as gym
    import topogym

    env = gym.make("TopoGym/MissionOrbitDock-rcs-v0", obs_mode="lidar")

Preview: the ids, observations, ``ref`` dynamics and canonical worlds
are frozen (see ``tests/missions/golden.json``). ``gym.make(id, seed=n)``
with ``n >= 1`` builds a certified procedural world; the published seed
table and splits are ``topogym/missions/seeds.json`` and
``docs/missions/splits/``. Baselines are not published yet.

- :mod:`~topogym.missions.env`: :class:`MissionEnv`, the gymnasium env.
- :mod:`~topogym.missions.variants`: the 36 variants as data.
- :mod:`~topogym.missions.bodies`: the embodiments and their declared
  parameters.
- :mod:`~topogym.missions.certify`: per-body certificates, the
  independent cross-check, the margin rule, and the turning-radius,
  phase, tether and directed-cost checks.
- :mod:`~topogym.missions.physics`: the physics backends (``ref``, the
  benchmark of record).
- :mod:`~topogym.missions.grid`: exact clearance and labelling in numpy.
"""

from topogym.missions.variants import MISSIONS, PROPS, Variant, all_variants, mission, variant


def __getattr__(name):
    if name == "MissionEnv":   # lazy, so `import topogym` stays cheap
        from topogym.missions.env import MissionEnv

        return MissionEnv
    raise AttributeError(name)


ENTRY_POINT = "topogym.missions.env:MissionEnv"


def env_id(variant_name: str, body: str) -> str:
    """The gymnasium id of one (variant, body) pair."""
    return f"TopoGym/Mission{variant_name}-{body}-v0"


def env_ids() -> list:
    """Every mission id, in variant order."""
    return [env_id(v.name, b.name) for v in all_variants() for b in v.bodies]


def register_all() -> None:
    """Register every (variant, body) pair (idempotent)."""
    import gymnasium as gym
    from gymnasium.envs.registration import register

    for v in all_variants():
        for b in v.bodies:
            i = env_id(v.name, b.name)
            if i not in gym.registry:
                register(id=i, entry_point=ENTRY_POINT,
                         kwargs={"variant": v.name, "body": b.name})


__all__ = ["MISSIONS", "PROPS", "MissionEnv", "Variant", "all_variants", "env_id", "env_ids",
           "mission", "register_all", "variant"]
