"""Physics backends for the continuous missions.

Backends integrate one body against the world; everything else (levels,
portals, phases, hazards, the tether, flow fields, rewards and
observations) lives in the shared env layer, so every backend sees the
same mission. ``ref`` is the benchmark of record and the only backend
with bitwise golden fixtures; the others are optional extras, checked
against ``ref`` by conformance tests, and are never imported until
asked for.
"""

from __future__ import annotations

from topogym.missions.physics.ref import RefBackend

#: backend name -> the extra that installs it (None: always available).
BACKENDS = {"ref": None, "jax": "jax", "mujoco": "mujoco"}


def backend(name: str):
    """The backend class called ``name``; a missing extra names its install."""
    if name not in BACKENDS:
        raise ValueError(f"unknown physics backend {name!r}; expected one of {sorted(BACKENDS)}")
    if name == "ref":
        return RefBackend
    try:
        if name == "jax":
            from topogym.missions.physics.jax_backend import JaxBackend as cls
        else:
            from topogym.missions.physics.mujoco_backend import MujocoBackend as cls
    except ImportError as e:
        raise ImportError(f'physics={name!r} needs pip install "topogym[{BACKENDS[name]}]"') from e
    return cls
