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
BACKENDS = {"ref": None}


def backend(name: str):
    """The backend class called ``name``; a missing extra names its install."""
    if name not in BACKENDS:
        raise ValueError(f"unknown physics backend {name!r}; expected one of {sorted(BACKENDS)}")
    if name == "ref":
        return RefBackend
    raise ImportError(f'physics={name!r} needs pip install "topogym[{BACKENDS[name]}]"')
