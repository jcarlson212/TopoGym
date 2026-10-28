"""Bodies: the embodiments a mission variant is certified for.

The certificate is per body, so a body's parameters are part of the
spec: once an id ships they are frozen like the geometry.

- ``r``: footprint radius (m). Free space for the body is clearance > r.
- ``speed``: still-water or air speed (m/s), used by the directed-cost
  statistic under currents and wind.
- ``turn_radius``: minimum turning radius (m) for curvature-limited
  bodies; certified in (x, y, theta) as well as by footprint.
- ``levels``: False for a body that ignores levels (a drone flies over
  a lower catwalk level instead of taking the stairs).
- ``footprint``: optional override ``(d, px, py) -> d`` of the world's
  signed distance for this body (a scout confined to catwalks, a hopper
  that clears crater rims).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable


@dataclass(frozen=True)
class Body:
    name: str
    r: float
    speed: float | None = None
    turn_radius: float | None = None
    levels: bool = True
    footprint: Callable | None = None

    def scaled(self, s: float) -> Body:
        """The same body with radius ``r * s`` (the margin rule's probe)."""
        return replace(self, r=self.r * s)


# Declared parameters. Speeds are set where a mission has a flow field;
# the physics milestone declares the rest (mass, acceleration, drag).
RCS = Body("rcs", 0.22)
TUG = Body("tug", 0.4)
ROVER = Body("rover", 0.32)
HOPPER = Body("hopper", 0.2)
ROBOT = Body("robot", 0.25)
TRUCK = Body("truck", 0.55)
AUV = Body("auv", 0.3, speed=1.5)
ROV = Body("rov", 0.22, speed=1.0)
QUAD = Body("quad", 0.18, speed=3.0)
FIXEDWING = Body("fixedwing", 0.45, speed=4.0, turn_radius=1.6)
SCOUT = Body("scout", 0.25)
DRONE = Body("drone", 0.2, levels=False)
