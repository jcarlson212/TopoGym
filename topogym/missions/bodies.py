"""Bodies: the embodiments a mission variant is certified for.

The certificate is per body, so a body's parameters are part of the
spec: once an id ships they are frozen like the geometry.

Geometry:

- ``r``: footprint radius (m). Free space for the body is clearance > r.
- ``levels``: False for a body that ignores levels (a drone flies over
  a lower catwalk level instead of taking the stairs).
- ``footprint``: optional override ``(d, px, py) -> d`` of the world's
  signed distance for this body (a scout confined to catwalks, a hopper
  that clears crater rims).

Dynamics (see ``topogym.missions.physics``):

- ``kind``: the actuation model.

  - ``"thrusters"``: holonomic; surge, sway and yaw commands.
  - ``"torpedo"``: surge and yaw only; drifts sideways with the flow.
  - ``"wheels"``: surge and yaw; the wheels grip, so there is no
    sideways slip and flow does not act.
  - ``"fixedwing"``: airspeed held in ``[min_speed, speed]``, yaw rate
    at most airspeed / ``turn_radius``, carried by the wind.
- ``medium``: ``"vacuum"`` (no drag; ``speed`` is a hard cap, the
  craft's safety governor), ``"ground"``, ``"water"`` or ``"air"``
  (linear drag relative to the medium, so full thrust settles at
  ``speed`` in still water or air, and a free body drifts with the
  current or wind).
- ``speed``: top speed (m/s), still water or air for flow missions.
- ``accel``: peak acceleration (m/s^2).
- ``yaw_rate``: peak yaw rate (rad/s); ``yaw_accel`` is reached in a
  time ``yaw_rate / yaw_accel``.
- ``turn_radius``: minimum turning radius (m) for curvature-limited
  bodies; certified in (x, y, theta) as well as by footprint.
- ``min_speed``: the stall speed of a fixed-wing (m/s).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

KINDS = ("thrusters", "torpedo", "wheels", "fixedwing")
MEDIA = ("vacuum", "ground", "water", "air")


@dataclass(frozen=True)
class Body:
    name: str
    r: float
    speed: float | None = None
    turn_radius: float | None = None
    levels: bool = True
    footprint: Callable | None = None
    kind: str = "wheels"
    medium: str = "ground"
    accel: float = 1.0
    yaw_rate: float = 1.5
    yaw_accel: float = 6.0
    min_speed: float = 0.0

    def scaled(self, s: float) -> Body:
        """The same body with radius ``r * s`` (the margin rule's probe)."""
        return replace(self, r=self.r * s)


# Declared parameters. Speeds and accelerations are at the scale of the
# 14 x 9 m maps: small craft, crawlers and drones, not full-size vehicles.
RCS = Body("rcs", 0.22, speed=0.5, kind="thrusters", medium="vacuum", accel=0.25,
           yaw_rate=1.0, yaw_accel=2.0)
TUG = Body("tug", 0.4, speed=0.4, kind="thrusters", medium="vacuum", accel=0.15,
           yaw_rate=0.6, yaw_accel=1.0)
ROVER = Body("rover", 0.32, speed=0.8, accel=1.0, yaw_rate=1.5)
HOPPER = Body("hopper", 0.2, speed=0.8, accel=1.2, yaw_rate=2.0)
ROBOT = Body("robot", 0.25, speed=1.0, accel=1.5, yaw_rate=2.0)
TRUCK = Body("truck", 0.55, speed=0.8, accel=0.6, yaw_rate=0.8, yaw_accel=2.0)  # skid-steer
AUV = Body("auv", 0.3, speed=1.5, kind="torpedo", medium="water", accel=0.8,
           yaw_rate=1.0, yaw_accel=3.0)
ROV = Body("rov", 0.22, speed=1.0, kind="thrusters", medium="water", accel=0.8,
           yaw_rate=1.2, yaw_accel=4.0)
QUAD = Body("quad", 0.18, speed=3.0, kind="thrusters", medium="air", accel=4.0,
            yaw_rate=3.0, yaw_accel=12.0)
FIXEDWING = Body("fixedwing", 0.45, speed=4.0, turn_radius=1.6, kind="fixedwing",
                 medium="air", accel=2.0, yaw_rate=2.5, min_speed=2.5)
SCOUT = Body("scout", 0.25, speed=1.0, accel=1.5, yaw_rate=2.0)
DRONE = Body("drone", 0.2, speed=2.0, levels=False, kind="thrusters", medium="air",
             accel=3.0, yaw_rate=3.0, yaw_accel=12.0)
