"""2DContinuousMissions: continuous 2D analogues of real exploration missions.

Six missions (orbital operations, lava tubes, a subterranean mine,
under-ice ocean, UAV search and rescue, industrial inspection), each with
six variants built to exhibit the topological properties that matter to
that mission: chambers, decoys, nesting, bottlenecks, loops, a glued
(cylinder) world, levels, tethers, currents and topology that changes on
a schedule. Every variant is certified per body, so the same map can have
different reachable topology for a small craft and a large one.

This package is in development: the geometry, bodies and certificates
are here; environments and ids are not registered yet.

- :mod:`~topogym.missions.variants`: the 36 variants as data.
- :mod:`~topogym.missions.bodies`: the embodiments and their declared
  parameters.
- :mod:`~topogym.missions.certify`: per-body certificates, the
  independent cross-check, the margin rule, and the turning-radius,
  phase, tether and directed-cost checks.
- :mod:`~topogym.missions.grid`: exact clearance and labelling in numpy.
"""

from topogym.missions.variants import MISSIONS, PROPS, Variant, all_variants, mission, variant

__all__ = ["MISSIONS", "PROPS", "Variant", "all_variants", "mission", "variant"]
