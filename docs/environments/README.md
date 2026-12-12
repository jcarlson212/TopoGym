# Environments

One page per family; ids are stable across releases.

- [Dilution](Dilution.md) — One chamber in an otherwise open world; difficulty scales purely with world size.
- [Chambers2](Chambers2.md) — Two chambers with fixed geometry; the world-scaling family (50 through 400).
- [ChamberCount](ChamberCount.md) — k separated chambers at fixed world size; the count axis of the discrimination regime.
- [EnlargedChamberCount](EnlargedChamberCount.md) — ChamberCount with the separation guaranteed: every pair of doors is more than an episode apart, so entering j chambers takes at least j chained episodes; the world grows with k to keep that guarantee.
- [OpenFieldChamberCount](OpenFieldChamberCount.md) — EnlargedChamberCount with the wall out of reach: the chambers ride a ring around the start, with open floor between it and the boundary, so following the wall cannot link them.
- [Decoys](Decoys.md) — One true chamber among k sealed decoys — structures that look identical from outside and enclose nothing.
- [Shape](Shape.md) — Area-matched chamber shapes (square, circle, triangle, star): shape is never confounded with size.
- [Nested](Nested.md) — Concentric shells around an innermost chamber, one door each on offset sides: entry forces traversing them in order.
- [GiveUp](GiveUp.md) — The chamber's door hides behind a dead-end corridor of the given length; longer corridors punish giving up early.
- [Bottleneck](Bottleneck.md) — A tree of rooms joined by width-1 corridors: zero homology signal, pure bottleneck difficulty.
- [Maze](Maze.md) — A seeded perfect maze (simply connected); the braid knob opens loops, each adding one H1 class.
- [EpicChase](EpicChase.md) — Chambers spaced a full episode apart along one long spiral corridor: no single episode can reach the goal, so progress requires resuming where the last one stopped.
- [EnlargedChamberCountDoors](EnlargedChamberCountDoors.md) — EnlargedChamberCount with the door slot switched on: the same world cell for cell, differing only in whether 'this is a door' is observable.
- [OpenFieldChamberCountDoors](OpenFieldChamberCountDoors.md) — OpenFieldChamberCount with the door slot switched on: the same world cell for cell, differing only in whether 'this is a door' is observable.
- [EpicChaseDoors](EpicChaseDoors.md) — EpicChase with the door slot switched on: the same world cell for cell, differing only in whether 'this is a door' is observable.
- [TopPlane](TopPlane.md) — The canonical corner-chamber layout on the walled plane — the control for the Top slice.
- [TopCylinder](TopCylinder.md) — Corner chambers on a cylinder: one wrapping axis.
- [TopMobius](TopMobius.md) — Corner chambers on a Möbius band: crossing the seam mirrors orientation.
- [TopTorus](TopTorus.md) — Corner chambers on a torus: all four corners are one point of the quotient.
- [TopKlein](TopKlein.md) — Corner chambers on a Klein bottle: one wrap, one flip; H1 carries torsion over Z.
- [TopRP2](TopRP2.md) — Corner chambers on the real projective plane: both identifications flipped.
- [IceShip](IceShip.md) — Arctic sailing: coastal land, berg decoys, and the treasure cavity behind a guaranteed narrow channel; hitting ice ends the episode.
- [Ladders](Ladders.md) — Platforms joined by ladders (vertical) and bridges (horizontal); the gem sits on the top platform.
- [BankRobber](BankRobber.md) — Nested rooms with the money in the center; door and hallway textures advertise the structure.
- [DontFall](DontFall.md) — A fatal central drop ringed by huts, one holding the ruby; the most novel direction is the drop.
- [SpaceWarp](SpaceWarp.md) — Four chambers and wormholes; the treasure chamber has no door and is enterable only through a wormhole inside another chamber.
- [ClownChase](ClownChase.md) — A troupe of clowns (default two, n_clowns configurable) wanders the carnival tents paying a depleting trickle of reward for approach; the treasure chamber is on the opposite side.
- [SearchRescue](SearchRescue.md) — A person trapped in the one intact chamber of a collapsed concrete structure: 160 rubble blocks form a dense maze of small transient holes; the chamber is the only large persistent one; explosive barrels punish careless routes.
- [EnvironmentalIceShip](EnvironmentalIceShip.md) — IceShip with seasons: winters grow the floating bergs (their fringe freezes in waves), summers shrink them; three cavities (one treasure) and sealed water pockets structure the landmass.
