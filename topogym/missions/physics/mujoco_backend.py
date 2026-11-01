"""``mujoco``: the body as a MuJoCo rigid body against heightfield walls.

The walls of every (phase, level) layer become one MuJoCo heightfield,
built from the layer's baked signed clearance ``wall``: the elevation
``clip(Z0 - SLOPE * (wall - SKIN), 0, 2 * Z0)`` crosses the body's centre
height ``Z0`` nearly vertically on the contour ``wall = SKIN``, so a
sphere of radius ``r`` touches it just before ``ref``'s contact would
(``wall = r``); the skin absorbs the soft contact's give. Only the
active layer's heightfield collides. The body is a sphere on planar
joints (x, y slides and a yaw hinge), with no gravity.

Each frame, the body's velocity comes from the same equations as ``ref``
(thrust, drag relative to the medium, no wheel slip, torpedo sway, the
fixed-wing's airspeed band); MuJoCo then integrates it and resolves the
contacts with its own soft-contact solver. Map edges are handled as in
``ref``. :meth:`MujocoBackend.contact` (the shared layer's push-out after
a tether pull or a phase change) is ``ref``'s geometric projection, as
is the push-out of a body that starts embedded in a wall.

The contact model differs from ``ref``'s, so trajectories diverge after
the first contact. ``ref``'s no-room rule is kept: a frame that would
end at clearance ``<= r`` leaves the body where it was, stopped, so no
backend passes a gap its certificate closes. The conformance tests hold
the two to the same free-space motion and the same certified space.
Benchmark numbers use ``ref``.

Install with ``pip install "topogym[mujoco]"`` (a small wheel; the model
is generated, there are no asset files).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from topogym.missions.physics import ref as R

#: Body centre height and heightfield ramp steepness (elevation per metre of clearance).
Z0, SLOPE = 1.0, 40.0
#: The heightfield's wall stands this far (m) outside ``ref``'s, so the few mm a soft
#: contact gives never bring the body to clearance r (where ``ref`` has no room).
SKIN = 0.01
#: MuJoCo steps per ``ref`` frame, and the contact's time constant (s).
INNER, SOLREF = 4, 0.01
#: Cells of padding round the raster (wrapped columns on a glued map).
PAD = 20
GEOM_FRICTION = R.FRICTION


class MujocoBackend:
    """Same interface as :class:`~topogym.missions.physics.ref.RefBackend`,
    plus :meth:`bind`, which the env calls with its baked layers."""

    name = "mujoco"

    def __init__(self, body, w, h, wrap):
        self.body = body
        self.w, self.h, self.wrap = float(w), float(h), bool(wrap)
        self._ref = R.RefBackend(body, w, h, wrap)
        b = body
        self.k = 0.0 if b.medium == "vacuum" else b.accel / b.speed
        self.kw = b.yaw_accel / b.yaw_rate
        self.model = self.data = None
        self._geoms = {}
        self._active = None

    def reset_state(self, x, y, th):
        return self._ref.reset_state(x, y, th)

    # -- the model -------------------------------------------------------------------

    def bind(self, baked, walls):
        """Build the model from ``walls``: ``{(phase, level): Grid}``, each the
        :class:`~topogym.missions.physics.ref.Grid` of a baked layer's ``wall``."""
        res = 1.0 / next(iter(walls.values())).inv
        fields, keys = [], list(walls)
        for key in keys:
            fields.append(self._elevation(np.asarray(walls[key].rows), res, baked.border))
        nrow, ncol = fields[0].shape
        rx, ry = 0.5 * res * (ncol - 1), 0.5 * res * (nrow - 1)
        cx = -PAD * res + 0.5 * res + rx
        cy = -PAD * res + 0.5 * res + ry
        assets = "\n".join(
            f'<hfield name="h{i}" nrow="{nrow}" ncol="{ncol}" size="{rx} {ry} {2 * Z0} 0.1"/>'
            for i in range(len(keys)))
        geoms = "\n".join(
            f'<geom name="g{i}" type="hfield" hfield="h{i}" pos="{cx} {cy} 0" '
            f'contype="1" conaffinity="1" friction="{GEOM_FRICTION} 0 0"/>'
            for i in range(len(keys)))
        xml = f"""<mujoco>
  <option timestep="{R.DT / INNER}" gravity="0 0 0" integrator="implicitfast">
    <flag filterparent="disable"/>
  </option>
  <default><geom solref="{SOLREF} 1"/></default>
  <asset>{assets}</asset>
  <worldbody>
    {geoms}
    <body name="agent" pos="0 0 {Z0}">
      <joint name="x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="y" type="slide" axis="0 1 0" damping="0"/>
      <joint name="th" type="hinge" axis="0 0 1" damping="0"/>
      <geom name="body" type="sphere" size="{self.body.r}" mass="1"
            contype="1" conaffinity="1" friction="{GEOM_FRICTION} 0 0"/>
    </body>
  </worldbody>
</mujoco>"""
        self.model = mujoco.MjModel.from_xml_string(xml)
        for i, f in enumerate(fields):
            adr = self.model.hfield_adr[i]
            self.model.hfield_data[adr:adr + f.size] = f.ravel() / (2 * Z0)
        self.data = mujoco.MjData(self.model)
        self._hgeom = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"g{i}")
                       for i in range(len(keys))]
        self._geoms = {id(walls[k]): self._hgeom[i] for i, k in enumerate(keys)}
        # compiled collidable (MuJoCo caches a per-body union of the flags), then all
        # switched off; step() switches on the active layer's heightfield
        for g in self._hgeom:
            self.model.geom_contype[g] = self.model.geom_conaffinity[g] = 0
        self._active = None

    def _elevation(self, wall, res, border):
        """Heightfield elevations (m) for one layer, padded round the raster;
        row 0 is the lowest y, as MuJoCo expects."""
        out = -(np.arange(PAD)[::-1] + 0.5) * res     # signed distance past a bordered edge
        if self.wrap:
            a = np.pad(wall, ((0, 0), (PAD, PAD)), mode="wrap")
        else:
            a = np.pad(wall, ((0, 0), (PAD, PAD)), mode="edge")
            if border:
                a[:, :PAD], a[:, -PAD:] = out, out[::-1]
        a = np.pad(a, ((PAD, PAD), (0, 0)), mode="edge")
        if border:
            a[:PAD], a[-PAD:] = out[:, None], out[::-1, None]
        return np.clip(Z0 - SLOPE * (a - SKIN), 0.0, 2 * Z0)

    def _activate(self, wall):
        g = self._geoms[id(wall)]
        if g != self._active:
            for h in self._hgeom:
                self.model.geom_contype[h] = self.model.geom_conaffinity[h] = int(h == g)
            self._active = g

    # -- stepping --------------------------------------------------------------------

    def _velocity(self, th, vx, vy, w, va, a0, a1, a2, fx, fy):
        """``ref``'s velocity update for one frame; returns the new
        ``(th, vx, vy, w, va)`` (th is where MuJoCo's hinge will land)."""
        b = self.body
        DT = R.DT
        if b.kind == "fixedwing":
            target = b.min_speed + 0.5 * (a0 + 1.0) * (b.speed - b.min_speed)
            dv, lim = target - va, b.accel * DT
            va += lim if dv > lim else (-lim if dv < -lim else dv)
            w = a1 * va / b.turn_radius
            th = R.wrap_angle(th + DT * w)
            s, c = R.sincos(th)
            return th, va * c + fx, va * s + fy, w, va
        if b.kind == "thrusters":
            au, av, ay_ = b.accel * a0, b.accel * a1, a2
        else:
            au, av, ay_ = b.accel * a0, 0.0, a1
        w = (w + DT * b.yaw_accel * ay_) / (1.0 + DT * self.kw)
        th = R.wrap_angle(th + DT * w)
        s, c = R.sincos(th)
        ru = c * (vx - fx) + s * (vy - fy)
        rv = -s * (vx - fx) + c * (vy - fy)
        if b.medium == "vacuum":
            ru, rv = ru + DT * au, rv + DT * av
            n = math.sqrt(ru * ru + rv * rv)
            if n > b.speed:
                ru, rv = ru * (b.speed / n), rv * (b.speed / n)
        else:
            ru = (ru + DT * au) / (1.0 + DT * self.k)
            if b.kind == "wheels":
                rv = 0.0
            elif b.kind == "torpedo":
                rv = rv / (1.0 + DT * self.k * R.SWAY_DRAG)
            else:
                rv = (rv + DT * av) / (1.0 + DT * self.k)
        return th, c * ru - s * rv + fx, s * ru + c * rv + fy, w, va

    def step(self, st, act, wall, flow=None):
        if self.model is None:
            raise RuntimeError("MujocoBackend.bind() must be called before step()")
        self._activate(wall)
        b, m, d = self.body, self.model, self.data
        x, y, th, vx, vy, w, va = st
        a0 = act[0]
        a1 = act[1] if len(act) > 1 else 0.0
        a2 = act[2] if len(act) > 2 else 0.0
        d.qpos[:] = (x, y, th)
        d.qvel[:] = (vx, vy, w)
        contacts = 0
        for _ in range(R.SUBSTEPS):
            fx = fy = 0.0
            if flow is not None and b.kind != "wheels":
                fx, fy = flow[0].sample(x, y), flow[1].sample(x, y)
            if wall.sample(x, y) <= b.r:     # embedded (a start inside a wall): ref's push-out
                x, y, vx, vy, _ = self._ref.contact(x, y, float(d.qvel[0]), float(d.qvel[1]),
                                                    wall)
                d.qpos[0], d.qpos[1], d.qvel[0], d.qvel[1] = x, y, vx, vy
            px_, py_ = x, y
            th1, vx, vy, w, va = self._velocity(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2], va,
                                                a0, a1, a2, fx, fy)
            d.qvel[:] = (vx, vy, w)
            hit = 0
            for _ in range(INNER):
                mujoco.mj_step(m, d)
                hit |= d.ncon > 0
            x, y = float(d.qpos[0]), float(d.qpos[1])
            vx, vy = float(d.qvel[0]), float(d.qvel[1])
            if self.wrap:
                x -= self.w * math.floor(x / self.w)
            elif x < 0.0 or x > self.w:
                x, vx = (0.0 if x < 0.0 else self.w), 0.0
            if y < 0.0 or y > self.h:
                y, vy = (0.0 if y < 0.0 else self.h), 0.0
            if wall.sample(x, y) <= b.r:     # no room (as in ref): stay put
                x, y, vx, vy, hit = px_, py_, 0.0, 0.0, 1
            d.qpos[:] = (x, y, th1)     # yaw is ours: contact friction must not spin it
            d.qvel[:] = (vx, vy, w)
            contacts += hit
        return [x, y, th1, vx, vy, w, va], contacts

    def contact(self, x, y, vx, vy, wall):
        return self._ref.contact(x, y, vx, vy, wall)
