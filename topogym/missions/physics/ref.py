"""``ref``: the reference physics backend, and the benchmark of record.

Plain Python floats, so every operation is one IEEE double add,
multiply, divide or square root, which every platform rounds the same
way. The only transcendental functions are :func:`sincos`, a fixed
polynomial built from those operations (platform libm ``sin``/``cos``
can differ in the last bit). The world comes in as baked grids
(``topogym.missions.bake``), so a step never evaluates an SDF.

One decision is ``SUBSTEPS`` frames of ``DT`` seconds (1/10 s), with the
action held. Each frame, semi-implicit Euler:

1. Velocity. Thrust from the action, rotated by the heading. Linear
   drag relative to the medium (``k = accel / speed``, so full thrust
   settles at ``speed``): ``v' = (v + dt a + dt k f) / (1 + dt k)``,
   implicit, so it is stable for any ``k``. A torpedo's sideways drag is
   ``SWAY_DRAG`` times its surge drag; wheels do not slip sideways and
   ignore the flow; a vacuum craft has no drag and a speed cap. Yaw rate
   follows the same first-order law towards ``yaw_rate * a_yaw``.
   The heading is advanced first, and the velocity is resolved in the
   new body axes (so wheels roll along the new heading).
2. Position. ``p += dt v``.
3. Fixed-wing. The airspeed tracks the throttle within
   ``[min_speed, speed]`` at most ``accel`` per second, the yaw rate is
   ``a_turn * airspeed / turn_radius``, and the ground velocity is the
   air velocity plus the wind.
4. Edges. A glued axis wraps. Otherwise the centre stays on the map,
   and the outward velocity is removed at the edge.
5. Contact. While the body's signed clearance at its centre is at most
   ``r``, push it out along the clearance gradient by a Newton step
   ``(r - d) / |grad|`` (capped) to just past ``r``, at most
   ``CONTACT_ITERS`` times, then remove the inward normal velocity
   (inelastic) and damp the tangential part by ``FRICTION``. Clearance
   stays strictly above ``r``, as in the certificate's free space. If
   there is no room (a gap narrower than the body, where the push has
   nowhere to go), the body stays where it was this frame and stops, so
   it never squeezes through a passage its certificate closes.
"""

from __future__ import annotations

import math

DT = 1.0 / 60.0
SUBSTEPS = 6
SWAY_DRAG = 6.0
FRICTION = 0.1
CONTACT_ITERS = 8
#: Contact keeps clearance strictly above r, as the certificate's free space does.
SKIN = 1e-6

# -- deterministic trig ------------------------------------------------------------

_INV_PIO2 = 6.36619772367581382433e-01
_PIO2_1 = 1.57079632673412561417e+00      # first 33 bits of pi/2
_PIO2_1T = 6.07710050650619224932e-11     # pi/2 - _PIO2_1
_S = (-1.66666666666666324348e-01, 8.33333333332248946124e-03, -1.98412698298579493134e-04,
      2.75573137070700676789e-06, -2.50507602534068634195e-08, 1.58969099521155010221e-10)
_C = (4.16666666666666019037e-02, -1.38888888888741095749e-03, 2.48015872894767294178e-05,
      -2.75573143513906633035e-07, 2.08757232129817482790e-09, -1.13596475577881948265e-11)
TWO_PI = 6.28318530717958647692
PI = 3.14159265358979323846


def sincos(x: float) -> tuple:
    """``(sin x, cos x)`` from IEEE basic operations only (fdlibm's
    kernels after a two-part reduction by pi/2; accurate to about 1e-16
    for the |x| < 1e5 the env uses)."""
    k = math.floor(x * _INV_PIO2 + 0.5)
    r = (x - k * _PIO2_1) - k * _PIO2_1T
    z = r * r
    s = r + r * z * (_S[0] + z * (_S[1] + z * (_S[2] + z * (_S[3] + z * (_S[4] + z * _S[5])))))
    c = 1.0 - 0.5 * z + z * z * (_C[0] + z * (_C[1] + z * (_C[2] + z * (_C[3] + z * (
        _C[4] + z * _C[5])))))
    q = k % 4
    if q == 0:
        return s, c
    if q == 1:
        return c, -s
    if q == 2:
        return -s, -c
    return -c, s


def wrap_angle(th: float) -> float:
    """``th`` folded into [-pi, pi)."""
    return th - TWO_PI * math.floor((th + PI) / TWO_PI)


# -- grid sampling -----------------------------------------------------------------


class Grid:
    """Bilinear sampling of a cell-centred grid (``res`` m cells), with
    the x axis glued when ``wrap``; off-grid samples clamp to the edge."""

    def __init__(self, a, res, wrap):
        self.rows = [list(map(float, row)) for row in a]
        self.H, self.W = len(self.rows), len(self.rows[0])
        self.inv = 1.0 / res
        self.res = res
        self.wrap = wrap

    def _ix(self, x, y):
        fx, fy = x * self.inv - 0.5, y * self.inv - 0.5
        if self.wrap:
            i = math.floor(fx)
            tx = fx - i
            i0, i1 = i % self.W, (i + 1) % self.W
        else:
            fx = min(max(fx, 0.0), self.W - 1.0)
            i0 = min(math.floor(fx), self.W - 2)
            tx, i1 = fx - i0, i0 + 1
        fy = min(max(fy, 0.0), self.H - 1.0)
        j0 = min(math.floor(fy), self.H - 2)
        return i0, i1, j0, j0 + 1, tx, fy - j0

    def sample(self, x, y):
        i0, i1, j0, j1, tx, ty = self._ix(x, y)
        r0, r1 = self.rows[j0], self.rows[j1]
        a = r0[i0] + tx * (r0[i1] - r0[i0])
        b = r1[i0] + tx * (r1[i1] - r1[i0])
        return a + ty * (b - a)

    def grad(self, x, y):
        """``(value, d/dx, d/dy)`` of the bilinear interpolant."""
        i0, i1, j0, j1, tx, ty = self._ix(x, y)
        r0, r1 = self.rows[j0], self.rows[j1]
        s00, s10, s01, s11 = r0[i0], r0[i1], r1[i0], r1[i1]
        a = s00 + tx * (s10 - s00)
        b = s01 + tx * (s11 - s01)
        gx = ((s10 - s00) + ty * ((s11 - s01) - (s10 - s00))) * self.inv
        gy = (b - a) * self.inv
        return a + ty * (b - a), gx, gy


# -- the backend -------------------------------------------------------------------


class RefBackend:
    """Integrates one body against a baked layer. State is the list
    ``[x, y, theta, vx, vy, w, airspeed]`` (world frame, m, rad, m/s)."""

    name = "ref"

    def __init__(self, body, w, h, wrap):
        self.body = body
        self.w, self.h, self.wrap = float(w), float(h), bool(wrap)
        b = body
        self.k = 0.0 if b.medium == "vacuum" else b.accel / b.speed
        self.kw = b.yaw_accel / b.yaw_rate

    def reset_state(self, x, y, th):
        b = self.body
        va = b.min_speed if b.kind == "fixedwing" else 0.0
        c, s = sincos(th)
        return [float(x), float(y), wrap_angle(float(th)), va * c, va * s, 0.0, va]

    def step(self, st, act, wall, flow=None):
        """Advance one decision. ``act`` is the clipped native action,
        ``wall`` the layer's signed-clearance :class:`Grid`, ``flow`` an
        optional ``(fx, fy)`` pair of Grids. Returns the new state and
        the number of frames in contact."""
        b = self.body
        x, y, th, vx, vy, w, va = st
        contacts = 0
        a0 = act[0]
        a1 = act[1] if len(act) > 1 else 0.0
        a2 = act[2] if len(act) > 2 else 0.0
        for _ in range(SUBSTEPS):
            fx = fy = 0.0
            if flow is not None and b.kind != "wheels":
                fx, fy = flow[0].sample(x, y), flow[1].sample(x, y)
            if b.kind == "fixedwing":
                target = b.min_speed + 0.5 * (a0 + 1.0) * (b.speed - b.min_speed)
                dv = target - va
                lim = b.accel * DT
                va += lim if dv > lim else (-lim if dv < -lim else dv)
                w = a1 * va / b.turn_radius
                th = wrap_angle(th + DT * w)
                s, c = sincos(th)
                vx, vy = va * c + fx, va * s + fy
            else:
                if b.kind == "thrusters":
                    au, av, ay_ = b.accel * a0, b.accel * a1, a2
                else:  # torpedo, wheels: surge and yaw only
                    au, av, ay_ = b.accel * a0, 0.0, a1
                w = (w + DT * b.yaw_accel * ay_) / (1.0 + DT * self.kw)
                th = wrap_angle(th + DT * w)
                s, c = sincos(th)
                # velocity relative to the medium, in body axes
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
                        rv = rv / (1.0 + DT * self.k * SWAY_DRAG)
                    else:
                        rv = (rv + DT * av) / (1.0 + DT * self.k)
                vx, vy = c * ru - s * rv + fx, s * ru + c * rv + fy
            px_, py_ = x, y
            x, y = x + DT * vx, y + DT * vy
            if self.wrap:
                x -= self.w * math.floor(x / self.w)
            elif x < 0.0 or x > self.w:
                x = 0.0 if x < 0.0 else self.w
                vx = 0.0
            if y < 0.0 or y > self.h:
                y = 0.0 if y < 0.0 else self.h
                vy = 0.0
            x, y, vx, vy, hit = self.contact(x, y, vx, vy, wall)
            if wall.sample(x, y) <= b.r:   # no room (a gap narrower than 2r): stay put
                x, y, vx, vy, hit = px_, py_, 0.0, 0.0, 1
            contacts += hit
        return [x, y, th, vx, vy, w, va], contacts

    def contact(self, x, y, vx, vy, wall):
        """Push the body out of the wall; ``(x, y, vx, vy, hit)``."""
        r = self.body.r + SKIN
        hit = 0
        for _ in range(CONTACT_ITERS):
            d, gx, gy = wall.grad(x, y)
            if d > self.body.r:
                break
            n = math.sqrt(gx * gx + gy * gy)
            if n < 1e-12:
                break
            nx, ny = gx / n, gy / n
            push = min((r - d) / max(n, 0.25), r - d + 2.0 * wall.res)   # Newton, capped
            x, y = x + push * nx, y + push * ny
            if self.wrap:
                x -= self.w * math.floor(x / self.w)
            else:
                x = min(max(x, 0.0), self.w)
            y = min(max(y, 0.0), self.h)
            vn = vx * nx + vy * ny
            if vn < 0.0:
                vx, vy = vx - vn * nx, vy - vn * ny
                vx, vy = vx * (1.0 - FRICTION), vy * (1.0 - FRICTION)
            hit = 1
        return x, y, vx, vy, hit
