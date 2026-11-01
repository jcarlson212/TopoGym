"""``jax``: the ``ref`` equations in JAX, jit-compiled and vmappable.

The same integrator as :mod:`~topogym.missions.physics.ref` (thrust,
implicit drag relative to the medium, wheels, torpedo sway, fixed-wing
airspeed band, edges, Newton contact, the no-room revert), written
branch-free so one compiled step serves a single env or, through
:meth:`JaxBackend.batch_step`, thousands of bodies at once. It runs in
float64 (inside ``jax.enable_x64``, so the caller's global setting is
untouched) with ``ref``'s own polynomial trig.

Not bitwise: XLA may fuse multiply-adds, so trajectories drift from
``ref`` by rounding and are held to it by the conformance tests
(``tests/missions/test_backends.py``). Benchmark numbers use ``ref``.

Install with ``pip install "topogym[jax]"``.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

from topogym.missions.physics import ref as R

#: ``jax.enable_x64`` (a context manager); older jax keeps it in ``jax.experimental``.
if hasattr(jax, "enable_x64"):
    _x64 = jax.enable_x64
else:  # pragma: no cover - jax < 0.6
    from jax.experimental import enable_x64 as _x64

_INV_PIO2, _PIO2_1, _PIO2_1T, _S, _C = R._INV_PIO2, R._PIO2_1, R._PIO2_1T, R._S, R._C


def sincos(x):
    """``ref``'s :func:`~topogym.missions.physics.ref.sincos`, in jnp."""
    k = jnp.floor(x * _INV_PIO2 + 0.5)
    r = (x - k * _PIO2_1) - k * _PIO2_1T
    z = r * r
    s = r + r * z * (_S[0] + z * (_S[1] + z * (_S[2] + z * (_S[3] + z * (_S[4] + z * _S[5])))))
    c = 1.0 - 0.5 * z + z * z * (_C[0] + z * (_C[1] + z * (_C[2] + z * (_C[3] + z * (
        _C[4] + z * _C[5])))))
    q = jnp.mod(k, 4.0)
    sin = jnp.where(q == 0, s, jnp.where(q == 1, c, jnp.where(q == 2, -s, -c)))
    cos = jnp.where(q == 0, c, jnp.where(q == 1, -s, jnp.where(q == 2, -c, s)))
    return sin, cos


def wrap_angle(th):
    return th - R.TWO_PI * jnp.floor((th + R.PI) / R.TWO_PI)


def _ix(a, x, y, inv, wrap):
    H, W = a.shape
    fx, fy = x * inv - 0.5, y * inv - 0.5
    if wrap:
        i = jnp.floor(fx)
        tx = fx - i
        i0 = jnp.mod(i, W).astype(jnp.int32)
        i1 = jnp.mod(i + 1, W).astype(jnp.int32)
    else:
        fx = jnp.clip(fx, 0.0, W - 1.0)
        i0 = jnp.minimum(jnp.floor(fx), W - 2).astype(jnp.int32)
        tx = fx - i0
        i1 = i0 + 1
    fy = jnp.clip(fy, 0.0, H - 1.0)
    j0 = jnp.minimum(jnp.floor(fy), H - 2).astype(jnp.int32)
    return i0, i1, j0, j0 + 1, tx, fy - j0


def sample(a, x, y, inv, wrap):
    """Bilinear sample of the cell-centred grid ``a``, as :class:`ref.Grid`."""
    i0, i1, j0, j1, tx, ty = _ix(a, x, y, inv, wrap)
    lo = a[j0, i0] + tx * (a[j0, i1] - a[j0, i0])
    hi = a[j1, i0] + tx * (a[j1, i1] - a[j1, i0])
    return lo + ty * (hi - lo)


def grad(a, x, y, inv, wrap):
    """``(value, d/dx, d/dy)`` of the bilinear interpolant."""
    i0, i1, j0, j1, tx, ty = _ix(a, x, y, inv, wrap)
    s00, s10, s01, s11 = a[j0, i0], a[j0, i1], a[j1, i0], a[j1, i1]
    lo = s00 + tx * (s10 - s00)
    hi = s01 + tx * (s11 - s01)
    gx = ((s10 - s00) + ty * ((s11 - s01) - (s10 - s00))) * inv
    return lo + ty * (hi - lo), gx, (hi - lo) * inv


@functools.cache
def _kernel(body, w, h, wrap):
    """The compiled functions for one body on one map (shared by every env)."""
    return _Kernel(body, w, h, wrap)


class JaxBackend:
    """Integrates one body kind against a baked layer; the same interface
    as :class:`~topogym.missions.physics.ref.RefBackend`."""

    name = "jax"

    def __init__(self, body, w, h, wrap):
        self.body = body
        self.w, self.h, self.wrap = float(w), float(h), bool(wrap)
        self._arrays = {}
        k = _kernel(body, self.w, self.h, self.wrap)
        self._step, self._step_flow, self._contact = k.step, k.step_flow, k.contact
        self._batch, self._batch_flow = k.batch, k.batch_flow

    # -- the env interface (Python lists in and out) -------------------------------

    def reset_state(self, x, y, th):
        return R.RefBackend(self.body, self.w, self.h, self.wrap).reset_state(x, y, th)

    def _array(self, grid):
        a = self._arrays.get(id(grid))
        if a is None or a[0] is not grid:
            with _x64(True):
                a = (grid, jnp.asarray(np.asarray(grid.rows, np.float64)))
            self._arrays[id(grid)] = a
        return a[1]

    def _args(self, act, wall, flow):
        act = list(act) + [0.0] * (3 - len(act))
        fx = self._array(flow[0]) if flow is not None else self._array(wall)
        fy = self._array(flow[1]) if flow is not None else self._array(wall)
        return act, self._array(wall), fx, fy, wall.inv

    def step(self, st, act, wall, flow=None):
        act, a, fx, fy, inv = self._args(act, wall, flow)
        with _x64(True):
            fn = self._step_flow if flow is not None else self._step
            out, contacts = fn(jnp.asarray(st, jnp.float64), jnp.asarray(act, jnp.float64),
                               a, fx, fy, inv)
            return [float(v) for v in np.asarray(out)], int(contacts)

    def batch_step(self, states, acts, wall, flow=None):
        """Advance ``N`` bodies at once on one layer: ``states`` ``(N, 7)``,
        ``acts`` ``(N, k)``; returns ``(states, contacts)`` as jax arrays."""
        acts = np.asarray(acts, np.float64)
        acts = np.pad(acts, ((0, 0), (0, 3 - acts.shape[1])))
        _, a, fx, fy, inv = self._args([], wall, flow)
        with _x64(True):
            fn = self._batch_flow if flow is not None else self._batch
            return fn(jnp.asarray(states, jnp.float64), jnp.asarray(acts), a, fx, fy, inv)

    def contact(self, x, y, vx, vy, wall):
        with _x64(True):
            out = self._contact(jnp.asarray([x, y, vx, vy], jnp.float64), self._array(wall),
                                wall.inv)
            x, y, vx, vy, hit = (float(v) for v in np.asarray(out))
        return x, y, vx, vy, int(hit)



class _Kernel:
    """``ref``'s frame, branch-free, for one body on one map."""

    def __init__(self, body, w, h, wrap):
        self.body, self.w, self.h, self.wrap = body, w, h, wrap
        with _x64(True):
            self.step = jax.jit(functools.partial(self._step_impl, flow=False))
            self.step_flow = jax.jit(functools.partial(self._step_impl, flow=True))
            self.contact = jax.jit(self._contact_impl)
            axes = (0, 0, None, None, None, None)
            self.batch = jax.jit(jax.vmap(functools.partial(self._step_impl, flow=False),
                                          in_axes=axes))
            self.batch_flow = jax.jit(jax.vmap(functools.partial(self._step_impl, flow=True),
                                               in_axes=axes))


    def _contact_impl(self, p, a, inv):
        """``ref``'s contact loop, with its early exit as a ``done`` flag."""
        b, wrap = self.body, self.wrap
        r = b.r + R.SKIN
        res = 1.0 / inv

        def body_fn(_, c):
            x, y, vx, vy, hit, done = c
            d, gx, gy = grad(a, x, y, inv, wrap)
            n = jnp.sqrt(gx * gx + gy * gy)
            act = ~done & (d <= b.r) & (n >= 1e-12)
            done = ~act
            ns = jnp.where(act, n, 1.0)
            nx, ny = gx / ns, gy / ns
            push = jnp.minimum((r - d) / jnp.maximum(ns, 0.25), r - d + 2.0 * res)
            x2, y2 = x + push * nx, y + push * ny
            x2 = x2 - self.w * jnp.floor(x2 / self.w) if wrap else jnp.clip(x2, 0.0, self.w)
            y2 = jnp.clip(y2, 0.0, self.h)
            vn = vx * nx + vy * ny
            inward = vn < 0.0
            vx2 = jnp.where(inward, (vx - vn * nx) * (1.0 - R.FRICTION), vx)
            vy2 = jnp.where(inward, (vy - vn * ny) * (1.0 - R.FRICTION), vy)
            return (jnp.where(act, x2, x), jnp.where(act, y2, y), jnp.where(act, vx2, vx),
                    jnp.where(act, vy2, vy), jnp.where(act, 1.0, hit), done)

        x, y, vx, vy = p[0], p[1], p[2], p[3]
        x, y, vx, vy, hit, _ = jax.lax.fori_loop(
            0, R.CONTACT_ITERS, body_fn, (x, y, vx, vy, jnp.zeros_like(x), jnp.zeros((), bool)))
        return jnp.stack([x, y, vx, vy, hit])

    def _step_impl(self, st, act, a, fxg, fyg, inv, flow):
        b, wrap = self.body, self.wrap
        k = 0.0 if b.medium == "vacuum" else b.accel / b.speed
        kw = b.yaw_accel / b.yaw_rate
        DT = R.DT
        a0, a1, a2 = act[0], act[1], act[2]

        def frame(_, c):
            x, y, th, vx, vy, w, va, contacts = c
            if flow and b.kind != "wheels":
                fx, fy = sample(fxg, x, y, inv, wrap), sample(fyg, x, y, inv, wrap)
            else:
                fx = fy = jnp.zeros_like(x)
            if b.kind == "fixedwing":
                target = b.min_speed + 0.5 * (a0 + 1.0) * (b.speed - b.min_speed)
                lim = b.accel * DT
                va = va + jnp.clip(target - va, -lim, lim)
                w = a1 * va / b.turn_radius
                th = wrap_angle(th + DT * w)
                s, c_ = sincos(th)
                vx, vy = va * c_ + fx, va * s + fy
            else:
                if b.kind == "thrusters":
                    au, av, ay_ = b.accel * a0, b.accel * a1, a2
                else:
                    au, av, ay_ = b.accel * a0, 0.0, a1
                w = (w + DT * b.yaw_accel * ay_) / (1.0 + DT * kw)
                th = wrap_angle(th + DT * w)
                s, c_ = sincos(th)
                ru = c_ * (vx - fx) + s * (vy - fy)
                rv = -s * (vx - fx) + c_ * (vy - fy)
                if b.medium == "vacuum":
                    ru, rv = ru + DT * au, rv + DT * av
                    n = jnp.sqrt(ru * ru + rv * rv)
                    scale = jnp.where(n > b.speed, b.speed / jnp.maximum(n, 1e-300), 1.0)
                    ru, rv = ru * scale, rv * scale
                else:
                    ru = (ru + DT * au) / (1.0 + DT * k)
                    if b.kind == "wheels":
                        rv = jnp.zeros_like(rv)
                    elif b.kind == "torpedo":
                        rv = rv / (1.0 + DT * k * R.SWAY_DRAG)
                    else:
                        rv = (rv + DT * av) / (1.0 + DT * k)
                vx, vy = c_ * ru - s * rv + fx, s * ru + c_ * rv + fy
            px_, py_ = x, y
            x, y = x + DT * vx, y + DT * vy
            if wrap:
                x = x - self.w * jnp.floor(x / self.w)
            else:
                out = (x < 0.0) | (x > self.w)
                x = jnp.clip(x, 0.0, self.w)
                vx = jnp.where(out, 0.0, vx)
            out = (y < 0.0) | (y > self.h)
            y = jnp.clip(y, 0.0, self.h)
            vy = jnp.where(out, 0.0, vy)
            x, y, vx, vy, hit = self._contact_impl(jnp.stack([x, y, vx, vy]), a, inv)
            stuck = sample(a, x, y, inv, wrap) <= b.r     # no room: stay put
            x, y = jnp.where(stuck, px_, x), jnp.where(stuck, py_, y)
            vx, vy = jnp.where(stuck, 0.0, vx), jnp.where(stuck, 0.0, vy)
            hit = jnp.where(stuck, 1.0, hit)
            return x, y, th, vx, vy, w, va, contacts + hit

        x, y, th, vx, vy, w, va, contacts = jax.lax.fori_loop(
            0, R.SUBSTEPS, frame, tuple(st) + (jnp.zeros_like(st[0]),))
        return jnp.stack([x, y, th, vx, vy, w, va]), contacts
