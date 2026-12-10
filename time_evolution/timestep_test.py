"""How large a time step keeps the dense solution unchanged: SSPRK3 and Crank-Nicolson.

Dense runs only, so the only error measured is that of the time discretisation.
Every variant advances its own copy of the field through the same velocity and
forcing, and is compared with a reference taken with a small SSPRK3 step.

The step of a variant is set by the advective Courant number C = |u|_max dt/dx of
the current velocity, and for SSPRK3 also by a diffusion number
dn = kappa dt/dx^2 kept inside its stability range (the 5-point Laplacian has
eigenvalues down to -8 kappa/dx^2 and SSPRK3 is stable on the real axis to 2.51,
so dn <= 0.31). Crank-Nicolson is unconditionally stable and has no diffusion
limit.

  reference  SSPRK3, C = C_prod/4, dn = 0.025
  production SSPRK3, the settings of the production runs (C = 0.5, dn = 0.1 for
             Kraichnan; C = 0.2, dn = 0.1 for the cellular flow)
  SSPRK3     C in SSP_C, dn <= 0.25
  CN         C in CN_C, by a sparse LU of (I - dt/2 A) on the full grid

Flows:
  kraichnan  the renewal model of kraichnan.py, started from the stationary
             dense field; each interval draws one velocity and one forcing mode,
             shared by all variants. A step never exceeds the interval tau, over
             which the velocity is frozen, so C = inf means one step per interval.
  cellular   the decaying cellular flow of run_decaying_cellular.py from its
             usual initial condition to T = 8. Not the forced steady state: every
             stable scheme has exactly the same fixed point there, so it cannot
             reveal the time step.

Recorded at every sample, per variant: relative L2 distance from the reference,
variance, the dissipation of the scheme kappa <theta, -lap5 theta>, the flatness
S4/S2^2 at r = 1, 2, 4, 8, and S2 at r = 1, 2, 8, 32; the shell spectrum averaged
over the second half; substeps, wall time, the largest Courant number used, and
the time of blow-up if any.

    python timestep_test.py kraichnan --L 8 --xi 2 --T 10 --init spin_L8_xi2.npy
    python timestep_test.py cellular --L 8
"""
import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
torch.set_num_threads(int(os.environ.get("PSCALAR_THREADS", "1")))
torch.set_default_dtype(torch.float64)

import forced_steady as fs  # noqa: E402
import hybrid_evolve as hev  # noqa: E402
import hybrid_operators as hop  # noqa: E402
import kraichnan as kr  # noqa: E402
import run_decaying_cellular as rdc  # noqa: E402
import run_kraichnan as rk  # noqa: E402

RESULTS = os.path.join(os.environ.get("PSCALAR_RESULTS", os.path.join(_HERE, "results")),
                       "timestep")
SSP_C = (0.5, 1.0, 1.25, 1.5)
CN_C = {"kraichnan": (1.0, 2.0, 4.0, 8.0, 16.0, np.inf),
        "cellular": (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)}
PROD = {"kraichnan": (0.5, 0.1), "cellular": (0.2, 0.1)}
R_FLAT = (1, 2, 4, 8)
R_S2 = (1, 2, 8, 32)
DN_SSP = 0.25


def variants(flow):
    c_prod, dn_prod = PROD[flow]
    v = [("ref", "ssprk3", c_prod / 4, 0.025), ("prod", "ssprk3", c_prod, dn_prod)]
    v += [(f"ssp_C{c:g}", "ssprk3", c, DN_SSP) for c in SSP_C]
    v += [(f"cn_C{c:g}", "cn", c, np.inf) for c in CN_C[flow]]
    return v


def substeps(interval, speed, kappa, dx, c, dn):
    """Number of equal steps covering one interval at Courant c and diffusion number dn."""
    dt = interval
    if speed > 0 and np.isfinite(c):
        dt = min(dt, c * dx / speed)
    if kappa > 0 and np.isfinite(dn):
        dt = min(dt, dn * dx * dx / kappa)
    return max(1, int(np.ceil(interval / dt - 1e-9)))


class SparseOps:
    """The dense solver's operator as a sparse matrix (forced_steady.operator),
    with the velocity-independent parts built once."""

    def __init__(self, L, dx, kappa):
        n = 2 ** L
        self.n, self.kappa = n, kappa
        self.Dx = (0.5 * (fs.shift(n, 1, hop.AXIS_X) - fs.shift(n, -1, hop.AXIS_X)) / dx).tocsr()
        self.Dy = (0.5 * (fs.shift(n, 1, hop.AXIS_Y) - fs.shift(n, -1, hop.AXIS_Y)) / dx).tocsr()
        self.D2 = ((fs.shift(n, 1, 0) + fs.shift(n, -1, 0) + fs.shift(n, 1, 1)
                    + fs.shift(n, -1, 1) - 4 * sp.identity(n * n)) / dx ** 2).tocsr()
        self.I = sp.identity(n * n, format="csr")

    def operator(self, ux, uy):
        Ux, Uy = sp.diags(ux.ravel()), sp.diags(uy.ravel())
        adv = -(Ux @ self.Dx + Uy @ self.Dy)
        con = -(self.Dx @ Ux + self.Dy @ Uy)
        return (0.5 * (adv + con) + self.kappa * self.D2).tocsr()

    def cn(self, A, dt):
        """Factorised Crank-Nicolson step for a frozen operator A."""
        lu = spl.splu((self.I - 0.5 * dt * A).tocsc())
        B = (self.I + 0.5 * dt * A).tocsr()
        shape = (self.n, self.n)
        return lambda f: lu.solve(B @ f.ravel()).reshape(shape)


def diagnostics(f, ref, kappa, dx):
    d1x = np.roll(f, -1, axis=1) - f
    d1y = np.roll(f, -1, axis=0) - f
    out = dict(l2=float(np.linalg.norm(f - ref) / max(np.linalg.norm(ref), 1e-300)),
               var=float(f.var()),
               chi5=float(kappa * ((d1x ** 2).mean() + (d1y ** 2).mean()) / dx ** 2))
    s2, s4 = [], []
    for r in sorted(set(R_FLAT) | set(R_S2)):
        d2 = rk.increments(f, r) ** 2
        s2.append(d2.mean())
        s4.append((d2 * d2).mean())
    rs = sorted(set(R_FLAT) | set(R_S2))
    s2, s4 = dict(zip(rs, s2)), dict(zip(rs, s4))
    out["flat"] = np.array([s4[r] / s2[r] ** 2 for r in R_FLAT])
    out["s2"] = np.array([s2[r] for r in R_S2])
    return out


class Bank:
    """The fields of all variants and their bookkeeping."""

    def __init__(self, flow, f0):
        self.v = variants(flow)
        self.f = [f0.copy() for _ in self.v]
        k = len(self.v)
        self.nsub = np.zeros(k, dtype=np.int64)
        self.wall = np.zeros(k)
        self.cmax = np.zeros(k)
        self.t_blow = np.full(k, np.nan)
        self.rows, self.t = [], []
        self.spec = None
        self.n_spec = 0

    def alive(self, j):
        return np.isnan(self.t_blow[j])

    def check(self, j, t, scale):
        f = self.f[j]
        if not np.isfinite(f).all() or np.abs(f).max() > 1e6 * scale:
            self.t_blow[j] = t
            self.f[j] = np.full_like(f, np.nan)
            print(f"  {self.v[j][0]} blew up at t={t:.3f}", flush=True)

    def sample(self, t, kappa, dx, second_half):
        ref = self.f[0]
        self.t.append(t)
        self.rows.append([diagnostics(f, ref, kappa, dx) if self.alive(j) else None
                          for j, f in enumerate(self.f)])
        if second_half:
            s = np.array([kr.shell_average(rk.power(f))[1] if self.alive(j)
                          else np.full(self.f[0].shape[0] // 2 + 1, np.nan)
                          for j, f in enumerate(self.f)])
            self.spec = s if self.spec is None else self.spec + s
            self.n_spec += 1

    def arrays(self):
        k, m = len(self.v), len(self.t)
        out = dict(t=np.array(self.t), names=np.array([v[0] for v in self.v]),
                   scheme=np.array([v[1] for v in self.v]),
                   C=np.array([v[2] for v in self.v]), dn=np.array([v[3] for v in self.v]),
                   nsub=self.nsub, wall=self.wall, cmax=self.cmax, t_blow=self.t_blow,
                   r_flat=np.array(R_FLAT), r_s2=np.array(R_S2),
                   spec=self.spec / max(self.n_spec, 1) if self.spec is not None else 0)
        for key, width in (("l2", 0), ("var", 0), ("chi5", 0), ("flat", len(R_FLAT)),
                           ("s2", len(R_S2))):
            a = np.full((k, m) + ((width,) if width else ()), np.nan)
            for s, row in enumerate(self.rows):
                for j, d in enumerate(row):
                    if d is not None:
                        a[j, s] = d[key]
            out[key] = a
        return out


def report(bank, label):
    a = bank.arrays()
    half = a["t"] >= a["t"][-1] / 2
    print(f"\n[{label}] variant        C     dn  substeps  wall(s)  Cmax   "
          f"L2(T)     var/ref  chi5/ref  F(1)/ref  F(2)/ref")
    ref = {k: np.nanmean(a[k][0, half], axis=0) for k in ("var", "chi5", "flat")}
    for j, name in enumerate(a["names"]):
        if not np.isnan(a["t_blow"][j]):
            print(f"[{label}] {name:12s} {a['C'][j]:6.3g} {a['dn'][j]:6.3g}  blew up at t={a['t_blow'][j]:.3f}")
            continue
        m = {k: np.nanmean(a[k][j, half], axis=0) for k in ("var", "chi5", "flat")}
        print(f"[{label}] {name:12s} {a['C'][j]:6.3g} {a['dn'][j]:6.3g} {a['nsub'][j]:9d} "
              f"{a['wall'][j]:8.1f} {a['cmax'][j]:6.2f}  {a['l2'][j, -1]:.2e}  "
              f"{m['var'] / ref['var']:.5f}  {m['chi5'] / ref['chi5']:.5f}  "
              f"{m['flat'][0] / ref['flat'][0]:.5f}  {m['flat'][1] / ref['flat'][1]:.5f}")


def run_kraichnan(L, xi, T, init, seed, n_samples, label):
    qmax = np.sqrt(2.0) if xi >= 2 else 2 ** L / 8
    model = kr.Kraichnan(L, xi, qmax, 0.5)
    kappa = model.default_kappa()
    n, dx, XX, YY = rdc.grid(L)
    tau = model.tau
    n_int = int(round(T / tau))
    every = max(1, n_int // n_samples)
    f0 = np.load(init)
    scale = np.abs(f0).max()
    ops = SparseOps(L, dx, kappa)
    bank = Bank("kraichnan", f0)
    rng = np.random.default_rng(seed)

    # the sparse operator must be the dense right-hand side, to round-off
    iv, ph, _, _ = model.draw(np.random.default_rng(seed + 100))
    uxd, uyd = model.velocity_dense(iv, ph, XX, YY)
    rhs = hev.dense_variable_rhs(uxd, uyd, dx, kappa=kappa, form="skew")
    A = ops.operator(uxd, uyd)
    g = np.random.default_rng(0).standard_normal((n, n))
    mism = np.linalg.norm((A @ g.ravel()).reshape(n, n) - rhs(g)) / np.linalg.norm(rhs(g))
    print(f"[{label}] xi={xi} tau={tau:.4g} kappa={kappa:.4g} {n_int} intervals; "
          f"sparse operator vs dense rhs: {mism:.1e}", flush=True)
    if mism > 1e-12:
        raise SystemExit("sparse operator does not reproduce the dense right-hand side")

    t_wall = time.time()
    for i in range(n_int + 1):
        t = i * tau
        if i % every == 0 or i == n_int:
            bank.sample(t, kappa, dx, t >= T / 2)
        if i == n_int:
            break
        iv, ph, jf, phf = model.draw(rng)
        a = float(model.amp[iv])
        uxd, uyd = model.velocity_dense(iv, ph, XX, YY)
        rhs = hev.dense_variable_rhs(uxd, uyd, dx, kappa=kappa, form="skew")
        fk = model.forcing_dense(jf, phf, XX, YY)
        A, cn_steps = None, {}
        for j, (name, scheme, c, dn) in enumerate(bank.v):
            if not bank.alive(j):
                continue
            m = substeps(tau, a, kappa, dx, c, dn)
            dt = tau / m
            t0 = time.time()
            f = bank.f[j]
            if scheme == "ssprk3":
                for _ in range(m):
                    f = hev.dense_step(f, rhs, dt, "ssprk3")
            else:
                A = ops.operator(uxd, uyd) if A is None else A
                if m not in cn_steps:          # variants with the same step share one LU
                    cn_steps[m] = ops.cn(A, dt)
                step = cn_steps[m]
                for _ in range(m):
                    f = step(f)
            bank.f[j] = f + fk
            bank.wall[j] += time.time() - t0
            bank.nsub[j] += m
            bank.cmax[j] = max(bank.cmax[j], a * dt / dx)
            bank.check(j, t + tau, scale)
        if (i + 1) % max(1, n_int // 10) == 0:
            print(f"[{label}] t={t + tau:.2f}  {time.time() - t_wall:.0f}s", flush=True)
    out = bank.arrays()
    out.update(flow="kraichnan", L=L, xi=xi, kappa=kappa, tau=tau, T=T, seed=seed,
               init=init, n_int=n_int, label=label)
    return bank, out


def run_cellular(L, T, dt_sample, n_samples, label):
    n, dx, _, _ = rdc.grid(L)
    kappa = 5e-3 * 4.0 ** (8 - L)
    ux, uy, _ = fs.velocity(L)
    umax = float(max(np.abs(ux).max(), np.abs(uy).max()))
    rhs = hev.dense_variable_rhs(ux, uy, dx, kappa=kappa, form="skew")
    ops = SparseOps(L, dx, kappa)
    A = ops.operator(ux, uy)
    f0 = rdc.initial_field(L)
    scale = np.abs(f0).max()
    mism = np.linalg.norm((A @ f0.ravel()).reshape(n, n) - rhs(f0)) / np.linalg.norm(rhs(f0))
    n_int = int(round(T / dt_sample))
    every = max(1, n_int // n_samples)
    print(f"[{label}] cellular kappa={kappa:.4g} umax={umax:.4f} {n_int} sample intervals of "
          f"{dt_sample}; sparse operator vs dense rhs: {mism:.1e}", flush=True)
    if mism > 1e-12:
        raise SystemExit("sparse operator does not reproduce the dense right-hand side")
    bank = Bank("cellular", f0)
    steps = {}
    t_wall = time.time()
    for i in range(n_int + 1):
        t = i * dt_sample
        if i % every == 0 or i == n_int:
            bank.sample(t, kappa, dx, t >= T / 2)
        if i == n_int:
            break
        for j, (name, scheme, c, dn) in enumerate(bank.v):
            if not bank.alive(j):
                continue
            m = substeps(dt_sample, umax, kappa, dx, c, dn)
            dt = dt_sample / m
            t0 = time.time()
            f = bank.f[j]
            if scheme == "ssprk3":
                for _ in range(m):
                    f = hev.dense_step(f, rhs, dt, "ssprk3")
            else:
                if j not in steps:
                    steps[j] = ops.cn(A, dt)
                for _ in range(m):
                    f = steps[j](f)
            bank.f[j] = f
            bank.wall[j] += time.time() - t0
            bank.nsub[j] += m
            bank.cmax[j] = max(bank.cmax[j], umax * dt / dx)
            bank.check(j, t + dt_sample, scale)
        if (i + 1) % max(1, n_int // 8) == 0:
            print(f"[{label}] t={t + dt_sample:.2f}  {time.time() - t_wall:.0f}s", flush=True)
    out = bank.arrays()
    out.update(flow="cellular", L=L, kappa=kappa, T=T, dt_sample=dt_sample, umax=umax,
               label=label)
    return bank, out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("flow", choices=("kraichnan", "cellular"))
    p.add_argument("--L", type=int, default=8)
    p.add_argument("--xi", type=float, default=2.0)
    p.add_argument("--T", type=float, default=None,
                   help="default: 10 (kraichnan), 8 (cellular)")
    p.add_argument("--init", default=None, help="stationary dense field (kraichnan)")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--dt-sample", type=float, default=0.25,
                   help="cellular: every variant lands on these times")
    p.add_argument("--label", required=True)
    a = p.parse_args()
    if a.flow == "kraichnan":
        if a.init is None:
            raise SystemExit("kraichnan needs --init (a stationary dense field)")
        bank, out = run_kraichnan(a.L, a.xi, a.T or 10.0, a.init, a.seed, a.samples, a.label)
    else:
        bank, out = run_cellular(a.L, a.T or 8.0, a.dt_sample, a.samples, a.label)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"ts_{a.label}.npz")
    np.savez_compressed(path, **out)
    report(bank, a.label)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
