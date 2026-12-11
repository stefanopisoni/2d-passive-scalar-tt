"""Wall time of one SSPRK3 substep, hybrid TT against dense, from 1024^2 to 4096^2.

The rank test (rank_resolution.py) gives the bond cap a stationary Kraichnan
field needs at a given error; this measures what a substep costs at that cap, so
the two together price a run. Each task fixes (L, N) and climbs the chi ladder
with the production stepper of run_kraichnan.py: the skew-form transport of one
Kraichnan velocity mode, plain truncation after every stage, single-threaded.
The state is the stationary xi = 4/3 field compressed at the cap, so the bonds
sit at chi from the first step; the bond reached after the timed steps is
recorded to show it. The dense substep is timed on the same field and velocity.

The number of substeps per unit time follows from the renewal scheme
(m = ceil(tau / stable_dt) per interval, tau the interval) and is averaged over
draws of the velocity mode for xi = 2 and xi = 4/3.

    python step_cost.py --L 12 --N 0 --init spin_L11_xi43.npy --label L12_N0

Writes results/step_cost/sc_<label>.npz.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
torch.set_num_threads(int(os.environ.get("PSCALAR_THREADS", "1")))
torch.set_default_dtype(torch.float64)

import hybrid_evolve as hev  # noqa: E402
import hybrid_ops as ho  # noqa: E402
import kraichnan as kr  # noqa: E402
import rank_resolution as rr  # noqa: E402
import run_decaying_cellular as rdc  # noqa: E402

RESULTS = os.path.join(os.environ.get("PSCALAR_RESULTS", os.path.join(_HERE, "results")),
                       "step_cost")
CHI = (16, 32, 64, 96, 128, 192, 256, 384, 512)
XI43 = 4.0 / 3.0


def model_of(L, xi):
    qmax = np.sqrt(2.0) if xi >= 2 else 2 ** L / 8
    return kr.Kraichnan(L, xi, qmax, 0.5)


def substeps_per_time(L, xi, cfl=0.5, diff_number=0.1, n_draws=4000, seed=0):
    """Mean substeps per interval and per unit time of the production stepper."""
    model = model_of(L, xi)
    kappa = model.default_kappa()
    dx = 2 * np.pi / 2 ** L
    rng = np.random.default_rng(seed)
    m = []
    for _ in range(n_draws):
        iv = model.draw(rng)[0]
        a = float(model.amp[iv])
        m.append(np.ceil(model.tau / hev.stable_dt(a, a, kappa, dx, cfl=cfl,
                                                   diff_number=diff_number) - 1e-9))
    m = float(np.mean(m))
    return m, m / model.tau, model.tau


def timed(fn, n):
    t = []
    out = None
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        t.append(time.perf_counter() - t0)
    return out, np.array(t)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--N", type=int, required=True)
    p.add_argument("--init", required=True, help="stationary xi=4/3 field, resampled to 2^L")
    p.add_argument("--chis", type=int, nargs="+", default=list(CHI))
    p.add_argument("--stop", type=float, default=900.0,
                   help="stop the ladder once a substep takes longer (s)")
    p.add_argument("--label", required=True)
    a = p.parse_args()
    L, N, n = a.L, a.N, 2 ** a.L

    f = np.load(a.init)
    if f.shape != (n, n):
        f = rr.spectral_resample(f, n)
    model = model_of(L, XI43)
    kappa = model.default_kappa()
    _, dx, XX, YY = rdc.grid(L)
    iv, ph, _, _ = model.draw(np.random.default_rng(7))
    amp = float(model.amp[iv])
    dt = hev.stable_dt(amp, amp, kappa, dx, cfl=0.5, diff_number=0.1)

    out = dict(L=L, N=N, label=a.label, init=a.init, kappa=kappa, dt=dt,
               threads=torch.get_num_threads())
    for xi, tag in ((2.0, "xi2"), (XI43, "xi43")):
        m, per_t, tau = substeps_per_time(L, xi)
        out.update({f"{tag}_m": m, f"{tag}_per_time": per_t, f"{tag}_tau": tau})
        print(f"[{a.label}] {tag}: tau={tau:.4g}, {m:.1f} substeps/interval, "
              f"{per_t:.0f} substeps per unit time", flush=True)

    uxd, uyd = model.velocity_dense(iv, ph, XX, YY)
    d_rhs = hev.dense_variable_rhs(uxd, uyd, dx, kappa=kappa, form="skew")
    hev.dense_step(f, d_rhs, dt, "ssprk3")
    _, td = timed(lambda: hev.dense_step(f, d_rhs, dt, "ssprk3"), 5)
    out["t_dense"] = float(np.median(td))
    print(f"[{a.label}] dense substep {out['t_dense']:.3f}s", flush=True)

    t0 = time.perf_counter()
    ops = hev.transport_operators(L, dx, kappa)
    ux, uy = model.velocity_hybrid(iv, ph, N)
    out["t_setup"] = time.perf_counter() - t0
    cap = int(rdc.geometric_bond_bounds(L, N).max())
    tf = torch.from_numpy(np.ascontiguousarray(f))
    rows = []
    for chi in a.chis:
        if chi >= cap:
            break
        trunc = hev.Truncation(bd_first=chi, bd_remaining=chi)
        rhs = hev.variable_rhs(ux, uy, L, N, dx, kappa=kappa, form="skew",
                               trunc=trunc, ops=ops)
        h = ho.field_to_hybrid(tf, L, N, bd_first=chi, bd_remaining=chi)
        b0 = int(max(ho.bond_dims(h)))
        t0 = time.perf_counter()
        h = hev.step_ssprk3(h, rhs, dt, trunc)            # warm-up, not counted
        t_first = time.perf_counter() - t0
        if t_first > a.stop:
            ts = np.array([t_first])
        else:
            n_time = 5 if t_first < 30 else (3 if t_first < 300 else 1)
            h, ts = timed(lambda: hev.step_ssprk3(h, rhs, dt, trunc), n_time)
        row = dict(chi=chi, t_step=float(np.median(ts)), t_min=float(ts.min()),
                   n_timed=len(ts), t_first=t_first, bond0=b0,
                   bond=int(max(ho.bond_dims(h))), rho=ho.num_params(h) / 4 ** L)
        rows.append(row)
        print(f"[{a.label}] chi={chi:4d} bond {b0}->{row['bond']} rho={row['rho']:.4f} "
              f"substep {row['t_step']:.3f}s (min {row['t_min']:.3f}, n={len(ts)}) "
              f"= {row['t_step'] / out['t_dense']:.1f}x dense", flush=True)
        for k in rows[0]:
            out[k] = np.array([r[k] for r in rows])
        os.makedirs(RESULTS, exist_ok=True)
        np.savez(os.path.join(RESULTS, f"sc_{a.label}.npz"), **out)
        if row["t_step"] > a.stop:
            print(f"[{a.label}] substep above {a.stop:.0f}s: ladder stopped", flush=True)
            break
    print(f"[{a.label}] -> {os.path.join(RESULTS, f'sc_{a.label}.npz')}")


if __name__ == "__main__":
    main()
