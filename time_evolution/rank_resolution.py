"""Kraichnan scalar: how the bond dimension needed at fixed accuracy grows with the grid.

The evolution runs exist at 256^2 and 512^2, where the intrinsic rank of the
stationary field roughly doubled with the grid. This test measures the trend
from 256^2 to 2048^2 on stationary dense fields, by static compression only.

Pipeline (cluster/submit_gonogo.slurm, family rr):
  1. upsample  the stationary 512^2 field (results/kraichnan/spin) to 1024^2 and
               2048^2 by zero-padding its spectrum;
  2. spin      run_kraichnan.py --dense from it, T = 10, so the new small scales
               fill in under the finer grid's kappa (default_kappa keeps the
               Batchelor or dissipation scale at a fixed number of cells);
  3. prod      run_kraichnan.py --dense from the spun-up field, T = 6, four
               snapshots two time units apart (for 256^2 and 512^2 from the
               existing stationary fields);
  4. compress  every snapshot at every (N, chi) of the ladder with
               compression_sweep.sweep, plus the intrinsic bond profiles.

    python rank_resolution.py upsample --src spin_L9_xi2.npy --L 11 --out up_L11_xi2.npy
    python rank_resolution.py compress --run decay_RR11_xi2_prod.npz --L 11 --xi 2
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

import compression_sweep as cs  # noqa: E402
import run_kraichnan as rk  # noqa: E402

RESULTS = os.path.join(os.environ.get("PSCALAR_RESULTS", os.path.join(_HERE, "results")),
                       "rank_resolution")
HEADS = {8: (0, 6, 8, 10), 9: (0, 8, 10, 12), 10: (0, 8, 10, 12, 14),
         11: (0, 10, 12, 14, 16)}


def spectral_resample(f: np.ndarray, m: int) -> np.ndarray:
    """f on an m x m grid with the same Fourier coefficients up to the smaller Nyquist."""
    n = f.shape[0]
    F = np.fft.fft2(f) / n ** 2
    G = np.zeros((m, m), dtype=complex)
    h = min(n, m) // 2
    for sy in (slice(0, h), slice(-h, None)):
        for sx in (slice(0, h), slice(-h, None)):
            G[sy, sx] = F[sy, sx]
    return np.real(np.fft.ifft2(G * m ** 2))


def upsample(src, L, out):
    f = np.load(src)
    g = spectral_resample(f, 2 ** L)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.save(out, g)
    print(f"{src} {f.shape} -> {out} {g.shape}: var {f.var():.5f} -> {g.var():.5f}")


def compress(run, L, xi, n_snaps, label):
    d = np.load(run)
    snaps = d["snaps"]
    if snaps.shape[1:] != (2 ** L, 2 ** L):
        raise SystemExit(f"{run}: snapshots are {snaps.shape[1:]}, expected {2 ** L}^2")
    snaps = snaps[-n_snaps:]
    r_sf = rk.separations(2 ** L)
    out = dict(L=L, xi=xi, run=run, snap_t=d["snap_t"][-n_snaps:], r_sf=r_sf,
               heads=np.array(HEADS[L]), chi_ladder=np.array(cs.CHI_LADDER),
               kappa=float(d["kappa"]), label=label)
    t0 = time.time()
    for s, f in enumerate(snaps):
        print(f"[{label}] snapshot {s} t={out['snap_t'][s]:.2f} var={f.var():.5f}", flush=True)
        ref = cs.reference_stats(f, r_sf)
        for k, v in ref.items():
            out[f"s{s}_ref_{k}"] = v
        if s == 0:
            for k, v in cs.intrinsic(f, L, HEADS[L]).items():
                out[f"s{s}_{k}"] = v
        for k, v in cs.sweep(f, L, HEADS[L], r_sf=r_sf, tag=f"[{label} s{s}]").items():
            out[f"s{s}_{k}"] = v
        out["n_snaps"] = s + 1
        os.makedirs(RESULTS, exist_ok=True)
        np.savez_compressed(os.path.join(RESULTS, f"rr_{label}.npz"), **out)
    print(f"[{label}] done in {time.time() - t0:.0f}s -> "
          f"{os.path.join(RESULTS, f'rr_{label}.npz')}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    u = sub.add_parser("upsample")
    u.add_argument("--src", required=True)
    u.add_argument("--L", type=int, required=True)
    u.add_argument("--out", required=True)
    c = sub.add_parser("compress")
    c.add_argument("--run", required=True, help="decay_*.npz of a dense run with snapshots")
    c.add_argument("--L", type=int, required=True)
    c.add_argument("--xi", type=float, required=True)
    c.add_argument("--snaps", type=int, default=4)
    c.add_argument("--label", required=True)
    a = p.parse_args()
    if a.mode == "upsample":
        upsample(a.src, a.L, a.out)
    else:
        compress(a.run, a.L, a.xi, a.snaps, a.label)


if __name__ == "__main__":
    main()
