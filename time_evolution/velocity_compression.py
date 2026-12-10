"""DNS velocity and vorticity in the hybrid TT: can they be stored cheaply enough
for a TT Navier-Stokes solver to make sense?

In a Navier-Stokes solver the velocity (or the vorticity) is the evolved field.
If it needs a large fraction of the dense parameter count at the accuracy a
solver requires, a TT solver costs more than a dense one. This test maps error
against parameters for the streamfunction psi, the velocity components
u_x = d_y psi and u_y = -d_x psi, and the vorticity omega = -lap psi, with the
DNS scalar theta of the same snapshot as the reference field of the paper.

Inputs (all spectral, on the periodic 2 pi box):
  --psi    streamfunction already coarsened to 2^L (results/psi_dns_L{9,10}.npy,
           obtained from vx_real/vy_real.00059 at 4096^2 by inverting the
           vorticity and truncating the spectrum)
  --vx/--vy  the raw 4096^2 velocity files, from which psi is rebuilt and
           coarsened to any grid (needs the DNS data drive)
  --theta  the raw 4096^2 scalar theta.00059, coarsened spectrally

    python velocity_compression.py --L 9 --psi psi_dns_L9.npy --theta theta.00059
    python velocity_compression.py --L 11 --theta theta.00059      # scalar only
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
import rank_resolution as rr  # noqa: E402
import run_kraichnan as rk  # noqa: E402

RESULTS = os.path.join(os.environ.get("PSCALAR_RESULTS", os.path.join(_HERE, "results")),
                       "velocity_compression")
HEADS = {9: (0, 8, 10, 12), 10: (0, 8, 10, 12, 14), 11: (0, 10, 12, 14, 16),
         12: (0, 10, 12, 14, 16)}


def read_theta(path):
    """theta.NNNNN: Fortran record of 4096^2 float64 (as in figure1.read_config)."""
    a = np.fromfile(path, dtype=np.float32)[1:-1].reshape(4096, -1).view(np.float64)
    return np.ascontiguousarray(a)


def read_velocity(path):
    """vx_real/vy_real.NNNNN: 4096 x 4098 float64 records, the last two columns padding."""
    a = np.fromfile(path, dtype=np.float32)[1:-1].reshape(4096, -1).view(np.float64)
    return np.ascontiguousarray(a[:, :-2])


def wavenumbers(n):
    k = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="xy")   # KX varies along columns = x
    return KX, KY


def psi_from_velocity(vx, vy):
    KX, KY = wavenumbers(vx.shape[0])
    K2 = KX ** 2 + KY ** 2
    K2[0, 0] = 1.0
    om = 1j * KX * np.fft.fft2(vy) - 1j * KY * np.fft.fft2(vx)
    ph = om / K2
    ph[0, 0] = 0.0
    return np.real(np.fft.ifft2(ph))


def fields_from_psi(psi):
    KX, KY = wavenumbers(psi.shape[0])
    ph = np.fft.fft2(psi)
    return dict(psi=psi,
                ux=np.real(np.fft.ifft2(1j * KY * ph)),
                uy=np.real(np.fft.ifft2(-1j * KX * ph)),
                omega=np.real(np.fft.ifft2((KX ** 2 + KY ** 2) * ph)))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--psi", default=None)
    p.add_argument("--vx", default=None)
    p.add_argument("--vy", default=None)
    p.add_argument("--theta", default=None)
    p.add_argument("--rho-max", type=float, default=1.0)
    p.add_argument("--label", default=None)
    a = p.parse_args()
    L, n = a.L, 2 ** a.L
    label = a.label or f"VC{L}"

    fields = {}
    if a.psi:
        psi = np.load(a.psi)
        if psi.shape != (n, n):
            raise SystemExit(f"{a.psi} is {psi.shape}, expected {n}^2")
        fields.update(fields_from_psi(psi))
    elif a.vx and a.vy:
        psi = psi_from_velocity(read_velocity(a.vx), read_velocity(a.vy))
        fields.update(fields_from_psi(rr.spectral_resample(psi, n)))
    if a.theta:
        fields["theta"] = rr.spectral_resample(read_theta(a.theta), n)
    if not fields:
        raise SystemExit("nothing to compress: pass --psi, --vx/--vy or --theta")

    r_sf = rk.separations(n)
    out = dict(L=L, heads=np.array(HEADS[L]), chi_ladder=np.array(cs.CHI_LADDER),
               r_sf=r_sf, fields=np.array(sorted(fields)), label=label,
               rho_max=a.rho_max)
    path = os.path.join(RESULTS, f"vc_{label}.npz")
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.time()
    for name in sorted(fields):
        f = fields[name]
        print(f"[{label}] {name}: rms {f.std():.4g}, mean {f.mean():.3g}", flush=True)
        for k, v in cs.reference_stats(f, r_sf).items():
            out[f"{name}_ref_{k}"] = v
        for k, v in cs.intrinsic(f, L, HEADS[L]).items():
            out[f"{name}_{k}"] = v
        for k, v in cs.sweep(f, L, HEADS[L], rho_max=a.rho_max, r_sf=r_sf,
                             tag=f"[{label} {name}]").items():
            out[f"{name}_{k}"] = v
        np.savez_compressed(path, **out)
    print(f"[{label}] done in {time.time() - t0:.0f}s -> {path}")


if __name__ == "__main__":
    main()
