"""Static compression of dense fields over a ladder of head sizes and bond caps.

Shared by the two representation tests (rank_resolution.py, velocity_compression.py).
For every (N, chi) the field is compressed with a uniform bond cap and no
tolerance, as in the evolution runs, and the following is recorded:

  rho          parameters of the plain truncation / 4^L
  l2_plain     relative L2 error of the plain truncation (best rank-chi)
  var_plain    variance of the plain truncation / variance of the field
  l2_proj      relative L2 error after projecting onto the mass and norm of the
               field (the budget rule applied to one compression; for the norm it
               is the renormalisation of the compression paper)
  rho_proj     parameters of the projected field (one extra bond)
  sf_proj      S_2, S_4, S_6 of the projected field at the separations r_sf
  spec_plain   shell-summed variance spectrum of the plain truncation

and, per head size, the bond profile the field needs at the probe accuracies of
run_decaying_cellular.EPS_PROBE (amplitude tolerances).

A configuration is skipped when chi reaches the largest geometric bond of the
chain (the compression is then lossless) or when rho exceeds rho_max.
"""
import time

import numpy as np
import torch

import hybrid_evolve as hev
import hybrid_ops as ho
import kraichnan as kr
import run_decaying_cellular as rdc
import run_kraichnan as rk

CHI_LADDER = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)


def params_of(L: int, N: int, chi: int) -> int:
    """Parameter count of a hybrid TT whose every bond is min(chi, geometric bound)."""
    b = np.minimum(rdc.geometric_bond_bounds(L, N), chi)
    b = np.append(b, 1)
    return int(2 ** N * b[0] + 2 * np.sum(b[:-1] * b[1:]))


def ladder(L: int, N: int, chis=CHI_LADDER, rho_max: float = 1.0):
    """Bond caps that are lossy and do not cost more than rho_max dense fields."""
    cap = int(rdc.geometric_bond_bounds(L, N).max())
    return [c for c in chis if c < cap and params_of(L, N, c) <= rho_max * 4 ** L]


def spectrum(f: np.ndarray) -> np.ndarray:
    return kr.shell_average(rk.power(f))[1]


def reference_stats(f: np.ndarray, r_sf: np.ndarray) -> dict:
    return dict(variance=float(f.var()), sf=rk.increment_stats(f, r_sf)["sf"],
                spec=spectrum(f))


def intrinsic(f: np.ndarray, L: int, Ns) -> dict:
    """Bond profile and parameter count at each probe accuracy, per head size."""
    out = {}
    for N in Ns:
        t0 = time.time()
        r = rdc.intrinsic_ranks(f, L, N)
        for k, v in r.items():
            out[f"N{N}_{k}"] = v
        print(f"    intrinsic N={N:2d}: " + "  ".join(
            f"eps={e:g} chi={int(np.max(r[f'intrinsic_bonds_{e:g}']))} "
            f"rho={r[f'intrinsic_params_{e:g}'] / 4 ** L:.3f}" for e in rdc.EPS_PROBE)
              + f"  ({time.time() - t0:.0f}s)", flush=True)
    return out


def sweep(f: np.ndarray, L: int, Ns, chis=CHI_LADDER, rho_max: float = 1.0,
          r_sf: np.ndarray = None, tag: str = "") -> dict:
    """Compress f at every (N, chi) of the ladder; one row per configuration."""
    if r_sf is None:
        r_sf = rk.separations(2 ** L)
    tf = torch.from_numpy(np.ascontiguousarray(f))
    nrm = float(np.linalg.norm(f))
    var = float(f.var())
    total, sq = float(f.sum()), float((f ** 2).sum())
    rows = []
    for N in Ns:
        for chi in ladder(L, N, chis, rho_max):
            t0 = time.time()
            h = ho.field_to_hybrid(tf, L, N, bd_first=chi, bd_remaining=chi)
            fp = ho.hybrid_to_field(h, L).numpy()
            hq = hev.project_invariants(h, L, N, total, sq)[0]
            fq = ho.hybrid_to_field(hq, L).numpy()
            row = dict(N=N, chi=chi,
                       rho=ho.num_params(h) / 4 ** L,
                       rho_proj=ho.num_params(hq) / 4 ** L,
                       l2_plain=float(np.linalg.norm(fp - f) / nrm),
                       l2_proj=float(np.linalg.norm(fq - f) / nrm),
                       var_plain=float(fp.var() / var),
                       sf_proj=rk.increment_stats(fq, r_sf)["sf"],
                       spec_plain=spectrum(fp),
                       wall=time.time() - t0)
            rows.append(row)
            print(f"  {tag} N={N:2d} chi={chi:4d} rho={row['rho']:.4f} "
                  f"l2={row['l2_plain']:.3e} l2_proj={row['l2_proj']:.3e} "
                  f"var={row['var_plain']:.4f} ({row['wall']:.1f}s)", flush=True)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {}
