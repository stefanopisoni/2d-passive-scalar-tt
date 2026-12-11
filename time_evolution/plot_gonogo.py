"""Figures and summary tables of the three go/no-go tests (cluster/submit_gonogo.slurm).

  gonogo_timestep.png  time-step error of SSPRK3 and Crank-Nicolson against a
                       reference at a quarter of the production step
  gonogo_velocity.png  error against parameter fraction for the DNS
                       streamfunction, velocity, vorticity and scalar
  gonogo_rank.png      bond dimension and parameter fraction a stationary
                       Kraichnan field needs at fixed error, 256^2 to 2048^2

All errors of the compression tests are global relative L2 errors of a plain
truncation at a uniform bond cap chi (compression_sweep.sweep). The fraction rho
is parameters over n^2; for each target the head size N with the smallest rho
is taken.

    PSCALAR_RESULTS=<pscalar_runs/results> python plot_gonogo.py
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("PSCALAR_RESULTS", os.path.join(_HERE, "results"))
FIGS = os.environ.get("PSCALAR_FIGS", os.path.join(_HERE, "figures"))
TARGETS = (1e-1, 3e-2, 1e-2)
XI_NAME = {"2": r"$\xi=2$", "43": r"$\xi=4/3$"}
CASE_COLOR = {"K8_xi2": "#1f77b4", "K9_xi2": "#0b3c6e", "K8_xi43": "#ff7f0e",
              "K9_xi43": "#a34a00", "C8": "#2ca02c", "C9": "#145a14"}
FIELD_COLOR = {"psi": "#2ca02c", "ux": "#1f77b4", "uy": "#6baed6", "omega": "#d62728",
               "theta": "#7f7f7f"}
FIELD_NAME = {"psi": r"$\psi$", "ux": r"$u_x$", "uy": r"$u_y$", "omega": r"$\omega$",
              "theta": r"$\theta$"}
L_COLOR = {8: "#9ecae1", 9: "#4292c6", 10: "#08519c", 11: "#08306b", 12: "#000000"}

plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.fontsize": 7})


def needed(x, err, target):
    """Smallest x at which err falls to target, interpolated in log-log; nan if never."""
    o = np.argsort(x)
    x, err = np.asarray(x, float)[o], np.asarray(err, float)[o]
    ok = np.nonzero(err <= target)[0]
    if ok.size == 0:
        return np.nan
    i = ok[0]
    if i == 0:
        return x[0]
    lx, le = np.log(x[i - 1:i + 1]), np.log(err[i - 1:i + 1])
    return float(np.exp(lx[0] + (np.log(target) - le[0]) * (lx[1] - lx[0]) / (le[1] - le[0])))


def envelope(rho, err):
    """Lower envelope of err over rho: the best error reachable at each budget."""
    o = np.argsort(rho)
    r, e = np.asarray(rho)[o], np.minimum.accumulate(np.asarray(err)[o])
    return r, e


def best_rho(N, chi, rho, err, target):
    """rho at which err reaches target, minimised over the head size."""
    vals = [needed(rho[N == n], err[N == n], target) for n in np.unique(N)]
    vals = [v for v in vals if np.isfinite(v)]
    return min(vals) if vals else np.nan


def chi_at(N, chi, err, target, n=0):
    return needed(chi[N == n], err[N == n], target)


# --------------------------------------------------------------------------
# 1. time step
# --------------------------------------------------------------------------
def timestep():
    runs = {}
    for f in sorted(glob.glob(os.path.join(RESULTS, "timestep", "ts_TS*.npz"))):
        tag = os.path.basename(f)[5:-4]           # K8_xi2, C9, ...
        runs[tag] = np.load(f, allow_pickle=False)
    if not runs:
        return
    print("\n== time step: L2 at T, and second-half means relative to the reference")
    print(f"{'case':8s} {'variant':10s} {'Cmax':>6s} {'steps/prod':>10s} {'L2(T)':>9s} "
          f"{'var':>8s} {'chi5':>8s} {'F(1)':>8s} {'F(8)':>8s}")
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2))
    for tag, a in runs.items():
        names, scheme, cmax = a["names"], a["scheme"], a["cmax"]
        half = a["t"] >= a["t"][-1] / 2
        mean = {k: np.nanmean(a[k][:, half], axis=1) for k in ("var", "chi5", "flat")}
        rel = {k: mean[k] / mean[k][0] for k in mean}
        l2 = a["l2"][:, -1]
        prod = int(np.nonzero(names == "prod")[0][0])
        for j, nm in enumerate(names):
            print(f"{tag:8s} {nm:10s} {cmax[j]:6.2f} {a['nsub'][j] / a['nsub'][prod]:10.3f} "
                  f"{l2[j]:9.2e} {rel['var'][j]:8.4f} {rel['chi5'][j]:8.4f} "
                  f"{rel['flat'][j, 0]:8.4f} {rel['flat'][j, -1]:8.4f}")
        col = CASE_COLOR.get(tag, "k")
        kra = tag.startswith("K")
        n = 2 ** int(re.findall(r"\d+", tag)[0])
        lab = f"{n}$^2$" + (f" {XI_NAME[tag.split('_xi')[1]]}" if kra else " cellular")
        for sch, ls, mk in (("ssprk3", "-", "o"), ("cn", "--", "s")):
            sel = (scheme == sch) & (names != "ref")
            o = np.argsort(cmax[sel])
            x = cmax[sel][o]
            axs[0, 0 if kra else 2].loglog(x, l2[sel][o], ls, marker=mk, ms=3, color=col,
                                          label=lab if sch == "ssprk3" else None)
            if kra:
                axs[0, 1].semilogx(x, 100 * (rel["chi5"][sel][o] - 1), ls, marker=mk, ms=3,
                                   color=col)
                axs[1, 0].semilogx(x, 100 * (rel["flat"][sel][o][:, 0] - 1), ls, marker=mk,
                                   ms=3, color=col)
        if tag in ("K9_xi2", "K9_xi43") and np.ndim(a["spec"]) == 2:
            ax = axs[1, 1 if tag == "K9_xi2" else 2]
            k = np.arange(a["spec"].shape[1])
            for j, nm in enumerate(names):
                if nm in ("ref", "ssp_C0.5"):
                    continue
                if nm == "prod" or nm.startswith("ssp") or nm in ("cn_C1", "cn_C4", "cn_C16",
                                                                   "cn_Cinf"):
                    c = plt.cm.viridis(min(np.log2(max(cmax[j], 0.5)) + 1, 6.5) / 6.5)
                    ax.semilogx(k[1:], a["spec"][j, 1:] / a["spec"][0, 1:],
                                "--" if scheme[j] == "cn" else "-", color=c, lw=1,
                                label=f"{nm} (C={cmax[j]:.2g})")
            ax.axhline(1, color="k", lw=0.6)
            ax.set_ylim(0.6, 1.4)
            ax.set_xlabel("k")
            ax.set_ylabel(r"$E(k)/E_{\rm ref}(k)$, second half")
            ax.set_title(f"512$^2$ {XI_NAME[tag.split('_xi')[1]]}: spectrum")
            ax.legend(fontsize=5.5, ncol=2)
    for ax in (axs[0, 0], axs[0, 2]):
        ax.set_xlabel(r"Courant number $C_{\max}$")
        ax.set_ylabel(r"relative $L^2$ error at $T$")
    axs[0, 0].set_title("Kraichnan, T = 10 (solid SSPRK3, dashed CN)")
    axs[0, 2].set_title("decaying cellular, T = 8")
    axs[0, 1].set_xlabel(r"$C_{\max}$")
    axs[0, 1].set_ylabel(r"$\chi_\theta/\chi_{\theta,\rm ref}-1$ (%)")
    axs[0, 1].set_title("Kraichnan: scalar dissipation")
    axs[1, 0].set_xlabel(r"$C_{\max}$")
    axs[1, 0].set_ylabel(r"$F(r{=}dx)/F_{\rm ref}-1$ (%)")
    axs[1, 0].set_title("Kraichnan: flatness of grid-scale increments")
    for ax in (axs[0, 1], axs[1, 0]):
        ax.axhline(0, color="k", lw=0.6)
    axs[0, 0].legend()
    axs[0, 2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "gonogo_timestep.png"))
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. velocity compression
# --------------------------------------------------------------------------
def velocity():
    runs = {}
    for f in sorted(glob.glob(os.path.join(RESULTS, "velocity_compression", "vc_VC*.npz"))):
        d = np.load(f, allow_pickle=False)
        runs[int(d["L"])] = d
    if not runs:
        return
    print("\n== DNS fields: rho (best head) at global L2 targets; intrinsic chi, rho at eps=1e-2")
    print(f"{'n':>5s} {'field':6s} " + " ".join(f"rho@{t:g}".rjust(9) for t in TARGETS)
          + f" {'chi@1e-2,N0':>12s} {'chi(eps)':>9s} {'rho(eps)':>9s}")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    summary = {}
    for L, d in runs.items():
        for fld in d["fields"]:
            g = lambda k: d[f"{fld}_{k}"]   # noqa: E731
            N, chi, rho, err = g("N"), g("chi"), g("rho"), g("l2_plain")
            rt = [best_rho(N, chi, rho, err, t) for t in TARGETS]
            heads = [int(h) for h in d["heads"]]
            ip = min(float(d[f"{fld}_N{h}_intrinsic_params_0.01"]) for h in heads) / 4 ** L
            ic = int(np.max(d[f"{fld}_N0_intrinsic_bonds_0.01"]))
            summary[(L, str(fld))] = ip
            print(f"{2 ** L:5d} {fld:6s} " + " ".join(f"{v:9.3g}" for v in rt)
                  + f" {chi_at(N, chi, err, 1e-2):12.4g} {ic:9d} {ip:9.3f}")
            r, e = envelope(rho, err)
            if L == 10:
                axs[0].loglog(r, e, "-", color=FIELD_COLOR[str(fld)], label=FIELD_NAME[str(fld)])
            elif L == 9 and fld != "theta":
                axs[0].loglog(r, e, ":", color=FIELD_COLOR[str(fld)])
            if fld == "theta":
                axs[1].loglog(r, e, "-", color=L_COLOR[L], label=f"{2 ** L}$^2$")
    for fld in FIELD_NAME:
        Ls = sorted(L for (L, f) in summary if f == fld)
        if Ls:
            axs[2].semilogy([2 ** L for L in Ls], [summary[(L, fld)] for L in Ls], "o-",
                            color=FIELD_COLOR[fld], label=FIELD_NAME[fld])
    axs[2].set_xscale("log", base=2)
    axs[2].axhline(1, color="k", lw=0.7)
    axs[0].set_title("DNS fields at 1024$^2$ (dotted: 512$^2$)")
    axs[1].set_title(r"DNS scalar $\theta$, spectrally coarsened")
    for ax in axs[:2]:
        ax.set_xlabel(r"parameter fraction $\rho$")
        ax.set_ylabel(r"relative $L^2$ error")
        ax.axhline(1e-2, color="k", ls=":", lw=0.7)
        ax.legend()
    axs[2].set_xlabel("grid n")
    axs[2].set_ylabel(r"$\rho$ at SVD tolerance $\varepsilon=10^{-2}$ (best N)")
    axs[2].set_title("intrinsic parameter fraction")
    axs[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "gonogo_velocity.png"))
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. rank against resolution
# --------------------------------------------------------------------------
def rank():
    runs = {}
    for f in sorted(glob.glob(os.path.join(RESULTS, "rank_resolution", "rr_RR*.npz"))):
        m = re.search(r"rr_RR(\d+)_xi(\d+)\.npz", f)
        runs[(int(m.group(1)), m.group(2))] = np.load(f, allow_pickle=False)
    if not runs:
        return
    print("\n== Kraichnan stationary fields: chi (N=0) and rho (best head) at global L2 targets,"
          " mean [min, max] over snapshots")
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
    table = {}
    for (L, xt), d in sorted(runs.items()):
        ns = int(d["n_snaps"])
        chis = np.array([[chi_at(d[f"s{s}_N"], d[f"s{s}_chi"], d[f"s{s}_l2_plain"], t)
                          for t in TARGETS] for s in range(ns)])
        rhos = np.array([[best_rho(d[f"s{s}_N"], d[f"s{s}_chi"], d[f"s{s}_rho"],
                                   d[f"s{s}_l2_plain"], t) for t in TARGETS] for s in range(ns)])
        table[(L, xt)] = (chis, rhos)
        ic = int(np.max(d["s0_N0_intrinsic_bonds_0.01"]))
        print(f"{2 ** L:5d} {XI_NAME[xt]:10s} snaps={ns} "
              + "  ".join(f"L2={t:g}: chi {np.nanmean(chis[:, i]):5.0f} "
                          f"[{np.nanmin(chis[:, i]):.0f},{np.nanmax(chis[:, i]):.0f}] "
                          f"rho {np.nanmean(rhos[:, i]):.3f}" for i, t in enumerate(TARGETS))
              + f"  intrinsic chi(eps=1e-2) s0={ic}")
        ax = axs[2 if xt == "2" else 3]
        for s in range(ns):
            r, e = envelope(d[f"s{s}_rho"], d[f"s{s}_l2_plain"])
            ax.loglog(r, e, "-", color=L_COLOR[L], lw=0.8, alpha=0.8,
                      label=f"{2 ** L}$^2$" if s == 0 else None)
    for xt, ls, mk in (("2", "-", "o"), ("43", "--", "s")):
        Ls = sorted(L for (L, x) in table if x == xt)
        n = np.array([2 ** L for L in Ls])
        for i, t in enumerate(TARGETS):
            c = plt.cm.plasma(0.15 + 0.3 * i)
            for j, ax in enumerate(axs[:2]):
                v = np.array([table[(L, xt)][j][:, i] for L in Ls])
                mu = np.nanmean(v, axis=1)
                err = np.vstack([mu - np.nanmin(v, axis=1), np.nanmax(v, axis=1) - mu])
                ax.errorbar(n, mu, yerr=err, fmt=ls, marker=mk, ms=3, color=c, capsize=2,
                            label=f"{XI_NAME[xt]}, $L^2={t:g}$")
    n0 = np.array([256, 2048])
    axs[0].loglog(n0, 30 * n0 / 256, "k:", lw=0.7, label=r"$\propto n$")
    axs[0].set_xscale("log", base=2)
    axs[0].set_yscale("log")
    axs[0].set_title(r"bond cap needed, $N=0$")
    axs[0].set_ylabel(r"$\chi$")
    axs[1].set_xscale("log", base=2)
    axs[1].set_yscale("log")
    axs[1].set_title(r"parameter fraction needed (best $N$)")
    axs[1].set_ylabel(r"$\rho$")
    for ax in axs[:2]:
        ax.set_xlabel("grid n")
        ax.legend(fontsize=5.5, ncol=2)
    for ax, xt in ((axs[2], "2"), (axs[3], "43")):
        ax.set_title(f"Kraichnan {XI_NAME[xt]}: 4 snapshots per grid")
        ax.set_xlabel(r"parameter fraction $\rho$")
        ax.set_ylabel(r"relative $L^2$ error")
        ax.axhline(1e-2, color="k", ls=":", lw=0.7)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "gonogo_rank.png"))
    plt.close(fig)
    return table


# --------------------------------------------------------------------------
# 4. cost of a run: substep time at the chi the rank test asks for
# --------------------------------------------------------------------------
def loglog_at(x, y, x0):
    """y(x0) by log-log interpolation; beyond the data, the slope of the last two points."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    if len(lx) == 1:
        return float(np.exp(ly[0])), x0 > x[0]
    if x0 <= x[-1]:
        return float(np.exp(np.interp(np.log(x0), lx, ly))), False
    s = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2])
    return float(np.exp(ly[-1] + s * (np.log(x0) - lx[-1]))), True


def cost(table):
    runs = {}
    for f in sorted(glob.glob(os.path.join(RESULTS, "step_cost", "sc_L*_N*.npz"))):
        d = np.load(f, allow_pickle=False)
        if "chi" in d:
            runs[(int(d["L"]), int(d["N"]))] = d
    if not runs:
        return
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for (L, N), d in sorted(runs.items()):
        c = L_COLOR.get(L, "k")
        axs[0].loglog(d["chi"], d["t_step"], "-" if N == 0 else "--", marker="o", ms=3,
                      color=c, label=f"{2 ** L}$^2$, N={N}")
        if N == 0:
            axs[0].axhline(float(d["t_dense"]), color=c, ls=":", lw=0.8)
    axs[0].set_xticks([16, 32, 64, 128, 256, 512], ["16", "32", "64", "128", "256", "512"])
    axs[0].xaxis.set_minor_formatter(plt.NullFormatter())
    axs[0].set_xlabel(r"bond cap $\chi$")
    axs[0].set_ylabel("wall time per SSPRK3 substep (s)")
    axs[0].set_title("substep cost, 1 thread (dotted: dense)")
    axs[0].legend(fontsize=6)

    # chi needed at each grid: measured where the rank test has the grid, else
    # extrapolated from the last three grids (linear in log chi against L)
    print("\n== projected wall time per unit simulated time, N=0 (x: extrapolated)")
    print(f"{'n':>5s} {'xi':>4s} {'L2':>5s} {'chi':>6s} {'t_sub(s)':>9s} {'sub/time':>9s} "
          f"{'TT h/time':>10s} {'dense h/time':>12s} {'TT/dense':>9s}")
    for k, (xt, ax) in enumerate((("2", axs[1]), ("43", axs[2]))):
        Lr = sorted(L for (L, x) in table if x == xt)
        for i, t in enumerate(TARGETS):
            col = plt.cm.plasma(0.15 + 0.3 * i)
            xs, ys, ext = [], [], []
            for L in sorted({L for (L, N) in runs if N == 0 and L >= 10}):
                d = runs[(L, 0)]
                per_time = float(d[f"xi{xt}_per_time"])
                if L in Lr:
                    chi, x1 = float(np.nanmean(table[(L, xt)][0][:, i])), False
                else:
                    use = Lr[-3:]
                    mu = [np.log(np.nanmean(table[(l, xt)][0][:, i])) for l in use]
                    chi, x1 = float(np.exp(np.polyval(np.polyfit(use, mu, 1), L))), True
                ts, x2 = loglog_at(d["chi"], d["t_step"], chi)
                tt_h, dn_h = ts * per_time / 3600, float(d["t_dense"]) * per_time / 3600
                xs.append(2 ** L)
                ys.append(tt_h)
                ext.append(x1 or x2)
                print(f"{2 ** L:5d} {xt:>4s} {t:5.2g} {chi:6.0f}{'x' if x1 else ' '} "
                      f"{ts:9.3g}{'x' if x2 else ' '} {per_time:9.0f} {tt_h:10.3g} "
                      f"{dn_h:12.3g} {tt_h / dn_h:9.0f}")
                if i == 0:
                    ax.plot(2 ** L, dn_h, "k_", ms=12, mew=2,
                            label="dense" if L == 10 else None)
            ax.plot(xs, ys, "-", color=col, label=f"TT, $L^2={t:g}$")
            for x, y, e in zip(xs, ys, ext):
                ax.plot(x, y, "o", color=col, mfc="white" if e else col, ms=4)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("grid n")
        ax.set_ylabel("wall hours per unit simulated time")
        ax.set_title(f"Kraichnan {XI_NAME[xt]}, N=0 (open: extrapolated)")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "gonogo_cost.png"))
    plt.close(fig)


def main():
    os.makedirs(FIGS, exist_ok=True)
    timestep()
    velocity()
    table = rank()
    if table:
        cost(table)
    print(f"\nfigures in {FIGS}")


if __name__ == "__main__":
    main()
