"""Summary figures of the 17-cluster fits.

Usage: plot_results.py --root R --mist F --parsec F --bc F --table MANN --fits D --old D --none D --outdir D

Writes cmds.png, heldout_gain.png, ages.png, masses.png and corrections.png.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

BLUE, ORANGE = "#257de0", "#f47230"          # two series, always in this order
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BANDS = ("G", "BP", "RP", "J", "H", "Ks")


def style(ax):
    """Light grid, no top and right frame."""
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def model(a, base, version):
    """Isochrones of one grid with the six bands used in the fits.

    Parameters
    ----------
    a : argparse.Namespace
        Command line options.
    base, version : str
        parsec or mist; none, A or B.

    Returns
    -------
    kairos.Isochrones
    """
    import kairos as ks
    from popjax import BCTable, EEPGrid

    iso = ks.Isochrones(EEPGrid.load(getattr(a, base)), BCTable.load(a.bc), version, native_mags=base == "parsec", min_logage=7.6)
    if base == "parsec":
        # The grid also stores DECam magnitudes
        g = iso.grid
        iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                           g.magnames[:6], dtype=np.float64)
    return iso


def clusters(d, tag):
    """Clusters of one fit, by name."""
    return {c["name"]: c for c in json.load(open(f"{d}/{tag}.json"))["clusters"]}


def single(a, base, name):
    """Uncorrected fit of one cluster on its own."""
    return json.load(open(f"{a.none}/{base}_{name.replace(' ', '')}.json"))


def cmds(a, names=("Pleiades", "Hyades", "Praesepe", "Ruprecht 147", "M67", "NGC 188")):
    """Color-magnitude diagrams with the uncorrected and corrected isochrones (MIST, version A)."""
    d = np.load(f"{a.root}/stage1_corrected.npz")
    c0, c1 = model(a, "mist", "none"), model(a, "mist", "A")
    fit, theta = clusters(a.fits, "mist_A_free_full"), np.load(f"{a.fits}/mist_A_free_full.npz")["theta"]
    fig, axs = plt.subplots(2, 3, figsize=(12, 10.5), sharex=True, sharey=True)
    for ax, n in zip(axs.flat, names):
        style(ax)
        p, q = np.array(fit[n]["phi"]), np.array(single(a, "mist", n)["phi"])
        x, s = d[n + "|x"], d[n + "|sig"]
        ok = (s[:, 1] < 1) & (s[:, 5] < 1)                                  # measured in BP and Ks
        ext = c1.rext * p[3]
        ax.plot((x[:, 1] - x[:, 5] - ext[1] + ext[5])[ok], (x[:, 0] - p[1] - ext[0])[ok], "o", ms=2.6, mew=0, color="#a3a29c",
                label="Stars", rasterized=True)
        for iso, t, r, col, lab in ((c0, np.zeros(0), q, ORANGE, "MIST, uncorrected (own best fit)"), (c1, theta, p, BLUE, "MIST + correction A")):
            m = np.array(iso(r[0], r[2], t)[0])
            m = m + (r[1] - p[1]) + (r[3] - p[3]) * iso.rext                 # same distance and reddening as the stars
            ax.plot(m[:, 1] - m[:, 5], m[:, 0], color=col, lw=2, label=lab)
        ax.set_title(f"{n}   {10 ** (p[0] - 9):.2f} Gyr", fontsize=12, loc="left", color=INK)
    axs[0, 0].set(xlim=(-0.7, 6.3), ylim=(11.5, -3.5))
    fig.legend(*axs[0, 0].get_legend_handles_labels(), frameon=False, fontsize=11, loc="upper left", ncol=3, markerscale=2)
    fig.supxlabel("BP − Ks, dereddened (mag)")
    fig.supylabel("Absolute G (mag)")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(f"{a.outdir}/cmds.png", dpi=130)


def gain(a):
    """Gain of every held-out cluster over its uncorrected fit."""
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 7), sharey=True)
    names = sorted(clusters(a.fits, "mist_A_free_full"), key=lambda n: -clusters(a.fits, "parsec_A_free_full")[n]["phi"][0])
    for ax, base in zip(axs, ("parsec", "mist")):
        style(ax)
        ax.axvline(0, color=MUTED, lw=1.2)
        for v, col, dy in (("A", BLUE, 0.13), ("B", ORANGE, -0.13)):
            g = [clusters(a.fits, f"{base}_{v}_free_{n.replace(' ', '')}")[n]["lnl_star"] - single(a, base, n)["lnl_star"] for n in names]
            ax.plot(g, np.arange(len(names)) + dy, "o", ms=8, color=col, mec="white", mew=1, label=f"Correction {v} (mean {np.mean(g):+.2f})")
        ax.set_title(base.upper(), loc="left", fontsize=12)
        ax.legend(frameon=False, loc="lower right", fontsize=10)
        ax.set_xlabel("Gain in log likelihood per star")
    axs[0].set_yticks(range(len(names)), names)
    axs[0].set_ylabel("Oldest (bottom) to youngest (top)")
    fig.suptitle("Each cluster predicted with a correction fitted to the other 16", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{a.outdir}/heldout_gain.png", dpi=130)


def ages(a):
    """Held-out ages against independent ages."""
    from prepare_clusters import CLUSTERS

    names = sorted((n for n in CLUSTERS if CLUSTERS[n][3]), key=lambda n: CLUSTERS[n][3])
    fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    for ax, base in zip(axs, ("parsec", "mist")):
        style(ax)
        ax.axhline(1, color=MUTED, lw=1.2)
        x = np.arange(len(names))
        r = lambda p, n: 10 ** (p[0] - CLUSTERS[n][3])
        ax.plot(x, [r(single(a, base, n)["phi"], n) for n in names], "D", ms=7, mfc="white", mec=MUTED, mew=1.5, label="Uncorrected")
        for v, col, dx in (("A", BLUE, -0.13), ("B", ORANGE, 0.13)):
            y = [r(clusters(a.fits, f"{base}_{v}_free_{n.replace(' ', '')}")[n]["phi"], n) for n in names]
            ax.plot(x + dx, y, "o", ms=8, color=col, mec="white", mew=1, label=f"Correction {v}")
        ax.set_xticks(x, [f"{n} ({10 ** (CLUSTERS[n][3] - 9):.2g})" for n in names], rotation=45, ha="right")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([0.7, 0.8, 1, 1.25, 1.5, 2, 2.5]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(base.upper(), loc="left", fontsize=12)
    axs[0].set_ylabel("Held-out age / independent age")
    axs[0].legend(frameon=False, loc="upper right")
    fig.supxlabel("Cluster (independent age, Gyr)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{a.outdir}/ages.png", dpi=130)


def masses(a):
    """Model masses of nearby binaries against the measured ones, before and after the change of the binary model."""
    from binary_term import BinaryMasses

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.5), sharex=True, sharey=True)
    for i, base in enumerate(("parsec", "mist")):
        for j, v in enumerate("AB"):
            ax, iso = axs[i, j], model(a, base, v)
            style(ax)
            ax.axhline(0, color=MUTED, lw=1.2)
            ax.axvline(0.7, color=MUTED, lw=1, ls=":")
            for d, col, lab in ((None, None, "Uncorrected"), (a.old, ORANGE, "Old correction"), (a.fits, BLUE, "New correction (faint companions)")):
                t, x, y = np.load(f"{d}/{base}_{v}_free_full.npz")["theta"] if d else np.zeros(iso.ntheta), [], []
                for k in (dict(), dict(mlo=0.12, mhi=0.35)):
                    b = BinaryMasses(iso, a.table, **k)
                    x, y = np.append(x, b.mtot), np.append(y, 100 * np.expm1(b.residuals(t)))
                ax.plot(x, y, "o", ms=7, color=col, mec="white", mew=0.8, label=lab) if d else ax.plot(x, y, "D", ms=6, mfc="none", mec=MUTED, mew=1.2, label=lab, zorder=3)
                x, y = np.array(x), np.array(y)
                print(base, v, lab, " ".join("%g-%g: %+.1f%% (%d)" % (lo, hi, np.median(y[(x >= lo) & (x < hi)]), ((x >= lo) & (x < hi)).sum())
                                             for lo, hi in ((0.2, 0.7), (0.7, 1.0), (1.0, 1.5))))
            ax.set_title(f"{base.upper()}, correction {v}", loc="left", fontsize=12)
            ax.legend(frameon=False, fontsize=9, loc="upper right")
    axs[0, 0].set_ylim(-30, 75)
    fig.supxlabel("Measured total mass of the binary (Msun)")
    fig.supylabel("Model mass − measured mass (%)")
    fig.tight_layout()
    fig.savefig(f"{a.outdir}/masses.png", dpi=130)


def corrections(a, logage=9.0):
    """Main-sequence corrections of version A in every band, at 1 Gyr and solar metallicity."""
    fig, axs = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for base, col in (("parsec", BLUE), ("mist", ORANGE)):
        iso, t = model(a, base, "A"), np.load(f"{a.fits}/{base}_A_free_full.npz")["theta"]
        v, m = iso.base(logage, 0.0)
        mass = 10 ** np.array(v["logMini"])
        dm = np.array(iso(logage, 0.0, t)[0]) - np.array(m)
        use = (np.arange(len(mass)) <= 200) & (mass > 0.35) & (mass < 1.6)
        for k, ax in enumerate(axs.flat):
            ax.plot(mass[use], dm[use, k], color=col, lw=2, label=base.upper())
    for k, ax in enumerate(axs.flat):
        style(ax)
        ax.axhline(0, color=MUTED, lw=1.2)
        ax.set_title(BANDS[k], loc="left", fontsize=12)
    axs[0, 0].invert_yaxis()
    axs[0, 0].legend(frameon=False)
    fig.supxlabel("Initial mass (Msun)")
    fig.supylabel("Correction A (mag); up = brighter")
    fig.tight_layout()
    fig.savefig(f"{a.outdir}/corrections.png", dpi=130)


def main():
    """Draw all figures."""
    ap = argparse.ArgumentParser()
    for k in ("root", "mist", "parsec", "bc", "table", "fits", "old", "none", "outdir"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for f in (gain, ages, masses, corrections, cmds):
        f(a)
        print("drew", f.__name__, flush=True)


if __name__ == "__main__":
    main()
