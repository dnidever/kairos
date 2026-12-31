"""Compare the stage 1 fits: ages, distances, and prediction of held-out clusters.

Run with ``python summarize_stage1.py OUTDIR``.
"""

import glob
import json
import sys

import numpy as np

from prepare_clusters import CLUSTERS

BANDS = ("G", "BP", "RP", "J", "H", "Ks")


def rms_by_band(npz, name):
    """Robust scatter and offset of the residuals of likely single members.

    Parameters
    ----------
    npz : numpy.lib.npyio.NpzFile
        Output of fit_clusters.py.
    name : str
        Cluster name.

    Returns
    -------
    ndarray, shape (6,)
        Median absolute residual (mag) per band, for stars within 0.4 mag of the curve in chi
        square terms (chi2 < 60), so that binaries and outliers count little.
    """
    k = name.replace(" ", "")
    r, ok = npz[k + "_res"], npz[k + "_chi2"] < 60
    return np.nanmedian(np.abs(r[ok]), 0)


def main(outdir):
    """Print the tables.

    Parameters
    ----------
    outdir : str
        Directory with the JSON and NPZ files.
    """
    res = {}
    for f in sorted(glob.glob(f"{outdir}/*.json")):
        r = json.load(open(f))
        res[r["tag"]] = {c["name"]: c for c in r["clusters"]}
        if not all(r["converged"]):
            print("not converged:", r["tag"])
    have = {n for c in res.values() for n in c}
    names = [n for n in CLUSTERS if n in have]
    print(len(res), "fits\n\nFull fits: age (Gyr) and shift of the distance modulus (mag) from the parallax")
    print("%-26s" % "" + "".join("%18s" % n for n in names))
    print("%-26s" % "independent age" + "".join("%18s" % ("%.3f" % 10 ** (CLUSTERS[n][3] - 9) if CLUSTERS[n][3] else "-") for n in names))
    for tag, c in res.items():
        if "_full" in tag:
            print("%-26s" % tag + "".join("%18s" % f"{10 ** (c[n]['phi'][0] - 9):.3f} ({c[n]['phi'][1] - c[n]['prior'][1]:+.3f})" for n in names))
    print("\nHeld-out clusters: age (Gyr) and gain in log likelihood per star over no correction")
    for base in ("parsec", "mist"):
        ref = res.get(f"{base}_none_free_full")
        if ref is None:
            continue
        for v in ("A", "B"):
            for ages in ("free", "li", "all", "six"):
                row, gain, dage = "", [], []
                for n in names:
                    r = res.get(f"{base}_{v}_{ages}_{n.replace(' ', '')}")
                    if r is None:
                        row += "%18s" % "-"
                        continue
                    g = r[n]["lnl_star"] - ref[n]["lnl_star"]
                    gain.append(g)
                    if CLUSTERS[n][3]:
                        dage.append(r[n]["phi"][0] - CLUSTERS[n][3])
                    row += "%18s" % f"{10 ** (r[n]['phi'][0] - 9):.3f} ({g:+.2f})"
                if gain:
                    print("%-26s" % f"{base}_{v}_{ages}" + row + f"   mean gain {np.mean(gain):+.2f}, |dlog age| {np.mean(np.abs(dage)):.3f}")
        print("%-26s" % f"{base}_none" + "".join("%18s" % f"{10 ** (ref[n]['phi'][0] - 9):.3f}" for n in names)
              + f"   |dlog age| {np.mean([abs(ref[n]['phi'][0] - CLUSTERS[n][3]) for n in names if CLUSTERS[n][3]]):.3f}")
    print("\nMedian absolute residual (mmag) along the single-star curve:", " ".join(BANDS))
    for tag in res:
        if "_free_full" in tag or "_li_full" in tag:
            z = np.load(f"{outdir}/{tag}.npz")
            print("%-26s" % tag + "  ".join(n[:4] + " " + "/".join("%.0f" % v for v in 1000 * rms_by_band(z, n)) for n in names))


if __name__ == "__main__":
    main(sys.argv[1])
