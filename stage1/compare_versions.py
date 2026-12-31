"""Compare versions A and B on held-out clusters, against single-cluster uncorrected fits.

Usage: compare_versions.py FITS NONE   (output folders of fit_clusters.py and uncorrected.py)
"""

import glob
import json
import os
import sys

import numpy as np

from prepare_clusters import CLUSTERS

YOUNG = ("Alpha Per", "Blanco 1", "Pleiades", "NGC 2516", "NGC 3532")
OLD = ("NGC 2420", "NGC 6819", "Ruprecht 147", "M67", "NGC 6253", "NGC 188")


def main(fits, none):
    """Print held-out ages and gains, age errors, and PARSEC minus MIST ages.

    Parameters
    ----------
    fits, none : str
        Folders with the joint fits and the uncorrected single-cluster fits.
    """
    res = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{fits}/*.json")}
    print(len(res), "fits; not converged:", [t for t, d in res.items() if not all(d["converged"])])
    for t in sorted(res):
        if "_full" in t:
            print("%-30s objective %.1f" % (t, res[t]["objective"]))
    get = lambda t, n: [c for c in res[t]["clusters"] if c["name"] == n][0]
    ages, names = {}, list(CLUSTERS)
    for base in ("parsec", "mist"):
        ref = {n: json.load(open(f"{none}/{base}_{n.replace(' ', '')}.json")) for n in names}
        held = {v: {n: get(f"{base}_{v}_free_{n.replace(' ', '')}", n) for n in names} for v in "AB"}
        ages[base] = {"none": ref, **held}
        ages[base]["fullA"], ages[base]["fullB"] = ({n: get(f"{base}_{v}_free_full", n) for n in names} for v in "AB")
        print(f"\n{base}: independent age | none | A held out (gain) | B held out (gain) | A, B all fitted   [Gyr; ln L per star]")
        gyr = lambda r: 10 ** (r["phi"][0] - 9)
        gain = {v: {n: held[v][n]["lnl_star"] - ref[n]["lnl_star"] for n in names} for v in "AB"}
        for n in sorted(names, key=lambda n: held["A"][n]["phi"][0]):
            a = CLUSTERS[n][3]
            print("%-13s %6s | %6.3f | %6.3f (%+.2f) | %6.3f (%+.2f) | %6.3f %6.3f" % (
                n, "%.3f" % 10 ** (a - 9) if a else "-", gyr(ref[n]), gyr(held["A"][n]), gain["A"][n], gyr(held["B"][n]), gain["B"][n],
                gyr(ages[base]["fullA"][n]), gyr(ages[base]["fullB"][n])))
        for v in "AB":
            g = gain[v]
            mid = [n for n in names if n not in YOUNG + OLD]
            print(f"  {v} mean gain %+.3f (young %+.2f, middle %+.2f, old %+.2f); below zero: %s" % (
                np.mean(list(g.values())), *(np.mean([g[n] for n in w]) for w in (YOUNG, mid, OLD)), [n for n in names if g[n] < 0]))
        d = np.array([gain["A"][n] - gain["B"][n] for n in names])
        print("  A minus B: mean %+.3f +- %.3f, A better in %d of %d" % (d.mean(), d.std(ddof=1) / len(d) ** 0.5, (d > 0).sum(), len(d)))
        ind = [n for n in names if CLUSTERS[n][3]]
        for v in ("none", "A", "B", "fullA", "fullB"):
            e = np.array([ages[base][v][n]["phi"][0] - CLUSTERS[n][3] for n in ind])
            w = np.array([n not in ("Pleiades", "Hyades") for n in ind])
            print("  %-5s |dlog age| mean %.3f median %.3f, mean offset %+.3f; without Pleiades and Hyades %.3f; largest %s %+.2f" % (
                v, abs(e).mean(), np.median(abs(e)), e.mean(), abs(e[w]).mean(), ind[np.argmax(abs(e))], e[np.argmax(abs(e))]))
    print("\nPARSEC minus MIST log age")
    for v in ("none", "fullA", "fullB"):
        d = np.array([ages["parsec"][v][n]["phi"][0] - ages["mist"][v][n]["phi"][0] for n in names])
        print("  %-5s mean |d| %.3f, median |d| %.3f, mean %+.3f" % (v, abs(d).mean(), np.median(abs(d)), d.mean()), dict(zip(names, d.round(2).tolist())))
    for base in ("parsec", "mist"):
        for v in "AB":
            f, a, r = ({c["name"]: c["phi"][0] for c in res[f"{base}_{v}_{k}"]["clusters"]} for k in ("free_full", "all_full", "free_full_rawplx"))
            print(f"{base} {v} largest change of log age: with independent ages %.3f, with raw parallaxes %.3f" % (
                max(abs(a[n] - f[n]) for n in names), max(abs(r[n] - f[n]) for n in names)))


if __name__ == "__main__":
    main(*sys.argv[1:3])
