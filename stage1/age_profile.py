"""How firmly do the data set each cluster's age?  Objective versus age for one finished fit.

The correction is held at the joint solution (as for a held-out cluster) and the other cluster
parameters are refitted at every age.  This shows separate minima and the width of each; it
leaves out the extra freedom from the correction changing with the age.

Usage: age_profile.py BASE VERSION AGES HOLD --root R --mist F --parsec F --bc F --outdir D
"""

import argparse
import json

import numpy as np

import kairos as ks
from options import add_binary_options, binary_kw
from popjax import BCTable, EEPGrid
from prepare_clusters import CLUSTERS


def main():
    """Print the penalized -log likelihood above the minimum on a grid of ages."""
    ap = argparse.ArgumentParser()
    for k in ("base", "version", "ages", "hold"):
        ap.add_argument(k)
    for k in ("root", "mist", "parsec", "bc", "outdir"):
        ap.add_argument("--" + k, required=True)
    add_binary_options(ap)
    a = ap.parse_args()
    tag = "_".join([a.base, a.version, a.ages, a.hold])
    res = {c["name"]: c for c in json.load(open(f"{a.outdir}/{tag}.json"))["clusters"]}
    theta = np.load(f"{a.outdir}/{tag}.npz")["theta"]
    iso = ks.Isochrones(EEPGrid.load(getattr(a, a.base)), BCTable.load(a.bc), a.version, native_mags=a.base == "parsec",
                        min_logage=7.6)
    if a.base == "parsec":
        g = iso.grid
        iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                           g.magnames[:6], dtype=np.float64)
    d = np.load(f"{a.root}/stage1_corrected.npz")
    print(tag)
    for n in CLUSTERS:
        c = {k.split("|")[1]: (d[k][()] if d[k].ndim == 0 else d[k]) for k in d.files if k.startswith(n + "|")}
        phi = np.array(res[n]["phi"])
        f, ages = [], phi[0] + np.arange(-0.16, 0.161, 0.02)
        for x in ages:
            p, s = c["prior"].copy(), c["psig"].copy()
            p[0], s[0] = x, 1e-4
            p[2], s[2] = phi[2], 0.005                       # the joint fit ties [M/H] together
            j = ks.JointFit(iso, [dict(c, prior=p, psig=s)], **binary_kw(a))
            q = phi.copy()
            q[0] = x
            f.append(j.solve(q[None], theta, floors=(ks.MODEL_FLOOR,), free_theta=False, maxiter=15)[2]["objective"])
        f = np.array(f) - np.nanmin(f)
        print("%-13s %.3f Gyr  " % (n, 10 ** (phi[0] - 9)) + " ".join(f"{10 ** (x - 9):.3g}:{v:.0f}" for x, v in zip(ages, f)), flush=True)


if __name__ == "__main__":
    main()
