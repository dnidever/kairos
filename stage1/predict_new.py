#!/usr/bin/env python
"""Predict one new cluster with a correction that was fitted to other clusters.

The correction is read from a finished fit and never changed; only the cluster's own
parameters are fitted, with its age free.  This tests a correction on clusters that
played no part in it or in any choice made while building it.

Usage: predict_new.py BASE VERSION CLUSTER --theta DIR [options]
Writes OUTDIR/BASE_VERSION_six_CLUSTER.json (and .npz), in the format of fit_clusters.py.
"""

import argparse
import json
import os

import numpy as np

import kairos as ks
from fit_clusters import residuals
from options import add_binary_options, binary_kw
from popjax import BCTable, EEPGrid


def main():
    """Fit one cluster with a fixed correction (skipped if the output exists)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("base", choices=("parsec", "mist"))
    ap.add_argument("version", choices=("none", "A", "B"))
    ap.add_argument("cluster", help="cluster name without spaces")
    for k in ("root", "mist", "parsec", "bc", "outdir", "theta"):
        ap.add_argument("--" + k, required=True)
    add_binary_options(ap)
    a = ap.parse_args()
    fn = os.path.join(a.outdir, f"{a.base}_{a.version}_six_{a.cluster}")
    if os.path.exists(fn + ".json"):
        return
    os.makedirs(a.outdir, exist_ok=True)
    d = np.load(f"{a.root}/stage1_corrected.npz")
    n = next(k.split("|")[0] for k in d.files if k.split("|")[0].replace(" ", "") == a.cluster)
    c = {k.split("|")[1]: (d[k][()] if d[k].ndim == 0 else d[k]) for k in d.files if k.startswith(n + "|")}
    iso = ks.Isochrones(EEPGrid.load(getattr(a, a.base)), BCTable.load(a.bc), a.version, native_mags=a.base == "parsec",
                        min_logage=7.6)
    if a.base == "parsec":
        # The grid also stores DECam magnitudes; keep the six bands used here
        g = iso.grid
        iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                           g.magnames[:6], dtype=np.float64)
    theta = np.zeros(0) if a.version == "none" else np.load(f"{a.theta}/{a.base}_{a.version}_free_full.npz")["theta"]
    fit = ks.JointFit(iso, [c], **binary_kw(a))
    phi, _, info = fit.fit(theta=theta, free_theta=False)
    p = phi[0]
    r, eep, chi2 = residuals(iso, c, p, theta)
    k = a.cluster
    np.savez_compressed(fn + ".npz", theta=theta, cov=info["cov"], **{k + "_res": r, k + "_eep": eep, k + "_chi2": chi2, k + "_x": c["x"]})
    row = dict(name=n, held=True, n=int(c["nused"]), phi=p.tolist(), err=np.sqrt(np.diag(info["cov"])).tolist(),
               prior=c["prior"].tolist(), psig=c["psig"].tolist(), lnl_star=fit.raw_lnl(phi, theta) / c["nused"])
    with open(fn + ".json.tmp", "w") as f:
        json.dump(dict(tag=os.path.basename(fn), clusters=[row], converged=[info["converged"]], moved=info["moved"],
                       objective=info["objective"], tried=[], seconds=0), f, default=float)
    os.replace(fn + ".json.tmp", fn + ".json")
    print(os.path.basename(fn), "age %.3f Gyr  dmu %+.3f  [M/H] %+.3f (%+.3f)  A_V %.2f (%+.2f)  binary %.2f  member %.3f  lnL/star %.3f" % (
        10 ** (p[0] - 9), p[1] - c["prior"][1], p[2], p[2] - c["prior"][2], p[3], p[3] - c["prior"][3],
        1 / (1 + np.exp(-p[5])), 1 / (1 + np.exp(-p[4])), row["lnl_star"]), flush=True)


if __name__ == "__main__":
    main()
