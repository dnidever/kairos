"""Uncorrected fits of single clusters: the baseline for the held-out predictions.

A held-out cluster is fitted on its own, with only its own measured distance, [M/H] and reddening.
The joint uncorrected fit also ties the [M/H] offsets of all clusters together, so it is not a fair
baseline.  Here every cluster is fitted alone, starting from the solutions of deep_scan.py.

Usage: uncorrected.py BASE CLUSTER --root R --mist F --parsec F --bc F --scan D --outdir D
"""

import argparse
import json
import os

import numpy as np

import kairos as ks
from popjax import BCTable, EEPGrid


def main():
    """Fit one cluster without a correction and write its parameters and likelihood."""
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cluster")
    for k in ("root", "mist", "parsec", "bc", "scan", "outdir"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    d = np.load(f"{a.root}/stage1_corrected.npz")
    n = [x for x in dict.fromkeys(k.split("|")[0] for k in d.files) if x.replace(" ", "") == a.cluster][0]
    c = {k.split("|")[1]: (d[k][()] if d[k].ndim == 0 else d[k]) for k in d.files if k.startswith(n + "|")}
    iso = ks.Isochrones(EEPGrid.load(getattr(a, a.base)), BCTable.load(a.bc), "none", native_mags=a.base == "parsec", min_logage=7.6)
    if a.base == "parsec":
        # The grid also stores DECam magnitudes; keep the six bands used here
        g = iso.grid
        iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                           g.magnames[:6], dtype=np.float64)
    f, theta = ks.JointFit(iso, [c], binaries=True), np.zeros(0)
    r = json.load(open(f"{a.scan}/{a.base}_none_free_full_{a.cluster}.json"))
    kw = dict(floors=(ks.MODEL_FLOOR,), free_theta=False, tol=0.01, maxiter=60)
    phi, _, info = min((f.solve(f.clip(np.array([p])), theta, **kw) for p in (r["phi"], r["old"])), key=lambda t: t[2]["objective"])
    os.makedirs(a.outdir, exist_ok=True)
    out = dict(name=n, phi=phi[0].tolist(), prior=c["prior"].tolist(), psig=c["psig"].tolist(), objective=info["objective"],
               converged=bool(info["converged"]), lnl_star=float(f.raw_lnl(phi, theta) / c["nused"]))
    fn = f"{a.outdir}/{a.base}_{a.cluster}.json"
    with open(fn + ".tmp", "w") as h:
        json.dump(out, h, default=float)
    os.replace(fn + ".tmp", fn)


if __name__ == "__main__":
    main()
