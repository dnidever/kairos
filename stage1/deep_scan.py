"""Search one cluster's age again in a finished fit, starting from its measured values.

The correction is held fixed (see ``JointFit.deep_rescan``).  Any better solution is written to a
small JSON file, which ``fit_clusters.py --moves`` uses as a new start for the joint fit.

Usage: deep_scan.py BASE VERSION AGES HOLD CLUSTER [--raw-parallax] --root R --mist F --parsec F --bc F --fits D --outdir D
"""

import argparse
import json
import os

import numpy as np

import kairos as ks
from options import add_binary_options, binary_kw
from popjax import BCTable, EEPGrid
from prepare_clusters import CLUSTERS


def main():
    """Scan one cluster and write its best solution (skipped if the output exists)."""
    ap = argparse.ArgumentParser()
    for k in ("base", "version", "ages", "hold", "cluster"):
        ap.add_argument(k)
    ap.add_argument("--raw-parallax", action="store_true")
    for k in ("root", "mist", "parsec", "bc", "fits", "outdir"):
        ap.add_argument("--" + k, required=True)
    add_binary_options(ap)
    a = ap.parse_args()
    tag = "_".join([a.base, a.version, a.ages, a.hold]) + ("_rawplx" if a.raw_parallax else "")
    fn = f"{a.outdir}/{tag}_{a.cluster}.json"
    if os.path.exists(fn):
        return
    os.makedirs(a.outdir, exist_ok=True)
    d = np.load(f"{a.root}/stage1_{'raw' if a.raw_parallax else 'corrected'}.npz")
    n = [x for x in dict.fromkeys(k.split("|")[0] for k in d.files) if x.replace(" ", "") == a.cluster][0]
    c = {k.split("|")[1]: (d[k][()] if d[k].ndim == 0 else d[k]) for k in d.files if k.startswith(n + "|")}
    age, sig, kind = CLUSTERS[n][3:]
    if a.cluster != a.hold and age and (a.ages == "all" or a.ages == kind):
        c["prior"], c["psig"] = c["prior"].copy(), c["psig"].copy()
        c["prior"][0], c["psig"][0] = age, sig
    row = [r for r in json.load(open(f"{a.fits}/{tag}.json"))["clusters"] if r["name"] == n][0]
    theta, phi = np.load(f"{a.fits}/{tag}.npz")["theta"], np.array(row["phi"])
    iso = ks.Isochrones(EEPGrid.load(getattr(a, a.base)), BCTable.load(a.bc), a.version, native_mags=a.base == "parsec",
                        min_logage=7.6)
    if a.base == "parsec":
        # The grid also stores DECam magnitudes; keep the six bands used here
        g = iso.grid
        iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                           g.magnames[:6], dtype=np.float64)
    f = ks.JointFit(iso, [c], **binary_kw(a))
    old = f.objective(phi[None], theta, ks.MODEL_FLOOR)
    new, moved = f.deep_rescan(phi[None], theta, verbose=True)
    out = dict(tag=tag, name=n, held=a.cluster == a.hold, old=phi.tolist(), phi=new[0].tolist(),
               gain=float(old - f.objective(new, theta, ks.MODEL_FLOOR)))
    with open(fn + ".tmp", "w") as h:
        json.dump(out, h)
    os.replace(fn + ".tmp", fn)
    print("wrote", fn, "log age %.3f -> %.3f gain %.2f" % (phi[0], new[0][0], out["gain"]))


if __name__ == "__main__":
    main()
