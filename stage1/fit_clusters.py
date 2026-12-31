#!/usr/bin/env python
"""Stage 1: fit six nearby open clusters with a shared isochrone correction.

The data come from prepare_clusters.py.

One cluster can be held out.  The correction then comes from the other five and is kept fixed
while the held-out cluster is fitted with its age free, which tests the prediction.

Usage: fit_clusters.py BASE VERSION AGES HOLD [options]
    BASE     parsec or mist
    VERSION  none, A (magnitude offsets) or B (shifts in Teff and L)
    AGES     free; li (lithium ages of Pleiades and Hyades); all (binaries too)
    HOLD     cluster name without spaces, or full
"""

import argparse
import json
import os
import time

import numpy as np

import kairos as ks
from popjax import BCTable, EEPGrid
from prepare_clusters import CLUSTERS, MISSING


def residuals(iso, c, phi, theta):
    """Observed minus model at the closest point of the single-star curve.

    Parameters
    ----------
    iso : kairos.Isochrones
        Model.
    c : dict
        Cluster.
    phi, theta : ndarray
        Parameters.

    Returns
    -------
    res : ndarray, shape (nstar, 6)
        Residuals (mag); NaN for missing bands.
    eep : ndarray of int
        Closest EEP.
    chi2 : ndarray
        Chi square of the closest point, with the model error included.
    """
    m = np.array(iso(phi[0], phi[2], theta)[0]) + phi[1] + phi[3] * iso.rext
    # Finer sampling along the curve
    k = np.linspace(0, len(m) - 1, 8 * (len(m) - 1) + 1)
    m = np.column_stack([np.interp(k, np.arange(len(m)), m[:, b]) for b in range(6)])
    iv = 1 / (c["sig"] ** 2 + ks.MODEL_FLOOR**2)
    d = c["x"][:, None] - m[None]
    chi2 = np.sum(d * d * iv[:, None], 2) - np.sum(d * iv[:, None], 2) ** 2 / (1 / c["tau"] ** 2 + iv.sum(1))[:, None]
    j = np.argmin(chi2, 1)
    i = np.arange(len(j))
    return np.where(c["sig"] < MISSING, d[i, j], np.nan), np.round(k[j]).astype(int), chi2[i, j]


def main():
    """Run one fit and write a JSON summary and an NPZ file (skipped if they exist)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("base", choices=("parsec", "mist"))
    ap.add_argument("version", choices=("none", "A", "B"))
    ap.add_argument("ages", choices=("free", "li", "all"))
    ap.add_argument("hold")
    for k in ("root", "mist", "parsec", "bc", "outdir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--raw-parallax", action="store_true", help="leave out Gaia's tentative parallax correction")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    names = list(CLUSTERS)
    d = np.load(f"{a.root}/stage1_{'raw' if a.raw_parallax else 'corrected'}.npz")
    cl = [{k.split("|")[1]: (d[k][()] if d[k].ndim == 0 else d[k]) for k in d.files if k.startswith(n + "|")} for n in names]
    tag = "_".join([a.base, a.version, a.ages, a.hold.replace(" ", "")]) + ("_rawplx" if a.raw_parallax else "")
    fn = os.path.join(a.outdir, tag)
    if os.path.exists(fn + ".json"):
        print("exists:", fn)
        return
    os.makedirs(a.outdir, exist_ok=True)
    iso = ks.Isochrones(EEPGrid.load(getattr(a, a.base)), BCTable.load(a.bc), a.version, native_mags=a.base == "parsec",
                         min_logage=7.6)
    if a.base == "parsec":
        # The grid also stores DECam magnitudes; keep the six bands used here
        g = iso.grid
        iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                           g.magnames[:6], dtype=np.float64)
    hold = [i for i, n in enumerate(names) if n.replace(" ", "") == a.hold.replace(" ", "")]
    if not hold and a.hold != "full":
        raise SystemExit("unknown cluster " + a.hold)
    train = [dict(c) for i, c in enumerate(cl) if i not in hold]
    for c in train:
        age, sig, kind = CLUSTERS[c["name"]][3:]
        if age and (a.ages == "all" or a.ages == kind):
            c["prior"], c["psig"] = c["prior"].copy(), c["psig"].copy()
            c["prior"][0], c["psig"][0] = age, sig
    kw = dict(binaries=True)
    fit = ks.JointFit(iso, train, mean_sig=0.002, flat=True, **kw)
    phi, theta, info = fit.fit(free_theta=iso.ntheta > 0, verbose=a.verbose)
    err = np.sqrt(np.diag(info["cov"]))[:len(train) * ks.NPHI].reshape(-1, ks.NPHI)
    rows, arr = [], dict(theta=theta, cov=info["cov"])

    def add(c, p, e, f, held):
        """Store the results of one cluster."""
        r, eep, chi2 = residuals(iso, c, p, theta)
        k = c["name"].replace(" ", "")
        arr.update({k + "_res": r, k + "_eep": eep, k + "_chi2": chi2, k + "_x": c["x"], k + "_id": c["source_id"]})
        rows.append(dict(name=c["name"], held=held, n=int(c["nused"]), phi=p.tolist(), err=e.tolist(), prior=c["prior"].tolist(),
                         psig=c["psig"].tolist(), lnl_star=f.raw_lnl(p[None], theta) / c["nused"]))

    for i, c in enumerate(train):
        add(c, phi[i], err[i], fit.single(i), False)
    conv = [info["converged"]]
    for i in hold:
        fh = ks.JointFit(iso, [cl[i]], **kw)
        ph, _, ih = fh.fit(theta=theta, free_theta=False)
        conv.append(ih["converged"])
        add(cl[i], ph[0], np.sqrt(np.diag(ih["cov"])), fh, True)
    np.savez_compressed(fn + ".npz", **arr)
    res = dict(tag=tag, clusters=rows, converged=conv, moved=info["moved"], objective=info["objective"], seconds=time.time() - t0)
    with open(fn + ".json.tmp", "w") as f:
        json.dump(res, f, default=float)
    os.replace(fn + ".json.tmp", fn + ".json")
    print("wrote", tag, f"{res['seconds']:.0f} s", conv)
    for r in rows:
        print("%-13s%s age %.3f +- %.3f  mu %.3f (%+.3f)  [M/H] %+.3f (%+.3f)  A_V %.3f  member %.3f  binary %.2f  lnL/star %.3f" % (
            r["name"], "*" if r["held"] else " ", r["phi"][0], r["err"][0], r["phi"][1], r["phi"][1] - r["prior"][1], r["phi"][2],
            r["phi"][2] - r["prior"][2], r["phi"][3], 1 / (1 + np.exp(-r["phi"][4])), 1 / (1 + np.exp(-r["phi"][5])), r["lnl_star"]))


if __name__ == "__main__":
    main()
