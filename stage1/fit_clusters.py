#!/usr/bin/env python
"""Stage 1: fit nearby open clusters with a shared isochrone correction.

The data come from prepare_clusters.py.

One cluster can be held out.  The correction then comes from the others and is kept fixed
while the held-out cluster is fitted with its age free, which tests the prediction.

Usage: fit_clusters.py BASE VERSION AGES HOLD [options]
    BASE     parsec or mist
    VERSION  none, A (magnitude offsets) or B (shifts in Teff and L)
    AGES     free; li (lithium ages only); all (binaries too)
    HOLD     cluster name without spaces, or full
"""

import argparse
import glob
import json
import os
import time

import numpy as np

import kairos as ks
from options import add_binary_options, binary_kw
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


def starts(dirs, base, version, hold, names):
    """Solutions of sibling fits, to be used as starting points.

    Parameters
    ----------
    dirs : list of str
        Directories with finished fits.
    base, version, hold : str
        Models and held-out cluster of this fit.  Fits of the same models with any set of ages
        and parallaxes are used, if they hold out the same cluster or none.
    names : list of str
        Clusters needed, in order.

    Returns
    -------
    list of (str, dict, ndarray)
        Label, phi of every cluster in the fit, and theta.
    """
    out = []
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/{base}_{version}_*.json")):
            tag = os.path.basename(f)[:-5]
            if tag.split("_")[3] not in (hold, "full"):
                continue
            phi = {c["name"]: np.array(c["phi"]) for c in json.load(open(f))["clusters"]}
            theta = np.load(f[:-5] + ".npz")["theta"]
            if all(n in phi for n in names):
                out.append((os.path.basename(d) + "/" + tag, phi, theta))
    return out


def best_fit(fit, first, cand, names, free_theta, verbose=False):
    """Refit from several starting points and keep the lowest objective.

    Parameters
    ----------
    fit : kairos.JointFit
        Fit to run.
    first : tuple or None
        A finished (phi, theta, info) to compare with.
    cand : list
        Output of ``starts``.
    names : list of str
        Clusters of the fit, in order.
    free_theta : bool
        Fit the correction too.  If False, theta of ``first`` is used for every start.
    verbose : bool
        Print progress.

    Returns
    -------
    phi, theta, info
        As :meth:`kairos.JointFit.fit`; ``info`` also has ``tried``, the objective of each start.
    """
    best, tried = first, [] if first is None else [("scratch", first[2]["objective"])]
    for label, p, t in cand:
        phi, theta = fit.clip(np.array([p[n] for n in names])), t if free_theta else first[1]
        kw = dict(floors=(ks.MODEL_FLOOR,), free_theta=free_theta, tol=0.01, maxiter=60, verbose=verbose)
        phi, theta, info = fit.solve(phi, theta, **kw)
        for _ in range(3):
            q, n = fit.rescan(phi, theta)
            if n == 0:
                break
            new = fit.solve(q, theta, **kw)
            if new[2]["objective"] >= info["objective"]:
                break
            phi, theta, info = new
        tried.append((label, info["objective"]))
        if verbose:
            print("start %-45s objective %.2f" % tried[-1], flush=True)
        if best is None or info["objective"] < best[2]["objective"]:
            best = phi, theta, dict(info, moved=[])
    return best[0], best[1], dict(best[2], tried=tried)


def read_moves(d, tag, full, gain=1.0):
    """Better solutions found by deep_scan.py for the clusters of one fit.

    Parameters
    ----------
    d : str
        Directory with the output of deep_scan.py.
    tag, full : str
        Name of this fit, and of the fit of the same models with no cluster held out.  The
        latter fills in clusters that were not searched in this fit.
    gain : float
        Smallest improvement of the objective to use.

    Returns
    -------
    dict
        phi for every cluster that has a better solution.
    """
    out = {}
    for t in (full, tag):
        for f in glob.glob(f"{d}/{t}_*.json"):
            r = json.load(open(f))
            if r["tag"] == t and r["gain"] > gain:
                out[r["name"]] = np.array(r["phi"])
    return out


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
    ap.add_argument("--starts", nargs="+", default=[], help="directories of finished fits to use as starting points")
    ap.add_argument("--resume", help="directory with an earlier run of this same fit, to be improved with --moves")
    ap.add_argument("--moves", help="directory with better cluster solutions from deep_scan.py")
    ap.add_argument("--masses", help="table of binaries with measured masses, to be fitted too (see masses/binary_term.py)")
    ap.add_argument("--mass-weight", type=float, default=1.0, help="weight of the binary masses (above 1 only for tests)")
    add_binary_options(ap)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    d = np.load(f"{a.root}/stage1_{'raw' if a.raw_parallax else 'corrected'}.npz")
    names = list(dict.fromkeys(k.split("|")[0] for k in d.files))         # the clusters prepared under this root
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
    kw = binary_kw(a)
    extra = None
    if a.masses and iso.ntheta:
        from binary_term import BinaryMasses

        extra = BinaryMasses(iso, a.masses, weight=a.mass_weight)
    fit = ks.JointFit(iso, train, mean_sig=0.002, flat=True, extra=extra, **kw)
    tn = [c["name"] for c in train]
    cand = starts(a.starts, a.base, a.version, a.hold.replace(" ", ""), tn)
    if a.resume:
        # Keep the earlier solution unless a start with the clusters moved does better
        cand = [c for c in starts([a.resume], a.base, a.version, a.hold.replace(" ", ""), tn) if c[0].endswith("/" + tag)]
        old = json.load(open(f"{a.resume}/{tag}.json"))
        first = (np.array([cand[0][1][n] for n in tn]), cand[0][2], dict(objective=old["objective"], moved=[], converged=old["converged"][0],
                                                                        cov=np.load(f"{a.resume}/{tag}.npz")["cov"]))
        moves = read_moves(a.moves, tag, "_".join([a.base, a.version, a.ages, "full"]) + ("_rawplx" if a.raw_parallax else ""))
        cand = [("moved " + ",".join(moves), dict(cand[0][1], **moves), cand[0][2])] if moves else []
        phi, theta, info = best_fit(fit, first, cand, tn, iso.ntheta > 0, True)
        cand += starts([a.resume], a.base, a.version, a.hold.replace(" ", ""), names)      # for the held-out cluster
    elif cand:
        phi, theta, info = best_fit(fit, None if iso.ntheta else fit.fit(free_theta=False), cand, tn, iso.ntheta > 0, True)
    else:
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
        first = fh.fit(theta=theta, free_theta=False)
        # Other starting points: only the cluster's own parameters differ, never the correction
        ph, _, ih = best_fit(fh, first, [c for c in cand if names[i] in c[1]], [names[i]], False, a.verbose)
        conv.append(ih["converged"])
        add(cl[i], ph[0], np.sqrt(np.diag(ih["cov"])), fh, True)
    np.savez_compressed(fn + ".npz", **arr)
    res = dict(tag=tag, clusters=rows, converged=conv, moved=info["moved"], objective=info["objective"], tried=info.get("tried", []), seconds=time.time() - t0)
    with open(fn + ".json.tmp", "w") as f:
        json.dump(res, f, default=float)
    os.replace(fn + ".json.tmp", fn + ".json")
    print("wrote", tag, f"{res['seconds']:.0f} s", conv)
    for r in rows:
        print("%-13s%s age %.3f +- %.3f  mu %.3f (%+.3f)  [M/H] %+.3f (%+.3f)  A_V %.3f  member %.3f  binary %.2f  MF %+.2f  q %+.2f  lnL/star %.3f" % (
            r["name"], "*" if r["held"] else " ", r["phi"][0], r["err"][0], r["phi"][1], r["phi"][1] - r["prior"][1], r["phi"][2],
            r["phi"][2] - r["prior"][2], r["phi"][3], 1 / (1 + np.exp(-r["phi"][4])), 1 / (1 + np.exp(-r["phi"][5])), r["phi"][6], r["phi"][7], r["lnl_star"]))


if __name__ == "__main__":
    main()
