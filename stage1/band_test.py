"""Band test: fit the corrections to Gaia G, BP, RP only and predict 2MASS J, H, Ks.

Version B shifts Teff and L, so it also predicts bands that were not fitted.  Version A has a
separate curve per band and says nothing about them: with J, H and Ks left out its curves for
those bands stay at zero, which makes it the control.

``fit`` runs one joint Gaia-only fit.  ``score`` refits one cluster to its Gaia magnitudes with the
correction fixed, then compares the observed J, H and Ks with the prediction.

Written for the solver before the band terms of version B were made color-only (2026-12-31).  There
``Bcol`` is the color-only form; the current solver averages over all six bands unless ``color_bands``
is given, so ``B`` and ``Bcol`` have to be revised before this is run with it.

Labels
------
none : no correction
A, B : corrections from the Gaia-only fits
Bcol : B with color terms that sum to zero over G, BP and RP, so they cannot act as a luminosity shift
Bphys : B without its color terms, so only the shifts in Teff and L
A6, B6 : corrections from the fits to all six bands (the best that can be expected)

Usage:
    band_test.py fit BASE {A,B,Bcol,Bphys} {cold,warm} --root R --mist F --parsec F --bc F --fits D --outdir D
    band_test.py score BASE LABEL CLUSTER         (same options)
    band_test.py table --outdir D
"""

import argparse
import glob
import json
import os

import numpy as np

WIDE = 100.0                         # error (mag) given to a band that is left out
IR = (3, 4, 5)                       # J, H, Ks
LABELS = ("none", "A", "B", "Bcol", "Bphys", "A6", "B6")


def gaia_only(c):
    """Copy of a cluster with J, H and Ks removed from the likelihood.

    Parameters
    ----------
    c : dict
        Cluster from prepare_clusters.py.

    Returns
    -------
    dict
        The same cluster with an error of ``WIDE`` in J, H and Ks and a placeholder magnitude (RP), so
        that nothing about the 2MASS data is left.  The field density is changed to match.
    """
    from prepare_clusters import MISSING

    good = c["sig"] < MISSING
    dcol = np.diff(np.where(good, c["x"], np.nan), axis=1)
    span = np.nanmax(dcol, 0) - np.nanmin(dcol, 0) + 0.4           # as in prepare_clusters.py
    x, s, b = c["x"].copy(), c["sig"].copy(), c["lnbkg"].copy()
    for k in IR:
        b += np.where(good[:, k], np.log(span[k - 1]) - np.log(WIDE * np.sqrt(2 * np.pi)), np.log(MISSING / WIDE))
        x[:, k], s[:, k] = x[:, 2], WIDE
    return dict(c, x=x, sig=s, lnbkg=b)


def load(a, version):
    """Read the clusters and the model.

    Parameters
    ----------
    a : argparse.Namespace
        Command line options.
    version : str
        none, A or B.

    Returns
    -------
    cl : list of dict
        Clusters with all six bands.
    iso : kairos.Isochrones
        Model.
    """
    import kairos as ks
    from popjax import BCTable, EEPGrid

    d = np.load(f"{a.root}/stage1_corrected.npz")
    names = list(dict.fromkeys(k.split("|")[0] for k in d.files))
    cl = [{k.split("|")[1]: (d[k][()] if d[k].ndim == 0 else d[k]) for k in d.files if k.startswith(n + "|")} for n in names]
    iso = ks.Isochrones(EEPGrid.load(getattr(a, a.base)), BCTable.load(a.bc), version, native_mags=a.base == "parsec", min_logage=7.6)
    if a.base == "parsec":
        # The grid also stores DECam magnitudes; keep the six bands used here
        g = iso.grid
        iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                           g.magnames[:6], dtype=np.float64)
    return cl, iso


def drop_ir(theta, version, color=True):
    """Set the parts of a correction that belong to J, H and Ks to zero.

    Parameters
    ----------
    theta : ndarray
        Correction.
    version : str
        A or B.
    color : bool
        If False, drop all color terms of version B.

    Returns
    -------
    ndarray
        Changed copy.
    """
    import kairos as ks

    t = theta.copy()
    if version == "A":
        t.reshape(6, ks.NCURVE)[3:] = 0
    else:
        t[2 * ks.NCURVE:].reshape(6, 6)[:, 3 if color else 0:] = 0
    return t


def joint(a):
    """Fit all clusters to their Gaia magnitudes and write phi, theta and the objective."""
    import kairos as ks
    from fit_clusters import best_fit

    fn = f"{a.outdir}/fit_{a.base}_{a.label}_{a.item}"
    if os.path.exists(fn + ".json"):
        return
    v, color = a.label[0], a.label != "Bphys"
    cl, iso = load(a, v)
    names = [c["name"] for c in cl]
    fit = ks.JointFit(iso, [gaia_only(c) for c in cl], mean_sig=0.002, flat=True, binaries=True)
    if not color:
        i = np.arange(2 * ks.NCURVE, iso.ntheta)
        fit.P[i, i] = 1e10                                                   # holds the color terms at zero
    if a.label == "Bcol":
        # Six coefficients (rows) by six bands.  A stiff penalty on the sum over the Gaia bands
        for q in range(6):
            i = 2 * ks.NCURVE + 6 * q + np.arange(3)
            fit.P[np.ix_(i, i)] += 1e8
    if a.item == "cold":
        phi, theta, info = fit.fit()
    else:
        f = f"{a.fits}/{a.base}_{v}_free_full"
        p = {c["name"]: np.array(c["phi"]) for c in json.load(open(f + ".json"))["clusters"]}
        t = drop_ir(np.load(f + ".npz")["theta"], v, color)
        if a.label == "Bcol":
            q = t[2 * ks.NCURVE:].reshape(6, 6)                              # a view, so t changes too
            q[:, :3] -= q[:, :3].mean(1, keepdims=True)
        phi, theta, info = best_fit(fit, None, [("six bands", p, t)], names, True, True)
    np.savez(fn + ".npz", theta=theta, phi=phi)
    with open(fn + ".tmp", "w") as h:
        json.dump(dict(objective=float(info["objective"]), converged=bool(info["converged"]), names=names), h)
    os.replace(fn + ".tmp", fn + ".json")
    print("wrote", fn, info["objective"], info["converged"])


def score(a):
    """Predict J, H and Ks of one cluster and compare with the data."""
    import kairos as ks

    fn = f"{a.outdir}/score_{a.base}_{a.label}_{a.item}.json"
    if os.path.exists(fn):
        return
    v = a.label if a.label == "none" else a.label[0]
    cl, iso = load(a, v)
    i = [c["name"].replace(" ", "") for c in cl].index(a.item)
    c, theta = cl[i], np.zeros(0)
    if a.label == "none":
        phi = np.array(json.load(open(f"{a.none}/{a.base}_{a.item}.json"))["phi"])
    elif a.label in ("A6", "B6"):
        f = f"{a.fits}/{a.base}_{v}_free_full"
        phi, theta = np.array(json.load(open(f + ".json"))["clusters"][i]["phi"]), np.load(f + ".npz")["theta"]
    else:
        f = min(glob.glob(f"{a.outdir}/fit_{a.base}_{a.label}_*.json"), key=lambda f: json.load(open(f))["objective"])
        z = np.load(f[:-5] + ".npz")
        phi, theta = z["phi"][i], z["theta"]
    g = gaia_only(c)
    fit = ks.JointFit(iso, [g], binaries=True)
    kw = dict(floors=(ks.MODEL_FLOOR,), free_theta=False, tol=0.01, maxiter=60)
    phi = fit.solve(fit.clip(phi[None]), theta, **kw)[0]
    phi = fit.deep_rescan(phi, theta, verbose=True)[0]
    # ln p(J, H, Ks | G, BP, RP): six-band minus Gaia-only likelihood.  Constants are the same for all labels
    n2 = int((c["sig"][:, 3:] < 5).any(1).sum())
    ln = ks.JointFit(iso, [c], binaries=True).raw_lnl(phi, theta) - fit.raw_lnl(phi, theta)
    # Color residuals at the closest point of the single-star curve, found from the Gaia bands alone
    p = phi[0]
    m = np.array(iso(p[0], p[2], theta)[0]) + p[1] + p[3] * iso.rext
    k = np.linspace(0, len(m) - 1, 8 * (len(m) - 1) + 1)
    m = np.column_stack([np.interp(k, np.arange(len(m)), m[:, b]) for b in range(6)])
    iv = 1 / (g["sig"][:, :3] ** 2 + ks.MODEL_FLOOR**2)
    d = c["x"][:, None, :3] - m[None, :, :3]
    chi2 = np.sum(d * d * iv[:, None], 2) - np.sum(d * iv[:, None], 2) ** 2 / (1 / c["tau"] ** 2 + iv.sum(1))[:, None]
    j = np.argmin(chi2, 1)
    r = (c["x"][:, 3:] - c["x"][:, 2:3]) - (m[j, 3:] - m[j, 2:3])                       # (J, H, Ks) - RP
    r[(c["sig"][:, 3:] >= 5) | (chi2.min(1) > 15)[:, None]] = np.nan
    mrp = c["x"][:, 2] - c["prior"][1] - 0.6 * c["prior"][3]                            # the same bins for every label
    out = dict(base=a.base, label=a.label, name=c["name"], phi=p.tolist(), nstar=n2, lnp=float(ln), gaia=float(fit.raw_lnl(phi, theta)),
               mrp=np.round(mrp, 3).tolist(), res=[[None if np.isnan(q) else round(float(q), 4) for q in w] for w in r])
    with open(fn + ".tmp", "w") as h:
        json.dump(out, h)
    os.replace(fn + ".tmp", fn)
    print("wrote", fn)


def table(outdir, step=1.0, nmin=8):
    """Print the comparison.

    Parameters
    ----------
    outdir : str
        Folder with the scores.
    step : float
        Bin width in absolute RP (mag).
    nmin : int
        Smallest number of stars in a bin.
    """
    for f in sorted(glob.glob(f"{outdir}/fit_*.json")):
        r = json.load(open(f))
        print("%-32s objective %.1f converged %s" % (os.path.basename(f), r["objective"], r["converged"]))
    for base in ("parsec", "mist"):
        S = {(r["label"], r["name"]): r for r in (json.load(open(f)) for f in glob.glob(f"{outdir}/score_{base}_*.json"))}
        labels = [v for v in LABELS if any(k[0] == v for k in S)]
        names = sorted({k[1] for k in S if all((v, k[1]) in S for v in labels)}, key=lambda n: S[labels[-1], n]["phi"][0])
        print(f"\n{base}: gain in ln p(J, H, Ks | Gaia) per star over no correction; {len(names)} clusters")
        print("%-14s" % "" + "".join("%8s" % v for v in labels[1:]))
        G = np.array([[(S[v, n]["lnp"] - S["none", n]["lnp"]) / S[v, n]["nstar"] for v in labels[1:]] for n in names])
        for n, g in zip(names, G):
            print("%-14s" % n + "".join("%+8.2f" % x for x in g))
        print("%-14s" % "mean" + "".join("%+8.2f" % x for x in G.mean(0)))
        print("%-14s" % "median" + "".join("%+8.2f" % x for x in np.median(G, 0)))
        print("%-14s" % "clusters > 0" + "".join("%8d" % x for x in (G > 0).sum(0)))
        print("rms over clusters and 1-mag bins of the median color residual (mmag)")
        for lo, hi, lab in ((-4, 12, "all"), (-4, 4, "M_RP < 4"), (4, 6, "4 to 6"), (6, 12, "> 6 (cool dwarfs)")):
            for q, band in enumerate(("J-RP", "H-RP", "Ks-RP")):
                row = []
                for v in labels:
                    med = []
                    for n in names:
                        r, m = np.array([[np.nan if x is None else x for x in w] for w in S[v, n]["res"]])[:, q], np.array(S[v, n]["mrp"])
                        for b in np.arange(lo, hi, step):
                            w = (m >= b) & (m < b + step) & np.isfinite(r)
                            if w.sum() >= nmin:
                                med.append(np.median(r[w]))
                    row.append("%5.0f (%+4.0f)" % (1000 * np.sqrt(np.mean(np.square(med))), 1000 * np.mean(med)))
                print("%-18s %-6s" % (lab, band) + "  ".join(f"{v} {x}" for v, x in zip(labels, row)))


def main():
    """Parse the command line and run one part."""
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("fit", "score", "table"))
    ap.add_argument("base", nargs="?")
    ap.add_argument("label", nargs="?", choices=LABELS)
    ap.add_argument("item", nargs="?", help="cold or warm (fit), or a cluster name without spaces (score)")
    for k in ("root", "mist", "parsec", "bc", "fits", "none", "outdir"):
        ap.add_argument("--" + k)
    a = ap.parse_args()
    if a.mode == "table":
        return table(a.outdir)
    os.makedirs(a.outdir, exist_ok=True)
    (joint if a.mode == "fit" else score)(a)


if __name__ == "__main__":
    main()
