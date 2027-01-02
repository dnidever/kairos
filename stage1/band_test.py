"""Band test: fit the corrections to some of the bands and predict the others.

Two cases, set with ``--left`` (the bands that are left out):

* ``--left 3 4 5`` (default): fit Gaia G, BP, RP and predict 2MASS J, H, Ks, which lie outside the
  fitted wavelength range.
* ``--left 3 4``: fit Gaia and Ks and predict J and H, which lie inside it.

Version B shifts Teff and L, so it also predicts bands that were not fitted.  Version A has a
separate curve per band and says nothing about them: its curves for those bands stay at zero, and so do
the color terms of version B.  If Ks is fitted, both can be interpolated in wavelength between RP and Ks.
``Aint`` and ``Bint`` are the fair comparison of the two versions.

``fit`` runs one joint fit without the left-out bands.  ``score`` refits one cluster to the fitted bands
with the correction fixed, then compares the left-out magnitudes with the prediction.

Labels
------
none : no correction
A : version A, with the curves of the left-out bands at zero
Aint : the same fit, with the curves of J and H interpolated in log wavelength between RP and Ks
B : version B.  Its color terms average to zero over the fitted bands, so they cannot act as a
    luminosity shift.  Those of the left-out bands stay at zero
Bint : the same fit, with the color terms of J and H interpolated as for Aint
Bphys : B without its color terms, so only the shifts in Teff and L
A6, B6 : corrections from the fits to all six bands (the best that can be expected)
Bcol : name of the present B in the first Gaia-only run (2026-12-31), where B still had the older
    color terms without the zero mean.  Only ``table`` accepts it.

Usage:
    band_test.py fit BASE {A,B,Bphys} {cold,warm,gaia} --root R --mist F --parsec F --bc F --fits D --outdir D
    band_test.py score BASE LABEL CLUSTER         (same options)
    band_test.py table --outdir D
"""

import argparse
import glob
import json
import os

import numpy as np

from options import add_binary_options, binary_kw

WIDE = 100.0                         # error (mag) given to a band that is left out
BANDS = ("G", "BP", "RP", "J", "H", "Ks")
LAM = (0.64, 0.51, 0.78, 1.24, 1.66, 2.16)   # approximate wavelengths (micron), used only for Aint
LABELS = ("none", "A", "Aint", "B", "Bint", "Bcol", "Bphys", "A6", "B6")


def fitted(left):
    """Bands that are fitted.

    Parameters
    ----------
    left : sequence of int
        Bands left out.

    Returns
    -------
    list of int
        The other bands.
    """
    return [k for k in range(6) if k not in left]


def leave_out(c, left):
    """Copy of a cluster with some 2MASS bands removed from the likelihood.

    Parameters
    ----------
    c : dict
        Cluster from prepare_clusters.py.
    left : sequence of int
        Bands to remove (3, 4, 5 for J, H, Ks).

    Returns
    -------
    dict
        The same cluster with an error of ``WIDE`` and a placeholder magnitude (RP) in those bands, so
        that nothing about their data is left.  The field density is changed to match.
    """
    from prepare_clusters import MISSING

    good = c["sig"] < MISSING
    m = np.where(good, c["x"], np.nan)

    def width(k, j):
        """Range (mag) of the field stars in the color of bands k and j, as in prepare_clusters.py."""
        d = m[:, k] - m[:, j]
        return np.nanmax(d) - np.nanmin(d) + 0.4

    x, s, b = c["x"].copy(), c["sig"].copy(), c["lnbkg"].copy()
    for k in left:
        b += np.where(good[:, k], np.log(width(k, k - 1)) - np.log(WIDE * np.sqrt(2 * np.pi)), np.log(MISSING / WIDE))
        x[:, k], s[:, k] = x[:, 2], WIDE
    # The field density is uniform in the colors of neighboring bands.  A fitted band that follows a
    # left-out one gets a new neighbor
    for k in fitted(left):
        if k - 1 in left:
            j = max(q for q in fitted(left) if q < k)
            b += np.where(good[:, k], np.log(width(k, k - 1)) - np.log(width(k, j)), 0.0)
    return dict(c, x=x, sig=s, lnbkg=b)


def load(a, version, color_bands=None):
    """Read the clusters and the model.

    Parameters
    ----------
    a : argparse.Namespace
        Command line options.
    version : str
        none, A or B.
    color_bands : sequence of int, optional
        Bands over which the color terms of version B average to zero.  Default all.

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
    iso = ks.Isochrones(EEPGrid.load(getattr(a, a.base)), BCTable.load(a.bc), version, native_mags=a.base == "parsec", min_logage=7.6,
                        color_bands=color_bands)
    if a.base == "parsec":
        # The grid also stores DECam magnitudes; keep the six bands used here
        g = iso.grid
        iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                           g.magnames[:6], dtype=np.float64)
    return cl, iso


def drop_bands(theta, version, left, color=True):
    """Set the parts of a correction that belong to the left-out bands to zero.

    Parameters
    ----------
    theta : ndarray
        Correction.
    version : str
        A or B.
    left : sequence of int
        Bands left out.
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
        t.reshape(6, ks.NCURVE)[list(left)] = 0
    else:
        t[2 * ks.NCURVE:].reshape(6, 6)[:, list(left) if color else slice(None)] = 0
    return t


def lowest(d, base, label):
    """File of the fit with the lowest objective among the different starting points.

    Parameters
    ----------
    d : str
        Folder with the fits.
    base, label : str
        Base isochrones and label of the fit.

    Returns
    -------
    str
        Name of the JSON file.
    """
    return min(glob.glob(f"{d}/fit_{base}_{label}_*.json"), key=lambda f: json.load(open(f))["objective"])


def joint(a):
    """Fit all clusters without the left-out bands and write phi, theta and the objective."""
    import kairos as ks
    from fit_clusters import best_fit

    fn = f"{a.outdir}/fit_{a.base}_{a.label}_{a.item}"
    if os.path.exists(fn + ".json"):
        return
    v, color = a.label[0], a.label != "Bphys"
    cl, iso = load(a, v, fitted(a.left))
    names = [c["name"] for c in cl]
    fit = ks.JointFit(iso, [leave_out(c, a.left) for c in cl], mean_sig=0.002, flat=True, **binary_kw(a))
    if not color:
        i = np.arange(2 * ks.NCURVE, iso.ntheta)
        fit.P[i, i] = 1e10                                                   # holds the color terms at zero
    if a.item == "cold":
        phi, theta, info = fit.fit()
    elif a.item == "warm":
        f = f"{a.fits}/{a.base}_{v}_free_full"
        p = {c["name"]: np.array(c["phi"]) for c in json.load(open(f + ".json"))["clusters"]}
        t = drop_bands(np.load(f + ".npz")["theta"], v, a.left, color)
        phi, theta, info = best_fit(fit, None, [("six bands", p, t)], names, True, True)
    else:
        # The best Gaia-only fit, where the present B is called Bcol
        f = lowest(a.gaia, a.base, "Bcol" if a.label == "B" else a.label)
        z = np.load(f[:-5] + ".npz")
        p = dict(zip(json.load(open(f))["names"], z["phi"]))
        phi, theta, info = best_fit(fit, None, [("Gaia only", p, z["theta"])], names, True, True)
    np.savez(fn + ".npz", theta=theta, phi=phi)
    with open(fn + ".tmp", "w") as h:
        json.dump(dict(objective=float(info["objective"]), converged=bool(info["converged"]), names=names), h)
    os.replace(fn + ".tmp", fn + ".json")
    print("wrote", fn, info["objective"], info["converged"])


def score(a):
    """Predict the left-out bands of one cluster and compare with the data."""
    import kairos as ks

    fn = f"{a.outdir}/score_{a.base}_{a.label}_{a.item}.json"
    if os.path.exists(fn):
        return
    v = a.label if a.label == "none" else a.label[0]
    cl, iso = load(a, v, None if a.label == "B6" else fitted(a.left))
    i = [c["name"].replace(" ", "") for c in cl].index(a.item)
    c, theta = cl[i], np.zeros(0)
    if a.label == "none":
        phi = np.array(json.load(open(f"{a.none}/{a.base}_{a.item}.json"))["phi"])
    elif a.label in ("A6", "B6"):
        f = f"{a.fits}/{a.base}_{v}_free_full"
        phi, theta = np.array(json.load(open(f + ".json"))["clusters"][i]["phi"]), np.load(f + ".npz")["theta"]
    else:
        z = np.load(lowest(a.outdir, a.base, a.label.replace("int", ""))[:-5] + ".npz")
        phi, theta = z["phi"][i], z["theta"].copy()
        if a.label in ("Aint", "Bint"):
            # One row per band.  Both are views, so theta changes too
            t = theta.reshape(6, ks.NCURVE) if v == "A" else theta[2 * ks.NCURVE:].reshape(6, 6).T
            if v == "B":
                t -= t[fitted(a.left)].mean(0)
            for k in a.left:
                w = np.log(LAM[k] / LAM[2]) / np.log(LAM[5] / LAM[2])
                t[k] = (1 - w) * t[2] + w * t[5]
    g, use = leave_out(c, a.left), fitted(a.left)
    fit = ks.JointFit(iso, [g], **binary_kw(a))
    kw = dict(floors=(ks.MODEL_FLOOR,), free_theta=False, tol=0.01, maxiter=60)
    phi = fit.solve(fit.clip(phi[None]), theta, **kw)[0]
    phi = fit.deep_rescan(phi, theta, verbose=True)[0]
    # ln p(left-out bands | fitted bands): six-band likelihood minus that of the fit.  Constants are the same for all labels
    n2 = int((c["sig"][:, a.left] < 5).any(1).sum())
    ln = ks.JointFit(iso, [c], **binary_kw(a)).raw_lnl(phi, theta) - fit.raw_lnl(phi, theta)
    # Color residuals at the closest point of the single-star curve, found from the fitted bands alone
    p = phi[0]
    m = np.array(iso(p[0], p[2], theta)[0]) + p[1] + p[3] * iso.rext
    k = np.linspace(0, len(m) - 1, 8 * (len(m) - 1) + 1)
    m = np.column_stack([np.interp(k, np.arange(len(m)), m[:, b]) for b in range(6)])
    iv = 1 / (g["sig"][:, use] ** 2 + ks.MODEL_FLOOR**2)
    d = c["x"][:, None, use] - m[None, :, use]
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


def table(outdir, left=(3, 4, 5), step=1.0, nmin=8):
    """Print the comparison.

    Parameters
    ----------
    outdir : str
        Folder with the scores.
    left : sequence of int
        Bands left out of the fits.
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
        print(f"\n{base}: gain in ln p({', '.join(BANDS[k] for k in left)} | the other bands) per star over no correction; {len(names)} clusters")
        print("%-14s" % "" + "".join("%8s" % v for v in labels[1:]))
        G = np.array([[(S[v, n]["lnp"] - S["none", n]["lnp"]) / S[v, n]["nstar"] for v in labels[1:]] for n in names])
        for n, g in zip(names, G):
            print("%-14s" % n + "".join("%+8.2f" % x for x in g))
        print("%-14s" % "mean" + "".join("%+8.2f" % x for x in G.mean(0)))
        print("%-14s" % "median" + "".join("%+8.2f" % x for x in np.median(G, 0)))
        print("%-14s" % "clusters > 0" + "".join("%8d" % x for x in (G > 0).sum(0)))
        print("rms over clusters and 1-mag bins of the median color residual (mmag)")
        for lo, hi, lab in ((-4, 12, "all"), (-4, 4, "M_RP < 4"), (4, 6, "4 to 6"), (6, 12, "> 6 (cool dwarfs)")):
            for q, band in ((k - 3, BANDS[k] + "-RP") for k in left):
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
    ap.add_argument("item", nargs="?", help="cold, warm or gaia (fit), or a cluster name without spaces (score)")
    for k in ("root", "mist", "parsec", "bc", "fits", "none", "gaia", "outdir"):
        ap.add_argument("--" + k)
    ap.add_argument("--left", type=int, nargs="+", default=[3, 4, 5], help="bands left out of the fits")
    add_binary_options(ap)
    a = ap.parse_args()
    if a.mode == "table":
        return table(a.outdir, a.left)
    os.makedirs(a.outdir, exist_ok=True)
    (joint if a.mode == "fit" else score)(a)


if __name__ == "__main__":
    main()
