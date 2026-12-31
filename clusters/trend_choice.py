"""Choose the form of each survey's [Fe/H] correction by leaving clusters out.

For one survey at a time, stars of that survey and of APOGEE are fitted together with one
constant per cluster.  Forms of the survey's correction, from simple to flexible:

- ``one``        a single offset
- ``type``       separate offsets for giants and dwarfs
- ``teff``       plus linear Teff terms for giants and dwarfs
- ``feh``        ``type`` plus a linear [Fe/H] term
- ``teff+feh``   both
- ``bins``       a free offset in every Teff bin

APOGEE itself always uses its own Teff bins, taken from the full fit.  The score is the rms
difference between the survey's cluster means and APOGEE's in clusters that were left out,
averaged over many random groupings, with differences above 0.25 dex dropped.  The error on
each gain comes from resampling clusters.

Run with ``python trend_choice.py ROOT``.
"""

import sys

import numpy as np

from metallicity_scale import BEST, BINS, CLIP, SURVEYS, fit, load
from trend_test import G0, T0  # noqa: F401  (same reference temperatures)

FORMS = ("one", "type", "teff", "feh", "teff+feh", "bins")


def columns(d, form, feh):
    """Correction terms for one survey.

    Parameters
    ----------
    d : pandas.DataFrame
        Stars of the survey.
    form : str
        One of ``FORMS``.
    feh : ndarray
        Cluster [Fe/H] of each star (dex).

    Returns
    -------
    ndarray, shape (n, p)
        Design matrix.
    """
    g = (d["b"] < 4).values
    if form == "one":
        return np.ones((len(d), 1))
    if form == "bins":
        return np.column_stack([d["b"].values == k for k in BEST]).astype(float)
    te = np.where(g, d["teff"] - T0["giant"], d["teff"] - T0["dwarf"]) / 1000
    c = [g, ~g]
    if "teff" in form:
        c += [g * te, ~g * te]
    if "feh" in form:
        c += [feh]
    return np.column_stack(c).astype(float)


def solve(d, form, ref, clip):
    """Fit the correction to clusters with a known APOGEE value.

    Parameters
    ----------
    d : pandas.DataFrame
        Stars of the survey in the training clusters.
    form : str
        One of ``FORMS``.
    ref : ndarray
        APOGEE cluster [Fe/H] for each star (dex).
    clip : float
        Rejection limit (dex).

    Returns
    -------
    ndarray
        Coefficients.
    """
    # Each cluster gets equal total weight up to 20 stars, so that M67 does not dominate
    n = d.groupby("cluster")["b"].transform("size").values
    w = np.sqrt(np.minimum(n, 20) / n)
    a, y = columns(d, form, ref), d["fe_h"].values - ref
    keep = np.abs(y - np.median(y)) < 0.5
    for it in range(8):
        ww = w[keep][:, None]
        # A weak pull to zero (0.3 dex) keeps empty bins and short temperature ranges stable
        aa = np.vstack([a[keep] * ww, np.eye(a.shape[1]) * 0.1 / 0.3])
        p = np.linalg.lstsq(aa, np.r_[y[keep] * w[keep], np.zeros(a.shape[1])], rcond=None)[0]
        keep = np.abs(y - a @ p) < clip * max(1.0, 2 - 0.3 * it)
    return p


def main(root, nrep=30, nfold=6):
    """Score every form for every survey.

    Parameters
    ----------
    root : str
        Clusters directory.
    nrep, nfold : int, optional
        Number of random groupings, and groups per grouping.
    """
    d = load(root)
    rng = np.random.default_rng(3)
    _, icl = np.unique(d["cluster"], return_inverse=True)
    clip = np.array([CLIP[s] for s in SURVEYS])[d["is_"]]
    f = fit(d["fe_h"].values, icl, d["is_"].values * len(BINS) + d["b"].values, icl.max() + 1, clip)[1]
    a = d[(d["is_"] == 0) & d["b"].isin(BEST)].copy()
    a["x"] = a["fe_h"] - f[a["b"]]
    ap = a.groupby("cluster")["x"].agg(["median", "count"])
    ap = ap[ap["count"] >= 3]["median"]
    for i in range(1, len(SURVEYS)):
        for sub in ("all", "giants", "dwarfs"):
            s = d[(d["is_"] == i) & d["b"].isin(BEST) & d["cluster"].isin(ap.index)]
            if sub != "all":
                s = s[(s["b"] < 4) == (sub == "giants")]
            n = s.groupby("cluster")["b"].size()
            s = s[s["cluster"].isin(n.index[n >= 3])].reset_index(drop=True)
            names, c = np.unique(s["cluster"], return_inverse=True)
            if len(names) < 8:
                print(f"\n{SURVEYS[i]} {sub}: only {len(names)} shared clusters")
                continue
            ref = ap.loc[s["cluster"]].values
            truth = ap.loc[names].values
            forms = [x for x in FORMS if sub == "all" or x != "type"]
            diff = {x: np.zeros((nrep, len(names))) for x in forms}
            for r in range(nrep):
                fold = rng.permutation(np.arange(len(names)) % nfold)
                for k in range(nfold):
                    tr, te = fold[c] != k, fold[c] == k
                    for x in forms:
                        p = solve(s[tr], x, ref[tr], CLIP[SURVEYS[i]])
                        y = s["fe_h"].values[te]
                        base = y - columns(s[te], x.replace("+feh", "").replace("feh", "type"), y) @ (p[:-1] if "feh" in x else p)
                        # The [Fe/H] term must use the cluster's own corrected value, not APOGEE's
                        m = np.array([np.median(base[c[te] == j]) for j in np.flatnonzero(fold == k)])
                        if "feh" in x:
                            m = m / (1 + p[-1])
                        diff[x][r, fold == k] = m - truth[fold == k]
            print(f"\n{SURVEYS[i]} {sub}: {len(names)} shared clusters, {len(s)} stars, [Fe/H] {truth.min():+.2f} to {truth.max():+.2f}")
            mean = {x: diff[x].mean(axis=0) for x in forms}
            ok = np.abs(mean["one"]) < 0.25
            base = np.sqrt((mean["one"][ok] ** 2).mean())
            for x in forms:
                sc = np.sqrt((mean[x][ok] ** 2).mean())
                b = [np.sqrt((mean[x][ok][j] ** 2).mean()) - np.sqrt((mean["one"][ok][j] ** 2).mean())
                     for j in (rng.integers(0, ok.sum(), ok.sum()) for _ in range(500))]
                p = solve(s, x, ref, CLIP[SURVEYS[i]])
                print(f"   {x:9s} rms on left-out clusters {sc:.3f}   change {sc - base:+.3f} +- {np.std(b):.3f}   terms {np.round(p, 3)}")


if __name__ == "__main__":
    main(sys.argv[1])
