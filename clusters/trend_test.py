"""Is a single [Fe/H] offset per survey enough, or are trends needed?

Two tests, both against APOGEE:

1. Stars observed by both surveys.  The difference is fitted with a constant, then with
   linear terms in Teff, logg and [Fe/H].  No cluster assumptions are needed.
2. All cluster stars.  Models of increasing complexity are fitted with whole clusters left
   out, and scored by how well the surveys then agree on those clusters.

In test 1 the [Fe/H] term uses the mean of the two surveys, because errors in either one
would otherwise create a false slope.

Run with ``python trend_test.py ROOT``.
"""

import sys

import numpy as np

from metallicity_scale import BINS, CLIP, SURVEYS, load

T0, G0 = {"giant": 4800.0, "dwarf": 5700.0}, {"giant": 2.6, "dwarf": 4.4}


def robust_fit(a, y, clip=3.0, niter=10):
    """Least squares with sigma clipping.

    Parameters
    ----------
    a : ndarray, shape (n, p)
        Design matrix.
    y : ndarray, shape (n,)
        Data.
    clip : float, optional
        Rejection limit in robust standard deviations.
    niter : int, optional
        Number of rounds.

    Returns
    -------
    p : ndarray
        Coefficients.
    keep : ndarray of bool
        Points used.
    """
    keep = np.abs(y - np.median(y)) < 0.5
    for _ in range(niter):
        p = np.linalg.lstsq(a[keep], y[keep], rcond=None)[0]
        r = y - a @ p
        s = max(1.483 * np.median(np.abs(r[keep] - np.median(r[keep]))), 0.02)
        keep = np.abs(r) < clip * s
    return p, keep


def common_stars(d, rng):
    """Test 1: print the trend of each survey minus APOGEE for shared stars.

    Parameters
    ----------
    d : pandas.DataFrame
        Output of ``metallicity_scale.load``.
    rng : numpy.random.Generator
        For the bootstrap errors.
    """
    print("\n1. Stars in both surveys: survey minus APOGEE (slopes per 1000 K, per dex in logg, per dex in [Fe/H])")
    ap = d[d["is_"] == 0].set_index("source_id")
    for i in range(1, len(SURVEYS)):
        o = d[d["is_"] == i].set_index("source_id")
        m = ap.join(o, how="inner", lsuffix="_a", rsuffix="_o")
        giant = m["b_a"].map(lambda k: BINS[k][0] == "giant")
        for kind in ("giant", "dwarf"):
            s = m[giant == (kind == "giant")]
            if kind == "dwarf":
                s = s[s["teff_a"] > 4500]                   # the known cool-dwarf problem is treated separately
            if len(s) < 15:
                print(f"   {SURVEYS[i]:8s} {kind}s: only {len(s)} shared stars")
                continue
            y = (s["fe_h_o"] - s["fe_h_a"]).values
            x = np.column_stack([np.ones(len(s)), (s["teff_a"] - T0[kind]) / 1000, s["logg_a"] - G0[kind],
                                 0.5 * (s["fe_h_a"] + s["fe_h_o"])])
            p0, k0 = robust_fit(x[:, :1], y)
            txt = f"   {SURVEYS[i]:8s} {kind}s n={len(s):4d}  offset {p0[0]:+.3f}  scatter {np.std((y - p0[0])[k0]):.3f}"
            for name, col in (("Teff", 1), ("logg", 2), ("[Fe/H]", 3)):
                a = x[:, [0, col]]
                p, k = robust_fit(a, y)
                b = [robust_fit(a[j], y[j])[0][1] for j in (rng.integers(0, len(y), len(y)) for _ in range(200))]
                txt += f" | {name} {p[1]:+.3f}+-{np.std(b):.3f} (scatter {np.std((y - a @ p)[k]):.3f})"
            print(txt)


def design(d, level, feh):
    """Columns of the survey correction for one model.

    Parameters
    ----------
    d : pandas.DataFrame
        Stars.
    level : str
        ``one`` (one offset per survey), ``type`` (separate for giants and dwarfs), ``teff``
        (plus a linear Teff term for each) or ``teff+feh`` (plus one [Fe/H] slope per survey).
    feh : ndarray
        Current estimate of each star's cluster [Fe/H] (dex), for the last model.

    Returns
    -------
    ndarray, shape (n, p)
        The columns.  APOGEE giants have no constant: they define the zero point.
    """
    g = (d["b"] < 4).values
    i = d["is_"].values
    te = np.where(g, (d["teff"] - T0["giant"]) / 1000, (d["teff"] - T0["dwarf"]) / 1000)
    cols = []
    for s in range(len(SURVEYS)):
        if level == "one":
            if s:
                cols.append(i == s)
        else:
            if s:
                cols.append((i == s) & g)
            cols.append((i == s) & ~g)
        if level.startswith("teff"):
            cols += [((i == s) & g) * te, ((i == s) & ~g) * te]
        if level.endswith("feh") and s:
            cols.append((i == s) * feh)
    return np.column_stack(cols).astype(float)


def cluster_fit(d, level, clip):
    """Fit one model by alternating cluster constants and correction terms.

    Parameters
    ----------
    d : pandas.DataFrame
        Stars, with integer column ``c`` for the cluster.
    level : str
        Model, see ``design``.
    clip : ndarray
        Rejection limit of each star (dex).

    Returns
    -------
    ndarray
        Coefficients of the ``design`` columns.
    """
    y, c = d["fe_h"].values, d["c"].values
    n = c.max() + 1
    const = d.groupby("c")["fe_h"].median().reindex(range(n)).values
    keep = np.abs(y - const[c]) < 0.4
    p = None
    for it in range(12):
        a = design(d, level, const[c])
        # Remove each cluster's mean from data and columns: this is the exact joint fit
        cnt = np.maximum(np.bincount(c[keep], minlength=n), 1)
        mean = lambda v: np.bincount(c[keep], v[keep], minlength=n) / cnt      # noqa: E731
        am = np.column_stack([mean(a[:, j]) for j in range(a.shape[1])])
        p = np.linalg.lstsq((a - am[c])[keep], (y - mean(y)[c])[keep], rcond=None)[0]
        const = mean(y - a @ p)
        keep = np.abs(y - a @ p - const[c]) < clip * max(1.0, 2.5 - 0.3 * it)
    return p


def left_out(d, rng, nfold=8):
    """Test 2: score each model on clusters left out of the fit.

    The score is the disagreement of cluster means between each survey and APOGEE, using
    giants at 4200-5500 K and dwarfs at 5000-6500 K.

    Parameters
    ----------
    d : pandas.DataFrame
        Output of ``metallicity_scale.load``.
    rng : numpy.random.Generator
        Assigns clusters to folds.
    nfold : int, optional
        Number of groups of clusters left out in turn.
    """
    good = ((d["b"] < 4) & d["teff"].between(4200, 5500)) | ((d["b"] >= 4) & d["teff"].between(5000, 6500))
    d = d[good].reset_index(drop=True)
    d["c"] = np.unique(d["cluster"], return_inverse=True)[1]
    clip = np.array([CLIP[s] for s in SURVEYS])[d["is_"]]
    fold = rng.permutation(np.arange(d["c"].max() + 1) % nfold)[d["c"]]
    print("\n2. Clusters left out: survey minus APOGEE cluster means, scatter (dex), number of clusters, and remaining"
          " slope with [Fe/H]")
    for level in ("one", "type", "teff", "teff+feh"):
        cor = np.full(len(d), np.nan)
        for k in range(nfold):
            tr = d[fold != k].copy()
            tr["c"] = np.unique(tr["c"], return_inverse=True)[1]
            p = cluster_fit(tr, level, clip[fold != k])
            te = d[fold == k]
            base = te["fe_h"].values.copy()
            for _ in range(3):                                # the [Fe/H] term needs the corrected value itself
                base = te["fe_h"].values - design(te, level, base) @ p
            cor[fold == k] = base
        d["x"] = cor
        t = d.groupby(["cluster", "is_"])["x"].agg(["median", "count"]).reset_index()
        t = t[t["count"] >= 3].pivot(index="cluster", columns="is_", values="median")
        txt = f"   {level:9s}"
        for s in range(1, len(SURVEYS)):
            ok = t[0].notna() & t[s].notna()
            dx = (t[s] - t[0])[ok].values
            q = np.abs(dx - np.median(dx)) < 0.2
            sl = np.polyfit(0.5 * (t[s] + t[0])[ok].values[q], dx[q], 1)[0]
            txt += f" | {SURVEYS[s]} {np.median(dx):+.3f}, scatter {1.483 * np.median(np.abs(dx - np.median(dx))):.3f}, rms {dx[q].std():.3f}, n={ok.sum()}, slope {sl:+.2f}"
        print(txt)


if __name__ == "__main__":
    stars, gen = load(sys.argv[1]), np.random.default_rng(2)
    common_stars(stars, gen)
    left_out(stars, gen)
