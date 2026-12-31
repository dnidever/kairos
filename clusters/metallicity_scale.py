"""Put APOGEE, GALAH, Gaia-ESO and Gaia GSP-Spec cluster [Fe/H] on one scale.

One fit to all stars of all surveys: ``[Fe/H] = C(cluster) + f(survey, star type)``.
The zero point is APOGEE DR17 red giants at 4600-5000 K.  Clusters observed by more than one
survey, or in more than one star type, tie everything together.

Each cluster's value then comes from the best star types only (giants 4200-5500 K and dwarfs
5000-6500 K).  A survey's error floor is found by comparing its cluster values with APOGEE's.

Run with ``python metallicity_scale.py ROOT``.  Writes ``ROOT/cluster_feh_bins.csv``.
"""

import sys

import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import lsqr

SURVEYS = ("apogee", "galah", "ges", "gspspec")
BINS = ([("giant", a, b) for a, b in ((3500, 4200), (4200, 4600), (4600, 5000), (5000, 5500))]
        + [("dwarf", a, b) for a, b in ((3500, 4000), (4000, 4500), (4500, 5000), (5000, 5500), (5500, 6000), (6000, 6500),
                                        (6500, 7000))])
REF = 2
BEST = [k for k, (t, a, _) in enumerate(BINS) if (t == "giant" and a >= 4200) or (t == "dwarf" and 5000 <= a < 6500)]
CLIP = {"apogee": 0.15, "galah": 0.2, "ges": 0.2, "gspspec": 0.25}       # dex


def load(root):
    """Read the survey tables and apply quality cuts.

    Parameters
    ----------
    root : str
        Clusters directory.

    Returns
    -------
    pandas.DataFrame
        One row per star and survey, with survey index ``is_`` and star-type bin ``b``.
    """
    clu = pd.read_parquet(f"{root}/raw/clusters.parquet").set_index("name")
    out = []
    for i, s in enumerate(SURVEYS):
        d = Table.read(f"{root}/survey_{s}.fits").to_pandas()
        for c in d.columns[d.dtypes == object]:
            d[c] = [x.decode().strip() if isinstance(x, bytes) else str(x).strip() for x in d[c]]
        for c in ("teff", "logg", "fe_h"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        # A batch with no rows turns the IDs into text; they must be integers to match surveys
        d["source_id"] = [int(x) for x in d["source_id"]]
        if s == "apogee":
            q = (d["snr"] > 50) & ((d["flag"].astype(float).fillna(0).astype("int64") & (1 << 23)) == 0)
        elif s == "galah":
            q = (d["snr"] > 30) & (d["flag"].astype(float) == 0) & (d["flag_fe_h"].astype(float) == 0)
        elif s == "ges":
            q = d["snr"] > 20
        else:
            # The first 13 characters flag broadening, extrapolation, noise and parameter problems
            q = d["flag"].map(lambda x: len(x) >= 13 and set(x[:13]) <= set("01"))
        d = d[q & d["fe_h"].between(-1.5, 0.8)].copy()
        # No reddening correction, so the limit is generous: it removes pre-main-sequence stars
        mg = d["phot_g_mean_mag"] - 5 * np.log10(d["cluster"].map(clu["distance_50"]) / 10)
        giant = d["logg"] < 3.6
        d["b"] = -1
        for k, (t, a, b) in enumerate(BINS):
            d.loc[(giant == (t == "giant")) & (d["teff"] >= a) & (d["teff"] < b), "b"] = k
        d = d[(d["b"] >= 0) & (~giant | ((mg < 4) & (d["logg"] > 1)))]
        d["is_"] = i
        print(f"{s}: {len(d)} good stars in {d['cluster'].nunique()} clusters")
        out.append(d[["source_id", "cluster", "is_", "b", "fe_h", "teff", "logg", "phot_g_mean_mag"]])
    return pd.concat(out, ignore_index=True)


def fit(y, icl, isb, ncl, clip, niter=8):
    """Fit cluster constants and survey-by-type offsets.

    Parameters
    ----------
    y : ndarray, shape (n,)
        [Fe/H] (dex).
    icl, isb : ndarray of int, shape (n,)
        Cluster index, and survey * nbin + bin index.
    ncl : int
        Number of clusters.
    clip : ndarray, shape (n,)
        Rejection limit of each star (dex).
    niter : int, optional
        Number of clipping rounds; the first ones use wider limits.

    Returns
    -------
    c, f : ndarray
        Cluster constants and offsets (dex); offsets without data are NaN.
    keep : ndarray of bool
        Stars used.
    """
    n, nf = len(y), len(SURVEYS) * len(BINS)
    rows = np.arange(n)
    free = isb != REF                                       # APOGEE reference bin: fixed at zero
    a = coo_matrix((np.ones(n + free.sum()), (np.r_[rows, rows[free]], np.r_[icl, ncl + isb[free]])), (n, ncl + nf))
    a = csr_matrix(a)
    keep = np.ones(n, bool)
    p = np.zeros(ncl + nf)
    for i in range(niter):
        p = lsqr(a[keep], y[keep], atol=1e-10, btol=1e-10, iter_lim=4000)[0]
        keep = np.abs(y - a @ p) < clip * max(1.0, 3 - i)
    f = p[ncl:].copy()
    f[np.bincount(isb[keep], minlength=nf) < 3] = np.nan
    f[REF] = 0
    return p[:ncl], f, keep


def cluster_means(d, f):
    """Mean corrected [Fe/H] per cluster and survey, from the best star types.

    Parameters
    ----------
    d : pandas.DataFrame
        Output of ``load``.
    f : ndarray
        Offsets from ``fit``.

    Returns
    -------
    pandas.DataFrame
        ``cluster``, ``is_``, ``x`` (dex), ``e`` (statistical error, dex), ``n``.
    """
    s = d[d["b"].isin(BEST)].copy()
    s["y"] = s["fe_h"] - f[s["is_"] * len(BINS) + s["b"]]
    rows = []
    for (c, i), g in s[np.isfinite(s["y"])].groupby(["cluster", "is_"]):
        y = g["y"].values
        y = y[np.abs(y - np.median(y)) < CLIP[SURVEYS[i]]]
        if len(y) >= 3:
            # Do not trust an accidentally small scatter from a few stars
            rows.append((c, i, y.mean(), max(y.std(ddof=1), 0.04) / len(y) ** 0.5, len(y)))
    return pd.DataFrame(rows, columns=["cluster", "is_", "x", "e", "n"])


def main(root):
    """Fit the scale, estimate errors, and write the combined list.

    Parameters
    ----------
    root : str
        Clusters directory.
    """
    d = load(root)
    nb = len(BINS)
    isb = d["is_"].values * nb + d["b"].values
    names, icl = np.unique(d["cluster"], return_inverse=True)
    clip = np.array([CLIP[s] for s in SURVEYS])[d["is_"]]
    _, f, keep = fit(d["fe_h"].values, icl, isb, len(names), clip)
    # Errors: resample whole clusters
    rng, boot = np.random.default_rng(1), []
    order = np.argsort(icl, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(icl))]
    for _ in range(40):
        idx = [order[start[j]:start[j + 1]] for j in rng.integers(0, len(names), len(names))]
        i = np.concatenate(idx)
        boot.append(fit(d["fe_h"].values[i], np.repeat(np.arange(len(idx)), [len(k) for k in idx]), isb[i], len(idx), clip[i], 5)[1])
    err = np.nanstd(boot, axis=0)
    print("\noffsets (dex) from APOGEE giants at 4600-5000 K; stars used in parentheses")
    print("%-18s" % "" + "".join("%26s" % s for s in SURVEYS))
    n = np.bincount(isb[keep], minlength=len(f))
    for k, (t, a, b) in enumerate(BINS):
        print("%-18s" % f"{t} {a}-{b}" + "".join(
            "%26s" % (f"{f[i * nb + k]:+.3f} +- {err[i * nb + k]:.3f} ({n[i * nb + k]})" if np.isfinite(f[i * nb + k]) else "-")
            for i in range(len(SURVEYS))))
    m = cluster_means(d, f)
    piv, pe = m.pivot(index="cluster", columns="is_", values="x"), m.pivot(index="cluster", columns="is_", values="e")
    floor = {0: 0.025}
    print("\ncluster values against APOGEE after the correction")
    for i in range(1, len(SURVEYS)):
        ok = piv[0].notna() & piv[i].notna()
        dx, x = (piv[i] - piv[0])[ok], piv[0][ok]
        stat2 = (pe[i] ** 2 + pe[0] ** 2)[ok]
        rob = 1.483 * (dx - dx.median()).abs().median()
        floor[i] = float(np.sqrt(max(rob ** 2 - stat2.median() - floor[0] ** 2, 0.02 ** 2)))
        good = (dx - dx.median()).abs() < 3 * max(rob, 0.03)
        slope, _ = np.polyfit(x[good], dx[good], 1)
        sboot = [np.polyfit(x[good].values[j], dx[good].values[j], 1)[0]
                 for j in (rng.integers(0, good.sum(), good.sum()) for _ in range(300))]
        print(f"   {SURVEYS[i]:8s} n={ok.sum():3d}  median {dx.median():+.3f}  mean of good {dx[good].mean():+.3f}  robust scatter {rob:.3f}"
              f"  outliers {(~good).sum()}  slope with [Fe/H] {slope:+.2f} +- {np.std(sboot):.2f}  error floor {floor[i]:.3f}")
    rows = []
    for c, g in m.groupby("cluster"):
        w = 1 / (g["e"] ** 2 + g["is_"].map(floor) ** 2)
        x = (w * g["x"]).sum() / w.sum()
        chi2 = (w * (g["x"] - x) ** 2).sum()
        rows.append(dict(cluster=c, fe_h=x, err=w.sum() ** -0.5, nsurvey=len(g), chi2=chi2, nstars=g["n"].sum(),
                         **{SURVEYS[i]: v for i, v in zip(g["is_"], g["x"])}))
    t = pd.DataFrame(rows)
    t["agree"] = t["chi2"] < np.array([0, 6.6, 9.2, 11.3])[t["nsurvey"] - 1] + 1e-9       # 1% level
    t.round(4).to_csv(f"{root}/cluster_feh_bins.csv", index=False)
    print(f"\n{len(t)} clusters: by number of surveys {t['nsurvey'].value_counts().sort_index().to_dict()}, with APOGEE "
          f"{t['apogee'].notna().sum()}, surveys disagree in {(~t['agree']).sum()}; [Fe/H] {t['fe_h'].min():.2f} to {t['fe_h'].max():.2f}")
    print("disagree:", t.loc[~t["agree"], "cluster"].tolist())
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        six = ["Melotte_22", "Melotte_25", "NGC_2632", "NGC_752", "Ruprecht_147", "NGC_2682"]
        print(t[t["cluster"].isin(six)].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
