"""Final cluster [Fe/H] list on the APOGEE DR17 red-giant scale.

Uses the simplest correction that ``trend_choice.py`` supports for each survey:

- APOGEE: its own offset per star-type bin (giants 4200-5500 K, dwarfs 5000-6500 K)
- GALAH: one offset
- Gaia-ESO: an offset and a linear Teff term, giants only
- Gaia GSP-Spec: one offset, giants only

No survey gets an [Fe/H] term.  Each survey's error floor is what its left-out clusters
need beyond their statistical errors and APOGEE's own floor.

Run with ``python cluster_feh.py ROOT``.  Writes ``ROOT/cluster_feh.csv``.
"""

import sys

import numpy as np
import pandas as pd

from metallicity_scale import BEST, BINS, CLIP, SURVEYS, fit, load
from trend_choice import columns, solve

FORM = {"galah": "one", "ges": "teff", "gspspec": "one"}
GIANTS_ONLY = ("ges", "gspspec")
APOGEE_FLOOR = 0.025       # dex, from apogee_holdout.py
MAX_GIANT_MG = 3.0         # absolute G without reddening correction; fainter "giants" are mostly young stars


def means(d, x, name, clip):
    """Clipped cluster means.

    Parameters
    ----------
    d : pandas.DataFrame
        Stars.
    x : ndarray
        Corrected [Fe/H] of each star (dex).
    name : str
        Prefix for the output columns.
    clip : float
        Largest distance from the cluster median (dex).

    Returns
    -------
    pandas.DataFrame
        Index cluster; columns ``<name>``, ``<name>_e`` (statistical error, dex) and
        ``<name>_n``.  Clusters with fewer than three stars are dropped.
    """
    rows = {}
    for c, y in pd.Series(np.asarray(x), index=d["cluster"].values).groupby(level=0):
        y = y.values[np.abs(y.values - np.median(y.values)) < clip]
        if len(y) >= 3:
            rows[c] = (y.mean(), max(y.std(ddof=1), 0.04) / len(y) ** 0.5, len(y))
    return pd.DataFrame.from_dict(rows, orient="index", columns=[name, name + "_e", name + "_n"])


def main(root):
    """Build the list and print a summary.

    Parameters
    ----------
    root : str
        Clusters directory.
    """
    d = load(root)
    clu = pd.read_parquet(f"{root}/raw/clusters.parquet").set_index("name")
    mg = d["phot_g_mean_mag"] - 5 * np.log10(d["cluster"].map(clu["distance_50"]) / 10)
    d = d[(d["b"] >= 4) | (mg < MAX_GIANT_MG)].reset_index(drop=True)
    icl = np.unique(d["cluster"], return_inverse=True)[1]
    clip = np.array([CLIP[s] for s in SURVEYS])[d["is_"]]
    f = fit(d["fe_h"].values, icl, d["is_"].values * len(BINS) + d["b"].values, icl.max() + 1, clip)[1]
    d = d[d["b"].isin(BEST)]
    a = d[d["is_"] == 0]
    t = means(a, a["fe_h"] - f[a["b"]], "apogee", CLIP["apogee"])
    ap, floor = t["apogee"].copy(), {"apogee": APOGEE_FLOOR}
    rng = np.random.default_rng(4)
    for i, s in enumerate(SURVEYS[1:], 1):
        q = d[(d["is_"] == i) & ((d["b"] < 4) | (s not in GIANTS_ONLY))].reset_index(drop=True)
        tr = q[q["cluster"].isin(ap.index)]
        n = tr["cluster"].value_counts()
        tr = tr[tr["cluster"].isin(n.index[n >= 3])]
        ref = ap.loc[tr["cluster"]].values
        p = solve(tr, FORM[s], ref, CLIP[s])
        names, c = np.unique(tr["cluster"], return_inverse=True)
        out = np.zeros((30, len(names)))
        for r in range(30):                                  # clusters left out in six groups
            fold = rng.permutation(np.arange(len(names)) % 6)
            for k in range(6):
                pk = solve(tr[fold[c] != k], FORM[s], ref[fold[c] != k], CLIP[s])
                y = tr["fe_h"].values - columns(tr, FORM[s], ref) @ pk
                for j in np.flatnonzero(fold == k):
                    out[r, j] = np.median(y[c == j]) - ap[names[j]]
        diff = out.mean(axis=0)
        m = means(q, q["fe_h"].values - columns(q, FORM[s], np.zeros(len(q))) @ p, s, CLIP[s])
        ok = np.abs(diff) < 0.25
        both = [x for x in names[ok] if x in m.index]
        stat2 = np.median(m.loc[both, s + "_e"] ** 2 + t.loc[both, "apogee_e"] ** 2)
        rms = np.sqrt((diff[ok] ** 2).mean())
        floor[s] = float(np.sqrt(max(rms ** 2 - stat2 - APOGEE_FLOOR ** 2, 0.02 ** 2)))
        print(f"{s}: terms {np.round(p, 3)}  {len(names)} shared clusters, left-out rms {rms:.3f}, {(~ok).sum()} beyond 0.25; "
              f"error floor {floor[s]:.3f}; {len(m)} clusters")
        t = t.join(m, how="outer")
    w = pd.DataFrame({s: 1 / (t[s + "_e"] ** 2 + floor[s] ** 2) for s in SURVEYS})
    x = t[list(SURVEYS)]
    t["fe_h"] = (w * x).sum(axis=1) / w.sum(axis=1)
    t["err"] = w.sum(axis=1) ** -0.5
    t["nsurvey"] = x.notna().sum(axis=1)
    t["chi2"] = (w * x.sub(t["fe_h"], axis=0) ** 2).sum(axis=1)
    t["agree"] = t["chi2"] < t["nsurvey"].map({1: 1e-6, 2: 6.6, 3: 9.2, 4: 11.3})           # 1% level
    t["distance_pc"] = clu["distance_50"].reindex(t.index)
    t["n_members"] = clu["n_stars_p>0.5"].reindex(t.index)
    t = t[["fe_h", "err", "nsurvey", "agree", "distance_pc", "n_members"] + [c for s in SURVEYS for c in (s, s + "_e", s + "_n")]]
    t.round(4).to_csv(f"{root}/cluster_feh.csv", index_label="cluster")
    good = t["agree"] & (t["err"] < 0.05)
    print(f"\n{len(t)} clusters, number of surveys {t['nsurvey'].value_counts().sort_index().to_dict()}; [Fe/H] {t['fe_h'].min():.2f}"
          f" to {t['fe_h'].max():.2f}; error < 0.05 and surveys agree: {good.sum()}; of those within 2 kpc with 100+ members:"
          f" {(good & (t['distance_pc'] < 2000) & (t['n_members'] >= 100)).sum()}")
    print("Gaia only:", (t[["apogee", "galah", "ges"]].isna().all(axis=1)).sum(), "clusters")
    print("disagree:\n", t.loc[~t["agree"], ["fe_h"] + list(SURVEYS)].round(3))
    print(t.loc[["Melotte_22", "Melotte_25", "NGC_2632", "NGC_752", "Ruprecht_147", "NGC_2682"], ["fe_h", "err"] + list(SURVEYS)].round(3))


if __name__ == "__main__":
    main(sys.argv[1])
