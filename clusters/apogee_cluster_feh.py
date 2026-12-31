"""Corrected APOGEE DR17 [Fe/H] for every cluster with enough stars.

Uses giants (4200-5500 K) and warm dwarfs (5000-6500 K), where the correction from
``apogee_trend.py`` is at most ~0.02 dex.  Cool dwarfs (4000-5000 K) are used only if a
cluster has fewer than three of those.  Stars below 4000 K are not used.

Run with ``python apogee_cluster_feh.py ROOT``.  Writes ``ROOT/apogee_cluster_feh.csv``.
"""

import sys

import numpy as np
import pandas as pd
from astropy.table import Table

from apogee_trend import BINS, YOUNG, fit

FLOOR = 0.025     # dex: rms difference between giants and warm dwarfs after correction
#: Optical spectroscopy, read from abstracts and search summaries (dex)
OPTICAL = {"Melotte_25": (0.146, "Cummings et al. 2017"), "NGC_2632": (0.156, "Cummings et al. 2017")}


def main(root):
    """Derive the correction, apply it, and write the cluster table.

    Parameters
    ----------
    root : str
        Clusters directory, with ``apogee_members.fits``.
    """
    d = Table.read(f"{root}/apogee_members.fits").to_pandas()
    d["cluster"] = [x.decode().strip() if isinstance(x, bytes) else x.strip() for x in d["cluster"]]
    d = d[(d["snr"] > 50) & (d["logg"] > -1) & (d["fe_h"].abs() < 1.5)
          & ((np.asarray(d["aspcap_flag"], dtype=np.int64) & (1 << 23)) == 0)].reset_index(drop=True)
    b = np.full(len(d), -1)
    for k, (kind, lo, hi) in enumerate(BINS):
        b[((d["logg"] < 3.6) == (kind == "giant")) & (d["teff"] >= lo) & (d["teff"] < hi)] = k
    d["bin"] = b
    d = d[b >= 0].reset_index(drop=True)
    s = d[~d["cluster"].isin(YOUNG)]
    n = s.groupby("cluster")["bin"].nunique()
    s = s[s["cluster"].isin(n.index[n >= 2])]
    names, icl = np.unique(s["cluster"], return_inverse=True)
    f = np.nan_to_num(fit(s["fe_h"].values, icl, s["bin"].values, len(names))[1])
    best = [k for k, (t, lo, _) in enumerate(BINS) if (t == "giant" and lo >= 4200) or (t == "dwarf" and 5000 <= lo < 6500)]
    cool = [k for k, (t, lo, _) in enumerate(BINS) if t == "dwarf" and 4000 <= lo < 5000]
    rows = []
    for name, g in d.groupby("cluster"):
        use, kind = g[g["bin"].isin(best)], "giants/warm dwarfs"
        if len(use) < 3:
            use, kind = g[g["bin"].isin(best + cool)], "includes cool dwarfs"
        if len(use) < 3:
            continue
        x = use["fe_h"].values - f[use["bin"].values]
        x = x[np.abs(x - np.median(x)) < 0.15]
        if len(x) < 3:
            continue
        stat = x.std(ddof=1) / len(x) ** 0.5
        rows.append((name, x.mean(), stat, np.hypot(stat, FLOOR), len(x), int((use["logg"] < 3.6).sum()), kind))
    t = pd.DataFrame(rows, columns=["cluster", "fe_h", "err_stat", "err_total", "n", "n_giants", "stars"])
    t.round(4).to_csv(f"{root}/apogee_cluster_feh.csv", index=False)
    print(len(t), "clusters;", (t["stars"] != "giants/warm dwarfs").sum(), "need cool dwarfs;",
          "[Fe/H] range %.2f to %.2f" % (t["fe_h"].min(), t["fe_h"].max()), "; median total error %.3f" % t["err_total"].median())
    o = Table.read(f"{root}/raw/occam_cluster-DR19-v2.fits").to_pandas()
    o["Name"] = [x.decode().strip() if isinstance(x, bytes) else x.strip() for x in o["Name"]]
    m = t.merge(o[["Name", "Fe_H_ASPCAP", "Num_Stars_ASPCAP"]], left_on="cluster", right_on="Name")
    diff = m["fe_h"] - m["Fe_H_ASPCAP"]
    print(f"minus OCCAM DR19: median {diff.median():+.3f}, robust scatter {1.483 * (diff - diff.median()).abs().median():.3f}, n={len(m)}")
    for c in ("Melotte_22", "Melotte_25", "NGC_2632", "NGC_752", "Ruprecht_147", "NGC_2682"):
        r = m[m["cluster"] == c].iloc[0]
        print(f"   {c:13s} corrected {r['fe_h']:+.3f} +- {r['err_total']:.3f} (n={r['n']}), OCCAM {r['Fe_H_ASPCAP']:+.3f}, optical {OPTICAL.get(c, '')}")


if __name__ == "__main__":
    main(sys.argv[1])
