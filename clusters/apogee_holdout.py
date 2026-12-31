"""Leave-one-cluster-out test of the APOGEE [Fe/H] correction from ``apogee_trend.py``.

For each cluster the correction is derived from all the other clusters.  The cluster's own
[Fe/H] is then measured separately from its giants, warm dwarfs (5000-6500 K) and cool
dwarfs (3500-5000 K), before and after correcting.  If the correction works, the
three groups agree.

Run with ``python apogee_holdout.py ROOT``.
"""

import sys

import numpy as np
from astropy.table import Table

from apogee_trend import BINS, YOUNG, fit

GROUPS = {"giants": [k for k, b in enumerate(BINS) if b[0] == "giant"]}
GROUPS["warm"] = [k for k, b in enumerate(BINS) if b[0] == "dwarf" and 5000 <= b[1] < 6500]
GROUPS["cool"] = [k for k, b in enumerate(BINS) if b[0] == "dwarf" and 3500 <= b[1] < 5000]


def main(root):
    """Run the test and print the differences between groups.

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
    d, b = d[b >= 0].reset_index(drop=True), b[b >= 0]
    y, cl = d["fe_h"].values, d["cluster"].values
    use = ~np.isin(cl, list(YOUNG))
    diffs = {}
    print("cluster          group     n   before   after   (after: 1-sigma error of the mean)")
    for name in np.unique(cl):
        me = cl == name
        have = [g for g, ks in GROUPS.items() if (np.isin(b, ks) & me).sum() >= 4]
        if len(have) < 2:
            continue
        rest = use & ~me
        ok = [c for c in np.unique(cl[rest]) if len(set(b[rest & (cl == c)])) >= 2]
        rest &= np.isin(cl, ok)
        names, icl = np.unique(cl[rest], return_inverse=True)
        f = np.nan_to_num(fit(y[rest], icl, b[rest], len(names))[1])
        val = {}
        for g in have:
            m = me & np.isin(b, GROUPS[g])
            raw, cor = y[m], (y - f[b])[m]
            s = np.abs(cor - np.median(cor)) < 0.15
            val[g] = np.mean(raw[s]), np.mean(cor[s])
            print(f"{name:15s}  {g:7s} {s.sum():3d}  {val[g][0]:+.3f}  {val[g][1]:+.3f}  +-{cor[s].std() / max(s.sum() - 1, 1) ** 0.5:.3f}")
        for i, g in enumerate(have):
            for h in have[i + 1:]:
                diffs.setdefault((g, h), []).append((name in YOUNG, val[h][0] - val[g][0], val[h][1] - val[g][1]))
    print("\ndifferences between groups, clusters older than 200 Myr:")
    for k, v in diffs.items():
        a = np.array([x[1:] for x in v if not x[0]])
        if len(a):
            print(f"   {k[1]} - {k[0]}: n={len(a)}  before mean {a[:, 0].mean():+.3f} rms {np.sqrt((a[:, 0]**2).mean()):.3f}"
                  f"   after mean {a[:, 1].mean():+.3f} rms {np.sqrt((a[:, 1]**2).mean()):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
