"""Measure how APOGEE DR17 [Fe/H] depends on star type inside open clusters.

Model: ``[Fe/H](star) = C(cluster) + f(type)``, with one constant per cluster and one
offset per star-type bin shared by all clusters.  Bins are in calibrated Teff, separately
for giants and dwarfs.  ``f`` is zero for the reference bin (red giants at 4600-5000 K).
It is fitted by clipped least squares, and its errors come from resampling whole clusters.

``f`` contains both APOGEE's errors and real changes in surface [Fe/H] from diffusion,
which lowers it near the turnoff.

Run with ``python apogee_trend.py ROOT``.
"""

import sys

import numpy as np
from astropy.table import Table

BINS = ([("giant", a, b) for a, b in ((3500, 4200), (4200, 4600), (4600, 5000), (5000, 5500))]
        + [("dwarf", a, b) for a, b in ((3000, 3500), (3500, 4000), (4000, 4500), (4500, 5000), (5000, 5500),
                                        (5500, 6000), (6000, 6500), (6500, 7000))])
REF = 2                                    # index of the reference bin
YOUNG = {"Melotte_22", "Melotte_20"}       # < 200 Myr: spots and activity, shown separately


def fit(y, icl, ibin, ncl, clip=0.15, niter=6):
    """Fit cluster constants and shared bin offsets.

    Parameters
    ----------
    y : ndarray, shape (n,)
        [Fe/H] of each star (dex).
    icl, ibin : ndarray of int, shape (n,)
        Cluster and bin index of each star.
    ncl : int
        Number of clusters.
    clip : float, optional
        Residuals above this (dex) are rejected: field stars and bad fits.

    Returns
    -------
    c, f : ndarray
        Cluster constants and bin offsets (dex).  Bins without data are NaN.
    keep : ndarray of bool
        Stars kept.
    """
    nb = len(BINS)
    a = np.zeros((len(y), ncl + nb))
    a[np.arange(len(y)), icl] = 1
    a[np.arange(len(y)), ncl + ibin] = 1
    # Start from cluster medians so that field stars do not pull the first fit
    med = np.array([np.median(y[icl == j]) if (icl == j).any() else 0 for j in range(ncl)])
    keep = np.abs(y - med[icl]) < 0.3
    a[:, ncl + REF] = 0
    for _ in range(niter):
        used = a[keep].any(axis=0)
        p = np.zeros(ncl + nb)
        p[used] = np.linalg.lstsq(a[keep][:, used], y[keep], rcond=None)[0]
        keep = np.abs(y - a @ p) < clip
    f = p[ncl:].copy()
    f[[not (keep & (ibin == k)).any() for k in range(nb)]] = np.nan
    return p[:ncl], f, keep


def main(root):
    """Fit the trend for calibrated and raw [Fe/H] and print it.

    Parameters
    ----------
    root : str
        Clusters directory, with ``apogee_members.fits``.
    """
    d = Table.read(f"{root}/apogee_members.fits").to_pandas()
    d["cluster"] = d["cluster"].str.decode("utf-8").str.strip() if isinstance(d["cluster"].iloc[0], bytes) else d["cluster"].str.strip()
    good = (d["snr"] > 50) & (d["teff"] > 2900) & (d["teff"] < 7000) & (d["logg"] > -1) & (d["fe_h"].abs() < 1.5)
    good &= (np.asarray(d["aspcap_flag"], dtype=np.int64) & (1 << 23)) == 0          # STAR_BAD
    d = d[good].reset_index(drop=True)
    giant = d["logg"] < 3.6
    ibin = np.full(len(d), -1)
    for k, (kind, lo, hi) in enumerate(BINS):
        ibin[(giant == (kind == "giant")) & (d["teff"] >= lo) & (d["teff"] < hi)] = k
    d["bin"] = ibin
    d = d[d["bin"] >= 0]
    print(len(d), "good stars in", d["cluster"].nunique(), "clusters")
    rng = np.random.default_rng(1)
    old = d[~d["cluster"].isin(YOUNG)]
    results = {}
    for col in ("fe_h", "fe_h_spec", "m_h"):
        s = old[np.isfinite(old[col]) & (old[col] > -2)]
        n_type = s.groupby("cluster")["bin"].nunique()
        s = s[s["cluster"].isin(n_type.index[n_type >= 2])]                 # one bin says nothing about f
        names, icl = np.unique(s["cluster"], return_inverse=True)
        y, b = s[col].values, s["bin"].values
        c, f, keep = fit(y, icl, b, len(names))
        boot = []
        for _ in range(200):
            pick = rng.integers(0, len(names), len(names))
            idx = [np.flatnonzero(icl == j) for j in pick]
            lab = np.concatenate([np.full(len(i), n) for n, i in enumerate(idx)])
            i = np.concatenate(idx)
            boot.append(fit(y[i], lab, b[i], len(names))[1])
        err = np.nanstd(boot, axis=0)
        results[col] = (names, c, f, err)
        print(f"\n{col}: {keep.sum()} of {len(y)} stars kept, {len(names)} clusters")
        for k, (kind, lo, hi) in enumerate(BINS):
            m = keep & (b == k)
            r = (y - c[icl] - f[b])[m]
            if m.sum():
                print(f"   {kind} {lo}-{hi} K: {f[k]:+.3f} +- {err[k]:.3f}  n={m.sum():4d} in {len(set(icl[m])):3d} clusters"
                      f"  scatter {r.std():.3f}")
    names, c, f, err = results["fe_h"]
    print("\ncluster constants on the giant scale (fe_h):")
    for want in ("Melotte_25", "NGC_2632", "NGC_752", "Ruprecht_147", "NGC_2682", "Melotte_111", "NGC_188", "NGC_6791", "NGC_6819"):
        if want in names:
            print(f"   {want}: {c[list(names).index(want)]:+.3f}")
    print("\nmedian fe_h by bin, individual clusters (n):")
    for want in ("Melotte_22", "Melotte_25", "NGC_2632", "NGC_752", "Ruprecht_147", "NGC_2682"):
        g = d[d["cluster"] == want].groupby("bin")["fe_h"].agg(["median", "count"])
        print("  ", want, "; ".join(f"{BINS[k][0][0]}{BINS[k][1]}-{BINS[k][2]} {r['median']:+.3f} ({int(r['count'])})" for k, r in g.iterrows()))


if __name__ == "__main__":
    main(sys.argv[1])
