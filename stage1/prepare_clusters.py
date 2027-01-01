#!/usr/bin/env python
"""Prepare the stage 1 clusters for the fit.

Data: members and parallaxes from Gaia DR4, magnitudes from Gaia DR3 (the model grids are for
the EDR3 passbands, and DR4 magnitudes differ by up to 0.03 mag with a color trend) and 2MASS.
Every star is moved to the mean distance of its cluster with its own parallax.

Usage: prepare_clusters.py ROOT.  Uses the clusters found in ROOT/members_photometry.fits.  Writes ROOT/stage1_corrected.npz and ROOT/stage1_raw.npz (with
and without Gaia's tentative parallax correction).  Needs pandas, unlike the fit.
"""

import sys

import numpy as np

#: Name: (name in the metallicity list, A_V, error, log age, error, kind of independent age).
#: Lithium: Burke+2004 (126-148 Myr) and other published values near 110-130 Myr for the Pleiades;
#: Martin+2018 (650 Myr; 800-975 with other models) for the Hyades.  Eclipsing binaries:
#: arXiv 2210.11649, 1808.07482, 2011.08365.  They depend on stellar models, hence the wide errors.
#: Clusters added 2026-12-31.  Lithium: Alpha Per 75 +- 5 to 90 +- 10 Myr (Galindo-Guil+2022, Barrado+2004,
#: Stauffer+1999); Blanco 1 114-132 Myr (arXiv 1010.6100, 1409.5137).  Eclipsing binaries: NGC 6811
#: 1.05 Gyr (1608.03917), NGC 6819 2.38 +- 0.22 Gyr (1601.04069), NGC 6253 3.80-4.25 Gyr (1410.1324),
#: NGC 188 6.2 +- 0.2 Gyr (0903.3566).  Compared with the papers 2026-12-31 (partly through summaries of the
#: full text): see README.md.  Most of the errors in the papers leave out differences between stellar models.
#: Reddening of the added clusters is 3.1 E(B-V) from the literature.  NGC 2447 has no good source, hence
#: its wide error; published values for NGC 6253 range from 0.11 to 0.26 in E(B-V).
CLUSTERS = {
    "Pleiades": ("Melotte_22", 0.12, 0.03, 8.10, 0.05, "li"),
    "Hyades": ("Melotte_25", 0.00, 0.01, 8.83, 0.08, "li"),
    "Praesepe": ("NGC_2632", 0.04, 0.03, None, None, ""),
    "NGC 752": ("NGC_752", 0.13, 0.03, 9.207, 0.03, "eb"),
    "Ruprecht 147": ("Ruprecht_147", 0.28, 0.08, 9.41, 0.055, "eb"),
    "M67": ("NGC_2682", 0.127, 0.02, 9.575, 0.04, "eb"),
    "Alpha Per": ("Melotte_20", 0.28, 0.06, 7.90, 0.06, "li"),
    "Blanco 1": ("Blanco_1", 0.05, 0.03, 8.08, 0.06, "li"),
    "NGC 2516": ("NGC_2516", 0.36, 0.06, None, None, ""),
    "NGC 3532": ("NGC_3532", 0.10, 0.03, None, None, ""),
    "NGC 2447": ("NGC_2447", 0.15, 0.10, None, None, ""),
    "NGC 6811": ("NGC_6811", 0.21, 0.06, 9.02, 0.045, "eb"),
    "IC 4651": ("IC_4651", 0.34, 0.06, None, None, ""),
    "NGC 2420": ("NGC_2420", 0.14, 0.04, None, None, ""),
    "NGC 6819": ("NGC_6819", 0.43, 0.08, 9.377, 0.04, "eb"),
    "NGC 6253": ("NGC_6253", 0.60, 0.20, 9.604, 0.04, "eb"),
    "NGC 188": ("NGC_188", 0.25, 0.06, 9.80, 0.03, "eb"),
}
#: Clusters old enough to have a long red giant branch: only the clump is cut there, not all giants
OLD = ("M67", "NGC 2420", "NGC 6819", "NGC 6253", "NGC 188")
MRP_FAINT, RP_FAINT = 9.0, 17.0     # faint limits: absolute (about 0.4 Msun) and apparent RP (mag)
PLX_SYS = 0.03                      # systematic parallax error (mas), half of the tentative DR4 correction
NCAP = 200                          # a cluster counts as at most this many stars
NMAX = 800                          # richer clusters are thinned at random to this many stars, for speed
MISSING = 5.0                       # error (mag) given to a missing band


def load_cluster(root, name, raw_parallax=False):
    """Prepare one cluster for the fit.

    Parameters
    ----------
    root : str
        Clusters directory.
    name : str
        Key of ``CLUSTERS``.
    raw_parallax : bool
        Do not apply Gaia's tentative parallax correction.

    Returns
    -------
    dict
        Input for :class:`kairos.JointFit`, plus ``source_id``, ``nused``, ``nall`` (before thinning) and ``ncut``.
    """
    import pandas as pd
    from astropy.table import Table

    t = Table.read(f"{root}/members_photometry.fits").to_pandas()
    p3 = Table.read(f"{root}/members_dr3phot.fits").to_pandas().drop_duplicates("source_id")
    for d in (t, p3):
        for c in d.columns[d.dtypes == object]:
            d[c] = [v.decode().strip() if isinstance(v, bytes) else str(v).strip() for v in d[c]]
    t = t[(t["cluster"] == name) & (t["probability"] > 0.5)]
    t = t.merge(p3.rename(columns={"source_id": "id3"}), left_on="dr3_source_id", right_on="id3").reset_index(drop=True)
    listname, av, eav = CLUSTERS[name][:3]
    # Distance of each star: its parallax combined with the depth of the cluster
    plx = (t["parallax"] - (0 if raw_parallax else t["tentative_parallax_bias"])).values
    err = t["parallax_error"].values
    ok = np.isfinite(plx) & np.isfinite(err)
    p0 = np.median(plx[ok])
    b = ok & (t["phot_g_mean_mag"].values < 15)
    rob = 1.483 * np.median(np.abs(plx[b] - np.median(plx[b])))
    depth = max(np.sqrt(max(rob**2 - np.median(err[b]) ** 2, 0)), 0.003 * p0**2)      # mas; at least 3 pc
    p0 = np.sum((plx / (err**2 + depth**2))[b]) / np.sum(1 / (err**2 + depth**2)[b])
    wt = np.where(ok, 1 / np.where(ok, err, 1) ** 2, 0)
    post = (wt * np.where(ok, plx, 0) + p0 / depth**2) / (wt + 1 / depth**2)
    tau = 5 / np.log(10) * (wt + 1 / depth**2) ** -0.5 / p0
    mu = 5 * np.log10(100 / p0)
    # Magnitudes: DR3 Gaia with DR4 signal-to-noise, and 2MASS with quality A or B
    x = t[["g3", "bp3", "rp3", "j_m", "h_m", "ks_m"]].astype(float).values
    s = np.column_stack([1.0857 / t[f"phot_{k}_mean_flux_over_error"].astype(float).values for k in ("g", "bp", "rp")]
                        + [t[k].astype(float).values for k in ("j_msigcom", "h_msigcom", "ks_msigcom")])
    s = np.hypot(s, 0.005)
    q = np.array([list((v + "XXX")[:3]) for v in t["ph_qual"]])
    x[:, 3:][~np.isin(q, ["A", "B"])] = np.nan
    x += 5 * np.log10(post / p0)[:, None]
    good = np.isfinite(x) & np.isfinite(s) & (s > 0) & (s < 0.3)
    maglim = min(mu + MRP_FAINT, RP_FAINT)
    use = good[:, 0] & good[:, 2] & (good.sum(1) >= 3) & (np.nan_to_num(x[:, 2], nan=99) < maglim)
    # G - RP exists for every star used.  The color cuts were set for M67 (A_V = 0.127)
    mg, col = x[:, 0] - mu - 0.85 * av, x[:, 0] - x[:, 2] - 0.22 * (av - 0.127)
    wd = (mg > 5) & (col < 0.15 + 0.12 * (mg - 5))
    # The clump is redder at high metallicity (matters for NGC 6253)
    feh = pd.read_csv(f"{root}/cluster_feh.csv").set_index("cluster").loc[listname, "fe_h"]
    red = 0.72 + 0.2 * max(feh - 0.1, 0)
    # Core-helium-burning giants are not in the fitted part of the isochrones (they end at the RGB tip)
    clump = (mg > 0.1) & (mg < 0.85) & (col > 0.5) & (col < red) if name in OLD else (mg < 1.4) & (col > 0.45)
    cut = use & (wd | clump)
    use &= ~cut
    nall = int(use.sum())
    if nall > NMAX:
        keep = np.random.default_rng(20261231).choice(np.where(use)[0], NMAX, replace=False)
        use = np.isin(np.arange(len(use)), keep)
    x, s, good, tau = x[use], s[use], good[use], tau[use]
    # Field density: uniform in RP and in the five colors between neighboring bands
    dcol = np.diff(np.where(good, x, np.nan), axis=1)
    span = np.nanmax(dcol, 0) - np.nanmin(dcol, 0) + 0.4
    lnbkg = -np.log(np.ptp(x[:, 2]) + 0.4) - np.log(span).sum()
    # A missing band takes a large error in the model; the field density must follow
    lnbkg = lnbkg + np.sum(~good * (np.append(np.log(span[:1]), np.log(span)) - np.log(MISSING * np.sqrt(2 * np.pi))), 1)
    s = np.where(good, s, MISSING)
    x = np.where(good, x, x[:, 2:3])
    f = pd.read_csv(f"{root}/cluster_feh.csv").set_index("cluster").loc[listname]
    prior = np.array([9.0, mu, f["fe_h"], av, 3.0, -0.6])
    psig = np.array([3.0, 5 / np.log(10) * PLX_SYS / p0, f["err"], eav, 2.0, 0.7])
    return dict(name=name, x=x, sig=s, tau=tau, maglim=maglim, lnbkg=lnbkg, prior=prior, psig=psig,
                w=min(1.0, NCAP / len(x)), source_id=t["source_id"].values[use], nused=len(x), nall=nall, ncut=int(cut.sum()),
                nwd=int((cut & wd).sum()), depth_pc=1000 * depth / p0**2, tau_med=float(np.median(tau)))


def main(root):
    """Prepare all clusters and print a summary.

    Parameters
    ----------
    root : str
        Clusters directory.
    """
    from astropy.table import Table

    have = {v.decode().strip() if isinstance(v, bytes) else str(v).strip()
            for v in np.unique(np.array(Table.read(f"{root}/members_photometry.fits")["cluster"]))}
    for raw in (False, True):
        out = {}
        print("raw parallaxes" if raw else "corrected parallaxes")
        for n in [k for k in CLUSTERS if k in have]:
            c = load_cluster(root, n, raw)
            print("%-13s used %4d of %4d  cut %2d (white dwarfs %d)  RP < %.1f  mu %.3f +- %.3f  [M/H] %+.3f +- %.3f  depth %.1f pc"
                  "  tau %.3f  2MASS %.2f" % (n, c["nused"], c["nall"], c["ncut"], c["nwd"], c["maglim"], c["prior"][1], c["psig"][1],
                                              c["prior"][2], c["psig"][2], c["depth_pc"], c["tau_med"], np.mean(c["sig"][:, 3] < MISSING)))
            out.update({f"{n}|{k}": v for k, v in c.items()})
        np.savez_compressed(f"{root}/stage1_{'raw' if raw else 'corrected'}.npz", **out)


if __name__ == "__main__":
    main(sys.argv[1])
