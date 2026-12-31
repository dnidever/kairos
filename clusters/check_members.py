"""Check the stage 1 cluster data: coverage, errors, APOGEE metallicity by star type, CMDs.

Run with ``python check_members.py ROOT``.  Prints the statistics and writes
``ROOT/members_cmd.png``.  Needs pandas, astropy and matplotlib.
"""

import os
import sys

import numpy as np
from astropy.table import Table

#: Common name -> name in the OCCAM catalog
OCCAM = {"Pleiades": "Melotte_22", "Hyades": "Melotte_25", "Praesepe": "NGC_2632", "NGC 752": "NGC_752",
         "Ruprecht 147": "Ruprecht_147", "M67": "NGC_2682"}


def main(root):
    """Print the checks and draw the color-magnitude diagrams.

    Parameters
    ----------
    root : str
        Clusters directory, with ``members_photometry.fits`` and ``raw/``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = Table.read(os.path.join(root, "members_photometry.fits")).to_pandas()
    for c in d.columns[d.dtypes == object]:
        d[c] = d[c].map(lambda x: x.decode() if isinstance(x, bytes) else x).str.strip()
    occ = Table.read(os.path.join(root, "raw", "occam_member-DR19.fits"))
    occ_name = np.array([str(x).strip() for x in occ["Cluster"]])
    prob = [c for c in d.columns if "prob" in c.lower() and c != "probable_match"][0]
    plx = d["parallax"] - d["tentative_parallax_bias"].fillna(0)
    d["mg"] = d["phot_g_mean_mag"] + 5 * np.log10(plx.clip(lower=1e-3) / 100)  # each star's own parallax (mas)
    d["color"] = d["phot_bp_mean_mag"] - d["phot_rp_mean_mag"]
    fig, axs = plt.subplots(2, 6, figsize=(20, 11))
    for i, (name, oname) in enumerate(OCCAM.items()):
        s = d[(d["cluster"] == name)]
        g, k = s["phot_g_mean_mag"], s["ks_m"]
        print(f"\n{name}: {len(s)} members, {(s[prob] > 0.5).sum()} with p > 0.5, G {g.min():.1f}-{g.max():.1f}")
        print(f"   have G {g.notna().mean():.3f}, BP and RP {s['color'].notna().mean():.3f}, parallax "
              f"{s['parallax'].notna().mean():.3f}, 2MASS {k.notna().mean():.3f}, 2MASS quality AAA "
              f"{(s['ph_qual'] == 'AAA').mean():.3f}, RUWE > 1.4 {(s['ruwe'] > 1.4).mean():.3f}, no RUWE {s['ruwe'].isna().mean():.3f}")
        snr = 1.0857 / s[["phot_g_mean_flux_over_error", "phot_bp_mean_flux_over_error", "phot_rp_mean_flux_over_error"]]
        print("   median errors (mag) G, BP, RP:", np.round(snr.median().values, 4), " J, H, Ks:",
              np.round(s[["j_msigcom", "h_msigcom", "ks_msigcom"]].median().values, 3))
        w = 1 / s["parallax_error"] ** 2
        ok = (s["ruwe"] < 1.4) & (s[prob] > 0.5)
        for lab, p in (("raw", s["parallax"]), ("bias-corrected", s["parallax"] - s["tentative_parallax_bias"])):
            m = ok & p.notna()
            print(f"   median parallax, {lab}: {p[m].median():.4f} mas = {1000 / p[m].median():.1f} pc")
        # APOGEE [Fe/H] by star type, from absolute G and BP-RP (no reddening correction)
        o = occ[occ_name == oname]
        t = {int(a): float(b) for a, b in zip(o["GaiaDR3_ID"], o["FeH_ASPCAP"])}
        fe = s["dr3_source_id"].map(t)
        print(f"   OCCAM stars {len(o)}, matched to members {fe.notna().sum()}")
        giant = (s["mg"] < 3.2) & (s["color"] > 0.85)
        for lab, m in (("giants", giant), ("BP-RP < 1.0", ~giant & (s["color"] < 1.0)),
                       ("1.0-1.6", ~giant & s["color"].between(1.0, 1.6)), ("> 1.6", ~giant & (s["color"] > 1.6))):
            f = fe[m].dropna()
            if len(f):
                print(f"      {lab:12s} n={len(f):3d}  [Fe/H] median {f.median():+.3f}  scatter {f.std():.3f}")
        for ax, x, xl in ((axs[0, i], s["color"], "BP - RP"), (axs[1, i], g - k, "G - Ks")):
            lo = s[prob] <= 0.5
            ax.plot(x[~lo], s["mg"][~lo], "k.", ms=2.5, label="p > 0.5")
            ax.plot(x[lo], s["mg"][lo], "x", color="0.6", ms=4, label="p <= 0.5")
            ax.set_xlabel(xl)
            ax.set_ylim(16, -3)
            ax.set_xlim(-0.6, 5 if xl == "BP - RP" else 6)
        axs[0, i].set_title(f"{name} ({len(s)})")
    axs[0, 0].set_ylabel("absolute G (own parallax)")
    axs[1, 0].set_ylabel("absolute G (own parallax)")
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(root, "members_cmd.png"), dpi=90)


if __name__ == "__main__":
    main(sys.argv[1])
