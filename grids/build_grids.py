"""Build the Gaia EDR3 + 2MASS color table and PARSEC grid used by Kairos.

Subcommands (outputs that already exist are skipped)::

    bc      MIST v1 UBVRIplus bolometric corrections -> bc_gaia2mass.npz
    parsec  Gaia EDR3, 2MASS and DECam CMD downloads  -> parsec_gaia2mass.npz
    check-mist, check-parsec   compare with existing isochrones -> check_*.json

The MIST EEP grid itself does not depend on the filters, so the existing
``mist_v12_eepgrid*_d002.npz`` files are used with the new color table.
"""

import argparse
import glob
import json
import os

import numpy as np

#: Band names in the MIST BC files, in the order used throughout Kairos
BC_BANDS = ("Gaia_G_EDR3", "Gaia_BP_EDR3", "Gaia_RP_EDR3", "2MASS_J", "2MASS_H", "2MASS_Ks")
#: The same bands in the PARSEC grid, followed by DECam griz
PARSEC_BANDS = ("GAIAEDR3_GMAG", "GAIAEDR3_GBPMAG", "GAIAEDR3_GRPMAG", "TMASS_JMAG", "TMASS_HMAG", "TMASS_KSMAG",
                "DECAM_GMAG", "DECAM_RMAG", "DECAM_IMAG", "DECAM_ZMAG")
#: CMD column name -> PARSEC grid column name, for each photometric system
RENAME = {
    "gaiaedr3": {"GMAG": "GAIAEDR3_GMAG", "G_BPMAG": "GAIAEDR3_GBPMAG", "G_RPMAG": "GAIAEDR3_GRPMAG"},
    "2mass": {"JMAG": "TMASS_JMAG", "HMAG": "TMASS_HMAG", "KSMAG": "TMASS_KSMAG"},
    "decam": {"GMAG": "DECAM_GMAG", "RMAG": "DECAM_RMAG", "IMAG": "DECAM_IMAG", "ZMAG": "DECAM_ZMAG"},
}
#: Physical columns that must agree between the separate downloads
PHYSICAL = ("LOGAGE", "MINI", "MASS", "LOGL", "LOGTE", "LOGG", "LABEL")


def build_bc(bcdir, out):
    """Convert the MIST v1 UBVRIplus tables to a popjax ``BCTable``.

    Parameters
    ----------
    bcdir : str
        Directory with the unpacked ``feh*.UBVRIplus`` files.
    out : str
        Output ``.npz`` file.
    """
    from popjax.bc import BCTable, read_bc_tables
    if os.path.exists(out):
        return
    table = BCTable(**read_bc_tables(bcdir, bands=BC_BANDS))
    table.save(out + ".tmp.npz")
    os.replace(out + ".tmp.npz", out)
    print("BC table", table.bc.shape, table.bands)


def read_system(rawdir, system):
    """Read all CMD files for one photometric system.

    Parameters
    ----------
    rawdir : str
        Directory with the ``parsec_mh*.dat.gz`` files.
    system : str
        Key of ``RENAME``.

    Returns
    -------
    dict
        Nominal [M/H] (dex, from the file name) -> astropy Table, sorted by log
        age.  Extra files for single ages are appended, and the original row
        order within each isochrone is kept.
    """
    from astropy.table import Table, vstack
    from parsec_download import read_cmd
    parts = {}
    for fn in sorted(glob.glob(os.path.join(rawdir, "parsec_mh*.dat.gz"))):
        mh = float(os.path.basename(fn)[len("parsec_mh"):][:5])
        names, arr = read_cmd(fn)
        # read_cmd prefixes every band with DECAM_, whatever the system is
        names = [n[len("DECAM_"):] if n.startswith("DECAM_") else n for n in names]
        tab = Table(arr, names=[RENAME[system].get(n, n) for n in names])
        parts.setdefault(mh, []).append(tab)
    out = {}
    for mh, tabs in parts.items():
        # An age can be in both the main and the single-age file: keep the first
        seen, keep = set(), []
        for t in sorted(tabs, key=len, reverse=True):
            ages = np.round(t["LOGAGE"], 3)
            keep.append(t[~np.isin(ages, list(seen))])
            seen |= set(ages)
        t = vstack(keep)
        out[mh] = t[np.argsort(np.round(t["LOGAGE"], 3), kind="stable")]
    return out


def build_parsec(rawdirs, out):
    """Merge the downloads row by row and resample them onto the EEP grid.

    Parameters
    ----------
    rawdirs : dict
        Photometric system -> directory with its raw files.
    out : str
        Output ``.npz`` file.

    Raises
    ------
    ValueError
        If the separate downloads do not hold the same isochrone points.
    """
    from astropy.table import vstack
    from popjax.eep import PARSEC_HB_SEGMENTS, build_eep_grid_parsec
    from popjax.isogrid import EEPGrid
    if os.path.exists(out):
        return
    data = {s: read_system(d, s) for s, d in rawdirs.items()}
    if len({tuple(sorted(d)) for d in data.values()}) != 1:
        raise ValueError("systems have different [M/H]: " + str({s: sorted(d) for s, d in data.items()}))
    merged = []
    for mh in sorted(data["gaiaedr3"]):
        # CMD leaves the last age (10.13) out of a multi-age request, and only DECam has
        # it from a separate one: keep the ages that every system has
        ages = set.intersection(*(set(np.round(data[s][mh]["LOGAGE"], 3)) for s in data))
        cut = {s: data[s][mh][np.isin(np.round(data[s][mh]["LOGAGE"], 3), list(ages))] for s in data}
        base = cut["gaiaedr3"]
        for s in ("2mass", "decam"):
            other = cut[s]
            if len(other) != len(base):
                raise ValueError(f"[M/H]={mh}: {len(base)} Gaia rows but {len(other)} {s} rows")
            for c in PHYSICAL:
                if not np.allclose(base[c], other[c], rtol=0, atol=2e-3):
                    raise ValueError(f"[M/H]={mh}: column {c} differs in {s}")
            for c in RENAME[s].values():
                base[c] = other[c]
        base["LABEL"] = base["LABEL"].astype(int)
        base["LOGAGE"], base["MH"] = np.round(base["LOGAGE"], 3), np.round(base["MH"], 3)
        merged.append(base)
    grid = build_eep_grid_parsec(vstack(merged), min_logage=7.4, magnames=PARSEC_BANDS,
                                 segments=PARSEC_HB_SEGMENTS, fill_bad=True)
    bad = grid.pop("bad")
    g = EEPGrid.from_dict(grid)
    g.save(out + ".tmp.npz")
    os.replace(out + ".tmp.npz", out)
    print("PARSEC grid", g.values.shape, "bands", g.magnames, "filled isochrones:", len(bad), flush=True)
    for b in bad:
        print("   filled", b)


def _stats(x):
    """Median offset, median and 95th-percentile absolute value of ``x`` (mag -> mmag)."""
    x = 1000 * np.asarray(x)[np.isfinite(x)]
    return dict(n=int(x.size), median=round(float(np.median(x)), 2), med_abs=round(float(np.median(np.abs(x))), 2),
                p95_abs=round(float(np.percentile(np.abs(x), 95)), 2))


def check_mist(bcfile, mist, isodir):
    """Check the MIST color table and grid against published isochrones.

    The color table is evaluated at the Teff, L and logg of each point of the MIST v1.2
    UBVRIplus isochrones.  The EEP grid plus color table is compared at fixed initial
    mass on the main sequence (native EEP 202 to 453).

    Parameters
    ----------
    bcfile, mist : str
        The color table and MIST EEP grid.
    isodir : str
        Directory with the published ``*.iso.cmd`` files.

    Returns
    -------
    dict
        Statistics (mmag) for each test and band.
    """
    import jax.numpy as jnp
    from popjax import BCTable, EEPGrid
    bct, grid = BCTable.load(bcfile), EEPGrid.load(mist)
    res = {}
    for feh, tag in ((0.0, "p0.00"), (-0.25, "m0.25"), (0.25, "p0.25"), (-1.5, "m1.50")):
        fn = glob.glob(os.path.join(isodir, "**", f"*feh_{tag}_afe_p0.0_*.iso.cmd"), recursive=True)[0]
        with open(fn) as f:
            cols = next(line for line in f if line.startswith("# EEP")).lstrip("#").split()
        d = np.loadtxt(fn, comments="#")
        c = {n: d[:, i] for i, n in enumerate(cols)}
        age, eep = c["log10_isochrone_age_yr"], c["EEP"]
        pub = np.column_stack([c[b] for b in BC_BANDS])
        ok = (eep >= 202) & (eep <= 605) & (age > 7.0) & (age < 10.2)
        mine = np.asarray(bct.mags(*(jnp.asarray(c[n][ok]) for n in ("log_Teff", "log_L", "log_g")),
                                   jnp.asarray(c["[Fe/H]"][ok])))
        res[f"MIST color table, [Fe/H]={feh}"] = {b: _stats(mine[:, i] - pub[ok, i]) for i, b in enumerate(BC_BANDS)}
        diffs = []
        for la in (8.1, 8.8, 9.0, 9.6, 10.0):
            v = np.asarray(grid(jnp.asarray(la), jnp.asarray(feh)))
            q = {k: v[:200, i] for i, k in enumerate(grid.quantities)}
            m = np.asarray(bct.mags(*(jnp.asarray(q[n]) for n in ("logTe", "logL", "logg")),
                                    jnp.asarray(feh + q.get("dFeH", 0.0))))
            s = np.abs(age - la) < 1e-3
            s &= (eep >= 202) & (eep <= 453)
            mass, order = 10 ** q["logMini"], np.argsort(q["logMini"])
            x = c["initial_mass"][s]
            inside = (x > mass.min()) & (x < mass.max())
            diffs.append(np.column_stack([np.interp(x[inside], mass[order], m[order, i]) - pub[s][inside, i]
                                          for i in range(len(BC_BANDS))]))
        diffs = np.vstack(diffs)
        res[f"MIST grid main sequence, [Fe/H]={feh}"] = {b: _stats(diffs[:, i]) for i, b in enumerate(BC_BANDS)}

    return res


def check_parsec(bcfile, parsec, old_parsec):
    """Check the PARSEC grid against the DECam-only grid and the MIST colors.

    Physical values and DECam magnitudes must match the existing grid at the shared
    ages.  PARSEC and MIST colors at the same Teff, L and logg are compared for
    information only: the two sets of color tables really differ.

    Parameters
    ----------
    bcfile, parsec, old_parsec : str
        The color table, new PARSEC grid and DECam-only PARSEC grid.

    Returns
    -------
    dict
        Largest differences, and color statistics (mmag) for each band.
    """
    import jax.numpy as jnp
    from popjax import BCTable, EEPGrid
    bct, new, old = BCTable.load(bcfile), EEPGrid.load(parsec), EEPGrid.load(old_parsec)
    res = {"PARSEC log age range": [float(new.logage[0]), float(new.logage[-1])]}
    ia = [int(np.argmin(np.abs(np.asarray(old.logage) - x))) for x in np.asarray(new.logage)]
    res["PARSEC node offset"] = float(np.max(np.abs(np.asarray(old.logage)[ia] - np.asarray(new.logage))))
    dv = np.abs(np.asarray(new.values) - np.asarray(old.values)[ia])
    res["PARSEC largest change in physical values"] = dict(
        zip(new.quantities, (float(x) for x in dv.max(axis=(0, 1, 2)))))
    res["PARSEC largest change in DECam magnitudes"] = float(
        np.max(np.abs(np.asarray(new.mags)[..., 6:] - np.asarray(old.mags)[ia])))
    res["PARSEC finite"] = bool(np.isfinite(np.asarray(new.values)).all() and np.isfinite(np.asarray(new.mags)).all())
    v = np.asarray(new.values)[:, -4]  # [M/H] = 0.0
    q = {k: jnp.asarray(v[..., i]) for i, k in enumerate(new.quantities)}
    m = np.asarray(bct.mags(q["logTe"], q["logL"], q["logg"], jnp.zeros_like(q["logTe"])))
    dm = np.asarray(new.mags)[:, -4, :, :6] - m
    for name, sl in (("main sequence", slice(0, 200)), ("giant branch", slice(280, 480))):
        res[f"PARSEC minus MIST colors, {name}, [M/H]={float(new.mh[-4])}"] = {
            b: _stats(dm[:, sl, i].ravel()) for i, b in enumerate(BC_BANDS)}
    return res


def report(res, out):
    """Write the statistics to JSON and print them.

    Parameters
    ----------
    res : dict
        Output of ``check_mist`` or ``check_parsec``.
    out : str
        Output JSON file.
    """
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for k, val in res.items():
        print(k, val if not isinstance(val, dict) else "")
        for b, s in (val.items() if isinstance(val, dict) else ()):
            print("   ", b, s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["bc", "parsec", "check-mist", "check-parsec"])
    ap.add_argument("--root", required=True, help="Kairos grids directory")
    ap.add_argument("--popjax", required=True, help="popjax directory on Tempest")
    ap.add_argument("--isodir", help="published MIST v1.2 UBVRIplus isochrones (check-mist)")
    a = ap.parse_args()
    bc, par = os.path.join(a.root, "bc_gaia2mass.npz"), os.path.join(a.root, "parsec_gaia2mass.npz")
    if a.cmd == "bc":
        build_bc(os.path.join(a.root, "bc", "UBVRIplus"), bc)
    elif a.cmd == "parsec":
        build_parsec({"gaiaedr3": os.path.join(a.root, "parsec/gaiaedr3/raw"),
                      "2mass": os.path.join(a.root, "parsec/2mass/raw"),
                      "decam": os.path.join(a.popjax, "work_parsec/fine/raw")}, par)
    elif a.cmd == "check-mist":
        report(check_mist(bc, os.path.join(a.popjax, "work_tracks/mist_v12_eepgrid_d002.npz"), a.isodir),
               os.path.join(a.root, "check_mist.json"))
    else:
        report(check_parsec(bc, par, os.path.join(a.popjax, "work_parsec/fine/parsec_hb.npz")),
               os.path.join(a.root, "check_parsec.json"))
