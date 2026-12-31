"""Add clusters to the stage 1 sample without using the Gaia archive.

Gaia DR4 values and DR3 source IDs come from the CCATS 26.1 member table itself.  DR3
magnitudes and 2MASS come from the NOIRLab Data Lab, whose Gaia-2MASS match is positional
(1.5 arcsec, no proper motion), so it is not suitable for stars moving faster than about
50 mas/yr.  The six original clusters keep the data from get_photometry.py.  M67 is fetched
both ways as a check.

Run with ``python add_clusters.py OLDROOT ROOT``.  ``ROOT`` gets ``members_photometry.fits``
and ``members_dr3phot.fits`` for all clusters.  Finished batches are kept in ``ROOT/queries_dl2``.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from astropy.table import Table

from get_surveys import DATALAB, query

#: CCATS name -> common name
NEW = {"Melotte_20": "Alpha Per", "Blanco_1": "Blanco 1", "NGC_2516": "NGC 2516", "NGC_3532": "NGC 3532",
       "NGC_2447": "NGC 2447", "NGC_6811": "NGC 6811", "IC_4651": "IC 4651", "NGC_2420": "NGC 2420",
       "NGC_6819": "NGC 6819", "NGC_6253": "NGC 6253", "NGC_188": "NGC 188", "NGC_2682": "M67"}
SQL = {"dr3": "SELECT source_id, phot_g_mean_mag AS g3, phot_bp_mean_mag AS bp3, phot_rp_mean_mag AS rp3, "
              "phot_bp_rp_excess_factor AS excess FROM gaia_dr3.gaia_source WHERE source_id IN ({})",
       "tmass": "SELECT x.id1 AS dr3_source_id, x.distance AS tmass_distance, t.designation, t.ph_qual, t.j_m, t.j_msigcom, "
                "t.h_m, t.h_msigcom, t.k_m AS ks_m, t.k_msigcom AS ks_msigcom "
                "FROM gaia_dr3.x1p5__gaia_source__twomass__psc AS x JOIN twomass.psc AS t ON x.id2 = t.designation "
                "WHERE x.id1 IN ({})"}


def fetch(kind, ids, qdir):
    """Run one of the queries in batches, three at a time, keeping each batch on disk.

    Parameters
    ----------
    kind : str
        Key of ``SQL``.
    ids : array of int
        Gaia DR3 source IDs.
    qdir : str
        Directory for the batches.

    Returns
    -------
    pandas.DataFrame
        All rows.
    """
    def one(i):
        """Fetch one batch unless it is on disk."""
        fn = f"{qdir}/{kind}_{i:03d}.csv"
        if not os.path.exists(fn):
            query(DATALAB, SQL[kind].format(",".join(map(str, ids[1000 * i:1000 * (i + 1)])))).to_csv(fn + ".tmp", index=False)
            os.replace(fn + ".tmp", fn)
        return pd.read_csv(fn)

    with ThreadPoolExecutor(3) as ex:
        return pd.concat(list(ex.map(one, range(-(-len(ids) // 1000)))), ignore_index=True)


def text(d):
    """Turn byte strings from a FITS table into plain text, in place."""
    for c in d.columns[d.dtypes == object]:
        d[c] = [v.decode().strip() if isinstance(v, bytes) else str(v).strip() for v in d[c]]
    return d


def main(old, root):
    """Build the tables for all clusters and compare M67 with the original data.

    Parameters
    ----------
    old, root : str
        Directory of the six-cluster data, and the new one.
    """
    qdir = f"{root}/queries_dl2"
    os.makedirs(qdir, exist_ok=True)
    m = pd.read_parquet(f"{old}/raw/members.parquet", filters=[("name", "in", list(NEW))], dtype_backend="numpy_nullable")
    # Nullable integers: as floats, which pandas uses when IDs are missing, the 19-digit IDs would be rounded
    assert str(m["dr3_source_id"].dtype) == "Int64", "DR3 source IDs must be read as integers"
    m["cluster"] = m["name"].map(NEW)
    m["dr3_source_id"] = m["dr3_source_id"].fillna(-1).astype("int64")
    for k in m.columns[[pd.api.types.is_extension_array_dtype(v) for v in m.dtypes]]:       # back to plain numpy columns
        if pd.api.types.is_float_dtype(m[k].dtype):
            m[k] = m[k].to_numpy(float, na_value=np.nan)
        elif pd.api.types.is_integer_dtype(m[k].dtype) and m[k].notna().all():
            m[k] = m[k].to_numpy("int64")
    for b in ("g", "bp", "rp"):
        m[f"phot_{b}_mean_flux_over_error"] = m[f"phot_{b}_mean_flux"] / m[f"phot_{b}_mean_flux_error"]
    ids = np.sort(m.loc[m["dr3_source_id"] > 0, "dr3_source_id"].unique())
    p3 = fetch("dr3", ids, qdir)
    tm = fetch("tmass", ids, qdir).sort_values("tmass_distance").drop_duplicates("dr3_source_id")
    m = m.merge(tm, on="dr3_source_id", how="left")
    o = text(Table.read(f"{old}/members_photometry.fits").to_pandas())
    m = m[[c for c in o.columns if c in m.columns]].reset_index(drop=True)
    print("columns not in the catalog:", [c for c in o.columns if c not in m.columns])
    c = o[o["cluster"] == "M67"].merge(m[m["cluster"] == "M67"], on="source_id", suffixes=("", "_n"))
    print("M67:", (o["cluster"] == "M67").sum(), "old,", (m["cluster"] == "M67").sum(), "new,", len(c), "shared")
    for k in ("parallax", "parallax_error", "tentative_parallax_bias", "phot_g_mean_mag", "phot_rp_mean_flux_over_error", "j_m", "ks_m", "ks_msigcom"):
        both = c[k].notna() & c[k + "_n"].notna()
        print("  %-30s both %4d  only old %3d  only new %3d  largest difference %.4g" % (
            k, both.sum(), (c[k].notna() & ~both).sum(), (c[k + "_n"].notna() & ~both).sum(), (c[k] - c[k + "_n"])[both].abs().max()))
    print("  DR3 IDs that differ:", (c["dr3_source_id"] != c["dr3_source_id_n"]).sum())
    out = pd.concat([o, m[m["cluster"] != "M67"]], ignore_index=True)
    for k in out.columns:
        if out[k].dtype == object or pd.api.types.is_extension_array_dtype(out[k].dtype):
            out[k] = np.array(["" if pd.isna(v) else str(v) for v in out[k]], dtype=object)
    Table.from_pandas(out).write(f"{root}/members_photometry.fits", overwrite=True)
    p = pd.concat([Table.read(f"{old}/members_dr3phot.fits").to_pandas(), p3], ignore_index=True).drop_duplicates("source_id")
    Table.from_pandas(p).write(f"{root}/members_dr3phot.fits", overwrite=True)
    g = out[out["probability"] > 0.5].groupby("cluster")
    cover = g["dr3_source_id"].apply(lambda v: v.isin(p["source_id"]).mean())
    if (cover < 0.95).any():
        raise RuntimeError("too few stars with DR3 magnitudes:\n" + cover.round(3).to_string())
    print(pd.DataFrame(dict(n=g.size(), dr3=cover, tmass=g["ks_m"].apply(lambda v: v.notna().mean()))).round(3))


if __name__ == "__main__":
    main(*sys.argv[1:3])
