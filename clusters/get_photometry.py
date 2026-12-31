"""Collect Gaia DR4 and 2MASS data for the members of the stage 1 clusters.

Members come from the CCATS 26.1 catalog (Hunt et al. 2026, arXiv:2612.39517,
https://zenodo.org/records/25562149).  Only their Gaia source IDs are sent to the Gaia
archive.  2MASS magnitudes use the archive's own Gaia DR3 cross-match, reached through
the DR4-to-DR3 table.  Batches already on disk are skipped, so the script can be rerun.

Run with ``python get_photometry.py ROOT``, where ``ROOT/raw`` holds the catalogs.
Writes ``ROOT/members_photometry.fits``.  Needs pandas, pyarrow and astropy.
"""

import io
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

#: CCATS name -> common name
CLUSTERS = {"Melotte_22": "Pleiades", "Melotte_25": "Hyades", "NGC_2632": "Praesepe",
            "NGC_752": "NGC 752", "Ruprecht_147": "Ruprecht 147", "NGC_2682": "M67"}
URL = "https://gea.esac.esa.int/tap-server/tap/sync"
BATCH = 400
GAIA = ("source_id, ra, dec, parallax, parallax_error, tentative_parallax_bias, pmra, pmdec, ruwe, "
        "unreliable_astrometry, unreliable_g_photometry, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, "
        "phot_g_mean_flux_over_error, phot_bp_mean_flux_over_error, phot_rp_mean_flux_over_error, "
        "phot_variable_flag, radial_velocity, radial_velocity_error")


def query(adql, ntry=8):
    """Run one synchronous ADQL query on the Gaia archive.

    Parameters
    ----------
    adql : str
        The query.
    ntry : int, optional
        Attempts before giving up; the wait between them grows by 15 s each time.

    Returns
    -------
    pandas.DataFrame
        The result, with source IDs kept as 64-bit integers.
    """
    data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=adql)).encode()
    for i in range(ntry):
        try:
            with urllib.request.urlopen(URL, data=data, timeout=120) as r:
                text = r.read().decode()
            if not text.lstrip().startswith("<"):
                return pd.read_csv(io.StringIO(text))
            message = text[:300]
        except urllib.error.HTTPError as e:
            message = f"HTTP {e.code}: {e.read()[-400:]!r}"
        except OSError as e:
            message = str(e)
        print(f"  attempt {i + 1} failed: {message}", flush=True)
        time.sleep(15 * (i + 1))
    raise RuntimeError("Gaia archive query failed")


def batched(name, ids, adql, outdir):
    """Run a query over batches of source IDs, saving each batch.

    Parameters
    ----------
    name : str
        Prefix of the batch files.
    ids : array of int
        Gaia source IDs.
    adql : str
        Query with ``{ids}`` where the comma-separated IDs go.
    outdir : str
        Directory for the batch files.

    Returns
    -------
    pandas.DataFrame
        All batches together.
    """
    out = []
    for i in range(0, len(ids), BATCH):
        fn = os.path.join(outdir, f"{name}_{i // BATCH:03d}.csv")
        if not os.path.exists(fn):
            query(adql.format(ids=",".join(map(str, ids[i:i + BATCH])))).to_csv(fn + ".tmp", index=False)
            os.replace(fn + ".tmp", fn)
            time.sleep(1)
        out.append(pd.read_csv(fn))
    return pd.concat(out, ignore_index=True)


def main(root):
    """Select the members, query the archive, and write one table.

    Parameters
    ----------
    root : str
        Clusters directory on Tempest.
    """
    from astropy.table import Table
    mem = pd.read_parquet(os.path.join(root, "raw", "members.parquet"))
    clu = pd.read_parquet(os.path.join(root, "raw", "clusters.parquet"))
    print("member columns:", list(mem.columns))
    mem["cluster"] = mem["id"].map(clu.set_index("id")["name"]).map(CLUSTERS) if "id" in mem else \
        mem["name"].map(CLUSTERS)
    mem = mem[mem["cluster"].notna()].copy()
    mem = mem[["cluster", "source_id"] + [c for c in mem.columns if "prob" in c.lower()]]
    ids = np.sort(mem["source_id"].astype("int64").unique())
    print(mem["cluster"].value_counts().to_dict(), "unique stars", len(ids), flush=True)
    qdir = os.path.join(root, "queries")
    os.makedirs(qdir, exist_ok=True)
    gaia = batched("gaia", ids, f"SELECT {GAIA} FROM gaiadr4.gaia_source WHERE source_id IN ({{ids}})", qdir)
    link = batched("dr3", ids, "SELECT source_id, dr3_source_id, angular_distance, magnitude_difference, probable_match "
                   "FROM gaiadr4.dr3_neighbourhood WHERE source_id IN ({ids})", qdir)
    # Keep one DR3 counterpart per star: a probable match if there is one, then the nearest
    link["bad"] = link["probable_match"].astype(str).str.lower() != "true"
    link = link.sort_values(["source_id", "bad", "angular_distance"]).drop_duplicates("source_id")
    ids3 = np.sort(link["dr3_source_id"].astype("int64").unique())
    tm = batched("tmass", ids3, "SELECT x.source_id AS dr3_source_id, x.angular_distance AS tmass_distance, "
                 "x.number_of_mates, t.designation, t.ph_qual, t.j_m, t.j_msigcom, t.h_m, t.h_msigcom, t.ks_m, "
                 "t.ks_msigcom FROM gaiadr3.tmass_psc_xsc_best_neighbour AS x "
                 "JOIN gaiadr3.tmass_psc_xsc_join AS j ON x.clean_tmass_psc_xsc_oid = j.clean_tmass_psc_xsc_oid "
                 "JOIN gaiadr1.tmass_original_valid AS t ON j.original_psc_source_id = t.designation "
                 "WHERE x.source_id IN ({ids})", qdir).drop_duplicates("dr3_source_id")
    out = mem.merge(gaia, on="source_id", how="left").merge(
        link[["source_id", "dr3_source_id", "probable_match"]], on="source_id", how="left").merge(
        tm, on="dr3_source_id", how="left")
    out["dr3_source_id"] = out["dr3_source_id"].fillna(-1).astype("int64")
    for c in out.columns[out.dtypes == object]:
        out[c] = out[c].fillna("").astype(str)
    fn = os.path.join(root, "members_photometry.fits")
    Table.from_pandas(out).write(fn, overwrite=True)
    out["has_gaia"], out["has_2mass"] = out["phot_g_mean_mag"].notna(), out["ks_m"].notna()
    print(out.groupby("cluster")[["has_gaia", "has_2mass"]].agg(["sum", "count"]))
    print("wrote", fn, len(out))


if __name__ == "__main__":
    main(sys.argv[1])
