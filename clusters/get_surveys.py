"""Fetch APOGEE, GALAH, Gaia GSP-Spec and Gaia-ESO values for open cluster members.

Members are CCATS 26.1 stars with p > 0.5 in Galactic open clusters with significance
above 4.  APOGEE DR17 and Gaia DR3 GSP-Spec come from the NOIRLab Data Lab and GALAH DR4
from Data Central, all looked up by Gaia source ID.  Gaia-ESO DR5.1 (ESO archive) has no
Gaia IDs, so a few columns are fetched for the whole survey and matched on the sky.

Gaia DR3 and DR4 IDs are assumed equal; the few stars where they differ are lost.
Finished batches are kept in ``ROOT/surveys/``, so the script can be rerun.

Run with ``python get_surveys.py ROOT SURVEY`` with SURVEY one of ``apogee``, ``galah``,
``gspspec``, ``ges``.  Writes ``ROOT/survey_<SURVEY>.fits``.
"""

import io
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from astropy.table import Table

DATALAB = "https://datalab.noirlab.edu/tap/sync"
#: survey -> service, query and faint limit (G mag)
SURVEYS = {
    "apogee": (DATALAB, "SELECT gaiaedr3_source_id AS source_id, teff, logg, fe_h, fe_h_err, snr, aspcap_flag AS flag "
               "FROM sdss_dr17.apogee2_allstar WHERE gaiaedr3_source_id IN ({ids})", 16.0),
    "galah": ("https://datacentral.org.au/vo/tap/sync",
              "SELECT gaiadr3_source_id AS source_id, teff, logg, fe_h, e_fe_h AS fe_h_err, snr_px_ccd3 AS snr, "
              "flag_sp AS flag, flag_fe_h FROM galah_dr4.mainstartable WHERE gaiadr3_source_id IN ({ids})", 15.0),
    "gspspec": (DATALAB, "SELECT source_id, teff_gspspec AS teff, logg_gspspec AS logg, mh_gspspec AS fe_h, "
                "mh_gspspec_lower, mh_gspspec_upper, flags_gspspec AS flag FROM gaia_dr3.astrophysical_parameters "
                "WHERE source_id IN ({ids}) AND mh_gspspec IS NOT NULL", 13.5),
}


def query(url, adql, ntry=6):
    """Run one TAP query.

    Parameters
    ----------
    url : str
        The service's synchronous endpoint.
    adql : str
        The query.
    ntry : int, optional
        Number of attempts; the wait grows by 10 s each time.

    Returns
    -------
    pandas.DataFrame
        The result, with lower-case column names.
    """
    data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", MAXREC=200000, QUERY=adql)).encode()
    for i in range(ntry):
        try:
            with urllib.request.urlopen(url, data=data, timeout=110) as r:
                text = r.read().decode()
            if not text.lstrip().startswith("<"):
                t = pd.read_csv(io.StringIO(text))
                t.columns = [c.lower().strip() for c in t.columns]
                return t
            msg = text[:500]
        except OSError as e:
            msg = str(e) + (e.read()[:500].decode(errors="replace") if hasattr(e, "read") else "")
        print("  failed:", " ".join(msg.split())[:400], flush=True)
        time.sleep(10 * (i + 1))
    raise RuntimeError("query failed")


def members(root, gmax):
    """Select open cluster members.

    Parameters
    ----------
    root : str
        Clusters directory.
    gmax : float
        Faint limit in G (mag).

    Returns
    -------
    pandas.DataFrame
        ``source_id``, ``ra``, ``dec`` (deg), ``cluster``, G and BP-RP of each star.
    """
    c = pd.read_parquet(f"{root}/raw/clusters.parquet")
    c = c[(c["type"] == "o") & c["galactic"] & (c["significance"] > 4) & ~c["name"].str.contains("splinter")]
    m = pd.read_parquet(f"{root}/raw/members.parquet",
                        columns=["id", "source_id", "probability", "ra", "dec", "phot_g_mean_mag", "bp_rp"])
    m = m[m["id"].isin(c["id"]) & (m["probability"] > 0.5) & (m["phot_g_mean_mag"] < gmax)]
    m = m.sort_values("probability", ascending=False).drop_duplicates("source_id")
    m["cluster"] = m["id"].map(c.set_index("id")["name"])
    return m.drop(columns=["id"])


def main(root, survey):
    """Fetch one survey, match it to the members, and write the table.

    Parameters
    ----------
    root, survey : str
        Clusters directory and survey name.
    """
    os.makedirs(f"{root}/surveys", exist_ok=True)
    if survey == "ges":
        fn = f"{root}/surveys/ges_all.csv"
        if not os.path.exists(fn):
            # In declination strips, to stay below the row limit of a single query
            edges = [-90, -60, -45, -30, -15, 0, 90]
            parts = [query("https://archive.eso.org/tap_cat/sync",
                           "SELECT RA, DECLINATION, GES_FLD, SETUP, SNR, TEFF, LOGG, FEH, E_FEH, SFLAGS FROM safcat.GES_DR5_1_V1 "
                           f"WHERE FEH IS NOT NULL AND DECLINATION >= {a} AND DECLINATION < {b}") for a, b in zip(edges, edges[1:])]
            print("Gaia-ESO rows per strip:", [len(p) for p in parts], flush=True)
            pd.concat(parts, ignore_index=True).to_csv(fn, index=False)
        t = pd.read_csv(fn).rename(columns={"declination": "dec", "feh": "fe_h", "e_feh": "fe_h_err", "sflags": "flag"})
        from astropy.coordinates import SkyCoord
        m = members(root, 19.0).reset_index(drop=True)
        i, sep, _ = SkyCoord(t["ra"], t["dec"], unit="deg").match_to_catalog_sky(SkyCoord(m["ra"], m["dec"], unit="deg"))
        ok = sep.arcsec < 1.0
        out = pd.concat([t[ok].drop(columns=["ra", "dec"]).reset_index(drop=True), m.iloc[i[ok]].reset_index(drop=True)], axis=1)
    else:
        url, adql, gmax = SURVEYS[survey]
        m = members(root, gmax)
        ids = np.sort(m["source_id"].astype("int64").values)
        jobs = [(k, ids[i:i + 1000]) for k, i in enumerate(range(0, len(ids), 1000))]
        print(survey, len(ids), "members,", len(jobs), "queries", flush=True)

        def one(job):
            fn = f"{root}/surveys/{survey}_{job[0]:04d}.csv"
            if not os.path.exists(fn):
                query(url, adql.format(ids=",".join(map(str, job[1])))).to_csv(fn + ".tmp", index=False)
                os.replace(fn + ".tmp", fn)
            return pd.read_csv(fn)

        with ThreadPoolExecutor(3) as ex:              # at most three queries at a time per service
            t = pd.concat(list(ex.map(one, jobs)), ignore_index=True)
        out = t.merge(m, on="source_id")
    out["source_id"] = [int(x) for x in out["source_id"]]
    out = out[np.isfinite(pd.to_numeric(out["fe_h"], errors="coerce"))]
    out["snr"] = pd.to_numeric(out["snr"], errors="coerce") if "snr" in out else np.nan
    out = out.sort_values("snr", ascending=False).drop_duplicates("source_id")
    for c in out.columns[out.dtypes == object]:
        out[c] = out[c].fillna("").astype(str)
    Table.from_pandas(out).write(f"{root}/survey_{survey}.fits", overwrite=True)
    n = out["cluster"].value_counts()
    print(survey, "done:", len(out), "stars in", len(n), "clusters;", (n >= 3).sum(), "clusters with 3 or more", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
