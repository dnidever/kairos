"""Look up APOGEE DR17 parameters for Gaia-selected members of the OCCAM clusters.

Members come from CCATS 26.1 (astrometry only).  OCCAM's own member list is not used,
because it removes stars whose [Fe/H] differs from the cluster mean and so would hide the
trends measured here.  Stars are matched by Gaia source ID, assuming the DR3 and DR4 IDs
are the same (true for most stars; the others are lost, not mismatched).

Run with ``python get_apogee.py ROOT``.  Writes ``ROOT/apogee_members.fits``.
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

URL = "https://datalab.noirlab.edu/tap/sync"
COLUMNS = ("apogee_id, gaiaedr3_source_id, teff, teff_spec, logg, logg_spec, m_h, fe_h, fe_h_spec, fe_h_err, vmicro, snr, "
           "aspcap_flag, starflag, extratarg_flag")


def query(adql, ntry=5):
    """Run one query on the Data Lab TAP service.

    Parameters
    ----------
    adql : str
        The query.
    ntry : int, optional
        Number of attempts, 10 s apart.

    Returns
    -------
    pandas.DataFrame
        The result.
    """
    data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", MAXREC=50000, QUERY=adql)).encode()
    for i in range(ntry):
        try:
            with urllib.request.urlopen(URL, data=data, timeout=90) as r:
                text = r.read().decode()
            if not text.lstrip().startswith("<"):
                return pd.read_csv(io.StringIO(text))
            msg = text[:600]
        except OSError as e:
            msg = str(e) + (e.read()[:600].decode() if hasattr(e, "read") else "")
        print("  failed:", msg, flush=True)
        time.sleep(10)
    raise RuntimeError("Data Lab query failed")


def main(root):
    """Match members to APOGEE and write the table.

    Parameters
    ----------
    root : str
        Clusters directory, with the catalogs in ``raw/``.
    """
    clu = pd.read_parquet(f"{root}/raw/clusters.parquet", columns=["id", "name", "distance_50"])
    mem = pd.read_parquet(f"{root}/raw/members.parquet")
    print("member columns:", list(mem.columns))
    occ = {str(x).strip() for x in Table.read(f"{root}/raw/occam_cluster-DR19-v2.fits")["Name"]}
    clu = clu[clu["name"].isin(occ)]
    print(len(occ), "OCCAM clusters,", len(clu), "found in CCATS")
    key = "id" if "id" in mem else "cluster_id"
    mem = mem[mem[key].isin(clu["id"])].copy()
    prob = [c for c in mem.columns if "prob" in c.lower()][0]
    mag = [c for c in mem.columns if c.lower() in ("phot_g_mean_mag", "g_mag", "g")]
    if mag:
        mem = mem[mem[mag[0]] < 16]                      # APOGEE has H < ~14
    mem = mem[mem[prob] > 0.5].drop_duplicates("source_id")
    mem["cluster"] = mem[key].map(clu.set_index("id")["name"])
    ids = np.sort(mem["source_id"].astype("int64").values)
    print(len(ids), "members to look up", flush=True)
    batches = [ids[i:i + 1000] for i in range(0, len(ids), 1000)]

    def one(b):
        return query(f"SELECT {COLUMNS} FROM sdss_dr17.apogee2_allstar WHERE gaiaedr3_source_id IN ({','.join(map(str, b))})")

    with ThreadPoolExecutor(3) as ex:                    # three at a time, to be polite
        ap = pd.concat(list(ex.map(one, batches)), ignore_index=True)
    out = ap.merge(mem[["source_id", "cluster", prob]], left_on="gaiaedr3_source_id", right_on="source_id")
    # Stars can have repeat entries: keep the highest S/N one
    out = out.sort_values("snr", ascending=False).drop_duplicates("source_id")
    for c in out.columns[out.dtypes == object]:
        out[c] = out[c].fillna("").astype(str)
    Table.from_pandas(out).write(f"{root}/apogee_members.fits", overwrite=True)
    print(len(out), "APOGEE stars in", out["cluster"].nunique(), "clusters")
    print(out["cluster"].value_counts().head(25).to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
