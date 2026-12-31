"""Compare Gaia DR4 and DR3 magnitudes of the cluster members.

The isochrone magnitudes are for the EDR3 passbands and zero points, so any offset or color
trend between the releases would look like an error of the isochrones.

Run with ``python check_dr3_photometry.py ROOT``.  Writes ``ROOT/members_dr3phot.fits``.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from astropy.table import Table

from get_surveys import DATALAB, query


def main(root):
    """Fetch DR3 magnitudes and print DR4 - DR3 by magnitude and by color.

    Parameters
    ----------
    root : str
        Clusters directory.
    """
    t = Table.read(f"{root}/members_photometry.fits").to_pandas()
    fn = f"{root}/members_dr3phot.fits"
    if not os.path.exists(fn):
        ids = t["dr3_source_id"][t["dr3_source_id"] > 0].astype("int64").values
        sql = ("SELECT source_id, phot_g_mean_mag AS g3, phot_bp_mean_mag AS bp3, phot_rp_mean_mag AS rp3, "
               "phot_bp_rp_excess_factor AS excess FROM gaia_dr3.gaia_source WHERE source_id IN ({})")
        with ThreadPoolExecutor(3) as ex:
            r = list(ex.map(lambda i: query(DATALAB, sql.format(",".join(map(str, ids[i:i + 1000])))), range(0, len(ids), 1000)))
        Table.from_pandas(pd.concat(r, ignore_index=True)).write(fn)
    m = t.merge(Table.read(fn).to_pandas(), left_on="dr3_source_id", right_on="source_id", suffixes=("", "_3"))
    print(len(m), "of", len(t), "stars have DR3 photometry")
    g, col = m["phot_g_mean_mag"], m["bp3"] - m["rp3"]
    d = {"G": g - m["g3"], "BP": m["phot_bp_mean_mag"] - m["bp3"], "RP": m["phot_rp_mean_mag"] - m["rp3"]}

    def row(label, k):
        """Print the median and robust scatter (mmag) for one selection."""
        if k.sum() > 9:
            print(f"   {label:16s} n={k.sum():5d}" + "".join(
                f"   {b} {1000 * np.nanmedian(x[k]):+6.1f} ({1483 * np.nanmedian(np.abs(x[k] - np.nanmedian(x[k]))):5.1f})" for b, x in d.items()))

    print("DR4 - DR3, median (scatter), mmag")
    for a, b in ((2, 6), (6, 8), (8, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 17), (17, 18), (18, 20)):
        row(f"G {a}-{b}", (g >= a) & (g < b))
    for a, b in ((-1, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 4.0)):
        row(f"BP-RP {a}-{b}", (col >= a) & (col < b) & (g < 17.5))


if __name__ == "__main__":
    main(sys.argv[1])
