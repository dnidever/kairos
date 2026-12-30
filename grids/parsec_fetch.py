"""Download PARSEC v1.2S isochrones with Gaia EDR3 and 2MASS magnitudes.

Uses the CMD web form (https://stev.oapd.inaf.it/cgi-bin/cmd) through popjax's
``benchmarks/parsec_download.py``, which must be on ``PYTHONPATH``.  The form has
no combined Gaia EDR3 + 2MASS option, so each [M/H] takes two requests.  They are
sent one at a time with a pause, and files that already exist are skipped.

Run with ``python parsec_fetch.py OUTDIR CAFILE``.  Files are written to
``OUTDIR/<system>/raw/parsec_mh<+-x.xx>.dat.gz``.
"""

import argparse
import sys

import parsec_download as pd

#: Photometric system name -> CMD form entry
SYSTEMS = {
    "gaiaedr3": "YBC_tab_mag_odfnew/tab_mag_gaiaEDR3.dat",
    "2mass": "YBC_tab_mag_odfnew/tab_mag_2mass.dat",
}


def main(outdir, cafile):
    """Fetch every [M/H] in both photometric systems.

    Parameters
    ----------
    outdir : str
        Output directory; one subdirectory is made per system.
    cafile : str
        CA certificate bundle that includes the server's intermediate certificate.
    """
    for name, photsys in SYSTEMS.items():
        pd.FORM["photsys_file"] = photsys
        print("==", name, photsys, flush=True)
        # Same ages (dex) and [M/H] (dex) as the DECam grid
        pd.cmd_fetch(argparse.Namespace(
            outdir=f"{outdir}/{name}", cafile=cafile, lagelow=7.37, lageupp=10.13, dlage=0.02,
            mhlow=-2.1, mhupp=0.3, dmh=0.1, pause=10.0))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
