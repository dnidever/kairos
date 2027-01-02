"""Compare fits with and without the binary masses.

Usage: summarize_masses.py TABLE --mist F --parsec F --bc F --fits DIR [DIR ...]
"""

import argparse
import json
import os

import numpy as np


def main():
    """Print the mass residuals, the cluster part of the objective and the ages of every fit."""
    import kairos as ks
    from binary_term import BinaryMasses
    from popjax import BCTable, EEPGrid

    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    for k in ("mist", "parsec", "bc"):
        ap.add_argument("--" + k)
    ap.add_argument("--fits", nargs="+")
    a = ap.parse_args()
    for base in ("parsec", "mist"):
        ages = {}
        for v in "AB":
            g = EEPGrid.load(getattr(a, base))
            iso = ks.Isochrones(g, BCTable.load(a.bc), v, native_mags=base == "parsec", min_logage=7.6)
            if base == "parsec":
                # The grid may also store other bands; keep the six used here
                g = iso.grid
                iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                                   g.magnames[:6], dtype=np.float64)
            b, P = BinaryMasses(iso, a.table), np.array(iso.prior())
            low = BinaryMasses(iso, a.table, mlo=0.12, mhi=0.35)
            for d in ["none"] + a.fits:
                f = f"{d}/{base}_{v}_free_full"
                if d != "none" and not os.path.exists(f + ".json"):
                    print(base, v, d, "missing")
                    continue
                t = np.zeros(iso.ntheta) if d == "none" else np.load(f + ".npz")["theta"]
                r, q, pen = b.residuals(t), low.residuals(t), b(t)[0]
                line = "%-6s %s %-18s ln(model/measured mass) median %+.3f scatter %.3f (%d); below 0.35 Msun %+.3f (%d); penalty %6.1f" % (
                    base, v, d, np.median(r), 1.4826 * np.median(abs(r - np.median(r))), len(r), np.median(q), len(q), pen)
                if d != "none":
                    j = json.load(open(f + ".json"))
                    ages[v, d] = {c["name"]: c["phi"][0] for c in j["clusters"]}
                    lnl = sum(c["lnl_star"] * min(c["n"], 200) for c in j["clusters"])
                    line += "  cluster lnL %.1f  correction prior %.1f  objective %.1f %s" % (lnl, 0.5 * t @ P @ t, j["objective"], j["converged"])
                print(line)
        keys = list(ages)
        print("\n%-13s" % base + "".join("%22s" % (v + " " + d.replace("out17_", "")) for v, d in keys))
        for n in (ages[keys[0]] if keys else ()):
            print("%-13s" % n + "".join("%22.3f" % 10 ** (ages[k][n] - 9) for k in keys))
        print()


if __name__ == "__main__":
    main()
