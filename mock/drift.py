#!/usr/bin/env python
"""How the parameter errors depend on the true age and metallicity of a cluster.

Usage: drift.py OUTDIR CASE [CASE ...]
"""

import glob
import json
import sys

import numpy as np


def main():
    """Print linear trends and errors in age and [M/H] bins (all clusters)."""
    for c in sys.argv[2:]:
        rows = []
        for f in sorted(glob.glob(f"{sys.argv[1]}/{c}_p1_s0*.json")):
            r = json.load(open(f))
            rows += [np.r_[x["true"][0], x["true"][2], np.subtract(x["fit"], x["true"])[:3]] for x in r["train"] + r["test"]]
        t, z, da, dm, dz = np.array(rows).T
        X = np.column_stack([np.ones_like(t), (t - 9.1) / 0.5, (z + 0.1) / 0.2])
        ok = np.abs(da) < 0.3
        ca, cz = (np.linalg.lstsq(X[ok], y[ok], rcond=None)[0] for y in (da, dz))
        ra, rz = np.std(da[ok] - X[ok] @ ca), np.std(dz[ok] - X[ok] @ cz)
        print(f"{c:16s} dlogage: const {ca[0]:+.3f} age slope {ca[1]:+.3f} mh slope {ca[2]:+.3f} rest {ra:.3f} | "
              f"d[M/H]: const {cz[0]:+.3f} age slope {cz[1]:+.3f} mh slope {cz[2]:+.3f} rest {rz:.3f}")
        b = [(8.3, 8.6), (8.6, 8.9), (8.9, 9.2), (9.2, 9.6), (9.6, 9.95)]
        print("   dlogage median(scatter) by log age:", "  ".join(
            f"{lo}: {np.median(da[(t >= lo) & (t < hi)]):+.3f}({np.std(da[(t >= lo) & (t < hi)]):.3f})" for lo, hi in b))


if __name__ == "__main__":
    main()
