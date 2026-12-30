#!/usr/bin/env python
"""Summarize the mock test: parameter errors and isochrone shape errors by case.

Usage: summarize.py OUTDIR
"""

import glob
import json
import sys

import numpy as np

CASES = ("control", "none", "A", "B", "A_age", "B_age", "A_mh", "B_mh", "A_fix", "B_fix")
PHASES = ("lowMS", "TO", "SGB", "RGB")


def stats(x):
    """Median and robust scatter (1.4826 MAD) of the finite values of ``x``."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return np.median(x), 1.4826 * np.median(np.abs(x - np.median(x)))


def main():
    """Print one table for held-out and one for training clusters."""
    runs = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/*.json"))]
    scales = sorted({r["prior_scale"] for r in runs})
    for part in ("test", "train"):
        print(f"\n{part} clusters: median (scatter) of fit - true; shape = median RMS distance per band, mmag")
        print(f"{'case':12s} {'n':>4s} {'log age':>16s} {'dist mod':>16s} {'[M/H]':>16s} {'A_V':>16s} | "
              + " ".join(f"{p:>6s}" for p in PHASES) + " | shape at true params | dlnL/star")
        for sc in scales:
            for case in CASES + ("true",):
                sel = [r for r in runs if r["prior_scale"] == sc and (r["case"] == case or (case == "true" and r["case"] == "none"))]
                if not sel or (case == "true" and part == "train"):
                    continue
                key = "test_true" if case == "true" else part
                c = [x for r in sel for x in r[key]]
                d = np.array([np.array(x["fit"]) - np.array(x["true"]) for x in c])
                line = f"{case + (f'_p{sc:g}' if sc != 1 else ''):12s} {len(c):4d} "
                line += " ".join("%+8.4f(%6.4f)" % stats(d[:, i]) for i in range(4))
                for s in ("shape_fit", "shape_attrue"):
                    line += " | " + " ".join("%6.1f" % (1e3 * stats([x[s][p] for x in c])[0]) for p in PHASES)
                if part == "test" and case != "true":
                    line += " | %.3f" % np.median([r["dlnl_test"] for r in sel])
                print(line)
    print("\nnot converged:", [(r["case"], r["seed"], r["converged"]) for r in runs if not all(r["converged"])])
    print("core-hours (8 cores): %.1f" % (sum(r["seconds"] for r in runs) * 8 / 3600))


if __name__ == "__main__":
    main()
