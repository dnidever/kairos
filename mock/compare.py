#!/usr/bin/env python
"""Set-by-set comparison of the mock-test cases on the held-out clusters.

All cases of one seed use identical clusters, so differences between cases
are paired.  Clusters of one seed share a correction and are not independent;
the uncertainty of a mean difference therefore comes from the seed-to-seed
scatter.

Usage: compare.py OUTDIR
"""

import glob
import json
import sys

import numpy as np

PAIRS = [("A", "B"), ("A_age", "B_age"), ("A_mh", "B_mh"), ("none", "A"), ("none", "B"),
         ("A", "A_age"), ("B", "B_age"), ("A", "A_mh"), ("B", "B_mh"),
         ("A_fix", "B_fix"), ("A", "A_fix"), ("B", "B_fix")]


def main():
    """Print error sizes by case, paired differences, and errors by cluster age."""
    runs = {}
    for f in glob.glob(sys.argv[1] + "/*.json"):
        r = json.load(open(f))
        runs[r["case"], r["seed"]] = r
    seeds = sorted({k[1] for k in runs})
    cases = ["control", "none", "A", "B", "A_age", "B_age", "A_mh", "B_mh", "A_fix", "B_fix"]
    cases = [c for c in cases if all((c, s) in runs for s in seeds)]
    # q[case]: (nseed, 8 clusters, 4 parameters), fit - true for the held-out clusters
    q = {c: np.array([[np.subtract(x["fit"], x["true"])[:4] for x in runs[c, s]["test"]] for s in seeds]) for c in cases}
    age = np.array([[x["true"][0] for x in runs["A", s]["test"]] for s in seeds])
    dl = {c: np.array([runs[c, s]["dlnl_test"] for s in seeds]) for c in cases}
    print("held-out: mean |error| and fraction of ages off by > 0.15 dex")
    for c in cases:
        a = np.abs(q[c])
        print(f"{c:8s} logage {a[..., 0].mean():.3f}  mu {a[..., 1].mean():.3f}  [M/H] {a[..., 2].mean():.3f}  bad ages {np.mean(a[..., 0] > 0.15):.2f}"
              f"  | logage bias, scatter: <1 Gyr {np.median(q[c][..., 0][age < 9]):+.3f} {np.std(q[c][..., 0][age < 9]):.3f}"
              f"  >1 Gyr {np.median(q[c][..., 0][age >= 9]):+.3f} {np.std(q[c][..., 0][age >= 9]):.3f}")
    print("\npaired differences, first minus second (mean +- error over seeds; positive = second is better), seeds won by second")
    for a, b in PAIRS:
        if a not in cases or b not in cases:
            continue
        line = f"{a:6s}-{b:6s}"
        for i, n in enumerate(("logage", "mu", "[M/H]")):
            d = (np.abs(q[a][..., i]) - np.abs(q[b][..., i])).mean(1)
            line += f"  {n} {d.mean():+.4f}+-{d.std(ddof=1) / np.sqrt(len(d)):.4f} ({np.sum(d > 0)}/{len(d)})"
        d = dl[b] - dl[a]
        print(line + f"  lnL/star {d.mean():+.3f}+-{d.std(ddof=1) / np.sqrt(len(d)):.3f} ({np.sum(d > 0)}/{len(d)})")
    print("\nlnL/star relative to the true model, by seed")
    for c in cases:
        print(f"{c:8s}", " ".join("%7.3f" % v for v in dl[c]))


if __name__ == "__main__":
    main()
