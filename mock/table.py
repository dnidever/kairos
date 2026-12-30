#!/usr/bin/env python
"""Compact table of held-out and training errors for every case in a folder.

Usage: table.py OUTDIR [CASE ...]
"""

import glob
import json
import sys

import numpy as np


def main():
    """Print one line per case, in the order given (default: alphabetical)."""
    runs = {}
    for f in glob.glob(sys.argv[1] + "/*.json"):
        r = json.load(open(f))
        runs.setdefault(r["case"], []).append(r)
    print(f"{'case':18s} n | held-out: logage bias  med|e|  mean|e|  >0.15  >0.3 | mu mean|e| | [M/H] bias  mean|e| | "
          "raw lnL/star | train: logage bias mean|e| >0.3 | [M/H] bias | shape at truth TO SGB RGB (mmag) | not conv | core-h")
    for c in sys.argv[2:] or sorted(runs):
        if c not in runs:
            continue
        rr = runs[c]
        e, t = (np.array([np.subtract(x["fit"], x["true"])[:4] for r in rr for x in r[p]]) for p in ("test", "train"))
        a, at = np.abs(e), np.abs(t)
        sh = [1e3 * np.nanmedian([x["shape_attrue"][k] for r in rr for x in r["test"]]) for k in ("TO", "SGB", "RGB")]
        raw = np.median([r.get("dlnl_raw", np.nan) for r in rr])
        print(f"{c:18s} {len(rr)} | {np.median(e[:, 0]):+.3f} {np.median(a[:, 0]):.3f} {a[:, 0].mean():.3f} {np.sum(a[:, 0] > 0.15):3d} "
              f"{np.sum(a[:, 0] > 0.3):3d} | {a[:, 1].mean():.3f} | {np.median(e[:, 2]):+.3f} {a[:, 2].mean():.3f} | {raw:+.3f} | "
              f"{np.median(t[:, 0]):+.3f} {at[:, 0].mean():.3f} {np.sum(at[:, 0] > 0.3):3d} | {np.median(t[:, 2]):+.3f} | "
              f"{sh[0]:.0f} {sh[1]:.0f} {sh[2]:.0f} | {sum(not all(r['converged']) for r in rr)} | {sum(r['seconds'] for r in rr) * 8 / 3600:.0f}")
    # the same held-out clusters fitted with the true model, at full and reduced weight
    for c in ("A", "A_n200", "A_mean_n200"):
        if c in runs:
            e = np.abs([np.subtract(x["fit"], x["true"])[:4] for r in runs[c] for x in r["test_true"]])
            print(f"true model in {c}: mean|e| logage {e[:, 0].mean():.4f} mu {e[:, 1].mean():.4f} [M/H] {e[:, 2].mean():.4f} max logage {e[:, 0].max():.3f}")


if __name__ == "__main__":
    main()
