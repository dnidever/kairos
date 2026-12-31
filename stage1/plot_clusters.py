"""Color-magnitude diagrams of the stars used in the stage 1 fits, for a check by eye.

Run with ``python plot_clusters.py ROOT``.  Writes ``ROOT/stage1_cmds.png``.
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(root):
    """Draw one panel per cluster: absolute G against dereddened G - RP.

    Parameters
    ----------
    root : str
        Clusters directory with ``stage1_corrected.npz``.
    """
    d = np.load(f"{root}/stage1_corrected.npz")
    names = list(dict.fromkeys(k.split("|")[0] for k in d.files))
    ncol = 6
    fig, ax = plt.subplots(-(-len(names) // ncol), ncol, figsize=(18, 13), sharex=True, sharey=True)
    for a in ax.flat[len(names):]:
        a.axis("off")
    for a, n in zip(ax.flat, names):
        x, p = d[n + "|x"], d[n + "|prior"]
        a.plot(x[:, 0] - x[:, 2] - 0.22 * p[3], x[:, 0] - p[1] - 0.85 * p[3], "k.", ms=2.5)
        a.set_title(f"{n}: {len(x)} stars, [Fe/H] {p[2]:+.2f}", fontsize=10)
        a.grid(alpha=0.3)
    ax.flat[0].set(xlim=(-0.3, 1.5), ylim=(11, -4))
    fig.supxlabel("G - RP, dereddened (mag)")
    fig.supylabel("Absolute G (mag)")
    fig.tight_layout()
    fig.savefig(f"{root}/stage1_cmds.png", dpi=80)


if __name__ == "__main__":
    main(sys.argv[1])
