"""Locate the largest MIST grid - published differences on the main sequence.

Run with ``python ms_tail.py BC MIST_GRID ISO_CMD_FILE``.  For each age, prints by
initial-mass bin the median and largest G and Ks differences (mmag) at fixed mass, and
the G difference perpendicular to the sequence, dG - (dG/dcolor) dcolor, in BP-RP.
"""

import sys

import numpy as np
import jax.numpy as jnp
from popjax import BCTable, EEPGrid

bct, grid = BCTable.load(sys.argv[1]), EEPGrid.load(sys.argv[2])
fn = sys.argv[3]
with open(fn) as f:
    cols = next(line for line in f if line.startswith("# EEP")).lstrip("#").split()
d = np.loadtxt(fn, comments="#")
c = {n: d[:, i] for i, n in enumerate(cols)}
feh = c["[Fe/H]_init"][0]
bands = list(bct.bands)
for la in (8.1, 8.8, 9.0, 9.6, 10.0):
    v = np.asarray(grid(jnp.asarray(la), jnp.asarray(feh)))
    q = {k: v[:200, i] for i, k in enumerate(grid.quantities)}
    m = np.asarray(bct.mags(*(jnp.asarray(q[n]) for n in ("logTe", "logL", "logg")), jnp.asarray(feh + q["dFeH"])))
    s = (np.abs(c["log10_isochrone_age_yr"] - la) < 1e-3) & (c["EEP"] >= 202) & (c["EEP"] <= 453)
    x, eep = c["initial_mass"][s], c["EEP"][s]
    pub = np.column_stack([c[b][s] for b in bands])
    mass = 10 ** q["logMini"]
    ok = (x > mass.min()) & (x < mass.max())
    x, eep, pub = x[ok], eep[ok], pub[ok]
    dm = np.column_stack([np.interp(x, mass, m[:, i]) for i in range(len(bands))]) - pub
    # Color difference at fixed G: what a color-magnitude diagram sees
    o = np.argsort(m[:, 0])
    dcol = np.interp(pub[:, 0], m[o, 0], (m[:, 1] - m[:, 2])[o]) - (pub[:, 1] - pub[:, 2])
    print(f"log age {la}: mass {x.min():.2f}-{x.max():.3f}, grid end {mass.max():.3f}")
    edges = np.array([0.1, 0.2, 0.4, 0.7, 1.0, 0.9 * x.max(), 0.97 * x.max(), x.max() + 1])
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (x >= lo) & (x < hi)
        if b.sum():
            print(f"   {lo:5.2f}-{hi:5.2f} n={b.sum():3d} EEP {eep[b].min():.0f}-{eep[b].max():.0f}"
                  f"  dG med {1e3*np.median(dm[b,0]):7.1f} max {1e3*np.abs(dm[b,0]).max():7.1f}"
                  f"  dKs max {1e3*np.abs(dm[b,5]).max():7.1f}  dcolor at fixed G max {1e3*np.abs(dcol[b]).max():6.1f}")
