"""Checks of binary_term.py: derivatives, and the response to a known shift.

Usage: test_binary_term.py TABLE GRID BC
"""

import sys

import numpy as np

import kairos as ks
from binary_term import BinaryMasses
from popjax import BCTable, EEPGrid


def main(table, grid, bc):
    """Run the checks for versions A and B (MIST)."""
    for v in "AB":
        iso = ks.Isochrones(EEPGrid.load(grid), BCTable.load(bc), v, native_mags=False, min_logage=7.6)
        b = BinaryMasses(iso, table)
        rng = np.random.default_rng(1)
        t, u = rng.normal(0, 0.003, iso.ntheta), rng.normal(0, 1, iso.ntheta)
        g = b(t)[1] @ u
        num = (b(t + 1e-6 * u)[0] - b(t - 1e-6 * u)[0]) / 2e-6
        print(v, len(b.mtot), "binaries; slope %.4f, numerical %.4f" % (g, num))
        assert abs(g / num - 1) < 1e-3
        if v == "A":
            # Brighter model stars at fixed mass: an observed star then gets a smaller mass
            t = np.zeros(iso.ntheta)
            t[5 * ks.NCURVE:5 * ks.NCURVE + ks.NF + ks.NG] = -0.1
            d = b.residuals(t) - b.residuals(0 * t)
            print("  model 0.1 mag brighter in Ks: change of ln(mass) %.3f to %.3f" % (d.min(), d.max()))
            assert d.max() < 0
        r = b.residuals(np.zeros(iso.ntheta))
        print("  uncorrected: median %+.3f, scatter %.3f, masses %.2f-%.2f" % (np.median(r), 1.48 * np.median(abs(r - np.median(r))),
                                                                              b.m2.min(), b.m1.max()))


if __name__ == "__main__":
    main(*sys.argv[1:])
