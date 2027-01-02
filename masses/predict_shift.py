"""Predict how far a finished fit should move when the binary masses are added.

The finished fit (without masses) is a minimum, so near it the rest of the objective is a parabola in the correction
whose curvature is the inverse of the saved covariance.  Adding the masses to that parabola takes a second, and shows
whether a full refit that hardly moves is right or stopped too early.

Usage: predict_shift.py TABLE --mist F --parsec F --bc F --fits DIR [--weights 1 10 100]
"""

import argparse

import numpy as np


def predict(term, theta0, cov, weight, niter=30):
    """Minimize the parabola plus the weighted binary penalty.

    Parameters
    ----------
    term : binary_term.BinaryMasses
        Penalty of the binaries, with weight 1.
    theta0 : ndarray, shape (ntheta,)
        Correction at the minimum without masses.
    cov : ndarray, shape (ntheta, ntheta)
        Covariance of the correction, with the cluster parameters free.
    weight : float
        Factor on the binary penalty.
    niter : int
        Number of Gauss-Newton steps.

    Returns
    -------
    theta : ndarray
        Predicted correction.
    cost : float
        Predicted loss of the clusters and prior together (units of ln L).
    """
    d = np.zeros_like(theta0)
    for _ in range(niter):
        _, g, h = term(theta0 + d)
        # Solve (K + w h) d_new = w (h d - g) with K = inv(cov), written without inverting cov
        new = np.linalg.solve(np.eye(len(d)) + weight * cov @ h, weight * cov @ (h @ d - g))
        d = 0.5 * d + 0.5 * new
    return theta0 + d, 0.5 * d @ np.linalg.solve(cov, d)


def main():
    """Print the predicted mass residuals and the cost for each model, version and weight."""
    import kairos as ks
    from binary_term import BinaryMasses
    from popjax import BCTable, EEPGrid

    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    for k in ("mist", "parsec", "bc"):
        ap.add_argument("--" + k)
    ap.add_argument("--fits")
    ap.add_argument("--weights", type=float, nargs="+", default=[1, 10, 100])
    a = ap.parse_args()
    for base in ("parsec", "mist"):
        for v in "AB":
            g = EEPGrid.load(getattr(a, base))
            iso = ks.Isochrones(g, BCTable.load(a.bc), v, native_mags=base == "parsec", min_logage=7.6)
            if base == "parsec":
                # The grid may also store other bands; keep the six used here
                g = iso.grid
                iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                                   g.magnames[:6], dtype=np.float64)
            term, d = BinaryMasses(iso, a.table), np.load(f"{a.fits}/{base}_{v}_free_full.npz")
            t0, n = d["theta"], len(d["theta"])
            cov = d["cov"][-n:, -n:]
            print(f"{base} {v} start: median {np.median(term.residuals(t0)):+.3f} penalty {term(t0)[0]:.2f}")
            for w in a.weights:
                t, cost = predict(term, t0, cov, w)
                print(f"   weight {w:5.0f}: median {np.median(term.residuals(t)):+.3f} penalty {term(t)[0]:.2f} cost to the rest {cost:.2f}", flush=True)


if __name__ == "__main__":
    main()
