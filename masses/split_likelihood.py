"""Find which part of the cluster likelihood resists the measured masses.

Two fits are compared: one without binary masses and one where they were given a large weight.  Both put the stars
equally close to the isochrone, but they give a star of a given magnitude a different mass.  Mass enters the likelihood
in two places: the number of stars along the main sequence, and the light of unresolved companions.  Here the mass
labels of the second fit are replaced by those of the first, in one place at a time.  The place where that
recovers the lost likelihood is the one that resists.

Usage: split_likelihood.py --root DIR --mist F --parsec F --bc F --fits FREE FORCED
"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

import kairos as ks
from popjax import BCTable, EEPGrid

NMS = 200                             # EEPs of the main sequence, where the labels are replaced


def log_counts(logm):
    """ln of the relative number of stars at each EEP for a Kroupa mass function.

    Parameters
    ----------
    logm : ndarray, shape (K,)
        log10 initial mass (Msun) at each EEP.

    Returns
    -------
    ndarray, shape (K,)
    """
    m = 10**logm
    return np.where(m < 0.5, -1.3, -2.3) * np.log(m / 0.5) + np.log(m) + np.log(np.maximum(np.gradient(logm), 1e-9))


def lnlike(fit, c, phi, theta, count_m, binary_m):
    """Log likelihood of one cluster with given mass labels.

    Parameters
    ----------
    fit : kairos.JointFit
        Any fit with the same model.
    c : dict
        Cluster.
    phi, theta : ndarray
        Parameters that set the isochrone.
    count_m, binary_m : ndarray, shape (K,)
        log10 mass (Msun) at each EEP, used for the star counts and for the companions.

    Returns
    -------
    ndarray, shape (nstar,)
        Weighted log likelihood of each star.
    """
    x, sig, mask, maglim, lnbkg, tau = fit._data(c, ks.MODEL_FLOOR)
    mags, lw0 = fit.iso(phi[0], phi[2], theta)
    own = np.array(fit.iso.grid(phi[0], phi[2])[:, fit.iso.q["logMini"]])
    # Only the change in the labels enters, so the model's own counts are kept where nothing changes
    dw = np.zeros(len(own))
    s = slice(0, NMS)
    dw[s] = (log_counts(count_m) - log_counts(own))[s]
    lw = lw0 + dw + phi[6] * np.log(10) * count_m
    m, lw = ks.add_binaries(mags, jnp.asarray(binary_m), lw, jax.nn.sigmoid(phi[5]), phi[7], fit.qs)
    m = m + phi[1] + phi[3] * jnp.asarray(fit.iso.rext)
    return (mask * np.array(fit._stars((m, ks.segment_logw(m, lw, maglim)), phi[4], x, sig, lnbkg, tau)))[:len(c["x"])]


def main():
    """Print the log likelihood lost by the second fit and how much each swap recovers."""
    ap = argparse.ArgumentParser()
    for k in ("root", "mist", "parsec", "bc"):
        ap.add_argument("--" + k)
    ap.add_argument("--fits", nargs=2)
    a = ap.parse_args()
    d = np.load(f"{a.root}/stage1_corrected.npz")
    names = list(dict.fromkeys(k.split("|")[0] for k in d.files))
    cl = {n: {k.split("|")[1]: (d[k][()] if d[k].ndim == 0 else d[k]) for k in d.files if k.startswith(n + "|")} for n in names}
    for base in ("parsec", "mist"):
        for v in "AB":
            iso = ks.Isochrones(EEPGrid.load(getattr(a, base)), BCTable.load(a.bc), v, native_mags=base == "parsec", min_logage=7.6)
            if base == "parsec":
                # The grid may also store other bands; keep the six used here
                g = iso.grid
                iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                                   g.magnames[:6], dtype=np.float64)
            fit = ks.JointFit(iso, [dict(cl[n]) for n in names], binaries=True)
            phi, th = [], []
            for f in a.fits:
                j = json.load(open(f"{f}/{base}_{v}_free_full.json"))["clusters"]
                phi.append({r["name"]: fit.clip(np.array(r["phi"])) for r in j})
                th.append(np.load(f"{f}/{base}_{v}_free_full.npz")["theta"])
            tot, bins = np.zeros(4), np.zeros((6, 4))
            edges = [-5, 2.5, 3.5, 4.5, 5.5, 6.5, 12]
            for c, n in zip(fit.cl, names):
                p0, p1 = phi[0][n], phi[1][n]
                m0, m1 = (np.array(iso.grid(p[0], p[2])[:, iso.q["logMini"]]) for p in (p0, p1))
                g0, g1 = (np.array(iso(p[0], p[2], t)[0])[:, 0] for p, t in ((p0, th[0]), (p1, th[1])))
                # Mass that the first fit gives to a star of the same absolute G
                sw = m1.copy()
                sw[:NMS] = np.interp(-g1[:NMS], -g0[:NMS], m0[:NMS])
                sw = np.maximum.accumulate(sw + np.arange(len(sw)) * 1e-9)
                free = lnlike(fit, c, p0, th[0], m0, m0)
                r = [lnlike(fit, c, p1, th[1], *l) - free for l in ((m1, m1), (sw, m1), (m1, sw), (sw, sw))]
                tot += [x.sum() for x in r]
                k = np.digitize(c["x"][:, 5] - p0[1], edges) - 1
                for i in range(6):
                    bins[i] += [x[k == i].sum() for x in r]
            print(f"{base} {v}: forced {tot[0]:+.0f}, labels swapped in counts {tot[1]:+.0f}, in companions {tot[2]:+.0f}, in both {tot[3]:+.0f}")
            for i in range(6):
                print(f"    M_Ks {edges[i]:4.1f} to {edges[i + 1]:4.1f}: " + " ".join("%+7.1f" % x for x in bins[i]), flush=True)


if __name__ == "__main__":
    main()
