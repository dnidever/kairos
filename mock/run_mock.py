#!/usr/bin/env python
"""Mock test of semi-empirical isochrones: one random set of clusters, one case.

Clusters are drawn from MIST and fitted with PARSEC (or MIST, as a control)
plus a shared correction.  Twenty-four clusters train the correction and
eight are held out.

Cases
-----
control   MIST fitted with MIST + version A (the correction should be zero)
none      PARSEC, no correction
A, B      PARSEC + version A or B, all ages free
A_age, B_age
          as above, with independent ages (0.03 dex) for six training clusters
A_mh, B_mh
          as A and B, with 0.02 dex errors in the measured [M/H] instead of 0.05
Any case can carry further options, joined by "_" (for example A_mean_n200):
mean      the mean offset of [M/H] from the measured values is held at 0 +- 0.01
mz        the same, held at 0 +- 0.001
flat      the mean offset and its trend with [M/H] are both held at 0 +- 0.002
amp       penalty on the size of the correction 5 times wider; smoothness as before
spread    independent ages (0.03 dex) for six training clusters evenly spaced in age rank
c<N>      N training clusters instead of 24 (the first 24 and the held-out ones stay the same)
basti     nature is BaSTI with its own color tables instead of MIST
n<N>      a cluster of more than N stars gets the weight of N stars, because
          the model error is shared by its stars and does not average down
zp        all measured [M/H] are 0.05 dex too high
bin       20-50% of the systems are unresolved binaries, and the model has them

A_fix, B_fix
          as A and B (0.05 dex errors), with [M/H] held at the measured value
          in every fit, including the reference fit with the true model

Usage: run_mock.py CASE SEED --mist F --parsec F --bc F --outdir D
"""

import argparse
import json
import os
import re
import time

import numpy as np

import kairos as ks
from popjax import EEPGrid, BCTable

NTRAIN, NTEST, NANCHOR = 24, 8, 6
MAGLIM = 19.5      # faint limit in i (mag)


def make_clusters(truth, seed, nstar=(300, 2000), mh_sig=0.05, zp=0.0, binaries=False, nextra=0):
    """Draw random clusters and their stars from the true isochrones.

    Parameters
    ----------
    truth : kairos.Isochrones
        The model that plays the role of nature.
    seed : int
        Random seed.  The clusters are identical for every case.
    nstar : tuple of int
        Range of the number of stars per cluster.
    mh_sig : float
        Error of the measured [M/H] (dex).
    zp : float
        Zero-point error added to every measured [M/H] (dex).
    binaries : bool
        Include unresolved binaries with mass ratios uniform in 0-1.
    nextra : int
        Number of clusters drawn beyond NTRAIN + NTEST.

    Returns
    -------
    list of dict
        Input for :class:`kairos.JointFit`, plus ``true`` (true phi) and
        ``nrgb`` (number of giants).
    """
    rng, rngb = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    out = []
    for _ in range(NTRAIN + NTEST + nextra):
        logage, mh, av = rng.uniform(8.3, 9.95), rng.uniform(-0.45, 0.22), rng.uniform(0, 0.6)
        dist = 10 ** rng.uniform(np.log10(0.3), np.log10(3.0))        # kpc
        mu = 5 * np.log10(dist * 100)
        n = int(10 ** rng.uniform(*np.log10(nstar)))
        nfield = int(0.1 * n)
        m, lw = (np.array(a) for a in truth(logage, mh, np.zeros(0)))
        logm, abs0 = np.array(truth.base(logage, mh)[0]["logMini"]), m
        fbin = rngb.uniform(0.2, 0.5)
        m = m + mu + av * truth.rext
        # number of stars per segment from the IMF, then uniform within it
        w = np.exp(np.logaddexp(lw[:-1], lw[1:]) - lw.max())
        w = w / w.sum()
        x, ph = np.zeros((0, m.shape[1])), np.zeros(0)
        while len(x) < n:
            k = rng.choice(len(w), 4 * n, p=w)
            u = rng.random(len(k))[:, None]
            t = m[k] * (1 - u) + m[k + 1] * u
            if binaries:
                # add the light of a companion to a random subset
                lm2 = logm[k] * (1 - u[:, 0]) + logm[k + 1] * u[:, 0] + np.log10(np.maximum(rngb.random(len(k)), 1e-3))
                m2 = np.column_stack([np.interp(lm2, logm, abs0[:, b]) for b in range(m.shape[1])]) + mu + av * truth.rext
                m2[(rngb.random(len(k)) > fbin) | (lm2 < logm[0])] = 99.0
                t = -2.5 * np.log10(10 ** (-0.4 * t) + 10 ** (-0.4 * m2))
            t = t + rng.normal(size=t.shape) * errors(t)
            ok = t[:, 2] < MAGLIM
            x, ph = np.vstack([x, t[ok]]), np.append(ph, k[ok])
        x, ph = x[:n], ph[:n]
        # field stars: uniform in (i, colors) over the range of the members
        c = np.column_stack([x[:, 2], x[:, 0] - x[:, 1], x[:, 1] - x[:, 2], x[:, 2] - x[:, 3]])
        lo, hi = c.min(0) - 0.2, c.max(0) + 0.2
        hi[0] = MAGLIM
        f = rng.uniform(lo, hi, (nfield, 4))
        fx = np.column_stack([f[:, 0] + f[:, 2] + f[:, 1], f[:, 0] + f[:, 2], f[:, 0], f[:, 0] - f[:, 3]])
        x = np.vstack([x, fx])
        true = np.array([logage, mu, mh, av, np.log(n / max(nfield, 1)), np.log(fbin / (1 - fbin)) if binaries else -0.6])
        # Measured values: parallax with a 10 uas systematic, [M/H] mh_sig, A_V 0.03 mag; age and fraction free
        psig = np.array([3.0, np.hypot(5 / np.log(10) * 0.01 * dist, 0.01), mh_sig, 0.03, 3.0, 0.7])
        prior = true + np.append(rng.normal(size=5), 0) * psig * [0, 1, 1, 1, 0, 0]
        prior[2], prior[5] = prior[2] + zp, -0.6
        prior[0], prior[4] = 9.2, 2.0
        out.append(dict(x=x, sig=errors(x), maglim=MAGLIM, lnbkg=-np.sum(np.log(hi - lo)), prior=prior, psig=psig,
                        true=true, nrgb=int(np.sum(ph >= ks.E_RGB)), age_meas=logage + 0.03 * rng.normal()))
    return out


def errors(m):
    """Photometric errors (mag): 0.01 floor, rising to about 0.04 at mag 21."""
    return np.hypot(0.01, 0.02 * 10 ** (0.3 * (m - 20)))


def shape_error(model, truth, phases):
    """RMS distance (mag) from true isochrone points to the model curve, by phase.

    Parameters
    ----------
    model, truth : ndarray, shape (481, nband)
        Apparent magnitudes.
    phases : dict of str -> ndarray of int
        EEP indices of each phase.

    Returns
    -------
    dict of str -> float
        RMS over the points of each phase of the distance per band.
    """
    a, d = model[:-1], np.diff(model, axis=0)
    dd = np.sum(d * d, 1) + 1e-20
    out = {}
    for k, idx in phases.items():
        r = []
        for p in truth[idx]:
            t = np.clip(np.sum((p - a) * d, 1) / dd, 0, 1)[:, None]
            r.append(np.min(np.sum((a + t * d - p) ** 2, 1)))
        out[k] = float(np.sqrt(np.mean(r) / model.shape[1])) if len(r) else np.nan
    return out


def evaluate(iso, truth, cl, phi, theta):
    """Compare fitted clusters with the truth.

    Parameters
    ----------
    iso, truth : kairos.Isochrones
        Fitted and true models.
    cl : list of dict
        Clusters.
    phi, theta : ndarray
        Fitted parameters.

    Returns
    -------
    list of dict
        True and fitted phi, and the shape error by phase with the fitted
        parameters (``fit``) and with the true ones (``attrue``).
    """
    rows = []
    for c, p in zip(cl, phi):
        t = c["true"]
        v, m = truth.base(t[0], t[2])
        mini = 10 ** np.array(v["logMini"])
        mt = np.array(m) + t[1] + t[3] * truth.rext
        r, e = mini / mini[ks.E_TO], np.arange(ks.E_TIP + 1)
        vis = mt[:, 2] < MAGLIM
        ph = dict(lowMS=np.where(vis & (e < ks.E_TO) & (r < 0.75) & (mini > 0.35))[0],
                  TO=np.where(vis & (e < ks.E_TO) & (r >= 0.75))[0],
                  SGB=np.where(vis & (e >= ks.E_TO) & (e < ks.E_RGB))[0], RGB=np.where(vis & (e >= ks.E_RGB))[0])
        row = dict(true=t.tolist(), fit=np.asarray(p).tolist(), n=len(c["x"]), nrgb=c["nrgb"])
        for name, q in (("shape_fit", p), ("shape_attrue", t)):
            mm = np.array(iso(q[0], q[2], theta)[0]) + q[1] + q[3] * iso.rext
            row[name] = shape_error(mm, mt, ph)
        rows.append(row)
    return rows


def main():
    """Run one case and write a JSON file (skipped if it exists)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("seed", type=int)
    for k in ("mist", "parsec", "bc", "outdir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--basti", help="BaSTI grid, for the option basti")
    ap.add_argument("--prior-scale", type=float, default=1.0)
    ap.add_argument("--small", action="store_true", help="few stars, for a quick check")
    ap.add_argument("--start-true", action="store_true", help="start clusters at the truth (local-minimum check)")
    ap.add_argument("--tight-first", action="store_true", help="see JointFit.fit")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    tag = f"{a.case}_p{a.prior_scale:g}_s{a.seed:03d}" + ("_true" if a.start_true else "") + ("_tight" if a.tight_first else "")
    fn = os.path.join(a.outdir, tag + ".json")
    if os.path.exists(fn):
        print("exists:", fn)
        return
    os.makedirs(a.outdir, exist_ok=True)
    t0 = time.time()
    bct, mist = BCTable.load(a.bc), EEPGrid.load(a.mist)
    truth = ks.Isochrones(mist, bct, "none", native_mags=False)
    base, *opt = a.case.split("_")
    if "basti" in opt:
        truth = ks.Isochrones(EEPGrid.load(a.basti), bct, "none", native_mags=True)
    version = "A" if base == "control" else base
    if base == "control":
        iso = ks.Isochrones(mist, bct, version, native_mags=False)
    else:
        iso = ks.Isochrones(EEPGrid.load(a.parsec), bct, version, native_mags=True)
    cl = make_clusters(truth, a.seed, (100, 300) if a.small else (300, 2000),
                       0.02 if "mh" in opt else 0.05, 0.05 if "zp" in opt else 0.0, "bin" in opt,
                       max([int(o[1:]) - NTRAIN for o in opt if re.fullmatch(r"c\d+", o)], default=0))
    if "fix" in opt:
        for c in cl:
            c["psig"][2] = 0.001      # dex; effectively fixed
    nw = [int(o[1:]) for o in opt if re.fullmatch(r"n\d+", o)]
    if nw:
        for c in cl:
            c["w"] = min(1.0, nw[0] / len(c["x"]))
    kw = dict(binaries="bin" in opt)
    train, test = cl[:NTRAIN] + cl[NTRAIN + NTEST:], cl[NTRAIN:NTRAIN + NTEST]
    if "age" in opt:
        for c in train[:NANCHOR]:
            c["prior"][0], c["psig"][0] = c["age_meas"], 0.03
    if "spread" in opt:
        rank = np.argsort([c["true"][0] for c in train])
        for i in rank[np.linspace(0, len(train) - 1, NANCHOR).round().astype(int)]:
            train[i]["prior"][0], train[i]["psig"][0] = train[i]["age_meas"], 0.03
    fit = ks.JointFit(iso, train, a.prior_scale, amp_scale=5.0 if "amp" in opt else 1.0,
                      mean_sig=0.01 if "mean" in opt else 0.001 if "mz" in opt else 0.002 if "flat" in opt else None,
                      flat="flat" in opt, **kw)
    start = np.array([c["true"] for c in train]) if a.start_true else None
    phi, theta, info = fit.fit(start, free_theta=iso.ntheta > 0, verbose=a.verbose, tight_first=a.tight_first)
    # held-out clusters: the correction is fixed, only phi is fitted
    ft = ks.JointFit(iso, test, **kw)
    phit, _, infot = ft.fit(theta=theta, free_theta=False)
    # reference: the same held-out clusters fitted with the true model
    fr = ks.JointFit(truth, test, **kw)
    phir, _, infor = fr.fit(free_theta=False)
    err = np.sqrt(np.diag(info["cov"]))
    res = dict(case=a.case, seed=a.seed, prior_scale=a.prior_scale, theta=theta.tolist(),
               theta_err=err[len(train) * ks.NPHI:].tolist(), converged=[info["converged"], infot["converged"], infor["converged"]],
               phi_err=err[:len(train) * ks.NPHI].reshape(len(train), -1).tolist(),
               train=evaluate(iso, truth, train, phi, theta), test=evaluate(iso, truth, test, phit, theta),
               test_true=evaluate(truth, truth, test, phir, np.zeros(0)),
               dlnl_test=(infor["objective"] - infot["objective"]) / sum(len(c["x"]) for c in test),
               seconds=time.time() - t0,
               dlnl_raw=(ft.raw_lnl(phit, theta) - fr.raw_lnl(phir, np.zeros(0))) / sum(len(c["x"]) for c in test), objective=info["objective"], moved=info["moved"], theta_penalty=float(0.5 * theta @ fit.P @ theta))
    with open(fn + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(fn + ".tmp", fn)
    print("wrote", fn, f"{res['seconds']:.0f} s", "dlnL/star", round(res["dlnl_test"], 4), res["converged"])


if __name__ == "__main__":
    main()
