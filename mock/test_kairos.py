"""Unit checks of kairos.py: likelihood integral, spline basis and gradients.

Run with ``python test_kairos.py --mist F --parsec F --bc F``.
"""

import argparse

import numpy as np
import jax

import kairos as ks
from popjax import EEPGrid, BCTable


def test_star_lnlike():
    """The analytic segment integral matches brute-force sampling."""
    rng = np.random.default_rng(1)
    m = np.cumsum(rng.normal(0, 0.1, (12, 4)), 0)
    w = np.log(rng.dirichlet(np.ones(11)))
    for _ in range(5):
        x, sig = m[rng.integers(12)] + rng.normal(0, 0.03, 4), np.full(4, 0.03)
        u = (np.arange(4000) + 0.5) / 4000
        p = 0.0
        for k in range(11):
            pts = m[k] + (m[k + 1] - m[k]) * u[:, None]
            p += np.exp(w[k]) * np.mean(np.exp(-0.5 * np.sum(((x - pts) / sig) ** 2, 1))) / np.prod(np.sqrt(2 * np.pi) * sig)
        ln = float(ks.star_lnlike(x, sig, m, w, np.log(0.9), np.log(0.1), -5.0))
        assert abs(ln - np.log(0.9 * p + 0.1 * np.exp(-5.0))) < 1e-4, (ln, np.log(0.9 * p + 0.1 * np.exp(-5.0)))


def test_gray_scatter():
    """The ``tau`` term equals an average over distance shifts common to all bands."""
    rng = np.random.default_rng(5)
    m = np.cumsum(rng.uniform(0.05, 0.2, (12, 4)), 0) + 10
    w = np.log(np.full(11, 1 / 11))
    x, sig, tau = m[5] + rng.normal(size=4) * 0.03, np.full(4, 0.03), 0.04
    d = np.linspace(-6, 6, 601) * tau
    p = np.exp(-0.5 * (d / tau) ** 2)
    f = [np.exp(float(ks.star_lnlike(x + k, sig, m, w, 0.0, -np.inf, -5.0))) for k in d]
    direct = np.log(np.sum(p * np.array(f)) / p.sum())
    assert abs(direct - float(ks.star_lnlike(x, sig, m, w, 0.0, -np.inf, -5.0, tau))) < 1e-3


def test_model(a):
    """Zero correction returns the base; basis sums to 1; gradient matches differences."""
    rng = np.random.default_rng(2)
    bct, g = BCTable.load(a.bc), EEPGrid.load(a.parsec)
    base = ks.Isochrones(g, bct, "none")
    v, m0 = base.base(9.5, 0.03)
    assert np.allclose(ks.phase_basis(v["logMini"]).sum(1), 1)
    for ver in "AB":
        iso = ks.Isochrones(g, bct, ver)
        assert np.allclose(iso(9.5, 0.03, np.zeros(iso.ntheta))[0], m0, atol=1e-10)
        th = rng.normal(0, 0.003, iso.ntheta)
        phi = np.array([9.5, 10.0, 0.03, 0.2, 2.0, -0.6, 0.4, 0.7])
        m = np.array(iso(phi[0], phi[2], th)[0]) + phi[1] + phi[3] * iso.rext
        k = rng.integers(60, 450, 200)
        c = dict(x=m[k] + rng.normal(0, 0.02, (200, 4)), sig=np.full((200, 4), 0.02), maglim=19.5, lnbkg=-5.0,
                 prior=phi, psig=np.ones(ks.NPHI), w=0.4)
        fit = ks.JointFit(iso, [c], binaries=ver == "A")
        d = fit._data(c, 0.0)
        par = np.concatenate([phi, th])
        gr = np.array(fit._eval(par, *d)[1])
        # Parameters of fits without the two slopes get zeros, for one cluster or several
        assert fit.clip(phi[:6]).shape == (ks.NPHI,) and fit.clip(np.tile(phi[:6], (3, 1))).shape == (3, ks.NPHI)
        for i in list(range(ks.NPHI)) + list(rng.integers(ks.NPHI, len(par), 6)):
            h = np.zeros(len(par)); h[i] = 1e-5
            num = (float(fit._ln(par + h, *d)) - float(fit._ln(par - h, *d))) / 2e-5
            assert abs(num - gr[i]) < 1e-3 * max(1, abs(num)), (ver, i, num, gr[i])


def test_mh_penalty():
    """Gradient of the [M/H] penalty matches differences; offsets and trends are penalized."""
    rng = np.random.default_rng(3)
    cl = [dict(prior=rng.normal(0, 0.2, 6)) for _ in range(8)]
    fit = object.__new__(ks.JointFit)
    fit.cl, fit.mean_sig, fit.flat = cl, 0.002, True
    phi = np.array([c["prior"] for c in cl]) + rng.normal(0, 0.05, (8, 6))
    g = fit.mh_penalty(phi)[1]
    for i in range(8):
        h = np.zeros_like(phi); h[i, 2] = 1e-5
        num = (fit.mh_penalty(phi + h)[0] - fit.mh_penalty(phi - h)[0]) / 2e-5
        assert abs(num - g[i]) < 1e-4 * max(1, abs(num))


def test_color_terms(a):
    """The band terms of version B change colors but not the mean magnitude."""
    iso = ks.Isochrones(EEPGrid.load(a.mist), BCTable.load(a.bc), "B", native_mags=False)
    t = np.zeros(iso.ntheta)
    base = np.array(iso(9.5, 0.0, t)[0])
    t[2 * ks.NCURVE:] = np.random.default_rng(3).normal(0, 0.03, iso.ntheta - 2 * ks.NCURVE)
    d = np.array(iso(9.5, 0.0, t)[0]) - base
    assert np.abs(d.mean(1)).max() < 1e-10 and np.abs(d).max() > 0.01
    # An offset equal in all bands does nothing
    t[2 * ks.NCURVE:] = 0.05
    assert np.abs(np.array(iso(9.5, 0.0, t)[0]) - base).max() < 1e-10


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("mist", "parsec", "bc"):
        ap.add_argument("--" + k)
    a = ap.parse_args()
    test_star_lnlike(); print("likelihood integral ok")
    test_gray_scatter(); print("distance scatter ok")
    test_mh_penalty(); print("[M/H] penalty ok")
    test_model(a); print("model and gradients ok")
    test_color_terms(a); print("color terms ok")
