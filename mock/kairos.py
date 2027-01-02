"""Kairos: semi-empirical isochrones.  Corrected isochrone model, star likelihood and joint fit.

The model takes a base isochrone grid (popjax ``EEPGrid``) and adds a smooth
correction shared by all clusters.  Two versions are implemented:

``"A"``
    Magnitude offsets in every band as a function of evolutionary phase.
``"B"``
    Shifts in log Teff and log L as a function of phase, converted to
    magnitudes with a bolometric-correction (BC) table, plus a small color
    term per band.
``"none"``
    The base isochrones unchanged.

All clusters are fitted together: the correction coefficients ``theta`` are
shared, and each cluster has its own ``phi`` = (log age, distance modulus,
[M/H], A_V, logit of the member fraction, logit of the binary fraction).
The binary fraction is used only if binaries are switched on.  The fit is a penalized maximum
likelihood, solved by a damped Newton method whose curvature matrix is the
outer product of the per-star scores.

Units: ages in yr (log10), masses in Msun, magnitudes in mag.
"""

import copy

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import erf, logsumexp

jax.config.update("jax_enable_x64", True)

# popjax EEP layout up to the RGB tip: MS 0-199, SGB 200-279, RGB 280-480
E_TO, E_RGB, E_TIP = 200, 280, 480
# Parameters per cluster: log age, distance modulus, [M/H], A_V, logit member fraction, logit binary fraction, and the
# change of the mass-function slope from Kroupa (positive: fewer low-mass stars), and the slope of the mass-ratio
# distribution of binaries (0: flat; positive: more equal-mass pairs)
NPHI = 8
# Unresolved binaries with a flat mass-ratio distribution: mass ratios of the
# model curves and the width of the interval each one stands for.  Ratios below
# 0.45 shift a star by less than 0.03 mag and are counted as single.
QBIN = np.array([0.55, 0.70, 0.81, 0.90, 0.97])
WBIN = np.array([0.18, 0.13, 0.10, 0.08, 0.06])
# Further ratios for the option ``low_q``, so that fainter companions are not counted as single stars
QLOW, WLOW = np.array([0.25, 0.39]), np.array([0.14, 0.14])
TAUBIN = 0.05                                  # gray scatter (mag) that fills the gaps between the curves
LOGM_RANGE = (np.log10(0.35), np.log10(2.5))   # range of the lower-MS spline (log10 Msun)
NF, NG = 7, 9                                  # spline sizes: lower MS, turnoff to RGB tip
# Coefficients per curve: constant and [M/H] slope everywhere, plus linear and
# quadratic dependence on turnoff mass from the turnoff on (see form_test.py)
NCURVE = 2 * (NF + NG) + 2 * NG
MODEL_FLOOR = 0.02                             # model error (mag) left after the correction, from form_test.py


def bspline(x, lo, hi, n):
    """Uniform cubic B-spline basis, constant beyond the ends of the range.

    Parameters
    ----------
    x : jax.Array, shape (K,)
        Coordinate.
    lo, hi : float
        Range covered by the splines; ``x`` is clipped to it.
    n : int
        Number of basis functions (at least 4).

    Returns
    -------
    jax.Array, shape (K, n)
        Basis values; each row sums to 1.
    """
    h = (hi - lo) / (n - 3)
    u = (jnp.clip(x, lo, hi) - lo) / h
    t = jnp.abs(u[:, None] - (jnp.arange(n) - 1.0))
    return jnp.where(t < 1, (4 - 6 * t**2 + 3 * t**3) / 6, jnp.where(t < 2, (2 - t) ** 3 / 6, 0.0))


def phase_basis(logm):
    """Basis of the shared correction along one isochrone.

    The lower main sequence is described by initial mass, and the turnoff to
    the RGB tip by evolutionary phase.  The two are blended between 0.75 and
    0.95 of the turnoff mass.  Phase runs from -1 (0.7 of the turnoff mass)
    through 0 (end of the MS) and 1 (base of the RGB) to 2 (RGB tip).

    Parameters
    ----------
    logm : jax.Array, shape (481,)
        log10 initial mass (Msun) of each EEP.

    Returns
    -------
    jax.Array, shape (481, NF + NG)
        Basis values; each row sums to 1.
    """
    e = jnp.arange(E_TIP + 1)
    ratio = 10 ** (logm - logm[E_TO])
    p_ms = jnp.clip((ratio - 1) / 0.3, -1.0, 0.0)
    p_ev = jnp.where(e < E_RGB, (e - E_TO) / (E_RGB - E_TO), 1 + (e - E_RGB) / (E_TIP - E_RGB))
    p = jnp.where(e < E_TO, p_ms, p_ev)
    s = jnp.clip((ratio - 0.75) / 0.2, 0.0, 1.0)
    s = jnp.where(e < E_TO, s * s * (3 - 2 * s), 1.0)[:, None]
    return jnp.concatenate([(1 - s) * bspline(logm, *LOGM_RANGE, NF), s * bspline(p, -1.0, 2.0, NG)], 1)


class Isochrones:
    """Base isochrones plus an optional shared correction.

    Parameters
    ----------
    grid : popjax.EEPGrid
        Base grid with at least 481 EEPs.
    bct : popjax.bc.BCTable
        BC table in the same bands as the data.
    version : {"none", "A", "B"}
        Correction type.
    native_mags : bool
        If True use the magnitudes stored in the grid; if False compute them
        from the BC table.
    min_logage : float
        Youngest log10 age (yr) kept from the grid.
    color_bands : sequence of int, optional
        Bands over which the band terms of version B average to zero.  Default all.  Give only the
        fitted bands if some are left out.

    Notes
    -----
    The band terms of version B can change colors but not the mean magnitude, so that a shift
    common to all bands has to be a shift in L.

    In version B the BC table supplies only the *change* in magnitude caused
    by the shift in Teff and L.  The base magnitudes keep their own color
    tables.
    """

    def __init__(self, grid, bct, version="none", native_mags=True, min_logage=7.95, color_bands=None):
        self.version, self.native = version, native_mags
        self.q = {k: i for i, k in enumerate(grid.quantities)}
        # Double precision, RGB tip and below, and only the ages used here.
        self.bct = type(bct)(bct.logteff, bct.logg, bct.feh, bct.av, bct.bc, bct.bands, dtype=jnp.float64)
        ok = np.array(grid.logage) >= min_logage
        self.grid = type(grid)(np.array(grid.logage)[ok], grid.mh, np.array(grid.values)[ok][:, :, :E_TIP + 1],
                               grid.quantities, None if grid.mags is None else np.array(grid.mags)[ok][:, :, :E_TIP + 1],
                               grid.magnames, dtype=jnp.float64)
        self.nband = len(bct.bands)
        self.color_bands = np.arange(self.nband) if color_bands is None else np.array(color_bands)
        # Extinction coefficients A_band/A_V, taken at a solar-type star
        self.rext = np.array(-(self.bct(3.76, 4.4, 0.0, 1.0) - self.bct(3.76, 4.4, 0.0, 0.0)))
        self.ntheta = {"none": 0, "A": NCURVE * self.nband, "B": 2 * NCURVE + 6 * self.nband}[version]

    def base(self, logage, mh):
        """Base isochrone at one age and metallicity.

        Parameters
        ----------
        logage, mh : float
            log10 age (yr) and [M/H] (dex).

        Returns
        -------
        v : dict of str -> jax.Array, shape (481,)
            Grid quantities (logTe, logL, logg, logMini, logdMini, ...).
        mags : jax.Array, shape (481, nband)
            Absolute magnitudes.
        """
        a = self.grid(logage, mh)
        v = {k: a[:, i] for k, i in self.q.items()}
        if self.native:
            return v, self.grid.interp_mags(logage, mh)
        return v, self.bct.mags(v["logTe"], v["logL"], v["logg"], mh + v.get("dFeH", 0.0))

    def __call__(self, logage, mh, theta):
        """Corrected isochrone.

        Parameters
        ----------
        logage, mh : float
            log10 age (yr) and [M/H] (dex).
        theta : jax.Array, shape (ntheta,)
            Shared correction coefficients.

        Returns
        -------
        mags : jax.Array, shape (481, nband)
            Corrected absolute magnitudes.
        logw : jax.Array, shape (481,)
            log of the relative number of stars at each EEP (Kroupa IMF).
        """
        v, m = self.base(logage, mh)
        mini = 10 ** v["logMini"]
        # Kroupa: slope 1.3 below 0.5 Msun, 2.3 above (continuous at the break)
        lnimf = jnp.where(mini < 0.5, -1.3 * jnp.log(mini / 0.5), -2.3 * jnp.log(mini / 0.5))
        logw = lnimf + v["logdMini"] * jnp.log(10.0)
        if self.version == "none":
            return m, logw
        b = phase_basis(v["logMini"])
        x = (v["logMini"][E_TO] - 0.2) / 0.3                  # scaled log turnoff mass
        b = jnp.concatenate([b, b * mh / 0.5, b[:, NF:] * x, b[:, NF:] * x**2], 1)
        curve = lambda c: b @ c
        if self.version == "A":
            return m + jax.vmap(curve, 0, 1)(theta.reshape(self.nband, NCURVE)), logw
        dte, dl = curve(theta[:NCURVE]), curve(theta[NCURVE:2 * NCURVE])
        z = mh + v.get("dFeH", 0.0)
        shift = (self.bct.mags(v["logTe"] + dte, v["logL"] + dl, v["logg"] + 4 * dte - dl, z)
                 - self.bct.mags(v["logTe"], v["logL"], v["logg"], z))
        # Color term: quadratic in log Teff, separately for dwarfs and giants.  Its mean over the bands is
        # removed; the prior then holds the unused mean of the coefficients at zero
        x = (v["logTe"] - 3.72) / 0.1
        g = jax.nn.sigmoid((3.6 - v["logg"]) / 0.15)
        poly = jnp.stack([jnp.ones_like(x), x, x**2], 1)
        f = jnp.concatenate([poly * (1 - g)[:, None], poly * g[:, None]], 1)
        color = theta[2 * NCURVE:].reshape(6, self.nband)
        color = color - color[:, self.color_bands].mean(1, keepdims=True)
        return m + shift + f @ color, logw

    def prior(self, scale=1.0, amp_scale=1.0):
        """Quadratic penalty on ``theta``: amplitude plus smoothness.

        Parameters
        ----------
        scale : float, optional
            Multiplies all prior widths; larger means more freedom.
        amp_scale : float, optional
            Multiplies only the widths of the penalty on the size of the
            curves.  A large value leaves constant offsets and slopes almost
            free and keeps only the smoothness penalty.

        Returns
        -------
        jax.Array, shape (ntheta, ntheta)
            Matrix ``P``; the penalty is ``0.5 * theta @ P @ theta``.
        """
        if self.version == "none":
            return jnp.zeros((0, 0))

        def block(n, amp, smooth):
            """Penalty of one spline with n coefficients."""
            d = np.diff(np.eye(n), 2, axis=0) / smooth
            return np.eye(n) / (amp * amp_scale) ** 2 + d.T @ d

        # widths: (amplitude, second difference) in mag, or dex for Teff and L
        curves = [(0.20, 0.06)] * self.nband if self.version == "A" else [(0.02, 0.006), (0.05, 0.015)]
        out = np.zeros((self.ntheta, self.ntheta))
        i = 0
        for amp, smooth in curves:
            for n in (NF, NG, NF, NG, NG, NG):     # constant, [M/H], turnoff mass, its square
                out[i:i + n, i:i + n] = block(n, amp, smooth)
                i += n
        out[range(i, self.ntheta), range(i, self.ntheta)] = 1 / 0.03**2
        return jnp.asarray(out / scale**2)


def add_binaries(mags, logm, logw, fbin, gamma=0.0, qs=(QBIN, WBIN)):
    """Isochrone curves for single stars and for binaries of several mass ratios.

    Parameters
    ----------
    mags : jax.Array, shape (K, nband)
        Magnitudes of single stars.
    logm : jax.Array, shape (K,)
        log10 initial mass (Msun); increasing.
    logw : jax.Array, shape (K,)
        log relative star numbers.
    fbin : float
        Fraction of systems that are binaries of any mass ratio (for a flat distribution).
    gamma : float
        Slope of the mass-ratio distribution, q**gamma.  It moves binaries between the curves and keeps their total.
    qs : tuple of ndarray
        Mass ratios of the curves and the interval each one stands for.

    Returns
    -------
    mags : jax.Array, shape (1 + len(QBIN), K, nband)
        Curves; the first is for single stars.
    logw : jax.Array, shape (1 + len(QBIN), K)
        log relative numbers.
    """
    def curve(q):
        """Combined light of a primary and a companion of q times its mass."""
        m2 = jax.vmap(lambda y: jnp.interp(logm + jnp.log10(q), logm, y), 1, 1)(mags)
        return -2.5 / np.log(10) * jnp.logaddexp(-0.4 * np.log(10) * mags, -0.4 * np.log(10) * m2)

    q, wq = (jnp.asarray(a) for a in qs)
    m = jnp.concatenate([mags[None], jax.vmap(curve)(q)])
    t = wq * (q / 0.8) ** gamma
    w = jnp.concatenate([jnp.array([1.0 - wq.sum() * fbin]), fbin * wq.sum() * t / t.sum()])
    return m, logw + jnp.log(w)[:, None]


def segment_lnp(a, logw, lndet):
    """log probability density of one star for each isochrone segment.

    Parameters
    ----------
    a : jax.Array, shape (K, nband)
        Model minus observed magnitudes in units of the errors (whitened).
    logw : jax.Array, shape (K - 1,)
        log probability of each segment.
    lndet : float
        log of the error volume (half the log determinant of the covariance).

    Returns
    -------
    jax.Array, shape (K - 1,)
        log densities.
    """
    d = a[1:] - a[:-1]
    ell = jnp.sqrt(jnp.sum(d * d, 1) + 1e-12)
    t0 = jnp.sum(a[:-1] * d, 1) / ell
    perp2 = jnp.maximum(jnp.sum(a[:-1] ** 2, 1) - t0**2, 0.0)
    along = 0.5 * (erf((t0 + ell) / np.sqrt(2)) - erf(t0 / np.sqrt(2)))
    return (logw - 0.5 * perp2 + jnp.log(along + 1e-300) - jnp.log(ell)
            - 0.5 * (a.shape[1] - 1) * np.log(2 * np.pi) - lndet)


def star_lnlike(x, sig, mags, logw, lnfc, lnfb, lnbkg, tau=0.0):
    """Log likelihood of one star, integrating exactly along the isochrone.

    Between neighboring EEPs the model is a straight segment in magnitude
    space with uniform star density, so the integral over a Gaussian error
    distribution is analytic and no dense resampling is needed.

    Parameters
    ----------
    x, sig : jax.Array, shape (nband,)
        Observed magnitudes and 1-sigma errors.
    mags : jax.Array, shape (C, K, nband) or (K, nband)
        Apparent model magnitudes: single stars, then binary curves.
    logw : jax.Array, shape (C, K - 1) or (K - 1,)
        log probability of each segment (normalized to sum to 1).
    lnfc, lnfb : float
        log member fraction and log field fraction.
    lnbkg : float
        log density of field stars (mag^-nband).
    tau : float, optional
        Scatter (mag) common to all bands, from the star's uncertain distance
        within its cluster.

    Returns
    -------
    float
        log likelihood density.
    """
    if mags.ndim == 2:
        mags, logw = mags[None], logw[None]
    c = jnp.linalg.cholesky(jnp.diag(sig**2) + tau**2)
    ln = segment_lnp((mags[0] - x) @ jnp.linalg.inv(c).T, logw[0], jnp.sum(jnp.log(jnp.diag(c))))
    if len(mags) > 1:
        # Binary curves: errors plus a gray scatter shared by all bands
        c = jnp.linalg.cholesky(jnp.diag(sig**2) + TAUBIN**2 + tau**2)
        a = (mags[1:] - x) @ jnp.linalg.inv(c).T
        lb = jax.vmap(segment_lnp, (0, 0, None))(a, logw[1:], jnp.sum(jnp.log(jnp.diag(c))))
        ln = jnp.concatenate([ln, lb.ravel()])
    return jnp.logaddexp(lnfc + logsumexp(ln), lnfb + lnbkg)


def segment_logw(mags, logw, maglim):
    """Segment log probabilities, including the faint limit in the 3rd band.

    Parameters
    ----------
    mags : jax.Array, shape (C, K, nband)
        Apparent model magnitudes.
    logw : jax.Array, shape (C, K)
        log relative star numbers per EEP.
    maglim : float
        Faint limit (mag) in band index 2.

    Returns
    -------
    jax.Array, shape (C, K - 1)
        log probabilities, normalized over all curves.
    """
    lw = jnp.logaddexp(logw[:, :-1], logw[:, 1:])
    mid = 0.5 * (mags[:, :-1, 2] + mags[:, 1:, 2])
    lw = lw + jax.scipy.stats.norm.logcdf((maglim - mid) / 0.03)
    return lw - logsumexp(lw)


class JointFit:
    """Penalized maximum-likelihood fit of many clusters with one correction.

    Parameters
    ----------
    iso : Isochrones
        Model.
    clusters : list of dict
        Each has ``x`` and ``sig`` (nstar, nband), ``maglim``, ``lnbkg``,
        ``prior`` (NPHI,) and ``psig`` (NPHI,): prior centers and widths of
        phi.  Optional ``w``: weight of the cluster's log likelihood, and
        ``tau`` (nstar,): distance scatter (mag).  ``lnbkg`` may be per star.
    prior_scale : float, optional
        Passed to :meth:`Isochrones.prior`.
    amp_scale : float, optional
        Passed to :meth:`Isochrones.prior`.
    mean_sig : float, optional
        Width (dex) of a penalty on the mean offset of [M/H] from the measured
        values.  It stops all clusters from drifting together, which each
        cluster's own prior resists only weakly.
    flat : bool, optional
        Also penalize a linear trend of the [M/H] offsets with the measured
        [M/H], with the same width (dex per rms spread of [M/H]).
    binaries : bool, optional
        Include unresolved binaries in the model.
    mf_sig : float, optional
        Prior width of each cluster's mass-function slope about the Kroupa slope.  The default holds it fixed.  Clusters
        lose low-mass stars, and with a fixed slope the correction bends the mass scale to fit the star counts.
    q_sig : float, optional
        Prior width of each cluster's slope of the mass-ratio distribution.  The default holds it flat.  The place of
        the binaries in the color-magnitude diagram depends on the mass-luminosity relation, so a wrong fixed
        distribution bends the mass scale.
    low_q : bool, optional
        Also include companions of 0.18-0.46 times the primary's mass.
    extra : callable, optional
        Other data that depend on the correction alone.  Called with theta, it returns its penalty
        (negative log likelihood), gradient and second derivatives.
    """

    def __init__(self, iso, clusters, prior_scale=1.0, amp_scale=1.0, mean_sig=None, flat=False, binaries=False, extra=None, mf_sig=1e-3, q_sig=1e-3, low_q=False):
        self.extra = extra
        self.qs = (np.append(QLOW, QBIN), np.append(WLOW, WBIN)) if low_q else (QBIN, WBIN)
        # Clusters are prepared with six parameters; the two slopes are added here
        clusters = [dict(c, prior=np.append(c["prior"][:6], [0.0, 0.0]), psig=np.append(c["psig"][:6], [mf_sig, q_sig])) for c in clusters]
        self.iso, self.cl, self.mean_sig, self.binaries = iso, clusters, mean_sig, binaries
        self.flat = flat
        self.nmax = max(len(c["x"]) for c in clusters)
        self.P = np.array(iso.prior(prior_scale, amp_scale))
        self._eval = jax.jit(self._scores)
        self._eval_phi = jax.jit(lambda phi, theta, *d: self._scores(phi, *d, theta=theta))
        self._ln = jax.jit(self._lnl)

    def _z(self, par, maglim):
        """Apparent magnitudes and segment weights for par = (phi, theta)."""
        m, lw = self.iso(par[0], par[2], par[NPHI:])
        logm = self.iso.grid(par[0], par[2])[:, self.iso.q["logMini"]]
        lw = lw + par[6] * np.log(10.0) * logm               # slope of the mass function; normalized in segment_logw
        if self.binaries:
            m, lw = add_binaries(m, logm, lw, jax.nn.sigmoid(par[5]), par[7], self.qs)
        else:
            m, lw = m[None], lw[None]
        m = m + par[1] + par[3] * jnp.asarray(self.iso.rext)
        return m, segment_logw(m, lw, maglim)

    def _stars(self, z, lf, x, sig, lnbkg, tau):
        """Per-star log likelihoods; lf is the logit of the member fraction."""
        return jax.vmap(lambda a, b, c, t: star_lnlike(a, b, z[0], z[1], jax.nn.log_sigmoid(lf), jax.nn.log_sigmoid(-lf),
                                                       c, t))(x, sig, lnbkg, tau)

    def _lnl(self, par, x, sig, mask, maglim, lnbkg, tau):
        """Total log likelihood of one cluster."""
        return jnp.sum(mask * self._stars(self._z(par, maglim), par[4], x, sig, lnbkg, tau))

    def _scores(self, par, x, sig, mask, maglim, lnbkg, tau, theta=None):
        """Log likelihood, gradient and two curvature matrices of one cluster.

        Returns the log likelihood, its gradient, the outer product of the
        per-star scores (``fish``), and the Gauss-Newton curvature of the
        distances perpendicular to the isochrone (``geom``).  ``fish``
        estimates the information near the solution but is far too small when
        the errors are inflated for annealing; ``geom`` is right there, so
        the solver steps with their sum.  If ``theta`` is given, ``par`` is
        phi alone and theta is held fixed, which is much faster.
        """
        full = (lambda p: self._z(p, maglim)) if theta is None else (
            lambda p: self._z(jnp.concatenate([p, theta]), maglim))
        z = full(par)
        jz = jax.jacfwd(full)(par)

        def one(a, b, c, t):
            """Value and gradient for one star with respect to (z, lf)."""
            f = lambda zz, lf: star_lnlike(a, b, zz[0], zz[1], jax.nn.log_sigmoid(lf), jax.nn.log_sigmoid(-lf), c, t)
            return jax.value_and_grad(f, (0, 1))(z, par[4])

        v, ((gm, gw), gf) = jax.vmap(one)(x, sig, lnbkg, tau)
        n = x.shape[0]
        npar, nb = len(par), x.shape[1]
        s = gm.reshape(n, -1) @ jz[0].reshape(-1, npar) + gw.reshape(n, -1) @ jz[1].reshape(-1, npar)
        s = s.at[:, 4].add(gf)
        # Perpendicular curvature.  gw[i, k] is the probability that star i
        # belongs to segment k.  Work in magnitudes scaled by the mean error
        # of the stars on each segment, so that a single direction u applies.
        jm = 0.5 * (jz[0][:, 1:] + jz[0][:, :-1]).reshape(-1, nb, npar)   # segment midpoints
        r = gw * mask[:, None, None]
        tau2 = TAUBIN**2 * (jnp.arange(gw.shape[1]) > 0)[:, None, None]
        iv = jnp.einsum("nck,cnb->ckb", r, 1 / (sig**2 + tau2)).reshape(-1, nb)
        d = (z[0][:, 1:] - z[0][:, :-1]).reshape(-1, nb)
        dn = jnp.sum(iv * d * d, 1) + 1e-12
        proj = jnp.einsum("kb,kb,kbp->kp", iv, d, jm)
        geom = jnp.einsum("kbp,kb,kbq->pq", jm, iv, jm) - (proj / dn[:, None]).T @ proj
        return jnp.sum(mask * v), mask @ s, (s * mask[:, None]).T @ s, geom

    def _data(self, c, floor):
        """Padded arrays for one cluster, with ``floor`` (mag) added to the errors."""
        n, nb = c["x"].shape
        x, s, k = np.full((self.nmax, nb), 15.0), np.full((self.nmax, nb), 0.1), np.zeros(self.nmax)
        x[:n], s[:n], k[:n] = c["x"], np.sqrt(c["sig"] ** 2 + floor**2), c.get("w", 1.0)
        b, t = np.zeros(self.nmax), np.zeros(self.nmax)
        b[:n], t[:n] = c["lnbkg"], c.get("tau", 0.0)
        return x, s, k, c["maglim"], b, t

    def clip(self, phi):
        """Keep phi inside the grid (log age and [M/H]) and the logit finite."""
        g = self.iso.grid
        phi = np.asarray(phi, float)
        if phi.shape[-1] < NPHI:                              # from a fit without the two slopes
            phi = np.concatenate([phi, np.zeros(phi.shape[:-1] + (NPHI - phi.shape[-1],))], -1)
        lo = [float(g.logage[0]) + 0.01, -5, float(max(g.mh[0], -1.5)), -0.5, -3, -4, -4, -6]
        hi = [float(g.logage[-1]) - 0.005, 25, float(g.mh[-1]) - 0.005, 3, 7, 3, 4, 10]
        return np.clip(phi, lo, hi)

    def objective(self, phi, theta, floor):
        """Penalized negative log likelihood of all clusters."""
        phi = np.array([self.clip(p) for p in phi])
        f = 0.5 * theta @ self.P @ theta
        if self.mean_sig:
            f += self.mh_penalty(phi)[0]
        if self.extra:
            f += self.extra(theta)[0]
        for c, p in zip(self.cl, phi):
            f -= float(self._ln(np.concatenate([p, theta]), *self._data(c, floor)))
            f += 0.5 * np.sum(((p - c["prior"]) / c["psig"]) ** 2)
        return f

    def mh_penalty(self, phi):
        """Penalty on the common offset (and trend) of [M/H] from the measured values.

        Parameters
        ----------
        phi : ndarray, shape (ncl, NPHI)
            Cluster parameters.

        Returns
        -------
        f : float
            Penalty.
        g : ndarray, shape (ncl,)
            Gradient with respect to the [M/H] of each cluster.
        h : ndarray, shape (ncl, ncl)
            Second derivatives.
        """
        m = np.array([c["prior"][2] for c in self.cl])
        d = phi[:, 2] - m
        q = [np.ones(len(m))]
        if self.flat:
            q.append((m - m.mean()) / m.std())
        q = np.array(q) / (len(m) * self.mean_sig)
        r = q @ d
        return 0.5 * r @ r, q.T @ r, q.T @ q

    def raw_lnl(self, phi, theta):
        """Log likelihood of all stars at full weight, without any penalty."""
        return sum(float(self._ln(np.concatenate([p, theta]), *self._data(dict(c, w=1.0), MODEL_FLOOR)))
                   for c, p in zip(self.cl, phi))

    def start(self, theta, floor=0.1):
        """Starting phi: scan log age with the other parameters at their priors."""
        g = self.iso.grid
        out = []
        for c in self.cl:
            d = self._data(c, floor)
            ages = np.arange(float(g.logage[0]) + 0.05, float(g.logage[-1]) - 0.01, 0.05)
            f = []
            for a in ages:
                p = c["prior"].copy()
                p[0] = a
                f.append(-float(self._ln(np.concatenate([self.clip(p), theta]), *d))
                         + 0.5 * ((a - c["prior"][0]) / c["psig"][0]) ** 2)
            p = c["prior"].copy()
            p[0] = ages[int(np.argmin(f))]
            out.append(self.clip(p))
        return np.array(out)

    def solve(self, phi, theta, floors=(0.1, 0.05, MODEL_FLOOR), maxiter=40, free_theta=True, tol=0.05, verbose=False):
        """Damped Newton iterations, annealing from inflated to final errors.

        Parameters
        ----------
        phi : ndarray, shape (ncl, NPHI)
            Starting cluster parameters.
        theta : ndarray, shape (ntheta,)
            Starting correction.
        floors : sequence of float
            Extra error (mag) at each annealing stage.  The last value is the
            model error kept in the final fit.
        maxiter : int
            Maximum iterations per stage.
        free_theta : bool
            If False only phi is fitted (used for held-out clusters).
        tol : float
            Stop a stage when the objective improves by less than this.
        verbose : bool
            Print progress.

        Returns
        -------
        phi, theta : ndarray
            Solution.
        info : dict
            ``objective``, ``cov`` (inverse of the score-based curvature of all
            parameters, phi first) and ``converged``.
        """
        phi = np.array([self.clip(p) for p in phi])
        nc, nt = len(self.cl), len(theta)
        ntot = nc * NPHI + (nt if free_theta else 0)
        for floor in floors:
            f, lam, conv = self.objective(phi, theta, floor), 1e-2, False
            for it in range(maxiter):
                H, F, g = np.zeros((ntot, ntot)), np.zeros((ntot, ntot)), np.zeros(ntot)
                it_ = slice(nc * NPHI, ntot)
                for i, c in enumerate(self.cl):
                    _, gi, fi, qi = (np.array(a) for a in (
                        self._eval(np.concatenate([phi[i], theta]), *self._data(c, floor)) if free_theta
                        else self._eval_phi(phi[i], theta, *self._data(c, floor))))
                    s = slice(i * NPHI, (i + 1) * NPHI)
                    for M, hi in ((H, fi + qi), (F, fi)):
                        M[s, s] += hi[:NPHI, :NPHI] + np.diag(1 / c["psig"] ** 2)
                        if free_theta:
                            M[s, it_] = hi[:NPHI, NPHI:]
                            M[it_, s] = hi[NPHI:, :NPHI]
                            M[it_, it_] += hi[NPHI:, NPHI:]
                    g[s] += -gi[:NPHI] + (phi[i] - c["prior"]) / c["psig"] ** 2
                    if free_theta:
                        g[it_] -= gi[NPHI:]
                if free_theta:
                    H[it_, it_] += self.P
                    F[it_, it_] += self.P
                    g[it_] += self.P @ theta
                    if self.extra:
                        _, ge, he = self.extra(theta)
                        g[it_] += ge
                        for M in (H, F):
                            M[it_, it_] += he
                if self.mean_sig:
                    k = np.arange(nc) * NPHI + 2
                    _, gm, hm = self.mh_penalty(phi)
                    g[k] += gm
                    for M in (H, F):
                        M[np.ix_(k, k)] += hm
                better = False
                for _ in range(10):
                    dx = -np.linalg.solve(H + lam * np.diag(np.diag(H)), g)
                    pn = np.array([self.clip(p) for p in phi + dx[:nc * NPHI].reshape(nc, NPHI)])
                    tn = theta + dx[it_] if free_theta else theta
                    fn = self.objective(pn, tn, floor)
                    if np.isfinite(fn) and fn < f:
                        better = True
                        break
                    lam *= 4
                if not better:
                    conv = True
                    break
                df, phi, theta, f = f - fn, pn, tn, fn
                lam = max(lam / 5, 1e-6)
                if verbose:
                    print(f"floor {floor:.2f} it {it:2d} f {f:12.2f} df {df:9.3f} lam {lam:.1e}", flush=True)
                if df < tol:
                    conv = True
                    break
        return phi, theta, dict(objective=f, cov=np.linalg.inv(F), converged=conv)

    def single(self, i):
        """A one-cluster view of this fit that shares the compiled functions."""
        f = copy.copy(self)
        f.cl, f.mean_sig, f.extra = [self.cl[i]], None, None
        return f

    def rescan(self, phi, theta, ntry=3, gain=1.0):
        """Try other ages for each cluster with the correction held fixed.

        A joint fit can leave a cluster at a wrong age.  Here every cluster is
        scanned in log age, refitted from the best ``ntry`` separate minima of
        the scan, and moved if the objective improves by more than ``gain``.

        Parameters
        ----------
        phi : ndarray, shape (ncl, NPHI)
            Current cluster parameters.
        theta : ndarray, shape (ntheta,)
            Correction (not changed).
        ntry : int
            Number of alternative starting ages per cluster.
        gain : float
            Required improvement in the penalized negative log likelihood.

        Returns
        -------
        phi : ndarray, shape (ncl, NPHI)
            Updated parameters.
        nmoved : int
            Number of clusters that moved.
        """
        g = self.iso.grid
        ages = np.arange(float(g.logage[0]) + 0.05, float(g.logage[-1]) - 0.01, 0.04)
        phi, nmoved = np.array([self.clip(p) for p in phi]), 0
        for i in range(len(self.cl)):
            f1 = self.single(i)
            if self.mean_sig:
                # The penalty on the common [M/H] offset links the clusters.  Hold [M/H] here, so that a
                # move that helps this cluster cannot make the joint fit worse; the refit frees it again.
                c = f1.cl[0]
                pr, ps = c["prior"].copy(), c["psig"].copy()
                pr[2], ps[2] = phi[i, 2], 1e-4
                f1.cl = [dict(c, prior=pr, psig=ps)]
            best, fbest = phi[i], f1.objective(phi[i:i + 1], theta, MODEL_FLOOR)
            prof = np.zeros(len(ages))
            for j, a in enumerate(ages):
                p = phi[i].copy()
                p[0] = a
                prof[j] = f1.objective(p[None], theta, 0.05)
            pad = np.concatenate([[np.inf], prof, [np.inf]])
            minima = np.where((prof <= pad[:-2]) & (prof <= pad[2:]))[0]
            for j in minima[np.argsort(prof[minima])][:ntry]:
                p = phi[i].copy()
                p[0] = ages[j]
                q, _, info = f1.solve(p[None], theta, floors=(0.05, MODEL_FLOOR), free_theta=False)
                if info["objective"] < fbest - gain:
                    best, fbest = q[0], info["objective"]
            if best is not phi[i] and np.any(best != phi[i]):
                phi[i], nmoved = best, nmoved + 1
        return phi, nmoved

    def deep_rescan(self, phi, theta, which=None, step=0.1, ntry=4, gain=1.0, verbose=False):
        """Search each cluster's age again from its measured values, with the correction fixed.

        :meth:`rescan` starts from the current distance, [M/H] and extinction.  If those have
        drifted together with a wrong age, it cannot find the way back.  Here every trial age
        starts from the prior centers instead, all parameters are refitted at once, and the
        best few are refined.

        Parameters
        ----------
        phi : ndarray, shape (ncl, NPHI)
            Current cluster parameters.
        theta : ndarray, shape (ntheta,)
            Correction (not changed).
        which : list of int, optional
            Clusters to search.  Default all.
        step : float
            Spacing of the trial ages (dex).
        ntry : int
            Number of solutions to refine per cluster.
        gain : float
            Required improvement in the cluster's penalized negative log likelihood.
        verbose : bool
            Print the clusters that move.

        Returns
        -------
        phi : ndarray, shape (ncl, NPHI)
            Updated parameters.
        moved : list of int
            Clusters with a better solution.  The penalty on the common [M/H] offset is left out
            here, so a joint refit has to confirm them.
        """
        g = self.iso.grid
        ages = np.arange(float(g.logage[0]) + 0.02, float(g.logage[-1]) - 0.01, step)
        phi, moved = np.array([self.clip(p) for p in phi]), []
        for i in range(len(self.cl)) if which is None else which:
            f1 = self.single(i)
            old = f1.objective(phi[i:i + 1], theta, MODEL_FLOOR)
            trial = []
            for a in ages:
                p = np.array(f1.cl[0]["prior"], float)
                p[0] = a
                q, _, info = f1.solve(p[None], theta, floors=(0.05, MODEL_FLOOR), free_theta=False, maxiter=12)
                trial.append((info["objective"], q[0]))
            trial.sort(key=lambda t: t[0])
            keep = []
            for f, q in trial:                                    # the best separate solutions
                if len(keep) < ntry and all(abs(q[0] - k[0]) > 0.02 for k in keep):
                    keep.append(q)
            best = min(((lambda r: (r[2]["objective"], r[0][0]))(f1.solve(q[None], theta, floors=(MODEL_FLOOR,), free_theta=False,
                                                                          maxiter=60, tol=0.01)) for q in keep), key=lambda t: t[0])
            if best[0] < old - gain:
                if verbose:
                    print("deep search: cluster", i, "log age %.3f -> %.3f, gain %.1f" % (phi[i, 0], best[1][0], old - best[0]), flush=True)
                phi[i] = best[1]
                moved.append(i)
        return phi, moved

    def fit(self, phi=None, free_theta=True, theta=None, rounds=4, verbose=False, tight_first=False):
        """Full fit: annealed joint solution, then rescan and refit until stable.

        Parameters
        ----------
        phi : ndarray, optional
            Starting cluster parameters.  Default: :meth:`start`.
        free_theta : bool
            Fit the shared correction too.
        theta : ndarray, optional
            Starting (or fixed) correction.  Default zero.
        rounds : int
            Maximum number of rescans.
        verbose : bool
            Print progress.
        tight_first : bool
            Hold distance, [M/H] and A_V close to their measured values (prior
            widths divided by 10) during annealing and the first rescan, then
            release them.  This keeps the blurred early stages from drifting
            along the direction in which a common [M/H] shift mimics a change
            of the correction.

        Returns
        -------
        phi, theta, info
            As :meth:`solve`; ``info`` also has ``moved``, the number of
            clusters moved in each round.
        """
        theta = np.zeros(self.iso.ntheta) if theta is None else theta
        phi = self.start(theta) if phi is None else phi
        if tight_first:
            tight = copy.copy(self)
            tight.cl = [dict(c, psig=c["psig"] * np.array([1, 0.1, 0.1, 0.1, 1, 1, 1, 1])) for c in self.cl]
            phi, theta, _ = tight.solve(phi, theta, free_theta=free_theta, verbose=verbose)
            phi, _ = tight.rescan(phi, theta)
            phi, theta, _ = tight.solve(phi, theta, floors=(MODEL_FLOOR,), free_theta=free_theta, verbose=verbose)
            if verbose:
                print("released: objective", round(self.objective(phi, theta, MODEL_FLOOR), 1), flush=True)
            phi, theta, info = self.solve(phi, theta, floors=(MODEL_FLOOR,), free_theta=free_theta, verbose=verbose)
        else:
            phi, theta, info = self.solve(phi, theta, free_theta=free_theta, verbose=verbose)
        moved = []
        for _ in range(rounds):
            phi0 = phi
            phi, n = self.rescan(phi, theta)
            moved.append(n)
            if verbose:
                print("rescan moved", n, "objective before", round(info["objective"], 1), flush=True)
            if n == 0:
                break
            old = phi0, theta, info
            phi, theta, info = self.solve(phi, theta, floors=(MODEL_FLOOR,), free_theta=free_theta, verbose=verbose)
            if info["objective"] > old[2]["objective"]:
                phi, theta, info = old
                break
        return phi, theta, dict(info, moved=moved)
