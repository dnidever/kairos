"""Measured total masses of nearby binaries as an extra term in the joint fit.

Cluster photometry alone hardly says whether a model star is too faint or has the wrong mass.  Binaries with a
measured total mass, and a Ks magnitude for each star, do.  They constrain the corrected model Ks magnitude at fixed mass.
"""

import jax
import jax.numpy as jnp
import numpy as np

from compare_masses import KS, read_mann

MLO = 0.35                            # lowest mass (Msun) at which the correction can vary; see kairos.LOGM_RANGE
SCATTER = 0.05                        # extra scatter in ln(total mass): errors in [Fe/H], activity, age
DELTA = 2.0                           # residual (sigma) beyond which outliers count less


class BinaryMasses:
    """Penalty from the total masses of binaries.

    For each binary the corrected isochrone gives a mass for each star from its absolute Ks magnitude.  The
    residual is ln(model total mass / measured total mass), with a penalty that grows only linearly for outliers.

    Parameters
    ----------
    iso : kairos.Isochrones
        Model with a correction (version A or B).
    table : str
        Table 1 of Mann et al. 2019 from VizieR.
    logage : float
        log10 age (yr) of the binaries.  It hardly matters at these masses.
    mlo, mhi : float
        Lowest and highest mass (Msun) of a star, from the uncorrected model, for a binary to be used.
    weight : float
        Factor applied to the penalty.  Values above 1 are only for tests of how firmly the other data resist.
    """

    def __init__(self, iso, table, logage=9.7, mlo=MLO, mhi=0.85, weight=1.0):
        d = read_mann(table)
        feh = np.clip(d["feh"], float(iso.grid.mh[0]), float(iso.grid.mh[-1]) - 0.005)
        m1, m2 = [], []
        zero = np.zeros(iso.ntheta)
        self.iso, self.logage, self.zero, self.weight = iso, logage, zero, weight
        # Same points of the isochrone for every binary: the main sequence up to 1.05 Msun
        mini = 10 ** np.array(iso.base(logage, 0.0)[0]["logMini"])
        self.use = np.flatnonzero((mini < 1.05) & (np.arange(len(mini)) <= 200))
        masses = jax.jit(jax.vmap(self._masses, (None, 0, 0, 0)))
        m1, m2 = (np.array(m) for m in masses(zero, feh, d["mk1"], d["mk2"]))
        ok = (np.minimum(m1, m2) >= mlo) & (np.maximum(m1, m2) <= mhi) & np.isfinite(d["feh"])
        self.name, self.m1, self.m2 = d["name"][ok], m1[ok], m2[ok]
        self.feh, self.mk1, self.mk2, self.mtot = feh[ok], d["mk1"][ok], d["mk2"][ok], d["mtot"][ok]
        self.sig = np.hypot(d["emtot"][ok] / d["mtot"][ok], SCATTER)
        self._r = jax.jit(self._residuals)
        self._j = jax.jit(jax.jacfwd(self._residuals))

    def _masses(self, theta, feh, mk1, mk2):
        """Masses (Msun) of the two stars of one binary from their absolute Ks (mag)."""
        m = 10 ** self.iso.base(self.logage, feh)[0]["logMini"][self.use]
        k = self.iso(self.logage, feh, theta)[0][self.use, KS]
        return jnp.interp(mk1, k[::-1], m[::-1]), jnp.interp(mk2, k[::-1], m[::-1])

    def _residuals(self, theta):
        """ln(model / measured total mass) in units of the errors."""
        m1, m2 = jax.vmap(self._masses, (None, 0, 0, 0))(theta, self.feh, self.mk1, self.mk2)
        return jnp.log((m1 + m2) / self.mtot) / self.sig

    def residuals(self, theta):
        """Residuals in ln(total mass), model minus measured.

        Parameters
        ----------
        theta : ndarray
            Correction.

        Returns
        -------
        ndarray
            One value per binary used.
        """
        return np.array(self._r(theta)) * self.sig

    def __call__(self, theta):
        """Penalty, gradient and Gauss-Newton second derivatives.

        Parameters
        ----------
        theta : ndarray, shape (ntheta,)
            Correction.

        Returns
        -------
        f : float
        g : ndarray, shape (ntheta,)
        h : ndarray, shape (ntheta, ntheta)
        """
        r, j = np.array(self._r(theta)), np.array(self._j(theta))
        q = np.sqrt(1 + (r / DELTA) ** 2)
        w = self.weight
        return w * float(np.sum(DELTA**2 * (q - 1))), w * (j.T @ (r / q)), w * ((j.T / q) @ j)
