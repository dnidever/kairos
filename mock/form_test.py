#!/usr/bin/env python
"""How well can a smooth correction represent MIST - PARSEC, with known ages?

Regresses the true magnitude differences, taken at equal mass (lower main
sequence) or equal phase (turnoff to RGB tip), on several forms of the
correction.  Only the part of the difference perpendicular to the isochrone
counts, because shifts along it barely affect a fit.  No stars are involved, so
the residual is the floor set by the form itself.  The regression is repeated
with a free age offset for every isochrone, as in a real fit.

Usage: form_test.py MIST PARSEC BC
"""

import sys

import numpy as np

import kairos as ks
from popjax import EEPGrid, BCTable


def main():
    """Print the RMS residual (mmag per band) by phase for each form."""
    bct = BCTable.load(sys.argv[3])
    mist = ks.Isochrones(EEPGrid.load(sys.argv[1]), bct, "none", native_mags=False)
    pars = ks.Isochrones(EEPGrid.load(sys.argv[2]), bct, "none")
    e = np.arange(ks.E_TIP + 1)
    rows = []
    for t in np.arange(8.3, 9.96, 0.11):
        for mh in (-0.45, -0.3, -0.15, 0.0, 0.12, 0.22):
            (vm, mm), (vp, mp) = mist.base(t, mh), pars.base(t, mh)
            lm, lp, mm, mp = (np.array(a) for a in (vm["logMini"], vp["logMini"], mm, mp))
            mto = lp[ks.E_TO]
            # MS: compare at equal M / M_TO near the turnoff and equal M well below it
            s = np.clip((10 ** (lp - mto) - 0.75) / 0.2, 0, 1)
            s = s * s * (3 - 2 * s)
            target = lp + s * (lm[ks.E_TO] - mto)
            ms = e < ks.E_TO
            d = mm - mp
            i = np.arange(ks.E_TO + 1)
            d[ms] = np.column_stack([np.interp(target[ms], lm[i], mm[i, b]) for b in range(4)]) - mp[ms]
            r = 10 ** (lp - mto)
            ph = np.select([ms & (r < 0.75), ms, e < ks.E_RGB], [0, 1, 2], 3)
            # unit tangent of the base isochrone, and its change with age at fixed phase
            tan = np.gradient(mp, axis=0)
            tan /= np.linalg.norm(tan, axis=1)[:, None] + 1e-12
            dt = (np.array(pars.base(t + 0.01, mh)[1]) - np.array(pars.base(t - 0.01, mh)[1])) / 0.02
            perp = lambda y: y - np.sum(y * tan, 1)[:, None] * tan
            ok = np.where(10 ** lp > 0.4)[0][::4]
            rows.append((np.array(ks.phase_basis(lp))[ok], mh / 0.5, mto / 0.3, perp(d)[ok], perp(dt)[ok], tan[ok], ph[ok]))
    forms = {"no correction": lambda z, x: [(), ()],
             "current: (1,z)": lambda z, x: [(1, z), (1, z)],
             "+ M_TO": lambda z, x: [(1, z), (1, z, x)],
             "+ M_TO, M_TO^2": lambda z, x: [(1, z), (1, z, x, x**2)],
             "+ M_TO^3, z M_TO": lambda z, x: [(1, z), (1, z, x, x**2, x**3, x * z)]}
    old = np.concatenate([np.full(len(r[6]), r[2] < np.log10(1.6) / 0.3) for r in rows])
    ph = np.concatenate([r[6] for r in rows])
    y = np.concatenate([r[3] for r in rows])
    print("perpendicular RMS, mmag per band")
    print(f"{'form':18s} {'ages':>6s} {'ncoef':>5s}   lowMS  TO    SGB   RGB   (all) |  same, turnoff mass < 1.6 Msun | rms age shift")
    for k, f in forms.items():
        for free in (False, True):
            cols = []
            for i, (B, z, x, _, dt, tan, _) in enumerate(rows):
                wf, wg = f(z, x)
                X = np.concatenate([B[:, :ks.NF] * w for w in wf] + [B[:, ks.NF:] * w for w in wg] + [np.zeros((len(B), 0))], 1)
                # projector (I - t t^T) couples the four bands
                Pm = np.eye(4) - tan[:, :, None] * tan[:, None, :]
                M = np.einsum("kbc,kj->kbcj", Pm, X).reshape(len(B) * 4, -1)
                if free:
                    N = np.zeros((len(B) * 4, len(rows)))
                    N[:, i] = dt.ravel()
                    M = np.hstack([M, N])
                cols.append(M)
            M = np.concatenate(cols)
            n = M.shape[1] - (len(rows) if free else 0)
            res, shift = y, 0.0
            if M.shape[1]:
                A = M.T @ M
                c = np.linalg.solve(A + 1e-6 * np.trace(A) / len(A) * np.eye(len(A)), M.T @ y.ravel())
                res = y - (M @ c).reshape(y.shape)
                shift = np.sqrt(np.mean(c[n:] ** 2)) if free else 0.0
            p = lambda m: " ".join("%5.0f" % (1e3 * np.sqrt(np.mean(res[m & (ph == j)] ** 2))) for j in range(4))
            print(f"{k:18s} {'free' if free else 'known':>6s} {n:5d}   {p(ph >= 0)}         | {p(old)}         | {shift:.3f} dex", flush=True)


if __name__ == "__main__":
    main()
