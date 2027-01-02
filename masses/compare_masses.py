#!/usr/bin/env python
"""Compare isochrones with the measured total masses of nearby low-mass binaries.

Data: Mann et al. 2019 (ApJ 871, 63; VizieR J/ApJ/871/63, table 1).  It has the 2MASS Ks magnitude of each
system, the Ks difference of the two stars, the total mass from the orbit, [Fe/H] and parallax.

The absolute Ks magnitude of each star gives a mass from the isochrone.  The test is the shift ``d`` (mag)
that has to be added to the model Ks magnitudes at fixed mass for the two masses to add up to the measured
total.  A positive ``d`` means that the model is too bright at that mass.  Below about 0.7 Msun the age hardly matters.

Usage:
    compare_masses.py TABLE --mist F --parsec F --bc F --fits D [--logage 9.7] [--out F]
"""

import argparse
import json

import numpy as np

KS = 5                                # index of the Ks band


def read_mann(fn):
    """Read table 1 of Mann et al. 2019 as written by VizieR (tab separated).

    Parameters
    ----------
    fn : str
        File name.

    Returns
    -------
    dict of str -> ndarray
        name, mk1, mk2 (absolute Ks of the two stars, mag), mtot, emtot (Msun, parallax error included), feh (dex),
        emk (mag, error of the absolute magnitudes), eplx (relative parallax error).
    """
    head, rows = None, []
    for line in open(fn):
        if line.startswith("#") or not line.strip():
            if head is not None and rows:
                break                                             # end of the first table
            continue
        w = [x.strip() for x in line.rstrip("\n").split("\t")]
        if head is None:
            head = w
        elif w[0].isdigit():
            rows.append(dict(zip(head, w)))
    get = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
    k, dk, plx, eplx = get("Ksmag"), get("DKsmag"), get("plx"), get("e_plx")
    mu = 5 * np.log10(100 / plx)
    k1 = k + 2.5 * np.log10(1 + 10 ** (-0.4 * dk))
    return dict(name=np.array([r["Name"] + " " + r["m_Name"] for r in rows]), mk1=k1 - mu, mk2=k1 + dk - mu, mtot=get("Mass"),
                emtot=get("e_Mass"), feh=get("[Fe/H]"), eplx=eplx / plx,
                emk=np.hypot(get("e_Ksmag"), 5 / np.log(10) * eplx / plx))


def magnitude_shift(mass, mk, d):
    """Shift of the model magnitudes that reproduces the total mass of each binary.

    Parameters
    ----------
    mass, mk : list of ndarray
        Model masses (Msun, increasing) and absolute Ks (mag), one pair per binary.
    d : dict
        Output of ``read_mann``.

    Returns
    -------
    shift, slope : ndarray
        Shift (mag), and change of the shift per change of the measured ln(total mass).  NaN where a star falls off the model.
    """
    t = np.linspace(-1.0, 1.0, 401)
    shift, slope = np.full(len(mk), np.nan), np.full(len(mk), np.nan)
    for i, (m, k) in enumerate(zip(mass, mk)):
        f = lambda x: np.interp(x, k[::-1], m[::-1], left=np.nan, right=np.nan)     # mass at a given magnitude
        tot = f(d["mk1"][i] - t) + f(d["mk2"][i] - t)                               # increases with t
        ok = np.isfinite(tot)
        if ok.sum() > 10 and tot[ok].min() < d["mtot"][i] < tot[ok].max():
            shift[i] = np.interp(d["mtot"][i], tot[ok], t[ok])
            slope[i] = np.interp(shift[i], t[ok], np.gradient(t[ok], np.log(tot[ok])))
    return shift, slope


def main():
    """Run the comparison for PARSEC and MIST with no correction, A and B."""
    import kairos as ks
    from popjax import BCTable, EEPGrid

    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    for k in ("mist", "parsec", "bc", "fits", "out"):
        ap.add_argument("--" + k)
    ap.add_argument("--logage", type=float, default=9.7)
    a = ap.parse_args()
    d = read_mann(a.table)
    mean = 0.5 * d["mtot"]
    print(f"{len(mean)} binaries, mean mass {mean.min():.2f}-{mean.max():.2f} Msun, [Fe/H] {np.nanmin(d['feh']):.2f} to {np.nanmax(d['feh']):.2f}")
    out = {k: v.tolist() for k, v in d.items()}
    for base in ("parsec", "mist"):
        for v in ("none", "A", "B"):
            g = EEPGrid.load(getattr(a, base))
            iso = ks.Isochrones(g, BCTable.load(a.bc), v, native_mags=base == "parsec", min_logage=7.6)
            if base == "parsec":
                # The grid may also store other bands; keep the six used here
                g = iso.grid
                iso.grid = type(g)(np.array(g.logage), g.mh, np.array(g.values), g.quantities, np.array(g.mags)[..., :6],
                                   g.magnames[:6], dtype=np.float64)
            theta = np.zeros(0) if v == "none" else np.load(f"{a.fits}/{base}_{v}_free_full.npz")["theta"]
            M, K = [], []
            for z in d["feh"]:
                m = 10 ** np.array(iso.base(a.logage, z)[0]["logMini"])
                k = np.array(iso(a.logage, z, theta)[0])[:, KS]
                use = np.isfinite(k) & np.isfinite(m) & (m < 0.95)
                m, k = m[use], k[use]
                keep = np.append(True, np.diff(m) > 0) & np.append(True, np.diff(k) < 0)
                M.append(m[keep]), K.append(k[keep])
            s, slope = magnitude_shift(M, K, d)
            # Error: total mass, plus 0.03 mag for the magnitudes.  The parallax error is already in the mass
            e = np.hypot(slope * d["emtot"] / d["mtot"], 0.03)
            out[f"{base}_{v}"] = s.tolist()
            print(f"\n{base} {v}: lowest model mass {min(x.min() for x in M):.2f} Msun, {np.isfinite(s).sum()} binaries used")
            for lo, hi in ((0.07, 0.15), (0.15, 0.25), (0.25, 0.4), (0.4, 0.75)):
                w = np.isfinite(s) & (mean >= lo) & (mean < hi)
                if w.sum():
                    q = s[w]
                    print("  mean mass %.2f-%.2f  N %2d  median shift %+.3f  mean/err %+.3f +- %.3f  scatter %.3f  typical error %.3f  slope with [Fe/H] %+.2f"
                          % (lo, hi, w.sum(), np.median(q), np.average(q, weights=e[w] ** -2), np.sum(e[w] ** -2) ** -0.5,
                             1.4826 * np.median(abs(q - np.median(q))), np.median(e[w]),
                             np.polyfit(d["feh"][w], q, 1)[0] if w.sum() > 5 else np.nan))
    if a.out:
        json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
