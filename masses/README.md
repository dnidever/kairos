# Measured masses of nearby binaries

Cluster photometry fixes where the corrected isochrone lies, but hardly says which mass sits at each point. Binaries with measured
total masses do. This folder tests the corrections against them, and can add them to the joint fit.

**Data:** Mann et al. 2019 (ApJ 871, 63), table 1: 62 nearby astrometric binaries with a total mass, parallax, [Fe/H] and Ks for
each star. Of these, 22 (MIST) or 23 (PARSEC) have both stars at 0.35-0.85 Msun, where the corrections can vary, and 13 or 14 lie
at 0.12-0.35 Msun, where the corrections are held constant. The lighter ones are never fitted.

**Method:** the corrected isochrone turns the absolute Ks of each star into a mass. The total is compared with the measured one. An
age of 5 Gyr is used; 1 Gyr gives nearly the same answer.

| File | Purpose |
|---|---|
| `compare_masses.py` | compares corrected models with the binaries |
| `binary_term.py` | the binaries as an extra term in `kairos.JointFit` |
| `summarize_masses.py` | compares finished fits |
| `predict_shift.py` | how far a fit should move when the binaries are added |
| `split_likelihood.py` | which part of the cluster likelihood resists |
| `test_binary_term.py` | test of the gradient |

## Results (2027-01-01)
Median of ln(model mass / measured mass). All fits use the 17 clusters of stage 1 together, with no cluster held out.

| Fit | PARSEC A | PARSEC B | MIST A | MIST B |
|---|---|---|---|---|
| **0.35-0.85 Msun** | | | | |
| No correction | +0.006 | +0.006 | -0.001 | -0.001 |
| Corrections of stage 1 | +0.045 | +0.065 | +0.044 | +0.090 |
| + binaries in the fit | +0.045 | +0.065 | +0.044 | +0.090 |
| + free mass-function slope (no binaries) | +0.045 | +0.063 | +0.044 | +0.090 |
| + free mass-ratio slope | +0.044 | +0.064 | +0.041 | +0.090 |
| + companions of 0.18-0.46 times the primary's mass | +0.024 | +0.003 | +0.022 | +0.034 |
| **Below 0.35 Msun** | | | | |
| No correction | +0.081 | +0.081 | -0.002 | -0.002 |
| Corrections of stage 1 | +0.213 | +0.289 | +0.133 | +0.229 |
| + all three changes | +0.125 | +0.102 | +0.024 | +0.018 |

- **The stage 1 corrections gave cool stars masses that are too high.** They made a star of given mass too faint in Ks.
- **Adding the binaries did nothing** at their real errors, because thousands of cluster stars outweigh about 20 binaries.
- **The cause was the model of unresolved binaries.** Forcing the masses to match (weight 100) cost 190-310 in cluster ln L. Nearly
  all of it came from the light of the companions and none from the star counts (`split_likelihood.py`). The fit had
  counted companions below 0.46 of the primary's mass as single stars, and the corrections bent the mass scale to make up for it.
- **With those companions included,** cluster ln L rises by 450-620 compared with the free mass function alone, the corrections
  shrink (their prior penalty falls by 50-70%), and forcing the masses costs only 2-50.
- **Ages change little.** The median PARSEC - MIST difference is 0.09 (A) and 0.11 dex (B). The one large change is the
  Pleiades with MIST A, from 0.20 to 0.10 Gyr.

| Gain in cluster ln L | PARSEC A | PARSEC B | MIST A | MIST B |
|---|---|---|---|---|
| Free mass-function slope | 107 | 106 | 121 | 108 |
| + free mass-ratio slope | 95 | 103 | 98 | 91 |
| + fainter companions | 395 | 345 | 519 | 407 |

**By total mass of the binary** (median error, %; final stage 1 fits, 2027-01-01). The medians above hide a problem near 0.4 Msun.

| | 0.2-0.7 Msun (13-14 binaries) | 0.7-1.0 Msun (11-12) | 1.0-1.5 Msun (11) |
|---|---|---|---|
| PARSEC, no correction | +8.5 | +8.9 | -0.5 |
| PARSEC A, old / new | +23.8 / +13.3 | +15.7 / +10.7 | +1.4 / +0.1 |
| PARSEC B, old / new | +33.5 / +10.4 | +18.9 / +7.6 | +2.1 / -1.2 |
| MIST, no correction | -0.2 | +5.5 | -0.3 |
| MIST A, old / new | +14.2 / +2.5 | +13.5 / +7.8 | +3.6 / +1.6 |
| MIST B, old / new | +25.7 / +1.9 | +22.8 / +9.9 | +6.4 / +2.8 |

**Limits**
- Stars of about 0.35-0.5 Msun stay 8-11% too heavy. Most of this is in the uncorrected isochrones; only PARSEC B improves on them.
- PARSEC still gives masses 10-13% too high below 0.35 Msun (8% without a correction).
- The mass-ratio slopes of the nearby and young clusters are about -2 and those of the older ones about 0. This may reflect what
  can be seen at each distance, so the slopes should not be read as real differences between clusters.
- Companions below 0.18 of the primary's mass are still counted as single stars, and only two curves cover 0.18-0.46.
- One test fit (MIST B, fainter companions, weight 100) reached the iteration limit.

The new options of `stage1/fit_clusters.py` are `--mf-sig 1.0 --q-sig 2.0 --low-q`. They are off by default in the scripts, and the sbatch files switch them on.
Cost of all these fits: about 250 core-hours.
