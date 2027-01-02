# Stage 1: nearby open clusters

First six clusters (Hyades, Pleiades, Praesepe, NGC 752, Ruprecht 147, M67), now 17 (Alpha Per to NGC 188), fitted together with PARSEC or MIST plus a shared correction:
A (magnitude offsets) or B (shifts in Teff and L). The solver is `mock/kairos.py`.

| Script | Purpose |
|---|---|
| `prepare_clusters.py ROOT` | Select stars and set the measured distances, [Fe/H] and reddening (needs pandas) |
| `fit_clusters.py` | One fit; can hold out one cluster and predict it |
| `make_tasks.py`, `run_stage1.sbatch` | The 92 fits, as a Slurm array (`OUT` and `ARGS` set the output folder and extra options) |
| `deep_scan.py`, `run_scan.sbatch` | Search one cluster's age again from its measured values; `fit_clusters.py --resume --moves` uses the result |
| `uncorrected.py`, `run_uncorrected.sbatch` | Uncorrected single-cluster fits, the baseline for held-out clusters |
| `compare_versions.py` | A against B on held-out clusters, with 17 clusters |
| `band_test.py`, `run_band.sbatch` | Fit some bands and predict the others: Gaia only (predict J, H, Ks) or Gaia and Ks (`LEFT="3 4"`, predict J and H) |
| `plot_results.py` | Summary figures of the 17-cluster fits |
| `options.py` | Options of the binary model, shared by all scripts; the sbatch files pass `--mf-sig 1.0 --q-sig 2.0 --low-q` |
| `predict_new.py`, `run_predict.sbatch` | Predict new clusters with a finished correction |
| `plot_clusters.py` | Color-magnitude diagrams of the prepared clusters |
| `age_profile.py` | How the fit gets worse as one cluster's age is moved, with the correction fixed |
| `summarize_stage1.py OUTDIR` | Ages, distances, held-out predictions and residuals |

## Choices
- **Magnitudes are from Gaia DR3**, memberships and parallaxes from DR4. DR4 is 12-29 mmag fainter in G with a color trend
  (`clusters/check_dr3_photometry.py`), and the model grids are for the EDR3 passbands.
- Each star is moved to its cluster's mean distance with its own parallax.
- Faint limit: absolute RP = 9 (about 0.4 Msun) or RP = 17. Red clump giants and white dwarfs are left out.
- Distance error: 0.03 mas systematic, half of Gaia's tentative parallax correction.
- **Independent ages** are in `prepare_clusters.py`. Some errors were set by judgment (see the check below).
  Eclipsing-binary ages depend on stellar models; the lithium ages do not depend on the turnoff.

## 17 clusters with faint companions (2027-01-01, current results)
The sections further down counted companions below 0.46 of the primary's mass as single stars, which bent the mass scale
(`../masses/README.md`). Here all fits, the uncorrected baseline and the band tests use a new binary model: companions down to 0.18
of the primary's mass, and a free mass-function slope and mass-ratio slope for each cluster. Measured binary masses are not fitted, so they
remain an independent check.

- All 80 fits converged. Each had at least two starting points. Of 136 new age searches, 5 found a better solution (by 1-4 in ln L), and
  the three full fits concerned were refitted.
- Cost: about 1,400 core-hours.

**Held-out clusters.** Gain and age error as defined below. The baseline is refitted with the same binary model, so gains are relative to a
different baseline than in the older tables.

| Grid | Version | Gain | Age error (11) | Age error without Pleiades and Hyades (9) |
|---|---|---|---|---|
| PARSEC | none | - | 0.102 | 0.063 |
| PARSEC | A | +0.55 | 0.075 | 0.078 |
| PARSEC | B | +0.52 | 0.059 | 0.061 |
| MIST | none | - | 0.083 | 0.079 |
| MIST | A | +1.65 | 0.065 | 0.064 |
| MIST | B | +1.58 | 0.068 | 0.062 |

**Ages (Gyr), all 17 clusters fitted, no independent ages used** ("none": each cluster fitted alone)

| | Independent | PARSEC none | A | B | MIST none | A | B |
|---|---|---|---|---|---|---|---|
| Alpha Per | 0.079 | 0.107 | 0.073 | 0.077 | 0.065 | 0.057 | 0.057 |
| Blanco 1 | 0.120 | 0.105 | 0.101 | 0.103 | 0.077 | 0.091 | 0.085 |
| Pleiades | 0.126 | 0.336 | 0.107 | 0.118 | 0.085 | 0.098 | 0.090 |
| NGC 2516 | - | 0.371 | 0.109 | 0.135 | 0.081 | 0.091 | 0.088 |
| NGC 3532 | - | 0.493 | 0.403 | 0.403 | 0.385 | 0.300 | 0.291 |
| Praesepe | - | 0.972 | 0.717 | 0.729 | 0.780 | 0.580 | 0.547 |
| Hyades | 0.676 | 0.901 | 0.761 | 0.773 | 0.730 | 0.618 | 0.594 |
| NGC 2447 | - | 0.790 | 0.719 | 0.758 | 0.623 | 0.554 | 0.570 |
| NGC 6811 | 1.047 | 1.073 | 1.161 | 1.174 | 0.855 | 0.873 | 0.859 |
| NGC 752 | 1.611 | 1.841 | 1.838 | 1.900 | 1.470 | 1.365 | 1.426 |
| IC 4651 | - | 2.127 | 2.171 | 2.247 | 1.603 | 1.691 | 1.696 |
| NGC 2420 | - | 2.450 | 2.804 | 2.810 | 2.404 | 2.270 | 2.269 |
| Ruprecht 147 | 2.570 | 3.797 | 2.999 | 3.034 | 3.540 | 2.452 | 2.422 |
| NGC 6819 | 2.382 | 2.825 | 3.112 | 3.137 | 2.481 | 2.563 | 2.545 |
| M67 | 3.758 | 3.786 | 4.489 | 4.460 | 4.394 | 4.390 | 4.284 |
| NGC 6253 | 4.018 | 3.695 | 4.594 | 4.602 | 3.680 | 3.948 | 3.947 |
| NGC 188 | 6.310 | 6.790 | 7.674 | 7.750 | 6.966 | 6.839 | 6.835 |

- **A predicts held-out clusters slightly better:** A minus B is +0.032 +- 0.016 (PARSEC) and +0.074 +- 0.023 (MIST), 12 of 17 clusters each.
  With all clusters fitted, A's objective is lower by 198 and 217, but it has more free curves.
- **Ages do not separate A and B.** With PARSEC, A is worse mostly because it puts the held-out NGC 6253 at 6.5 Gyr instead of about 4.
- **The age scale is still not fixed.** PARSEC ages are older than MIST ages by 0.085 (A) and 0.107 dex (B) on average (none: 0.138).
  M67 stays near 4.3-4.5 Gyr. Alpha Per moves away from its lithium age with MIST (0.086 to 0.057 Gyr with A).
- **Gains are still close to zero or slightly negative** for NGC 2420, NGC 6819, NGC 6253 and NGC 188 (at most +0.2).
- **Corrections are smaller:** their prior penalty falls by 52-68%.
- **Masses of nearby binaries (not fitted)** are in `../masses/README.md`: clearly better than with the old corrections, but binaries of
  0.7-1.0 Msun in total are still 8-11% too heavy, of which 5-9% is already there without a correction.
- Figures: `figures/`, drawn by `plot_results.py`.

**Band tests.** Gain per star over no correction for the bands that were not fitted; in brackets, clusters that improve.
"J, H, Ks" is predicted from fits to G, BP, RP; "J, H" from fits to G, BP, RP, Ks. Each fit had two
starting points; the second was better by more than 0.2 only for PARSEC A with J and H (by 2.8, at the iteration limit), and is used there.

| Version | PARSEC J, H, Ks | MIST J, H, Ks | PARSEC J, H | MIST J, H |
|---|---|---|---|---|
| A, no correction in the predicted bands | -0.12 (6) | +0.02 (6) | -1.45 (0) | -0.51 (2) |
| A, interpolated | - | - | +0.10 (12) | +0.43 (15) |
| B, no color terms in the predicted bands | -0.28 (5) | -2.04 (0) | -1.96 (1) | +0.12 (11) |
| B, interpolated | - | - | -0.29 (2) | +0.49 (15) |
| B, shifts in Teff and L only | -0.05 (10) | -0.73 (1) | not run | not run |
| A, fitted to all six bands | +0.88 (17) | +2.75 (16) | +0.27 (16) | +1.00 (17) |
| B, fitted to all six bands | +0.80 (14) | +2.66 (15) | +0.23 (13) | +0.94 (15) |

- **Neither version predicts bands outside the fitted wavelength range.** B still fails for cool dwarfs with MIST.
- **Inside the range, interpolation works** for A with both grids, and for B only with MIST.
- Fitting a band directly is always clearly better, so new bands should be fitted.

## 17 clusters, old binary model (2026-12-31, replaced by the section above)
- **Added:** Alpha Per, Blanco 1, NGC 2516, NGC 3532, NGC 2447, NGC 6811, IC 4651, NGC 2420, NGC 6819, NGC 6253 and NGC 188, so that
  the youngest and oldest of the first six are no longer extrapolated. At most 800 stars per cluster are used, drawn at random.
- **Wrong ages:** the first fits left some clusters at wrong ages, mostly without a correction (Hyades at 0.077 Gyr with MIST). The age
  search kept distance, [M/H] and reddening at their current values. `JointFit.deep_rescan` starts from the measured values instead.
- **Version B changed:** its band terms now average to zero over the bands, because they had been absorbing luminosity shifts.
  The six-cluster results below used neither change.
- **Cost:** about 3,500 core-hours with the band tests, including passes that were replaced.

**Held-out clusters.** Gain is in log likelihood per star over uncorrected single-cluster fits. Age error is the mean |delta log age| of
the 11 clusters with independent ages, which were not used in these fits.

| Grid | Version | Gain | Age error (11) | Age error without Pleiades and Hyades (9) |
|---|---|---|---|---|
| PARSEC | none | - | 0.090 | 0.049 |
| PARSEC | A | +0.56 | 0.066 | 0.065 |
| PARSEC | B | +0.54 | 0.086 | 0.088 |
| MIST | none | - | 0.064 | 0.074 |
| MIST | A | +1.65 | 0.063 | 0.055 |
| MIST | B | +1.63 | 0.062 | 0.054 |

**Ages (Gyr), all 17 clusters fitted, no independent ages used**

| | Independent | PARSEC none | A | B | MIST none | A | B |
|---|---|---|---|---|---|---|---|
| Alpha Per | 0.079 | 0.106 | 0.108 | 0.105 | 0.064 | 0.086 | 0.082 |
| Blanco 1 | 0.120 | 0.106 | 0.102 | 0.094 | 0.144 | 0.091 | 0.078 |
| Pleiades | 0.126 | 0.336 | 0.103 | 0.105 | 0.126 | 0.196 | 0.081 |
| NGC 2516 | - | 0.432 | 0.108 | 0.107 | 0.138 | 0.084 | 0.079 |
| NGC 3532 | - | 0.492 | 0.403 | 0.409 | 0.364 | 0.303 | 0.300 |
| Praesepe | - | 0.982 | 0.723 | 0.735 | 0.791 | 0.600 | 0.606 |
| Hyades | 0.676 | 0.888 | 0.771 | 0.780 | 0.725 | 0.630 | 0.642 |
| NGC 2447 | - | 0.789 | 0.718 | 0.774 | 0.631 | 0.590 | 0.623 |
| NGC 6811 | 1.047 | 1.070 | 1.136 | 1.165 | 0.858 | 0.891 | 0.903 |
| NGC 752 | 1.611 | 1.836 | 1.883 | 1.910 | 1.436 | 1.427 | 1.492 |
| IC 4651 | - | 2.121 | 2.119 | 2.188 | 1.609 | 1.684 | 1.724 |
| NGC 2420 | - | 3.562 | 2.804 | 2.812 | 2.408 | 2.327 | 2.311 |
| Ruprecht 147 | 2.570 | 2.891 | 3.024 | 3.060 | 4.046 | 2.489 | 2.507 |
| NGC 6819 | 2.382 | 2.824 | 3.135 | 3.161 | 2.494 | 2.604 | 2.627 |
| M67 | 3.758 | 3.785 | 4.514 | 4.509 | 4.384 | 4.400 | 4.391 |
| NGC 6253 | 4.018 | 3.684 | 4.627 | 4.613 | 3.712 | 3.980 | 4.069 |
| NGC 188 | 6.310 | 6.800 | 7.763 | 7.782 | 6.972 | 6.819 | 6.889 |

- **A and B tie on held-out clusters:** A minus B is +0.021 +- 0.011 (PARSEC) and +0.020 +- 0.024 (MIST). With all clusters fitted, A has the
  lower objective, by 168 (PARSEC) and 96 (MIST), but also more free curves.
- **Gains are largest for young clusters** and close to zero for NGC 2420, NGC 6253 and NGC 188.
- **The corrections do not fix the age scale.** PARSEC improves only through the Pleiades; M67 moves from 3.8 to 4.5 Gyr. PARSEC and
  MIST ages differ by 0.14 dex on average without a correction and 0.09 with either (median 0.11 and 0.09), PARSEC older.
- **Pleiades, MIST with A:** 0.196 Gyr, with a nearly as good solution near 0.09 Gyr.
- **Color terms left in B** are 0.03-0.05 mag for 3500-4000 K dwarfs with PARSEC. With MIST they mostly change BP: BP-RP by 0.11 mag at
  4000 K and 0.16 mag at 3500 K, which points to the color tables.
- The uncorrected joint MIST fit did not fully converge. It is not used in the tables above.

### Check of the independent ages against the papers (2026-12-31)
Some papers were read only in part or through summaries.

| Cluster | Used (Gyr) | Paper | Comment |
|---|---|---|---|
| Alpha Per | 0.079 | 0.079 [2205.06354](https://arxiv.org/abs/2205.06354), 0.090 +- 0.010 [astro-ph/9909207](https://arxiv.org/abs/astro-ph/9909207) | lithium |
| Blanco 1 | 0.120 | 0.114-0.126 [1409.5137](https://arxiv.org/abs/1409.5137), 0.132 +- 0.024 [1010.6100](https://arxiv.org/abs/1010.6100), 0.137 (2205.06354) | lithium |
| Pleiades | 0.126 | 0.127 (2205.06354), 0.126-0.148 [astro-ph/0309461](https://arxiv.org/abs/astro-ph/0309461) | lithium |
| Hyades | 0.676 | 0.650 +- 0.070 [1802.07155](https://arxiv.org/abs/1802.07155), 0.695 (2205.06354) | lithium |
| NGC 6811 | 1.05 | 1.05 from the primary, 1.21 from the secondary [1608.03917](https://arxiv.org/abs/1608.03917) | no model fits both stars |
| NGC 752 | 1.61 | 1.61 +- 0.03 +- 0.05 [2210.11649](https://arxiv.org/abs/2210.11649) | |
| NGC 6819 | 2.38 | 2.38 +- 0.05 +- 0.22 [1601.04069](https://arxiv.org/abs/1601.04069) | error includes model differences |
| Ruprecht 147 | 2.57 | 2.65 (PARSEC), 2.48 (MIST) [1808.07482](https://arxiv.org/abs/1808.07482) | we use the middle |
| M67 | 3.76 | 3.5-4.0 [2011.08365](https://arxiv.org/abs/2011.08365) | the binary alone gives 3.0 +- 0.3 |
| NGC 6253 | 4.02 | 3.80-4.25 [1410.1324](https://arxiv.org/abs/1410.1324) | Dartmouth only |
| NGC 188 | 6.3 | 6.2 +- 0.2 [0903.3566](https://arxiv.org/abs/0903.3566) | |

- The lithium ages depend on the models used: 0.118-0.156 Gyr for the Pleiades in 2205.06354.
- **Weakest:** M67, where the age is not really that of the binary; NGC 6811; and NGC 6253.
- **Reddening:** the papers give a higher E(B-V) for NGC 6819 (0.16 against 0.14) and a lower one for NGC 6253 (0.11 against 0.19),
  both within about 1.3 of the errors used. NGC 2447 and NGC 2516 still have no checked source.

## Band test, old binary model (replaced)
Can the corrections predict bands that were not fitted? The first test fitted G, BP and RP of all 17 clusters and predicted J, H and Ks
of the same clusters. Gain is in log likelihood per star over no correction, averaged over the clusters; in brackets, the
number of clusters that improve.

| Version | PARSEC | MIST |
|---|---|---|
| A (no correction in J, H, Ks) | -0.08 (4) | +0.51 (10) |
| B, band terms before the change | -2.70 (2) | -5.02 (0) |
| B, color-only band terms | -0.27 (7) | -2.50 (0) |
| B, shifts in Teff and L only | +0.17 (12) | -0.65 (1) |
| A, fitted to all six bands | +1.07 (17) | +2.93 (16) |
| B, fitted to all six bands (before the change) | +1.04 (14) | +2.83 (15) |

B fails: it makes the coolest dwarfs 4-14% cooler, which helps their Gaia colors but makes J, H and Ks too bright.
The fits ran with the code of commit efad142 and the solver before it. Cost: 182 core-hours.

### Second test: fit Gaia and Ks, predict J and H
J and H lie inside the fitted wavelength range. Neither version fits anything to them, so the A curves and the B color terms are
also tried with values interpolated in log wavelength between RP and Ks. Each fit had three starting points; the best was used.

| Version | PARSEC | MIST |
|---|---|---|
| A, no correction in J and H | -4.05 (0) | -2.79 (0) |
| A, interpolated | +0.19 (11) | +0.14 (14) |
| B, no color terms in J and H | -1.75 (1) | +0.06 (10) |
| B, interpolated | -0.25 (2) | +0.45 (15) |
| B, shifts in Teff and L only | -0.07 (5) | -0.13 (2) |
| A, fitted to all six bands | +0.29 (17) | +0.97 (17) |
| B, fitted to all six bands | +0.22 (14) | +0.94 (15) |

- **No clear winner:** interpolated A is better with PARSEC and interpolated B with MIST.
- **Shifts in Teff and L alone do not help** with either grid, so B predicts new bands only through its color terms.
- Interpolated A makes Blanco 1 and the Pleiades worse with MIST (-1.4 and -1.2), from J of the cool dwarfs (-63 mmag).
- The best PARSEC fit with Teff and L only did not fully converge. Cost: 215 core-hours.

## Results, six clusters, old binary model (2026-12-31)
All 92 fits converged. Each was started from 4-8 earlier solutions and the best was kept, because single starts can stop at a
poorer solution. In 21 of 92 fits the best start still beat the second best by more than 2 in the objective, so some may not be at
the true best solution; most of the worst cases are version B with PARSEC. Cost: 101 core-hours for the first pass, 294 for the refits.

**Held-out clusters** (correction from the other five, no independent ages used). Gain is in log likelihood per star over no
correction. Age error is the mean |delta log age| against the independent ages; Praesepe has none.

| Grid | Version | Gain | Age error (5) | Age error without Pleiades and M67 (3) |
|---|---|---|---|---|
| PARSEC | none | - | 0.149 | 0.074 |
| PARSEC | A | +0.78 | 0.044 | 0.034 |
| PARSEC | B | +0.76 | 0.115 | 0.049 |
| MIST | none | - | 0.044 | 0.026 |
| MIST | A | +2.88 | 0.066 | 0.055 |
| MIST | B | +2.85 | 0.106 | 0.054 |

**Ages (Gyr), all six clusters fitted, no independent ages used**

| | Pleiades | Hyades | Praesepe | NGC 752 | Ruprecht 147 | M67 |
|---|---|---|---|---|---|---|
| Independent | 0.126 | 0.676 | - | 1.611 | 2.570 | 3.758 |
| PARSEC, none | 0.418 | 0.884 | 0.982 | 1.836 | 2.877 | 3.787 |
| PARSEC, A | 0.100 | 0.763 | 0.725 | 1.627 | 2.881 | 3.896 |
| PARSEC, B | 0.104 | 0.749 | 0.736 | 1.777 | 2.908 | 3.894 |
| MIST, none | 0.110 | 0.729 | 0.785 | 1.529 | 2.439 | 4.558 |
| MIST, A | 0.085 | 0.606 | 0.587 | 1.410 | 2.451 | 4.427 |
| MIST, B | 0.082 | 0.576 | 0.572 | 1.423 | 2.449 | 4.250 |

- **Shapes:** both versions predict unseen clusters much better than no correction, and equally well.
- **Ages:** A does better than B on held-out ages, but most of that is one cluster. B puts the held-out Pleiades at 0.25-0.29 Gyr.
- **The corrections do not fix the age scale.** With PARSEC the ages move toward the independent ones; with MIST they move away.
  After correction, PARSEC and MIST ages still differ by 0.07 (A) to 0.09 dex (B) on average.
- **Independent ages have little effect** as weighted now: adding them changes ages by at most about 2%. Moving one cluster's age
  by 5% typically costs a few units of log likelihood with the correction fixed, so formal age errors are far too small.
- **Parallaxes:** without the correction to the Gaia parallaxes, M67 is pulled 0.07-0.13 mag from its parallax distance,
  against 0.01-0.05 mag with it.
- With PARSEC and B, NGC 752 has two nearly equal solutions, 1.63 and 1.78 Gyr.
- Only five clusters have independent ages, some of which depend on models, so the age comparison is a weak test.
