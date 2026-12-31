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
| `band_test.py`, `run_band.sbatch` | Fit Gaia bands only and predict J, H, Ks (written for the solver before B became color-only) |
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
- **Independent ages** are in `prepare_clusters.py`. Some errors were set by judgment and the values still need to be checked
  against the papers. Eclipsing-binary ages depend on stellar models; the lithium ages do not depend on the turnoff.

## 17 clusters (in progress, 2026-12-31)
- **Added:** Alpha Per, Blanco 1, NGC 2516, NGC 3532, NGC 2447, NGC 6811, IC 4651, NGC 2420, NGC 6819, NGC 6253 and NGC 188, so that
  the youngest and oldest of the first six are no longer extrapolated. At most 800 stars per cluster are used, drawn at random.
- **Reddenings and independent ages** of the added clusters come from abstracts and search summaries, and are not yet checked
  against the papers.
- **Wrong ages:** the first fits left some clusters at wrong ages, mostly without a correction (Hyades at 0.077 Gyr with MIST). The age
  search kept distance, [M/H] and reddening at their current values. `JointFit.deep_rescan` starts from the measured values instead.
- **Version B changed:** its band terms now average to zero over the bands, because they had been absorbing luminosity shifts.
  Final numbers wait for the refits. The six-cluster results below used neither change.

## Results, six clusters (2026-12-31)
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
