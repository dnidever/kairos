# Stage 1: six nearby open clusters

Hyades, Pleiades, Praesepe, NGC 752, Ruprecht 147 and M67, fitted together with PARSEC or MIST plus a shared correction:
A (magnitude offsets) or B (shifts in Teff and L). The solver is `mock/kairos.py`.

| Script | Purpose |
|---|---|
| `prepare_clusters.py ROOT` | Select stars and set the measured distances, [Fe/H] and reddening (needs pandas) |
| `fit_clusters.py` | One fit; can hold out one cluster and predict it |
| `make_tasks.py`, `run_stage1.sbatch` | The 92 fits, as a Slurm array |
| `summarize_stage1.py OUTDIR` | Ages, distances, held-out predictions and residuals |

## Choices
- **Magnitudes are from Gaia DR3**, memberships and parallaxes from DR4. DR4 is 12-29 mmag fainter in G with a color trend
  (`clusters/check_dr3_photometry.py`), and the model grids are for the EDR3 passbands.
- Each star is moved to its cluster's mean distance with its own parallax.
- Faint limit: absolute RP = 9 (about 0.4 Msun) or RP = 17. Red clump giants and white dwarfs are left out.
- Distance error: 0.03 mas systematic, half of Gaia's tentative parallax correction.
- **Independent ages** are in `prepare_clusters.py`. Some errors were set by judgment and the values still need to be checked
  against the papers. Eclipsing-binary ages depend on stellar models; the lithium ages do not depend on the turnoff.

## Status (2026-12-30)
Four trial fits converged. The full set is running; no conclusion on A versus B yet.
