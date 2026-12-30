# Gaia EDR3 + 2MASS grids

Built 2026-12-30. The files are too large for this repository; they are on Tempest in `/home/group/davidnidever/`.

| File | Contents |
|---|---|
| `kairos/grids/bc_gaia2mass.npz` | MIST v1 color table: G, BP, RP, J, H, Ks |
| `popjax/work_tracks/mist_v12_eepgrid_d002.npz` | MIST v1.2 grid (existing; does not depend on filters). Log age 7.0-10.2 |
| `kairos/grids/parsec_gaia2mass.npz` | PARSEC v1.2S grid with its own magnitudes in the same six bands plus DECam griz. Log age 7.41-10.11, [M/H] -2.1 to +0.3 |

All ages are spaced by 0.02 dex. Load them with popjax's `BCTable.load` and `EEPGrid.load`.

## Rebuilding
Both scripts need `popjax` and its `benchmarks/` folder on `PYTHONPATH`.
1. `parsec_fetch.py OUTDIR CAFILE` downloads the 50 PARSEC tables (~40 minutes, one request at a time).
2. `build_grids.py bc` and `build_grids.py parsec` build the files.
3. `build_grids.py check-mist` and `check-parsec` write `check_mist.json` and `check_parsec.json`.

## Checks
- **MIST color table:** at the same Teff, logg and L, it reproduces the published MIST magnitudes to 0.2-3 mmag (median).
- **PARSEC:** Teff, L, logg, masses and DECam magnitudes are identical to the existing DECam grid. No isochrone needed filling.
- **PARSEC minus MIST colors at the same Teff, L and logg ([M/H] = 0):** typically 10-40 mmag. BP differs by more than
  0.5 mag at the 95th percentile on the main sequence. This is a real difference between the two sets of color tables.

## Differences from the published MIST isochrones (`ms_tail.py`)
The MIST grid is built from the tracks and differs from the published `.iso.cmd` files at fixed mass:
- **0.7-0.9 Msun, [Fe/H] = 0:** the published values miss the 0.75, 0.80 and 0.85 Msun tracks; the grid matches them to
  0.0001 dex. At 0.80 Msun the published log L is 0.016 dex too low and log Teff 0.004-0.005 dex too low.
- **~0.3 Msun, [Fe/H] = +0.25:** the published files repeat single masses with scattered log L (up to ~0.1 dex).
- **0.10-0.15 Msun:** up to 80 mmag, probably from interpolating in mass rather than log mass. Not settled; use with care.

## Limit
The PARSEC server leaves the last age (10.13) out of multi-age requests, so this grid ends at log age 10.11 (12.9 Gyr).
