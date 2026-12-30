# Kairos

Semi-empirical isochrones: small, smooth corrections to stellar isochrones, measured from many star clusters at once.

**Status:** early development. In the mock test, version A cuts age errors for left-out clusters from ~0.2 dex to 0.03-0.06 dex.
No real clusters have been fitted yet.

- `docs/design_plan.md`: goals, method and stages
- `mock/`: mock test. Clusters are drawn from MIST and fitted with PARSEC plus a correction, either in magnitudes
  (version A) or in Teff and luminosity (version B)
- `grids/`: scripts and checks for the Gaia EDR3 + 2MASS isochrone grids

Uses the isochrone grids and color tables of [popjax](https://github.com/dnidever/popjax).
