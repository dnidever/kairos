# Kairos: semi-empirical isochrones. Design plan (2026-12-29)

**Status:** draft for review. The mock test (stage 0) has been run; no real clusters have been fitted.

## Goal
Use many star clusters with multi-band photometry, spectroscopic abundances and Gaia DR4 parallaxes to measure how
real stars differ from model isochrones. Express the difference as a small, smooth, physical correction shared by
all clusters. This is the isochrone counterpart of SEMA, which does the same for T(τ) in model atmospheres.

Deliverables:
1. Corrected isochrones, with uncertainties, usable in Chronos and popjax.
2. A map of where the models fail, by evolutionary phase and metallicity.
3. A comparison of two ways to correct isochrones: directly in magnitudes, or through Teff and luminosity.

## Design in brief
- **Base model:** MIST tracks and bolometric corrections (BCs). PARSEC is a second base, to test how much the answer
  depends on the starting model.
- **Correction:** two versions, fitted to the same data and compared (decided 2026-12-29):
  - **A, magnitudes:** a small offset in each band as a function of evolutionary phase
  - **B, physical:** small shifts in Teff and luminosity, converted to magnitudes
- **Age:** independent ages for a few clusters enter as priors. A Sun-based age scale is follow-up work (section 3).
- **Fit:** one penalized joint fit with measured priors. No sampled hierarchical model, and no neural network at first.
- **First step:** a mock test with a known answer, before any real data.

## 1. What is inferred
**Shared by all clusters:**
- *Version A:* one offset curve δm_b(phase, [M/H]) per band. With six bands and 6–8 nodes, about 70–100 parameters.
- *Version B:* ΔTeff and ΔlogL curves shared by all bands, plus a small color term δBC per band, held near zero.
  About 40 parameters.

**Per cluster:** age, distance modulus, [Fe/H], [α/Fe], A_V, binary fraction, field fraction, and optionally
differential reddening. Parallax, spectroscopy and dust maps enter as Gaussian priors with their real errors,
*including systematics*. They are not held fixed.

**Test of the main assumption:** the correction is shared. After the fit, each cluster's leftover residual along the
sequence is examined. If residuals exceed the errors and follow a cluster property (rotation, helium, activity), the
shared form is incomplete.

## 2. How the corrections are applied

### Version A: offsets in magnitude
`m_b' = m_b(model) + δm_b(phase, [M/H])`

- The most direct choice, with the fewest assumptions about *why* the model is wrong.
- Offsets are in magnitudes, not colors, so a color correction is just the difference of two of them.
- Every band needs its own curve, and a new filter set needs a new calibration.

### Version B: shifts in Teff and luminosity
1. `logTeff' = logTeff + ΔlogTeff` and `logL' = logL + ΔlogL`
2. Recompute gravity so the star stays self-consistent: `logg' = logg + 4 ΔlogTeff − ΔlogL`
3. Convert to magnitudes with the BC tables at (Teff', logg', composition), then add δBC per band.

δBC is quadratic in log Teff, separately for dwarfs and giants, and **averages to zero over the fitted bands** (since 2026-12-31).
It allows for errors in the synthetic spectra or passbands, but a shift common to all bands has to go into ΔlogL. Without this
rule, δBC reached 0.1-0.3 mag for cool dwarfs, much of it common to all bands. δBC does not carry over to other filters.

- One ΔTeff curve predicts the offsets in *every* band, including bands not used in the fit. In practice this did not work (stage 1
  results, 17 clusters).
- It can be checked against spectroscopic Teff and eclipsing-binary radii.
- It assumes the misfit is mostly a temperature or luminosity error. If it is really a color-table error, B will fit
  poorly or push everything into δBC.
- ΔlogL gets a tighter prior toward zero, because a real change in L would also change lifetimes, which we ignore.

### Common to both
Corrections go on each star first. Then binaries are built by summing two *corrected* stars, and extinction and
distance are applied. Initial masses and IMF weights are unchanged.

### How A and B are related, and why both are worth doing
Any Teff or luminosity shift can be written as a set of magnitude offsets, but not the reverse. So A is the flexible
version and B is a special case with a physical meaning. That gives a clean test:

| Outcome | Meaning |
|---|---|
| B predicts left-out clusters as well as A | The misfit behaves like a temperature/luminosity error; prefer B (simpler, works in any filter) |
| A predicts clearly better | The misfit is mostly in the color tables or something else band-specific; prefer A |
| B wins in one phase, A in another | Different causes, for example Teff on the RGB and colors for M dwarfs |

A second test needs no new fit: take A's offsets at each phase and ask whether one ΔTeff and ΔlogL reproduce the pattern
across the bands. Predicting a band left out of the fit is a third test, which only B can attempt.

### Which coordinate the correction depends on
Evolutionary phase (EEP) is the natural choice, with one exception: the lower main sequence. On the popjax grid, main-sequence points are spaced along each isochrone from the lowest
mass to the end of the main sequence. The same grid index is therefore a different mass and stage at different ages.

| Regime | Coordinate | Reason |
|---|---|---|
| Lower main sequence | initial mass | These stars have barely evolved; the misfit is tied to mass (radius inflation, molecules) |
| Turnoff to RGB tip | the tracks' native EEP | Same physical stage at every age |

*Added after the mock test:* phase alone is not enough. From the turnoff on, the correction also depends on turnoff mass
(linear and quadratic terms).

The two coordinates (mass and EEP) are blended smoothly below the turnoff. This needs the native MIST EEP stored with each grid point, a small
addition to popjax.

### Functional form
Each correction is a product of smooth basis functions:

`Δ(x, [M/H]) = Σ_ij θ_ij B_i(x) C_j([M/H])`  (Δ is δm_b in version A; ΔlogTeff or ΔlogL in version B)

where B_i are cubic B-splines on about 6–8 nodes in x (mass or EEP), and C_j is constant plus linear in [M/H]. A
quadratic term is added only if held-out clusters support it. Outside the calibrated range the correction fades to
zero and is flagged as uncalibrated.

popjax's own tests favor this over a neural network: networks were 5–20× less accurate than its interpolated grid,
with wrong gradients. A network is worth another look only if residuals show structure that splines miss.

### Build up in steps
1. Lower main sequence only, both versions. Compare A with Wang et al. (2025) and B with BRUTUS.
2. Extend both through the giant branch.
3. Add ΔlogL to B.

A step is kept only if it improves clusters left out of the fit.

## 3. Age: building outward from the Sun (follow-up, not this paper)

### What this paper needs
Ages matter here for one reason: around the turnoff, an age error and an isochrone correction look alike. This paper
handles that simply:
- Clusters with independent ages (lithium depletion, eclipsing binaries, oscillations) use them as priors.
- All other ages are free, on the *model's* age scale.
- The correction is reported as reliable only where it does not depend on age. We expect that to include the lower main
  sequence and most of the giant branch, and possibly not the turnoff. The mock test will show where the line falls.

The paper then makes no claim about absolute ages. The rest of this section is kept as the starting point for a
separate absolute-age project, which could use the corrected isochrones.

### Why the Sun is special, and its limits
The Sun is the one star whose age is known precisely (4.57 Gyr, from meteorites) and whose mass, radius, luminosity
and composition are also measured. The limit is that stellar models are *already* tuned to it, through mixing length
and initial helium. Matching the Sun is therefore required but adds little new information. The new leverage comes
from working **differentially**: comparing stars with the Sun so that shared model errors cancel.

The Sun brightens by about 9% per Gyr at its present age (standard approximation). At fixed mass and composition,
0.01 mag in luminosity is therefore about 0.1 Gyr. In practice mass and composition errors dominate.

### An explicit clock correction
Define

`t_true = t_model × [1 + ε(M_TO, [M/H])]`, with `ε = 0` at the Sun

Here M_TO is the mass now leaving the main sequence. **Photometry cannot measure ε**, because each cluster's age is free.
Only independent age anchors constrain it. In this paper ε is set to zero.

Its prior is zero at the Sun and widens with distance from the Sun in mass and metallicity. The age error on any
cluster then has a traceable part: how far it is from the Sun, and which anchors lie between.

### The ladder

| Rung | What it adds | Main weakness |
|---|---|---|
| 0. Sun | ε = 0; ΔTeff and ΔlogL must vanish at 1 M☉, solar composition, 4.57 Gyr | Already built into the models |
| 1. Solar twins (field) | How L and Teff change with age at 1 M☉; the Sun's own colors, which Gaia cannot observe directly | Ages still use the models, but differentially |
| 2. 18 Sco, 16 Cyg A/B | Oscillations probe the core, so they check rung 1 | Few stars; seismic ages also use models |
| 3. M67 | Near-solar age and composition, and contains solar twins: ties field twins to a whole sequence | Turnoff is ~1.3 M☉, where convective cores start |
| 4. NGC 188, NGC 6791 | Older; NGC 6791 has eclipsing binaries with measured masses and radii | NGC 6791 is metal-rich and helium-enhanced |
| 5. Young clusters | Lithium depletion boundary ages (~20–150 Myr) | A different clock and mass range; not a continuation of the solar one |
| 6. Globular clusters | ~0.8 M☉ turnoffs | Composition, diffusion and distance |

**Published precision at rung 1:** about 0.4–0.8 Gyr per twin from isochrones. [Y/Mg] gives about 0.8 Gyr, but it is
calibrated on those same ages, so it is not independent. For 18 Sco, isochrones give 4.2 Gyr against 3.66 Gyr from
oscillations. For 16 Cyg, 6.4 ± 0.2 against 7.0 ± 0.1 Gyr. The clocks still disagree by about 10–15%.

### Two consequences
- **The ladder has a natural break near 1.2 M☉.** Above it, stars have convective cores, and extra mixing at the core
  edge changes ages in a way the Sun cannot test. Clusters younger than roughly 4–5 Gyr are on the far side. They need
  eclipsing binaries or asteroseismology.
- **Globular clusters may be closer to the Sun than young open clusters are.** Their turnoff stars have radiative
  cores, like the Sun. The step is mostly in composition, not in the type of star.

### A deliberate experiment: solar-mass stars in clusters
Compare each cluster's ~1 M☉ stars, not its turnoff, with the Sun. For near-solar-composition clusters of different
ages this follows a one-solar-mass star through time using nearly solar physics. M67 comes first. Distance, reddening
and abundance errors set the precision, so the mock test should measure how good it can be before we rely on it.

**How it works.** Masses are not needed. Pick cluster stars with the Sun's temperature and composition and measure how
bright they are compared with the Sun. At fixed temperature a star brightens steadily as it ages. Numbers from the
grids on Tempest ([M/H] = 0, 5772 K, M_bol):

| Model | 1 Gyr | 3 Gyr | 5 Gyr | Change from 3 to 5 Gyr | Value at 4.57 Gyr |
|---|---|---|---|---|---|
| MIST v1.2 | 4.912 | 4.842 | 4.758 | 0.084 | 4.778 |
| BaSTI | 4.926 | 4.855 | 4.774 | 0.081 | 4.792 |
| PARSEC (coarse grid) | 4.966 | 4.900 | 4.822 | 0.078 | 4.849 |

- The models disagree on the absolute brightness by up to 0.07 mag (about 1.7 Gyr) but on the *rate* by only ~8%. That
  is the case for working relative to the Sun.
- The rate is about 0.04 mag per Gyr. So 0.01 mag in distance is 0.25 Gyr, 10 K in Teff is 0.4 Gyr, and 0.03 dex in
  [M/H] is 0.8 Gyr. Many stars average down random errors, but not errors shared by the whole cluster.
- If masses are known (eclipsing binaries), the rate at fixed mass is 0.10 mag per Gyr, over twice as strong.
- At [M/H] = 0, 1 M☉ and 4.57 Gyr, MIST gives 5848 K and 1.11 L☉, not the Sun. Part of this is probably that the Sun was
  born slightly more metal-rich than its surface is now. The comparison must match birth composition.

The result is a *relative* age scale tied to the Sun. It is not model-free. Absolute ages could be a project of their
own, and this ladder would be its starting point.

## 4. Degeneracies

| Looks alike | What separates them |
|---|---|
| Correction and age | Clusters of many ages sharing one correction; independent ages as priors |
| Correction and distance | Parallaxes; nearby clusters set the correction |
| ΔTeff and δBC (version B) | Many bands; spectroscopic Teff of members |
| Correction and reddening | Low-reddening clusters first; reddening shifts all stars, the correction varies along the sequence |
| Correction and [M/H] | Spectroscopic abundances with a realistic ~0.05 dex scale error |
| Correction and helium | Eclipsing binaries; leave multiple-population globulars until late |

**Distance sets the order.** For an assumed 10 µas parallax systematic:

| Distance | Example | Error in distance modulus |
|---|---|---|
| 0.5 kpc | nearby open clusters | 0.011 mag |
| 1.8 kpc | M4 | 0.04 mag |
| 4.5 kpc | 47 Tuc | 0.10 mag |
| 10 kpc | typical globular | 0.22 mag |

Nearby open clusters define the correction near solar metallicity. Only the nearest globulars extend it. The DR4
systematic still has to be taken from the DR4 astrometry papers; 10 µas is a placeholder based on EDR3.

### Next step for B: measured masses and luminosities (proposed 2026-12-31)
Cluster photometry says little directly about mass, so B cannot easily tell a wrong luminosity at fixed mass from a star of
another mass on the same isochrone. Stars with measured masses can.
- **Data:** eclipsing binaries, and wide astrometric binaries at low mass. Close eclipsing pairs can be inflated and cooler
  because of magnetic activity.
- **Extra term in the joint fit:** compare each star's mass, luminosity and [Fe/H] with the corrected model at that mass, with its
  age free within limits. Below about 0.7 Msun age hardly matters. Binaries in the fitted clusters share the cluster's age and
  [Fe/H], so they are the best cases.
- **No double counting:** a binary that also sets a cluster's independent age must not enter twice.
- **Conflict to settle:** B keeps the initial masses and ages of the base model. A luminosity change at fixed mass also implies
  different lifetimes, which B ignores.

**Result (2027-01-01, `masses/README.md`):** the stage 1 corrections gave masses 4-9% too high at 0.35-0.85 Msun. The cause was that
companions below 0.46 of the primary's mass were counted as single stars. Including them, and freeing the mass-function and mass-ratio
slopes of each cluster, brings the median error to 0-3% and improves the cluster fits. Stage 1 was redone with this binary model. Stars of about 0.35-0.5 Msun
stay 8-11% too heavy, mostly because of the uncorrected isochrones.
Masses above 0.85 Msun are not tested yet.

### Possible version C: tune the stellar models themselves (idea, 2026-12-31)
Instead of correcting finished isochrones, vary the uncertain inputs of the models and fit a few of them to all clusters at once.
- **Inputs to vary:** mixing length, convective overshoot, helium, atomic diffusion, the surface boundary condition, and spots or
  magnetic inflation for cool dwarfs. MIST is built with the public MESA code, so this is possible in principle.
- **Method:** run small grids to see how each input shifts the isochrones, then fit the input values with priors.
- **Advantage over A and B:** lifetimes change consistently, so it could help with the ages.
- **Limits:** some inputs mimic each other, it needs much more computing, and it cannot fix errors in the color tables, so small color
  terms are still needed. Measured masses and luminosities would help tell the inputs apart.

## 5. Fitting method
- **Structure:** shared parameters in an outer loop, per-cluster parameters in an inner loop. Each cluster's
  contribution can run in parallel.
- **Objective:** star-by-star likelihood + measured priors + a smoothness penalty on the corrections.
- **Solver:** damped Gauss–Newton, with derivatives from JAX.
- **Smoothness:** set by leaving out whole clusters, not by sampling a hyperparameter.
- **Errors:** resample clusters (bootstrap), and compare MIST-based with PARSEC-based results.

Added after the mock test (details in section 7):
- **Weight cap:** a cluster counts as at most 200 stars. The leftover model error is shared by all of a cluster's stars,
  so it does not average down as more are added.
- **[M/H] constraint:** each cluster's [M/H] varies within its measurement error, but the average offset from
  spectroscopy, and its trend with [M/H], are held at 0 ± 0.002 dex.

This gets the main benefit of a hierarchical model, pooling information across clusters, without its machinery.
Written as statistics it is a penalized maximum-likelihood fit.

**Likelihood:** Chronos's, which handles each star in all bands with its own errors, IMF weights, binaries, field stars
and selection limits. It has to be ported to JAX. popjax's binned two-band diagram remains useful as a check.

## 6. What exists and what is missing

| Piece | Have | Need |
|---|---|---|
| Isochrones | popjax MIST v1.2 grid (0.02 dex in age), differentiable | Native EEP per point (initial mass is already stored); the correction layer |
| Color tables | DECam, Gaia EDR3 and 2MASS (MIST v1; `grids/README.md`) | - |
| α-enhancement | v2.5 DECam isochrones on Tempest, not unpacked | v2.5 tracks ([α/Fe] −0.2 to +0.6; listed for download) |
| PARSEC | 0.02 dex grid in Gaia EDR3, 2MASS and DECam, log age 7.41-10.11 (`grids/README.md`) | Log age 10.13, for globulars |
| Likelihood | Chronos (NumPy) | JAX port |
| Open clusters | – | DR4 member lists (Hunt et al. 2026, public) |
| Globulars | EDR3 catalogs and member lists; APOGEE metallicities | DR4 versions |

**Metallicity scale:** corrected APOGEE DR17 giants are the reference, and other surveys are tied to it through shared
clusters. Offsets, trend tests and the cluster list are in `clusters/README.md`.

## 7. Stages

**Stage 0: mock test (go/no-go).** Generate clusters from MIST and fit them with PARSEC plus the correction, so the
right answer is known. Start in DECam bands, where both models are already on disk.
- *Runs:* (a) control, MIST fitted with MIST; (b) no correction; (c) versions A and B, ages free; (d) versions A and B
  with independent ages for a few clusters.
- *Limit:* MIST and PARSEC differ in both temperatures and color tables, so the mock can show that A and B work, but not
  which one real stars prefer. Only stage 1 can answer that.
- *Pass:* the control returns zero correction. In (d), the lower main sequence and RGB differences are recovered
  within errors, and distance bias falls well below the 0.07 mag Chronos found for this mismatch.
- *Learn:* which phases are measurable, how A and B compare, how much of the correction ages absorb, and how many
  independent ages are needed.
- *If (c) fails and (d) works:* continue, limited to anchored regions. *If (d) fails:* rethink the form first.

**Stage 1: about 10 nearby open clusters** in Gaia + 2MASS. This is the real A-versus-B comparison. Candidates: Hyades, Pleiades,
Praesepe, NGC 752, Ruprecht 147, M67. Check against BRUTUS and Wang et al.

**Stage 2: giants.** More open clusters with giant branches, including NGC 188 and NGC 6791, plus APOGEE Teff as a check
on version B.

**Stage 3: low metallicity.** M4, NGC 6397, NGC 6752 and 47 Tuc with α-enhanced models. The horizontal branch stays
out; it depends on mass loss and helium.

**Stage 4: validation.** Predict held-out clusters, then fit a larger globular cluster sample and compare with standard isochrones.

Jobs run on Tempest (`unsafe` partition). Stage 0 should report core-hours before stage 1 is sized.

### Mock test results (2026-12-29)

Code: `mock/`; outputs: `mock/results/`. Each run draws 32 clusters from MIST (300-2000 stars, DECam griz, 10% field, no
binaries) and fits them with PARSEC. Twenty-four clusters set the correction and eight are held out. Eight random sets
per case, 282 core-hours in total. Mean absolute errors for the 64 held-out clusters:

| Case | log age | Distance modulus | [M/H] | lnL per star below the true model |
|---|---|---|---|---|
| Control: MIST fitted with MIST | 0.010 | 0.007 | 0.006 | 0.002 |
| PARSEC, no correction | 0.223 | 0.162 | 0.391 | 1.03 |
| A | 0.077 | 0.035 | 0.136 | 0.14 |
| B | 0.074 | 0.024 | 0.161 | 0.15 |
| A, 6 known ages | 0.060 | 0.036 | 0.134 | 0.15 |
| B, 6 known ages | 0.065 | 0.025 | 0.162 | 0.16 |
| A, [M/H] errors 0.02 dex | 0.056 | 0.029 | 0.088 | 0.16 |
| B, [M/H] errors 0.02 dex | 0.070 | 0.026 | 0.067 | 0.19 |

(lnL column: median over the eight sets.)

- **Both versions work, and neither wins overall.** Ages agree within the noise (A minus B: 0.003 ± 0.006 dex). B gives
  better distances in all 8 sets (by 0.012 ± 0.002 mag). A predicts held-out stars slightly better with tight [M/H]
  (7 of 8 sets). B has a built-in advantage: it shares its color tables with the fake data.
- **[M/H] comes out about 0.16 dex too low**, whatever the starting point. Holding [M/H] near its measured value and
  then releasing it did not help. The likely reason, not proven, is that the smooth correction cannot fully turn PARSEC
  into MIST and a common [M/H] shift makes up part of the difference. Tighter [M/H] reduces the shift but does not
  remove it. See the follow-up below.
- **Known ages:** six (0.03 dex each) reduce A's age error by 0.017 ± 0.007 dex; the gain for B is not significant.
- **Evolutionary phase is not enough.** From the turnoff on, the correction must also depend on turnoff mass (linear and
  quadratic terms; `mock/form_test.py`). A 0.02 mag model error is kept for what no smooth correction removes.
- **Limits:** no binaries, one filter set, one pair of models. The test cannot say which version real stars prefer.

#### Follow-up: [M/H] held at the measured values (2026-12-30)
Cases `A_fix` and `B_fix`: the same clusters, each [M/H] held at its measured value (0.05 dex random error). 16 runs,
76 core-hours. Errors in log age for the 64 held-out clusters:

| Case | Median error | Mean error | Off by > 0.3 dex | Mean without those |
|---|---|---|---|---|
| A, [M/H] free | 0.067 | 0.077 | 0 | 0.077 |
| A, [M/H] held | 0.047 | 0.116 | 4 | 0.060 |
| B, [M/H] free | 0.058 | 0.074 | 1 | 0.070 |
| B, [M/H] held | 0.069 | 0.129 | 4 | 0.073 |
| True model, [M/H] held | 0.011 | 0.068 | not counted (largest 1.83) | - |

- **The common [M/H] shift is gone** (+0.002 dex), and the lower main sequence of the corrected model is much closer to
  the truth at the true parameters (8-9 mmag instead of 29-33).
- **Some clusters fail badly**, mostly old ones fitted as very young, with the real turnoff treated as field stars. The
  true model also fails for some clusters when [M/H] is held, so this comes mainly from giving each cluster no freedom
  to absorb its own measurement error, not from the correction.
- **Conclusion:** do not fix [M/H] cluster by cluster. Let each vary within its measurement error, but require the
  *average* offset of all clusters from their spectroscopic values to be zero. Tested in the next section.
- The average then rests on the zero point of the spectroscopic scale. Tested below.

#### Overnight: getting the ages right (2026-12-30)
Changes, each tested on 4-8 random sets:
1. **Weight cap:** each cluster counts as at most 200 stars (`n200`).
2. **[M/H] constraint:** the average offset from the measured [M/H], and its trend with [M/H], are held at 0 ± 0.002 dex
   (`flat`). Each cluster still varies within its 0.05 dex error.
3. **Known ages:** six training clusters with ages good to 0.03 dex, evenly spaced from young to old (`spread`).

Mean absolute errors for the 64 held-out clusters. All rows use the weight cap; the A and B rows also use the [M/H]
constraint:

| Fake clusters made with | Setup | log age: none | A | B | Distance: none | A | B |
|---|---|---|---|---|---|---|---|
| MIST | no known ages | 0.204 | 0.060 | 0.077 | 0.110 | 0.038 | 0.020 |
| MIST | 6 random known ages | - | 0.050 | 0.074 | - | 0.036 | 0.022 |
| MIST | 6 spread known ages | - | 0.052 | 0.060 | - | 0.038 | 0.022 |
| MIST | spread ages, 60 training clusters | - | 0.054 | 0.058 | - | 0.029 | 0.018 |
| MIST | spread ages, 20-50% binaries | 0.216 | 0.064 | 0.066 | 0.088 | 0.034 | 0.021 |
| MIST | random ages, all measured [M/H] 0.05 dex too high | - | 0.047 | 0.079 | - | 0.038 | 0.023 |
| BaSTI | 6 random known ages | - | 0.033 | 0.064 | - | 0.025 | 0.027 |
| BaSTI | 6 spread known ages | 0.218 | 0.032 | 0.051 | 0.145 | 0.024 | 0.026 |

("None" has no correction, so known ages and the [M/H] constraint do not apply. Fitting with the true model gives 0.005
in age and 0.006 in distance.)

- **A gives better or equal ages in every setup; B gives better distances when MIST is the truth.** With BaSTI as the
  truth, distances are the same. B shares its color tables with the MIST clusters, so BaSTI is the fairer comparison.
- **BaSTI is the independent check.** The method was tuned on the MIST held-out clusters, so those numbers are somewhat
  optimistic. BaSTI was only run afterward, and its errors are not worse.
- **B distorts the age scale:** too old by ~0.09 dex near 200 Myr and too young by ~0.04 dex above ~3 Gyr, even with
  spread known ages. A's trend is about three times weaker.
- **A bias remains with MIST:** A's ages are ~0.03 dex too old on average, and more clusters or known ages do not remove
  it. This is a limit of the form of the correction, not of the amount of data.
- **[M/H]** errors fall from ~0.14-0.16 to 0.03-0.05 dex.
- **Spectroscopic zero point:** a 0.05 dex error moves the median age by only ~0.014 dex.
- **Tried without a clear gain:** a looser size penalty on the correction (`amp`).
- **Rare failures:** A with binaries misses 4 of 64 ages by more than 0.15 dex (2 by more than 0.3); B misses 8 (1).

**Recommended setup for real clusters:** A as the main version, B as the check; weight cap, [M/H] constraint, and known
ages spread over the full age range.

**Limits:** DECam griz only; fake clusters; field level and binaries follow the same simple form in data and fit; no
rotation, differential reddening, [α/Fe] or horizontal branch; known ages have random errors only. Total for all mock
work: 1,556 core-hours.

### Stage 1 results, six clusters (2026-12-31)

Tables are in `stage1/README.md`. Both versions predict held-out clusters much better than uncorrected isochrones, and tie on that
measure. A does better on held-out ages, mostly because B misses the Pleiades when it has to extrapolate. Neither settles the age
scale: corrected PARSEC and MIST ages still differ by 0.07-0.09 dex, and corrected MIST ages agree less well with the independent
ages than uncorrected ones. **A stays the main version and B the check.** Two things are needed next: more clusters, so that the
youngest and oldest are not extrapolated, and a decision on how strongly the independent ages should count.

### Stage 1 results, 17 clusters with faint companions (2027-01-01, current)
Tables and figures are in `stage1/`. The conclusions of the older fits below hold with the new binary model. A predicts held-out clusters
slightly better than B (by 0.03 in ln L per star with PARSEC and 0.07 with MIST). Ages do not separate them, and neither fixes the age
scale: PARSEC ages stay 0.09-0.11 dex older than MIST ages. Neither predicts bands outside the fitted range. **Recommendation:** keep A as the main version.

### Stage 1 results, 17 clusters, old binary model (2026-12-31)
Tables are in `stage1/README.md`. A and B, now with color-only band terms, still tie on held-out clusters, and neither fixes the age scale.

**Band tests.** Fitted to Gaia only, B does not reliably predict J, H and Ks. Fitted to Gaia and Ks, with values for J and H interpolated
between RP and Ks, A predicts them better with PARSEC and B with MIST. Shifts in Teff and L alone do not help in either case. So the
expected advantage of B, one correction for every filter system, is not seen, and the Teff shifts should not be read as real
temperature errors. **Recommendation:** keep A as the main version and fit new bands directly. Measured masses and luminosities (section 4) are
the best way to separate errors in Teff and L from errors in the color tables.

## 8. Relation to other projects
- **SEMA:** its T(τ) results change both the BCs and the surface boundary condition that sets RGB Teff. If ΔTeff on the
  RGB matches what SEMA's structure implies, that part of the correction has a physical cause.
- **Absolute ages:** a possible follow-up, sketched in section 3.
- **Chronos and popjax:** the corrected isochrones feed back into both.

## 9. Prior work
- **BRUTUS** (Speagle et al. 2025, arXiv:2503.02227). ΔTeff and Δradius on MIST v1.2, from six near-solar open clusters
  (NGC 2548, 752, 188, 2632, 2682, 3532). Two slopes in mass, zero above 1 M☉ and damped after the main sequence:
  at 0.5 M☉, about 4.5% cooler and 4.5% larger. The damping scales were set by hand for lack of data. Giants are
  explicitly not addressed.
- **Wang et al. 2025** (arXiv:2411.12987). Polynomials in Gaia color for MIST and PARSEC, from the Hyades, Pleiades and
  Praesepe. No age or metallicity term found in the parts read.
- **An et al. 2007** (astro-ph/0607549). Empirical color–Teff corrections from four nearby clusters. Abstract-level
  reading only.
- **What looks new here:** the giant branch, metallicity dependence measured from data, many clusters fitted jointly,
  and a direct comparison of magnitude and physical corrections. A full ADS search is still needed before claiming any of it.

Age references: solar twins, arXiv:1504.07598, 1806.08014, 2609.15621; [Y/Mg], doi:10.1051/0004-6361/201527848; M67
twins, arXiv:1009.4579, 1011.1276; M67 eclipsing binary, arXiv:2011.08365; NGC 6791, arXiv:1205.4071. These were read
as search summaries, not in full.

## 10. Decisions
**Made (2026-12-29):**
- Try both kinds of correction, magnitudes and Teff/luminosity, and compare them.
- Working name: **Kairos** (kept unless a better one turns up).

**Open:**
1. **Age scope.** It may not belong in this paper. This draft leaves it out (section 3).
