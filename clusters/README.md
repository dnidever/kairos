# Stage 1 cluster data

Data are on Tempest in `/home/group/davidnidever/kairos/clusters/`. Members come from CCATS 26.1 (Gaia DR4).

| Script | Purpose |
|---|---|
| `get_photometry.py`, `check_members.py` | Gaia DR4 and 2MASS data for the six clusters, and checks |
| `add_clusters.py` | The 11 added clusters: members and DR4 values from CCATS, DR3 magnitudes and 2MASS from the NOIRLab Data Lab |
| `get_apogee.py` | APOGEE DR17 parameters for Gaia-selected members of the OCCAM clusters |
| `apogee_trend.py` | [Fe/H] offset with star type, shared by all clusters |
| `apogee_holdout.py` | The same correction tested on clusters left out of it |
| `apogee_cluster_feh.py` | Corrected cluster values: `apogee_cluster_feh.csv` (58 clusters) |
| `get_surveys.py` | APOGEE, GALAH DR4, Gaia-ESO DR5.1 and Gaia DR3 GSP-Spec for members of 6,600 open clusters |
| `metallicity_scale.py` | All surveys fitted together with a free offset per star type (a look at the trends) |
| `trend_test.py`, `trend_choice.py` | Is one offset per survey enough? Shared stars, and clusters left out |
| `cluster_feh.py` | **Final list:** `cluster_feh.csv` (319 clusters) |

## Metallicity scale (2026-12-30)
**Reference:** APOGEE DR17 [Fe/H] of red giants at 4600-5000 K. Offsets of other stars, from 57 clusters:

| Stars | Offset (dex) |
|---|---|
| Giants 3500-4200 / 4200-4600 / 5000-5500 K | -0.064 / -0.021 / +0.002 |
| Dwarfs 5000-5500 / 5500-6000 / 6000-6500 K | -0.005 / +0.016 / +0.003 |
| Dwarfs 4500-5000 / 4000-4500 / 3500-4000 K | -0.023 / -0.087 / -0.127 |
| Dwarfs 6500-7000 K | -0.079 (few stars; diffusion may contribute) |

- **Rule:** use giants (4200-5500 K) and dwarfs (5000-6500 K). Cool dwarfs only if nothing else is available.
- **Left-out clusters:** giants and warm dwarfs agree to 0.025 dex rms (5 clusters), taken as the floor on the errors. The cool
  minus warm dwarf difference falls from -0.063 to -0.003 dex on average (rms 0.070 to 0.033, 7 clusters).
- **Optical check:** Hyades +0.131 (optical +0.146) and Praesepe +0.177 (+0.156). Only two clusters so far.
- **OCCAM's member list was not used** to derive this, because it rejects stars that differ from the cluster mean.

**Limits:** the offsets include diffusion, which lowers surface [Fe/H] near the turnoff, so they are not purely APOGEE's
errors. The cool-dwarf offset is uncertain, varies between clusters (it over-corrects the Pleiades by ~0.035 dex) and
rests on 6-9 clusters near solar metallicity. The correction holds for DR17 only and must be rederived for other releases.

## Other surveys on the APOGEE scale (2026-12-30)
Corrected APOGEE DR17 is the reference; the others are tied to it through shared clusters. We tested whether one offset
per survey is enough, scoring each form by the rms difference from APOGEE in clusters left out of the fit (dex):

| Survey (shared clusters) | One offset | + linear Teff | + linear [Fe/H] | + both | Used |
|---|---|---|---|---|---|
| GALAH (11) | 0.029 | 0.033 | 0.031 | 0.035 | one offset, -0.014 |
| Gaia-ESO giants (17) | 0.055 | **0.037** | 0.063 | 0.047 | +0.021 + 0.173 (Teff-4800)/1000 |
| Gaia-ESO dwarfs (13) | 0.110 | 0.097 | 0.093 | 0.085 | not used |
| Gaia GSP-Spec giants (30) | 0.076 | 0.084 | 0.083 | 0.094 | one offset, -0.014 |
| Gaia GSP-Spec dwarfs (10) | 0.115 | 0.137 | 0.112 | 0.144 | not used |

- **Teff:** APOGEE needs its star-type offsets (above) and Gaia-ESO giants need a slope (gain 0.017 +- 0.007). Stars observed
  by both surveys show the same slope independently (+0.125 +- 0.030 per 1000 K).
- **[Fe/H]:** no significant slope against APOGEE for the cluster means: GALAH -0.07 +- 0.06, Gaia-ESO +0.03 +- 0.08, GSP-Spec
  -0.14 +- 0.09 dex per dex. This cannot show a slope that APOGEE itself has.
- **GALAH giants** in common with APOGEE show a slope of +0.083 +- 0.023 per 1000 K, but it does not improve the clusters.
- **Errors:** floors of 0.025 (APOGEE), 0.020 (GALAH, Gaia-ESO giants) and 0.063 dex (GSP-Spec).
- **Result:** 319 clusters, 63 with two or more surveys; 190 have only GSP-Spec. 125 have errors below 0.05 dex and no
  disagreement, 59 of them within 2 kpc with 100 or more members.
- **Look before using:** NGC 2243, NGC 4337 and NGC 6791 disagree between surveys (`agree` = False). Clusters with one survey
  cannot be checked this way. Few shared clusters are below -0.3 dex.
