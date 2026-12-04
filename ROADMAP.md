# GRSl2bgen roadmap

## OWT and bloom detection (beyond Tarasenko et al.)

Not for the current article: the article keeps the Ta2025 classification (spectral angle, without type 5a) and the
superbloom criterion. This section records why visible blooms are missed and how the OWT part could be upgraded.

### Diagnosis (22 Nov 2026)

Test: `grstbx/notebook/case_study/tarasenko/analysis/owt_library_test.py` (outputs in `owt_library_test/`), four
windows of tile 30TWT at 20 m (GRS 3.1.1 L2A): 2021-09-03, 2021-08-14, 2018-07-31, 2019-07-16. "Visible bloom" =
red-edge extent (NDCI > 1/11 on a 3x3 median, Rrs705 > 0.0015, groups >= 9 px). Visual reference: 10 m L1C RGB/ReGB
composites (`analysis/l1c_regb_10m.py`, `/data/satellite/Sentinel-2/l1c_regb_10m/30TWT/index.html`).

1. **The detection gate, not the OWT, misses most blooms.** The paper method detects 8-29 % of the visible red-edge
   area. The missed area fails the superbloom criterion: Rrs705 <= 0.005 (diluted blooms, 68-83 % of the missed area
   in 2021) or Rrs705/Rrs665 <= 1.8 (46-75 % in 2018-2019, e.g. the discoloured water of the Vilaine plume). Only
   6-29 % of it is superbloom assigned to a water type, mostly **5b** (82-87 %) and 4b; 3-10 % is in patches below
   0.04 km2.
2. **The distance is not the lever.** Euclidean distance of area-normalised spectra vs spectral angle (Ta2025):
   same blooms, 4-29 % less detected area, no new bloom (same on the 189-image sample of 21 Nov: 168 vs 186 events,
   `analysis/distance_test/`). Euclidean top-3 + SAM = SAM.
3. **Green blooms have no red edge.** On 2021-09-03, the green swirls offshore of the Loire (107 km2 in the window)
   have a 560 nm peak (560/490 = 1.9) and OC2 chl-a ~8 mg m-3 (background 1.0, diluted bloom margins 7.5), but
   Rrs665-783 ~0 or negative (-0.0006 sr-1 at 740 nm, also in the background: over-correction of the red/NIR by the
   atmospheric correction offshore). No red-edge gate can see them, and the OWT puts them in 4a/4b.
4. **The invRrs library as built is not robust.** 14 invRrs water types + 42 HABLAB bloom spectra (14 species x chl-a
   20/200/600, one moderate background): the species of the detected pixels are unstable (cyanobacteria and "other
   HABLAB species" dominate, L. chlorophorum almost never chosen); without the superbloom gate (log-Rrs Euclidean),
   76-87 % of the bloom-class pixels are outside the visible blooms (turbid plumes classified as blooms). The bloom
   and water spectra were simulated over different backgrounds, so the class competition reflects the background
   (SPM, CDOM) rather than the species.

### Plan

1. **Two stages: detect, then identify.**
   - Detection and intensity of the bloom from continuous indices with spatial coherence, replacing the fixed
     superbloom thresholds: red edge (NDCI or MCI) for dense blooms, blue-green information (560/490 or an OC chl-a
     anomaly relative to the local background) for green and diluted blooms; the refined extent (NDCI growth,
     chl_min) becomes part of this stage.
   - Species identification only on the detected pixels, with a bloom-type library and a confidence (angle, gap to
     the second class), "unidentified bloom" allowed.
2. **Reduce Ta2025 for identification.** Merge the near-identical water types (3a/3b: 2.9 deg, 4a/4b: 1.8 deg); 5a
   already left out; 5b absorbs superbloom pixels (29 % of the missed area on 2019-07-16) but removing it adds false
   cyanobacteria on vegetated shores (paper test): handle it in stage 1 (bottom / shallow mask, see GRSshallowat
   `optically_shallow` flag) rather than by exclusion.
3. **invRrs library v2.**
   - Joint grid simulated with the same model and SRFs: species (HABLAB IOPs) x chl-a (log grid, ~5-600 mg m-3) x
     background (SPM, a_cdom) matching the water types, so that a bloom and a water type are compared on the same
     background.
   - Hierarchical classification: water type (background) first, then bloom species within the matching
     background.
   - Distance with uncertainty: Mahalanobis or likelihood using the ensemble spread
     (`notebook/tarasenko/data/water_types_invRrs_s2_ensemble.nc`, 200 members) and the Rrs uncertainty of GRS, giving
     memberships instead of a hard class.
   - Validation: HABLAB test set (`hablab_invRrs_testset_s2.nc`), training images, REPHY matchups (incl. L. polyedra
     2021-2022, which Ta2025 labels L. chlorophorum).
4. **Atmospheric correction.** Negative Rrs at 665-783 nm offshore (2021-09-03) remove the red edge of moderate
   blooms: check the GRS 3.1.1 red/NIR residual on clear water (GRS roadmap); meanwhile, offset or band weighting in
   the classification.
5. **Evaluation set.** Label bloom / no bloom (and green / red-edge) windows from the 10 m composites and the ReGB
   catalogue (`/data/satellite/Sentinel-2/regb_catalogue/30TWT`), then score each configuration by precision and
   recall per window instead of by eye; extend `owt_library_test.py` to it.

## QAA refit with invRrs (2027)

Full item: S12 of the roadmap of the v1 report (`report/grsl2bgen_v1_report/main.tex`, section Roadmap).

The QAA v6 (`utils.qaa_v6_iops`, `cdom.py`) chains closed-form steps whose coefficients were fitted on the open
ocean: `rrs = Rrs / (0.52 + 1.7 Rrs)` and g0 = 0.089, g1 = 0.1245 at a single geometry, the reference band switched
at Rrs665 = 0.0015 with empirical a(lambda0), the bbp slope eta from rrs443/rrs560, and zeta', xi' of the adg/aphy
split. Symptoms in this version: ill-conditioned CDOM split (S5), Kd490_Lee13 of 0.9 m-1 on the deep sea on some
images (S4), a(443) off by 64 % where the spectrum fits no OWT well (S6).

Plan: keep the QAA structure (closed-form functions, tabulated coefficients, no iterative inversion) and refit
each step on invRrs 1.6.

1. **Training set.** Rrs above the surface, MSI band-integrated, clear to extremely turbid: phytoplankton
   (Bricaud 1998 aphy, HABLAB species), CDOM and detritus with variable slopes, minerals by size distribution and
   refractive index (absorbing sediments included), sea and fresh water, Raman and chlorophyll fluorescence, all
   Sentinel-2 sun and viewing geometries.
2. **Steps refitted.**
   - rrs-u: the invRrs above-water relationship (illumination and water terms, geometry-dependent coefficients),
     so the L2A Rrs is used as it is.
   - Reference band chosen continuously among 560, 665, 705 and 740 nm instead of the 0.0015 switch, with
     a(lambda0) refitted.
   - eta refitted with particle size and mineral fraction.
   - zeta', xi' refitted on the MSI bands, or the split replaced by a two-band least squares including 705 nm.
   - Fluorescence and Raman baseline removed from the red-band steps (biased in blooms).
3. **Parameters and uncertainty.** Coefficients and their covariance in a versioned NetCDF per sensor, read
   through the configuration like the OWT databases; fit residuals and the 6 % model error propagated to a
   per-pixel uncertainty of a, bb, adg443 and Kd (could replace the S5 sensitivity flags).
4. **Evaluation.** Against the full invRrs inversion, the current QAA v6, TELQUEL (IOPs, a_cdom(443) of 174
   events, Kd, Secchi), BIOSOPE clear waters and the Bagré SPM; criteria: error, valid fraction, robustness to
   +/-5e-4 sr-1 on Rrs. Kd490_Lee13, Zsd_Lee15, Zeu_Lee05, Kd_par_Lee05 and adg443_QAAv6Chl inherit the refit
   without renaming, the coefficient version in their attributes.

For the bloom work above: a QAA refitted with the HABLAB species gives a, bb and the background (SPM, CDOM) of
each pixel in closed form, i.e. the background needed by the joint invRrs library (plan item 3).
