# R2, third family: sphere statistics and the von Mises-Fisher sampler

Date: 2026-12-04. Baseline: a frozen export of commit `7884c10`; the files of this session are identical at commit `7fd3612`. The family holds the coordinates of a sphere, the sphere width that the whitening turns into a radius, and the von Mises-Fisher distribution of the zoo with its closed forms. The circle statistics and the wrapped Gaussian have their own reports, `R02-circle-statistics.md` and `R02-wrapped-gaussian.md`.

## Scope

| Place | Location |
|---|---|
| Polar forms and their ranges | `core/topology.py:63-97` |
| Tolerance of the sphere checks | `core/topology.py:51` |
| Coordinates of unit vectors | `core/topology.py:241-262` |
| Unit vectors, area element, range mask | `core/topology.py:265-304` |
| Sphere width | `core/samples.py:314-361` |
| von Mises-Fisher distribution: parameters, draws, log density | `zoo/distributions.py:534-651` |
| Mean resultant length and log-normaliser | `zoo/closed_forms.py:95`, `:1192-1236`, `:1683-1697` |
| Sphere rows of the case `von_mises_fisher` | `zoo/cases.py:1014-1120` |
| Validation check `sphere-width` | `scripts/zoo_validation/transport.py:1823-1904`, `docs/validation.md:1020-1054` |
| Design text | `DESIGN.md` rows at lines 166, 180, 257 and 654; text at 661 and 696; "Sources by method", lines 963 and 989 |
| Call sites | `transforms/whiten.py:594`; `metrics/_embedding.py:57`; `estimators/knn.py:403-408`, `:590`; `zoo/distributions.py:604`, `:634`, `:645`; `zoo/cases.py:1069`, `:1078`; `scripts/zoo_validation/transport.py:1846` |

The KL and Hellinger rows of the zoo case belong to session R9. The calls in `gw/lisa/transforms.py` belong to session R20.

## The seven checks

| Method | 1 Code against docstring | 2 Docstring against design | 3 Citation | 4 Numbers | 5 Validity | 6 Assumptions | 7 Call sites |
|---|---|---|---|---|---|---|---|
| `PolarForm`, `unit_vectors`, `sphere_coordinates` | agrees | agrees | passes | agrees | textbook | tolerance stated | agree |
| `spherical_width` | F-032 | agrees | passes; see "Sources" | agrees | sound for concentrated sets; F-033 | F-034, F-035 | agree |
| Density of `VonMisesFisher` | agrees | agrees | passes | agrees | textbook | none | agree |
| Draws of `VonMisesFisher` | agrees | agrees | passes | agrees | textbook; F-036 | none | agree |
| Resultant length and log-normaliser | agrees | agrees | passes | agrees | textbook; F-036 | threshold without a stated reason (F-036) | agree |
| Sphere rows of `von_mises_fisher` | F-037 | agrees | passes | agrees | not applicable | none | agree |

Notes on the table:

- **Check 1, sphere width.** With weights of sum one and offsets from the point of largest weight u₀, the code forms 1 − R̄² = Σwᵢ‖uᵢ − u₀‖² − ‖Σwᵢ(uᵢ − u₀)‖² and returns √((1 − R̄²)/(1 + R̄)), which is √(1 − R̄). Both identities hold to 5 × 10⁻⁵⁰ in arithmetic at 50 digits.
- **Check 1, sampler.** The distribution function of the cosine w is F(w) = (e^(κw) − e^(−κ))/(e^κ − e^(−κ)). Its inverse is the documented 1 − w = −ln(e^(−2κ) + u(1 − e^(−2κ)))/κ. The draw rotates (√(1 − w²) cos φ, √(1 − w²) sin φ, w) into an orthonormal frame whose third axis is μ.
- **Check 3.** `PolarForm` cites the eryn paper for the priors `SineUniform` and `CosineUniform`. Both classes exist on the pinned branch of eryn (`eryn/priors/analytical.py`) and sample sin β and cos θ, as the docstring says. Session R3 owns the map between those coordinates.
- **Check 5.** The check `sphere-width` supports the function. Its claims measure what the docstring states: the width of von Mises-Fisher samples against √(1 − A(κ)) and against 1/√κ. It draws from the zoo's own sampler and compares with the zoo's own closed form; the blind replication with SciPy's sampler makes the comparison independent.
- **Check 7.** The whitening calls the width once per posterior and takes the root mean square. The embedding and the nearest-neighbour estimator ignore the range mask of `unit_vectors`, so a polar value outside its range counts as the pole.

## Evidence

Scripts and data: `scripts/review/R02/sphere_statistics/` in the developers' workspace (`make_inputs.py`, `inputs.npz`, `cases.json`, `package_side.py`, `package_outputs.json`, `package_experiments.py`, `package_experiments.json`, `width_check_replication.py`, `width_check_replication.json`, `compare_details.py`, and the blind agent's `blind/blind.py`, `blind/blind_outputs.json` and `blind/open_choices.md`); the rerun of the check in `scripts/review/R02/validation/`.

**Inputs.** 126 points for the unit vectors in the four polar forms, with both poles, values outside the range and azimuths outside [0, 2π). 40 Cartesian vectors, with the six axis directions, the azimuth cut and points 10⁻⁹ rad from a pole. 19 cases of the width: 500 points in each of the four forms, random weights, 40 appended points of zero weight, log weights shifted by +700 and −800, a batch of shape (2, 3, 200), sets centred on either pole and on the azimuth cut, uniform points, two clusters 2 rad apart, ties, one positive weight, a set known to 10⁻⁷ rad, coinciding points and two opposite points. Five distributions with κ from 0.01 to 10⁴ in the four forms, with up to two normal axes, and 22 points each. 17 values of κ from 0 to 10⁶. Six sampler cases with κ from 10⁻⁶ to 10⁸ and the 1 000 uniform numbers that the package draws for each key. Seven zoo cases.

**The package against the blind values**

| Quantity | Values | Worst difference |
|---|---|---|
| Unit vectors and log area element inside the range; range mask | 126 points | 1.1 × 10⁻¹⁶; masks identical |
| Azimuth and polar coordinate | 40 vectors in four forms | 1.8 × 10⁻¹⁶ relative |
| Sphere width | 24 | 1.7 × 10⁻¹⁵ relative; 4 × 10⁻¹⁴ on the uniform points |
| Log density | 110 points | 1.4 × 10⁻¹⁴ absolute; −∞ at the same points |
| Mean resultant length | 17 | 6.5 × 10⁻¹⁶ against 50 digits, except 1.0 to 3.7 × 10⁻¹² at κ of 0.01 to 0.011 and 2.8 × 10⁻¹⁴ at 0.05 |
| Log-normaliser | 17 | 3.5 × 10⁻¹⁶ against 50 digits |
| 1 − w of the package's draws against the documented inversion of the same uniform numbers | 6 000 | 4.4 × 10⁻¹⁶ absolute from κ = 1; 1.0 × 10⁻¹⁴ at 0.01; 6.4 × 10⁻¹¹ at 10⁻⁶ |
| Reference rows (centres, mean resultant length, angular shift) | 7 cases | 7.8 × 10⁻¹⁴ |
| Eagerly against `jax.jit` | all of the above | 8.5 × 10⁻¹³ absolute on log densities near 10⁴, rounding elsewhere |
| A row alone against the batch | 6 rows | identical bits |

- The width is the same in the four polar forms to 1.1 × 10⁻¹⁶. Zero-weight padding changes it by 5.6 × 10⁻¹⁷.
- On the set known to 10⁻⁷ rad the package is within 3.4 × 10⁻¹² of the value at 50 digits; a direct float64 evaluation of √(1 − R̄) keeps 1.9 digits.
- The blind log densities agree with `scipy.stats.vonmises_fisher` within 2.5 × 10⁻¹⁴, and the densities in the coordinates of each polar form integrate to 1 within 4 × 10⁻¹⁵ (5.7 × 10⁻¹³ at κ = 10⁴).
- By quadrature at 50 digits, 2π ∫ C(κ) e^(κw) dw = 1 and E[w] = coth κ − 1/κ to 3 × 10⁻⁴⁹ at κ of 0.01, 1, 20 and 400.
- Converted to coordinates and back, the 40 vectors return within 5.8 × 10⁻¹⁶ in latitude and colatitude. In the sine and cosine forms a point 10⁻⁹ rad from a pole returns at the pole, because its height rounds to 1.

**The sampler in distribution.** 200 000 package draws at κ of 0.01, 1, 50 and 10⁴ (`package_experiments.py`):

| Quantity | Result |
|---|---|
| Kolmogorov-Smirnov test of the cosine against F | p of 0.55, 0.71, 0.78 and 0.98 |
| Same for the angle around μ against the uniform distribution | p of 0.37, 0.35, 0.61 and 0.54 |
| Rank correlation of the cosine with the cosine and the sine of that angle | p of 0.28 to 0.57, and one of 0.004 at κ = 1; eight fresh keys gave 0.085 to 0.97 |
| Length of the mean vector against coth κ − 1/κ | within 1.1 standard errors |
| The same key in the four polar forms | the same points within 1 × 10⁻¹³ |

The blind agent's own implementation of the documented sampler and SciPy's sampler gave p of 0.13 to 0.69 and lengths within 1.6 standard errors.

**The claims of the width.**

- 1/κ − (1 − R̄) is 2e^(−2κ)/(1 − e^(−2κ)): 3.16, 2.31, 2.04 and 2.00 times e^(−2κ) at κ of 0.5, 1, 2 and 5 (F-032).
- For a von Mises-Fisher distribution, in the population:

| κ | √(1 − R̄) | 1/√κ | Root mean square of a tangent component | √(E[θ²]/2) |
|---|---|---|---|---|
| 1 | 0.8288 | 1 | 0.5595 | 0.9590 |
| 2 | 0.6802 | 0.7071 | 0.5183 | 0.7539 |
| 10 | 0.3162 | 0.3162 | 0.3000 | 0.3219 |
| 100 | 0.1000 | 0.1000 | 0.0995 | 0.1002 |

- A cloud that is Gaussian in the tangent plane with widths (a, b), mapped onto the sphere, has a width of 0.99998, 0.9891, 0.9852 and 0.9699 times √((a² + b²)/2) at (0.01, 0.01), (0.1, 0.3), (0.3, 0.3) and (0.5, 0.1) rad. A round cloud of width σ reads σ(1 − σ²/6). The two rules agree within 1% up to 0.20 rad, and up to 0.25 rad for a round cloud (F-033).

**Finite samples (F-033).** The package's `spherical_width` on 4 000 replicates of the zoo's draws: the relative bias of the squared width times N is −0.97 ± 0.07 at κ = 100 and −1.03 ± 0.07 at κ = 10 for N = 20, and −1.43 ± 0.05 at κ = 1. The blind agent found a bias of the width of −0.6/N from κ = 10 with SciPy's draws. Uniform points on the sphere read 0.889, 0.952 and 0.985 at N = 20, 100 and 1 000; the width never exceeds 1.

**The check `sphere-width`: vintages.** The docstring holds no number of the check. Measured width with its standard error, 4 000 samples per set:

| κ | Exact | Page (seed 20261117, 24 replicates) | Rerun (seed 20261203, 24 replicates) | Blind, SciPy's sampler (24 replicates) | Review (2 000 replicates) |
|---|---|---|---|---|---|
| 1 | 0.82883 | 0.8297 ± 0.0011 | 0.8309 ± 0.0012 | 0.83038 ± 0.00089 | 0.82889 ± 0.00011 |
| 2 | 0.68021 | 0.67949 ± 0.00078 | 0.68225 ± 0.00096 | 0.67805 ± 0.00094 | 0.68004 ± 0.00011 |
| 5 | 0.44711 | 0.44829 ± 0.00070 | 0.44578 ± 0.00060 | 0.44660 ± 0.00066 | 0.44716 ± 0.00008 |
| 10 | 0.31623 | 0.31571 ± 0.00049 | 0.31596 ± 0.00041 | 0.31626 ± 0.00044 | 0.31616 ± 0.00006 |
| 20 | 0.22361 | 0.22407 ± 0.00030 | 0.22352 ± 0.00036 | 0.22394 ± 0.00038 | 0.22355 ± 0.00004 |
| 50 | 0.14142 | 0.14149 ± 0.00022 | 0.14112 ± 0.00024 | 0.14139 ± 0.00020 | 0.14138 ± 0.00003 |
| 100 | 0.10000 | 0.09982 ± 0.00015 | 0.10018 ± 0.00015 | 0.09994 ± 0.00012 | 0.09999 ± 0.00002 |
| 200 | 0.07071 | 0.070513 ± 0.000096 | 0.07060 ± 0.00011 | 0.07068 ± 0.00015 | 0.07071 ± 0.00001 |
| 400 | 0.05000 | 0.050046 ± 0.000080 | 0.049906 ± 0.000077 | 0.049949 ± 0.000065 | 0.05000 ± 0.00001 |

- Both claims pass in the three runs of 24 replicates. The largest deviation from the exact width is 2.1, 2.2 and 2.3 standard errors.
- With 2 000 replicates the nine means lie within 1.9 standard errors and within 3.2 × 10⁻⁴ of the exact width, relative.
- The tolerance of the first claim, 1% of the exact width, is 5 to 9 standard errors (F-035).
- The page names κ = 400 as the worst case of the first claim. The harness picks the case with the least room to its allowance in absolute units, as its docstring states; by deviation over allowance the worst row of the page is κ = 200, at 0.19.

**Baseline tests.** As for the first family: 363 passed on the frozen export, in 44 s.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/core/test_topology.py:61`, `:122`, `:145` (ranges of the polar forms) | Literal | |
| `tests/core/test_topology.py:168` (round trip of coordinates) | Property | 20 random vectors; no pole, no value outside the range; the area element is not tested here |
| `tests/core/test_samples.py:358` (width against SciPy) | Independent (`scipy.stats.directional_stats`) | Four polar forms, equal weights |
| `tests/core/test_samples.py:370` (integer and zero weights) | Property | |
| `tests/core/test_samples.py:392` (width of zoo draws is 1/√κ) | The zoo's sampler | Relative 0.015 at 50 000 draws, about 5 standard errors |
| `tests/core/test_samples.py:407`, `:422` (coinciding, opposite and narrow sets) | Exact value; independent (tangent offsets) | |
| `tests/zoo/test_distributions.py:259` (integral in every polar form) | Independent (grid integral) | Tests the area elements |
| `tests/zoo/test_distributions.py:272` (log density against SciPy) | Independent (`scipy.stats.vonmises_fisher`) | One κ; it also checks the log-normaliser |
| `tests/zoo/test_distributions.py:288` (draws have the mean resultant length) | The zoo's closed form | That form is tested by quadrature at `tests/zoo/test_closed_forms.py:917` |
| `tests/zoo/test_distributions.py:304`, `:316` (same points in every form; outside the range) | Property | |
| `tests/zoo/test_closed_forms.py:917` (resultant length) | Independent (SciPy quadrature) | Six κ across the switch of the series, relative 10⁻⁹ |
| `tests/zoo/test_closed_forms.py:974` (Hellinger of opposite directions) | The log-normaliser itself | Circular for the log-normaliser |
| `tests/zoo/test_cases.py:733` (shift over the pole) | Literal | |

The survey listed the log-normaliser as without an independent check. The comparison of the log density with SciPy at `tests/zoo/test_distributions.py:272` is one, at κ = 60. No test covers the distribution of the cosine or of the angle of the draws beyond their mean.

## Choices that the documentation left open

The blind agent listed 25 points (`blind/open_choices.md`). Those that a reader could decide differently:

- The unit vector and the area element of a polar value outside its range. The code clips the value, so it returns the pole and the area element of the pole, with the mask false. The docstring states only the mask.
- The area element at an exact pole: ln cos(π/2) is −37.3 in float64, and ln sin(0) is −∞.
- The reference point among tied largest weights (the code takes the first); it changes the width by 1 × 10⁻¹⁶.
- A height beyond ±1 by one rounding step is clipped; the vector is not rescaled.
- The row `angular_shift` for a rotation beyond π is the angle between the centres (F-037).
- The agent did not have the module docstring of `zoo/cases.py`, which gives the unit of that row (see "Deviations").

## Sources

| Source | Opened | Basis |
|---|---|---|
| `fisher1953dispersion` | Yes, pages 295 to 297 (Sections 1.1 and 2.1) | A scan from the archive of the University of Adelaide (<https://hdl.handle.net/2440/15264>), which the developers supplied as `scripts/review/R02/249.pdf` after the archive and the publisher refused automated access |
| `fisher1987statistical` | No | Title check; the documented inversion is the inverse of the distribution function, and the draws pass the tests above |
| `mardia2000directional` | No | Title check; a book, not reachable |
| `karnesis2023eryn` | No | Title check; the two priors were read in the pinned branch of eryn |
| Mardia (2024), "Fisher's Legacy of Directional Statistics, and Beyond to Statistics on Manifolds", arXiv:2405.17919 | Yes, Sections 4 and 5.1 | A review of Fisher (1953), read before the paper itself was at hand; not in the bibliography |

What Fisher (1953) states. The paper numbers no equations, so the places are pages and sections.

- **Density (Section 1.1, page 295).** The frequency density over the unit sphere is taken proportional to e^(κ cos θ), with θ the angular displacement from the true position.
- **Width of a concentrated distribution (page 296).** For large κ the distribution "tends to conform to a two-dimensional isotropic Gaussian distribution in which κ is the invariance, or the reciprocal of the variance, in all directions". This is the docstring's width 1/√κ along each tangent direction, and the sentence of the validation page that cites the paper.
- **Normalising constant (page 296).** "The absolute element of frequency" is df = κ/(2 sinh κ) e^(κ cos θ) sin θ dθ. This is the density of the cosine that the sampler inverts. Divided by the 2π of the longitude it gives the constant κ/(4π sinh κ) per unit area of the docstrings, a form that the paper does not print.
- **Mean direction (page 296).** The estimate of the true direction is the direction of the vector sum of the unit vectors, whose length the paper calls R.
- **Mean resultant length (Section 2.1, page 297).** For a known pole the estimate of κ solves coth k − 1/k = x/N, "the equation of maximum likelihood", with x the sum of the N values of cos θ. Its expectation form is the docstrings' R̄ = coth κ − 1/κ.

Pages 298 to 305 (the distribution of R, the test of significance and the examples) were not read; no docstring of this family rests on them. All three citations of the paper in this family pass against its text.

What the review of Mardia (2024) states. It agrees with the paper: its Eq. (5) gives the constant with respect to the area, which for the sphere is κ/(4π sinh κ); its Eq. (6) quotes Fisher's density of θ; it states that for large κ the pair (√κ θ cos φ, √κ θ sin φ) is an isotropic bivariate normal with unit variances; and its Eq. (14) gives Fisher's estimate for a known pole, which it places in Section 2.1 of the paper.

`spherical_width` is a construction derived by the package, for which the reference rule asks to open the source. What it takes from the sources is R̄ and the mean resultant length of the von Mises-Fisher distribution; the steps of its own (the width √(1 − R̄), half the mean squared chord, the form of 1 − R̄²) are confirmed by the recomputation.

## Documented limitations

| Limitation | Stated at | Number reproduced | Visible to the user | Opinion |
|---|---|---|---|---|
| On wide spheres the width falls below 1/√κ | Second claim of `sphere-width`, `docs/validation.md:1051`; the docstring limits 1/√κ to a concentrated distribution | Yes: 0.830 and 0.961 of 1/√κ at κ = 1 and 2 on the page, 0.831 and 0.965 in the rerun, 0.829 and 0.962 exactly | Yes | Acceptable: the width sets the scale of a sphere, and the chordal rows warn above 0.2 rad |

## Findings

F-032 to F-037 in `review/findings.md`. No error was found: the coordinates, the width, the density, the draws and the closed forms return the documented numbers.

## Decisions at the checkpoint (2026-12-04)

- F-032, F-033, F-034 and F-037: the three wordings below are approved.
- F-035: recorded for the rebuild of the validation page. The tolerance of the first claim becomes 0.1% of the exact width plus the standard errors.
- F-036: record only.
- Sources: Fisher (1953) is read. Automated access to it failed and a review of the paper was read first; the developers then supplied a scan, of which pages 295 to 297 were read.

## Approved simple fixes

Applied in the session that moves the record into the repository. Each changes wording only.

**F-032 and F-034, `core/samples.py`, docstring of `spherical_width`.** The sentence "A von Mises-Fisher distribution of concentration κ has R̄ = coth κ − 1/κ (Fisher 1953), so 1 − R̄ = 1/κ to within e^(−2κ), and the width is 1/√κ, the angular standard deviation along each tangent direction of a concentrated distribution." becomes:

> A von Mises-Fisher distribution of concentration κ has R̄ = coth κ − 1/κ (Fisher 1953), so 1 − R̄ = 1/κ − 2e^(−2κ)/(1 − e^(−2κ)), and the width is 1/√κ, the angular standard deviation along each tangent direction of a concentrated distribution; at κ = 1 it is 0.83 (see :ref:`validation-sphere-width`).

**F-033, same docstring.** After "The width is zero when all points coincide and one when the unit vectors average to zero." the docstring gains:

> The estimate is the plug-in one: for a concentrated set its square reads low by a fraction Σwᵢ² of itself, one over the Kish size. A round cloud of tangent width σ reads σ(1 − σ²/6), 1% low at 0.25 rad.

**F-037, `zoo/cases.py`, docstring of `von_mises_fisher`, argument `shift`.** "Angle of the rotation, in units of the width." becomes:

> Angle of the rotation, in units of the width. The row ``angular_shift`` carries the angle between the two centres, which equals the rotation up to π.

## Deviations

- **The blind brief lacked one docstring.** The documentation file of this family did not hold the module docstring of `zoo/cases.py`, which defines the row `angular_shift` in units of the width. The agent reported the angle in radians; after division by the width the seven rows are identical.
- **One primary source came after the checkpoint.** The checkpoint of this family was held on the recomputation and on a review of Fisher (1953). The paper itself was read afterwards, from the scan that the developers supplied; it confirms the statements that the docstrings take from it and changes no finding.

## Notes for later sessions

- **R3:** the sample width and the rule of the whitening from a Fisher matrix (root of half the trace in the tangent plane) agree within 1% up to 0.20 rad and differ by 3% at widths of (0.5, 0.1) rad (F-033). The width of a bimodal sky is set by the separation of its modes: two clusters 2 rad apart with widths of 0.05 rad read 0.66. Measure what the radius 1/s then does to the rows of each mode.
- **R3:** `PolarForm` states that eryn's `SineUniform` and `CosineUniform` sample sin β and cos θ; both do, inside [−1, 1] reduced by eryn's safety margin.
- **R9 and R10:** the embedding and the nearest-neighbour distances ignore the range mask of `unit_vectors`; a polar value outside its range counts as the pole.
- **R9:** the KL and Hellinger rows of the case `von_mises_fisher` rest on the two closed forms reviewed here, which are exact to rounding from κ = 0.05.
- **R21:** the page names the worst case of a claim by its absolute room; where the allowance scales with the truth, another row can be nearer to its limit in relative terms.
- **Rebuild of the validation page:** the first claim of `sphere-width` takes a tolerance of 0.1% (F-035).

## Not done

- The KL and Hellinger rows of the zoo case (session R9); the calls of the coordinate functions in `gw/lisa/transforms.py` (session R20); the pooling of the width over posteriors and the radius of the sphere (session R3).
- The two books were not read. Of Fisher (1953), pages 298 to 305 were not read.

## Cost of the family

One blind agent of about 18 minutes with a script of 7 s; one web agent of one minute; three pages of Fisher (1953) read from the supplied scan; the package side, the sampler tests, the finite-sample measurements and the replication of the check with 2 000 replicates together under one minute of compute; the full-mode rerun of `sphere-width` took 1.3 s; reading of about 380 lines of source, 200 lines of tests, 80 lines of the validation script and the design rows.
