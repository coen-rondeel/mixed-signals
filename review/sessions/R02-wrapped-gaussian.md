# R2, second family: the wrapped Gaussian of the zoo

Date: 2026-12-04. Baseline: a frozen export of commit `7884c10`; the files of this session are identical at commit `7fd3612`. The family holds the wrapped Gaussian that the zoo uses for its circle cases, with its density, its draws and its mean resultant length. The circle statistics and the sphere statistics have their own reports, `R02-circle-statistics.md` and `R02-sphere-statistics.md`.

## Scope

| Place | Location |
|---|---|
| Reach of the winding sum | `zoo/distributions.py:69` (`WRAPPING_REACH`) |
| Wrapped Gaussian: parameters, draws, log density | `zoo/distributions.py:450-531` |
| Mean resultant length of a wrapped normal | `zoo/closed_forms.py:989-1019` |
| Circle rows of the case `wrapped_gaussians` | `zoo/cases.py:901-966` |
| Design text | `DESIGN.md` rows at lines 165 and 653; text at 661; "Sources by method", line 987 |
| Call sites | `zoo/cases.py:958` and `:963` |

The marginal rows of the case (Kuiper's V, W1, the Anderson-Darling distance, JS and Hellinger) belong to session R8, and its row `mean_shift` to session R7.

## The seven checks

| Method | 1 Code against docstring | 2 Docstring against design | 3 Citation | 4 Numbers | 5 Validity | 6 Assumptions | 7 Call sites |
|---|---|---|---|---|---|---|---|
| Density of `WrappedGaussian` | F-028 | agrees | passes | agrees on the circle | textbook | reach of 12σ confirmed | agree |
| Draws of `WrappedGaussian` | agrees | agrees | passes | agrees in distribution | textbook | none | agree |
| `wrapped_normal_resultant_length` | agrees | agrees | passes | agrees | textbook | none | agree |
| Circle rows of `wrapped_gaussians` | F-029 | agrees | passes | agrees | not applicable | none | agree |

Notes on the table:

- **Check 1.** The density sums the unwrapped normal over the windings k P for k from −W to W, with W = ⌈12σ/P⌉ + 1 and σ the standard deviation of the circle coordinate. The sum is centred on the point and the mean as given.
- **Check 6.** With the count of the code, the first omitted term lies between e^(−72.1) and e^(−10⁸) of the largest summed term over the points of the circle, also with the other coordinates six standard deviations out at the same time. The statement "below e^(−72)" holds for a mean on the circle.
- **Check 7.** The only construction in the source is the zoo case, which reduces both centres onto the circle first. No test and no validation script builds the class with a mean off the circle.

## Evidence

Scripts and data: `scripts/review/R02/wrapped_gaussian/` in the developers' workspace (`make_inputs.py`, `inputs.npz`, `cases.json`, `package_side.py`, `package_outputs.json`, `compare_samples.py`, `omitted_terms.py`, and the blind agent's `blind/blind.py`, `blind/blind_outputs.json` and `blind/open_choices.md`).

**Inputs.** Eight distributions: one parameter centred on the cut of [0, 2π) with a width of 0.6; two correlated parameters on [−π, π); widths of 3 and of 30 periods; three parameters with the circle on the second axis, a random covariance and the circle [1, 4); a width of 10⁻³; a mean ten periods above the circle and a mean one period above it, both with a width of 0.5. Per distribution 38 to 42 points on the circle (draws, a regular grid, both ends, and other coordinates six standard deviations out), ten points outside it (one period above, two periods below) and a grid of 63 values for the distribution function. Eight pairs of width and period for the mean resultant length, and five zoo cases.

**The package against the blind values**

| Quantity | Result |
|---|---|
| Log density on the circle against the truth (a Fourier series, and a winding sum centred on the nearest image and run to e^(−200)), six distributions with the mean on the circle | within 1.1 × 10⁻¹⁴; 1.4 × 10⁻⁹ on values near −4.5 × 10⁶ for the width of 10⁻³ |
| Points one period above and two periods below the circle, same distributions | equal to the periodic value within 9 × 10⁻¹⁶ |
| Mean ten periods above the circle | the package returns about −5 026 where the truth is about −0.23; largest difference 5.25 × 10³ on the circle |
| Mean one period above the circle | within 9 × 10⁻¹⁶ on the circle; 90 nats off two periods below it |
| Eagerly against `jax.jit` | within 3.6 × 10⁻¹⁵ |
| Integral of the density (blind quadrature of the documented sum) | 1 within 2 × 10⁻¹⁵ for the distributions with the mean on the circle; 0 for the mean ten periods above |
| Marginal of the circle coordinate against the wrapped normal | within 1 × 10⁻¹⁵ |
| `wrapped_normal_resultant_length`, eight pairs | identical |
| Circle rows of five zoo cases | identical |

**Draws.** 200 000 package draws per distribution against the blind distribution function and moments (`compare_samples.py`):

| Quantity | Result |
|---|---|
| Draws inside [lower, lower + P) | all, in the eight distributions |
| Kolmogorov-Smirnov distance on the grid | 0.0000 to 0.0028; the 1% critical value is 0.0036 |
| Moments E[cos k a(θ − μ)], E[sin k a(θ − μ)] for k = 1, 2, 3 and the cross moments with the other coordinates | 51 values, worst 2.65 standard errors, root mean square 0.6 to 1.5 per distribution |
| The worst distribution on 40 fresh keys | mean deviation of 0.24, 0.17 and 0.06 standard errors for k = 1, 2, 3 |

The draws are exact for every mean, also for the mean ten periods above the circle. The blind agent drew the same distributions with NumPy and found the same agreement.

**Moments by quadrature.** The blind agent confirmed R = exp(−½(2πσ/P)²) to 1.2 × 10⁻¹⁶ and the cross moment a Cov(x, θ) R for the correlated cases, and from them the circular standard deviation σ.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/zoo/test_distributions.py:205` (integral of two correlated parameters) | Independent (grid integral) | |
| `tests/zoo/test_distributions.py:221` (width of three periods) | Independent (grid integral) | Also holds the winding count as a record of the rule |
| `tests/zoo/test_distributions.py:231` (periodic density) | Property | One period, mean on the circle |
| `tests/zoo/test_distributions.py:241` (draws) | The zoo's closed form | That form is tested by quadrature at `tests/zoo/test_closed_forms.py:747` |
| `tests/zoo/test_cases.py:708`, `:722` (reference rows) | Literal | A shift across the cut; none beyond half a period |

No test compares the density pointwise with an independent wrapped normal, and none builds a mean off the circle.

## Choices that the documentation left open

The blind agent listed 12 points (`blind/open_choices.md`). Those that a reader could decide differently:

- The number of windings. The docstring gives the reach of 12 standard deviations beyond the circle, not the count. The agent took ⌈12σ/P⌉; the code takes one more. The density differs by 4 × 10⁻¹⁶.
- The density of a point outside the circle. The base class says −∞ outside the support; this class returns the periodic value.
- `wrapped_normal_resultant_length` promises a value in the open interval (0, 1). In float64 it returns exactly 0 for σ/P above about 6.15, where the exponent underflows, and exactly 1 below about 2 × 10⁻⁹. The developers decided on 2026-12-04 to record this here without a finding.
- The agent did not have the module docstring of `zoo/cases.py`, which defines the row `mean_shift` on a circle as the shortest signed arc (see "Deviations").

## Sources

| Source | Opened | Basis |
|---|---|---|
| `mardia2000directional` | No | Title check; the Fourier series and the quadrature confirm the wrapped density and its mean resultant length |

## Findings

F-028 and F-029 in `review/findings.md`. The density and the draws are correct for every case that the package builds.

## Decisions at the checkpoint (2026-12-04)

- F-028: the docstring states the condition now. A later fix session makes the constructor reduce the mean of the circle coordinate onto [lower, lower + P), so that the condition disappears. No number of an existing case changes, because their means lie on the circle.
- F-029: the wording below is approved.
- The edge values of `wrapped_normal_resultant_length` stay a recorded open choice.

## Approved simple fixes

Applied in the session that moves the record into the repository. Each changes wording only.

**F-028, `zoo/distributions.py`, docstring of `WrappedGaussian`.** The sentence "The density sums the unwrapped density over windings k P, for every k whose term matters: the sum reaches 12 standard deviations of the circle coordinate beyond the circle, where a term is below e^(−72) of the largest." becomes:

> The density sums the unwrapped density over windings k P for k from −W to W, with W = ⌈12σ/P⌉ + 1 and σ the standard deviation of the circle coordinate. For a mean and points on the circle the sum reaches 12 standard deviations beyond the circle, where a term is below e^(−72) of the largest, and a point within one period of the circle has the density of its image on it. The sum does not follow a mean that lies off the circle: reduce the mean onto [lower, lower + P) first, as the zoo cases do. Draws are exact for any mean.

**F-029, `zoo/cases.py`, docstring of `wrapped_gaussians`, argument `shift`.** "Shift of the circular mean, in units of σ; the true σ_eff of the circle marginal." becomes:

> Shift of the circular mean, in units of σ; the true σ_eff of the circle marginal while the shift stays below half a period. A larger shift reaches the centre the shorter way round, and the reference rows carry that arc.

## Deviations

- **The blind brief lacked one docstring.** The documentation file of this family did not hold the module docstring of `zoo/cases.py`, which defines the reference rows. The agent therefore listed the short arc of a large shift as an open point; the module docstring states it. F-029 concerns the argument text of the builder, which still calls the shift the true σ_eff without a range.

## Notes for later sessions

- **Fix session:** reduce the mean of the circle coordinate in the constructor of `WrappedGaussian` (F-028), with a test that a mean several periods away gives the density of its image.
- **R7 and R8:** the rows `mean_shift` and the marginal rows of `wrapped_gaussians` take the shorter arc; a shift of 9 at a width of 0.5 rad gives −3.57.
- **R4:** the draws of the class rest on those of `Gaussian`, which that session reviews.

## Not done

- The marginal rows of the case `wrapped_gaussians` (session R8) and its rows `mean_shift` and `mahalanobis_shift` (session R7).

## Cost of the family

One blind agent of about 16 minutes with a script of 13 s; the package side with 1.6 × 10⁶ draws and the two comparison scripts under one minute of compute; reading of about 130 lines of source and 80 lines of tests.
