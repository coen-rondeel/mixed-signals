# R2, first family: circle statistics

Date: 2026-12-04. Baseline: a frozen export of commit `7884c10`; the files of this session are identical at commit `7fd3612`. The family holds the four statistics of values on a circle that the whitening, the metrics, the estimators, the diagnostics and the report call. The wrapped Gaussian of the zoo and the sphere statistics have their own reports, `R02-wrapped-gaussian.md` and `R02-sphere-statistics.md`.

## Scope

| Place | Location |
|---|---|
| Circular standard deviation | `core/samples.py:184-217` |
| Mean resultant length | `core/samples.py:220-246` |
| Circular mean | `core/samples.py:249-287` |
| Representatives about a centre | `core/samples.py:290-311` |
| Shared sum 1 − R̄² | `core/samples.py:364-379` |
| Design text | `DESIGN.md` rows at lines 84, 214 and 232; text at 509 and 551; "Sources by method", lines 951 and 987 |
| Call sites | `transforms/whiten.py:580`; `metrics/moments.py:383-386`, `:414`, `:432`; `metrics/marginal.py:658-667`; `estimators/base.py:275-277`, `:302`; `estimators/gaussian.py:220`; `estimators/gmm.py:499`; `estimators/kde.py:486`; `estimators/knn.py:398`; `diagnostics/_common.py:88`; `diagnostics/chains.py:146-148`; `diagnostics/modes.py:385`; `diagnostics/shape.py:315-316`; `report/corner.py:459`, `:473`, `:680` |

No validation check supports these functions, so the blind recomputation is their main evidence.

## The seven checks

| Method | 1 Code against docstring | 2 Docstring against design | 3 Citation | 4 Numbers | 5 Validity | 6 Assumptions | 7 Call sites |
|---|---|---|---|---|---|---|---|
| `circular_standard_deviation` | agrees; F-030 and F-031 on what it leaves out | agrees | passes | agrees | textbook; F-031 on wide circles | no constants | agree |
| `mean_resultant_length` | agrees | agrees | passes | agrees | textbook | no constants | agree |
| `circular_mean` | agrees | agrees | passes | agrees | textbook | no constants | agree |
| `unwrap_about` | agrees | agrees | passes | agrees | textbook | no constants | agree |

Notes on the table:

- **Check 1.** With weights of sum one, the code forms v = Σw(1 − cos Δφ) and s = Σw sin Δφ from angles measured at the value of largest weight, and 1 − R̄² = 2v − v² − s². The circular standard deviation is √(−ln(1 − (1 − R̄²))) times P/(2π), which is √(−2 ln R̄) in the units of the values. The circular mean is the argument of the same sums, added to the reference value and reduced onto the circle. `unwrap_about` reduces onto [centre − P/2, centre + P/2).
- **Check 3.** Mardia and Jupp (2000) passes the title check for all four functions; reference level 1.
- **Check 7.** Every call passes the period, the lower end and the centre in the documented order and meaning. Calls with a centre of 0 take the shortest signed arc of a difference. The diagnostics convert the width to radians before they compare it with their limit of 1 rad.

## Evidence

Scripts and data: `scripts/review/R02/circle_statistics/` in the developers' workspace (`make_inputs.py`, `inputs.npz`, `cases.json`, `package_side.py`, `package_outputs.json`, `package_experiments.py`, `package_experiments.json`, `compare_truth.py`, and the blind agent's `blind/blind.py`, `blind/blind_outputs.json` and `blind/open_choices.md`), with `scripts/review/R02/build_documentation.py` and `scripts/review/R01/compare_outputs.py`.

**Inputs.** 19 cases of the three statistics: 400 values on the circle [−1, 2) with equal weights, with random weights, with 50 appended samples of zero weight and with log weights shifted by +700 and −800; a batch of shape (2, 3, 100); a wrapped normal centred on the cut, and the same points with whole periods added; widths of 10⁻⁹ next to the upper end and of 10⁻⁷ on a circle that starts at 10⁶; coinciding values; two opposite points; six evenly spaced points; one positive weight; two equal largest weights; a wrapped normal of 2 rad; two opposite clusters; a period of 0.01; integer weights. Four cases of representatives with 699 values, among them values at both ends of the interval and values near 10⁶.

**Fidelity and truth: the package against the blind values**

| Quantity | Values | Worst difference |
|---|---|---|
| R̄, against arithmetic at 50 digits on the stored inputs | 22 in 17 cases | 1.9 × 10⁻¹⁵ relative |
| Circular standard deviation, same | 22 | 5.8 × 10⁻¹⁶ relative |
| Circular mean, same | 22 | 1.4 × 10⁻¹⁶ of a period |
| Representatives, against the blind implementation | 699 | 1.8 × 10⁻¹⁵ absolute |
| Eagerly against `jax.jit` | 23 cases | 4 × 10⁻¹⁶ relative for R̄ and the width; 3 × 10⁻¹⁶ of a period for the mean |
| A row alone against the batch | 6 rows | identical bits |

- Two opposite points have R̄ = 0 exactly. The package returns 0 and +∞, the exact answer.
- Six evenly spaced points have R̄ = 1.0 × 10⁻¹⁶ for the stored floats. The package returns 0 and +∞, and its mean is arbitrary, as the docstring says. A value of R̄ below about 10⁻⁸ is not resolved, because 1 − R̄² then rounds to 1; only exactly symmetric sets reach it.
- Zero-weight padding changes no value. Whole periods added to the values change the width by 2.3 × 10⁻¹⁶ and the mean by 3 × 10⁻¹⁷ of a period.
- On the narrow cases the package keeps full precision. A direct float64 evaluation of the definition loses 13.5 digits at a width of 10⁻⁷ on the circle that starts at 10⁶ and all digits at 10⁻⁹. `scipy.stats.circstd` returns 0 at the width of 10⁻⁹ and 2 × 10⁻⁸ for coinciding values.
- In exact rational arithmetic the representatives agree, except for two values that lie within one rounding step of an end of the interval, where the result is one period from the exact one. A value that already lies inside the interval comes back within 2 × 10⁻¹⁶ of a period, not bit for bit.

**The population claim.** By quadrature of the wrapped density the circular standard deviation of a wrapped normal equals its width to 10⁻³⁰ at 0.05, 0.3, 1, 2 and 3 rad. For other shapes it is a different number: a von Mises distribution with κ = 2 has 0.848 rad against a root mean square angle of 0.874 rad; a uniform arc of half-width 1.5 rad has 0.903 rad against a linear standard deviation of 0.866 rad.

**Finite samples (F-030 and F-031).** The package's `circular_standard_deviation` on 4 000 replicates of equal-weight draws (`package_experiments.py`), mean with its standard error:

| Width (rad) | N = 100 | N = 1 000 | N = 10 000 |
|---|---|---|---|
| 0.1 | 0.0992 ± 0.0001 | 0.1000 ± 0.0000 | 0.1000 ± 0.0000 |
| 0.3 | 0.2970 ± 0.0003 | 0.2999 ± 0.0001 | 0.3000 ± 0.0000 |
| 1 | 0.9938 ± 0.0012 | 0.9993 ± 0.0004 | 0.9998 ± 0.0001 |
| 2 | 1.968 ± 0.004 | 1.997 ± 0.001 | 2.000 ± 0.000 |
| 3 | 2.259 ± 0.004 | 2.708 ± 0.004 | 2.968 ± 0.003 |
| uniform (true value ∞) | 2.263 ± 0.004 | 2.737 ± 0.004 | 3.125 ± 0.003 |

The scatter between realisations is 0.18 to 0.27 rad in the last two rows.

- **Plug-in estimate.** On a narrow circle (width 0.01 rad, 20 000 replicates) the mean squared circular width over the mean unbiased variance of `weighted_covariance` is 0.9000, 0.9500 and 0.9900 at N = 10, 20 and 100, the factor 1 − 1/N. The blind agent measured the bias of the squared width times N as −0.634 ± 0.010 at 1 rad and N = 100, against −(1 − R²) = −0.632 from a second-order expansion. With fixed unequal weights of Kish size 100 at N = 1 000 it found −0.597 ± 0.033 per Kish size; the package gave −0.0111 ± 0.0026 at a Kish size of 77, against −0.0082 with the Kish size and −0.0006 with N. The bias follows the Kish size.
- **Saturation.** On a uniform circle N R̄² follows an exponential distribution with mean one, so the mean of the squared estimate is ln N + 0.577 (Euler's constant). The blind agent measured 5.179, 7.482 and 9.799 against 5.182, 7.485 and 9.788. The estimate therefore reads about √(ln N + 0.58), and a wrapped normal of 3 rad reads the same as a uniform circle at N = 100. For 2 rad at N = 100 the estimate is 1.6% low.
- **Linear statistics about the mean.** Unwrapped about its circular mean, a wrapped normal keeps 99.7% of its linear standard deviation at 1 rad, 94.3% at 1.5 rad and 82.9% at 2 rad; the mass beyond half a period is 0.17%, 3.6% and 11.6%.

**Baseline tests.** `tests/core/test_samples.py`, `test_topology.py`, `tests/zoo/test_distributions.py`, `test_closed_forms.py` and `test_cases.py`: 363 passed on the frozen export, in 44 s.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/core/test_samples.py:237` (width against SciPy) | Independent (`scipy.stats.circstd`) | Equal weights, one wide sample |
| `tests/core/test_samples.py:248`, `:303` (integer weights) | Property | |
| `tests/core/test_samples.py:261` (wrapped normal has its width) | Independent (the generating width) | Relative 0.01 at 200 000 draws, about 6 standard errors |
| `tests/core/test_samples.py:269` (coinciding values) | Exact value | |
| `tests/core/test_samples.py:282` (width of 10⁻⁷) | Independent (`numpy.std`) | The comparison uses the divisor N, as the estimate does |
| `tests/core/test_samples.py:291` (mean against SciPy) | Independent (`scipy.stats.circmean`) | |
| `tests/core/test_samples.py:318` (R̄ from unit vectors) | Independent (NumPy) | |
| `tests/core/test_samples.py:328` (opposite clusters) | Exact value | |
| `tests/core/test_samples.py:335` (narrow mean at the boundary) | Independent (`numpy.mean`) | |
| `tests/core/test_samples.py:343` (representatives) | Property | Five values, none at an end |

No test covers unequal real weights against an independent value, the bias of the estimate or a wide circle.

## Choices that the documentation left open

The blind agent listed 20 points (`blind/open_choices.md`). Those that a reader could decide differently:

- The reference value among tied largest weights (the code takes the first); it changes no value above 4 × 10⁻¹⁶.
- How R̄ is formed from 1 − R̄² near R̄ = 0, where a direct sum gives 6 × 10⁻¹⁷ for two opposite points and the package gives 0.
- What the circular mean returns when it rounds to the upper end of the interval; the code returns the lower end.
- The interval of the representatives is half open, but its ends are not representable, so a value within one rounding step of an end can land on either side.

## Sources

| Source | Opened | Basis |
|---|---|---|
| `mardia2000directional` | No | Title check; SciPy, arithmetic at 50 digits and quadrature confirm every formula |

## Findings

F-030 and F-031 in `review/findings.md`. No error was found: the four functions return the documented numbers, also where a direct evaluation loses its digits.

## Decisions at the checkpoint (2026-12-04)

- F-030: document only. No number of the package changes.
- F-031: the docstring gains the sentence below now. Session R3 measures what the whitening does with a circle that is not resolved, and session R7 what the width ratio and its null do; the developers decide after those numbers whether a warning or another scale is needed.
- The wording below is approved.

## Approved simple fixes

Applied in the session that moves the record into the repository. The change is wording only.

**F-030 and F-031, `core/samples.py`, docstring of `circular_standard_deviation`.** After the sentence "It is zero when all values coincide and grows without bound as R̄ falls to zero." the docstring gains:

> The estimate is the plug-in one: on a narrow circle its square is 1 − Σwᵢ² times the unbiased variance of :func:`weighted_covariance`. In a sample R̄ stays near 1/√N_eff or above, with N_eff the Kish size, because 2 N_eff R̄² follows a χ² distribution with two degrees of freedom on a uniform circle (the Rayleigh test, Mardia and Jupp 2000). A uniform circle therefore reads about √(ln N_eff + 0.58) rad, 2.7 rad at N_eff = 1 000, and a width near or above that value is not resolved.

## Deviations

None in this family.

## Notes for later sessions

- **R3:** the whitening divides a circle by its circular standard deviation. Measure the scale and its scatter for a uniform circle and for unequal sample sizes of the two posteriors (F-031), and whether a warning reaches the user.
- **R7:** the width ratio on circles takes the same estimate. Two uniform circles with N_eff of 1 000 and 10 000 give a ratio of about 0.88 from their sizes alone; measure the row and its null. The widths of circles are plug-in estimates and those of real parameters are unbiased (F-030).
- **R5:** the Rayleigh statistic of `estimators/base.py:302` takes R̄ and the Kish size; on a uniform circle 2 N_eff R̄² has mean 2, as the measurements here confirm (N R̄² of 1.001, 1.001 and 0.986).
- **R14:** the numbers on linear statistics about the mean (99.7% at 1 rad, 94.3% at 1.5 rad) belong to the documented limit of 1 rad of the diagnostics.

## Not done

- The consequences of F-031 for the whitening, the width ratio and their nulls (sessions R3 and R7).

## Cost of the family

One blind agent of about 19 minutes with a script of 84 s; the package side and the finite-sample measurements under one minute of compute; reading of about 200 lines of source, 120 lines of tests, 21 call sites and the design rows.
