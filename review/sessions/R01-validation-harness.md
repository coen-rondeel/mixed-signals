# R1, third family: the validation harness

Date: 2026-12-03. Baseline: a frozen export of commit `7884c10`. The harness decides the verdict of every claim on the validation page, so its pass rules are a construction of the package's own that every later session relies on. This report covers the rules, the build that applies them and the design of the check `effect-recovery`.

## Scope

| Place | Location |
|---|---|
| Critical value of a mean | `scripts/zoo_validation/report.py:46-98` |
| Measurements: mean of replicates, rate, margin | `report.py:176-263` |
| Claims: cases, limits, rates | `report.py:432-763` |
| Empirical p-values, rejection counts, rate measurements | `scripts/zoo_validation/common.py:192-230` |
| Resolution with its leave-one-out error | `common.py:252-318` |
| Dimension counts of a space | `common.py:330-339` |
| Build: seed, quick and full mode, exit status | `scripts/build_validation.py`, `report.py:151-173` and `:839-847` |
| Design of `effect-recovery` | `scripts/zoo_validation/effects.py:77-98` and `:298-784` |
| Design text | `DESIGN.md` row at line 299 and text at line 668; the introduction of `docs/validation.md` |
| Committed results | `docs/validation/results.json` (seed 20261117, full mode, 2026-11-18) |

## The seven checks

| Rule | 1 Code against docstring | 3 Citation | 4 Numbers | 5 Validity | 6 Assumptions |
|---|---|---|---|---|---|
| Critical value (Student t) | agrees; F-025 | F-027 | agrees | holds for normal replicates; F-026 | factor 3 stated |
| Mean of replicates and margin | agrees | F-027 | agrees | sound | none |
| Rate with its binomial error | agrees; F-025 | F-027 | agrees | F-022 | none |
| Claims on cases and limits | agrees | none needed | agrees | sound | tolerances set by each check |
| Rate claims | agrees | F-027 | agrees | F-022 | factor 3 stated |
| Empirical p-values and rejection counts | agrees | owned by session R6 | agrees | levels exact at 99 and 199 draws | none |
| Resolution and its leave-one-out error | agrees; F-025 | F-027 | agrees | sound | none |
| Dimension counts | agrees | none needed | agrees | not applicable | none |
| Build | agrees | none needed | not applicable | F-023 | seed stated on the page |

- **Check 2.** The design has no row on the pass rules. The introduction of the page states them: three standard errors, the Student t quantile for few replicates, and a verdict computed from the run. One mismatch of durations: F-024.
- **Check 7.** The 27 published checks hold 142 claims: 64 on cases within a tolerance, 4 on cases above a reference, 41 that a check evaluates itself, 15 on rates within their levels, 9 on rates at most at a level, 3 on a rate above a level and 6 on a limit. Each session reads the claims of its own checks.

## Evidence

Scripts and data: `scripts/review/R01/validation_harness/` in the developers' workspace (`make_inputs.py`, `inputs.npz`, `cases.json`, `build_documentation.py`, `package_side.py`, `package_outputs.json`, `compare.py`, `page_rate_claims.py`, `page_rate_claims.json`, and the blind agent's `blind/blind.py`, `blind/blind_outputs.json` and `blind/open_choices.md`).

**Fidelity: the documented rules, implemented blind, against the harness**

| Rule | Values | Result |
|---|---|---|
| Critical value at 11 replicate counts | 11 | 2 × 10⁻¹⁴ relative, except one open choice (below) |
| Mean, error and margin of five sets of replicates | 20 | 2 × 10⁻¹⁶ relative |
| Rate and error of five rates | 10 | identical with a level; an open choice without one (below) |
| Verdict and worst case of eight claims on cases, both rules | 32 | identical |
| Verdicts of 12 claims on limits | 12 | identical |
| Verdicts of seven rate claims under three rules | 42 | identical |
| Rejection counts and rates at three levels | 9 | identical |
| Empirical p-values of six replicates with ties | 6 | identical |
| Resolution, ratio and their errors | 20 | 3 × 10⁻¹⁵ relative, with an open choice (below) |
| Dimension counts of three spaces | 6 | identical |

Three places where the blind agent read the documentation differently from the code (F-025):

- `critical_value(1)` returns 3; the agent took the quantile at zero degrees of freedom as infinite. A mean of one replicate has no error, so its margin is zero either way.
- `Measurement.from_rate` without a level divides the shifted rate's variance by the trials; the agent divided by the trials plus two. The errors differ by 0.5 to 2%. The harness uses this error for display only.
- `pooled_resolution` and `resolution_ratio` leave out a replicate whose signal or variance is not finite; the agent let the NaN through and gave the dropped form as its alternative, which matches the code.

**Truth 1: the critical value.** SciPy's Student t quantile at the tail probability of three normal standard errors agrees with the harness to 2 × 10⁻¹⁴. Probability that a correct claim fails the rule "mean within the critical value times its standard error", by Monte Carlo with 2 × 10⁶ repetitions (nominal 0.0027):

| Replicates | Normal, critical value | Normal, factor 3 | Unit exponential, critical value | Unit exponential, factor 3 |
|---|---|---|---|---|
| 3 | 0.0028 | 0.096 | 0.012 | 0.174 |
| 5 | 0.0027 | 0.040 | 0.024 | 0.104 |
| 12 | 0.0027 | 0.012 | 0.024 | 0.047 |
| 60 | 0.0027 | 0.0040 | 0.0094 | 0.0116 |

The factor does what its docstring states for normal replicates. Skewed replicates fail 4 to 9 times more often (F-026), which errs towards a false alarm.

**Truth 2: the rate claims on the page (F-022).** For each of the 27 rate claims, `page_rate_claims.py` recovers the number of replicates from the printed binomial errors and gives, with the exact binomial distribution, the counts that the rule accepts, the probability that an exactly calibrated test fails, and the true rate at which the claim fails with probability 0.5 and 0.9:

| Check | Rule | Replicates | Level | Accepted rejections | Fails when calibrated | Fails half the time at | Fails 9 in 10 at |
|---|---|---|---|---|---|---|---|
| `permutation-uniformity`, `split-half` | within | 120 | 1% | 0 to 4 | 0.0074 | 3.9% | 6.6% |
| | | | 5% | 0 to 13 | 0.0028 | 11.4% | 15.4% |
| | | | 10% | 3 to 21 | 0.0041 | 18.0% | 22.8% |
| `permutation-uniformity`, sliced W2 | within | 10 | 1% | 0 to 1 | 0.0043 | 16% | 34% |
| | | | 5% | 0 to 2 | 0.0115 | 26% | 45% |
| | | | 10% | 0 to 3 | 0.0128 | 36% | 55% |
| `permutation-weights` | within | 70 | 5% | 0 to 8 | 0.0080 | 12.3% | 17.9% |
| `permutation-weights`, width ratio | within | 100 | 5% | 0 to 11 | 0.0043 | 11.6% | 16.1% |
| `permutation-thinned-chains`, `split-half` | at most | 120 | 5% | 0 to 13 | 0.0028 | 11.4% | 15.4% |
| `permutation-thinned-chains` | at most | 300 | 5% | 0 to 26 | 0.0026 | 8.9% | 11.1% |
| `permutation-thinned-chains` | at most 1.5 times | 300 | 5% | 0 to 36 | below 10⁻⁴ | 12.2% | 14.8% |
| `split-chain-kuiper` | within | 300 | 5% | 4 to 26 | 0.0027 | 8.9% | 11.1% |

- The 27 claims rest on 10, 70, 100, 120 or 300 replicates.
- The 15 claims of the kind "within" test 45 levels. A rate that is too low can fail at 12 of them: at none of the 1% levels, at one of the 5% levels (300 replicates) and at 11 of the 10% levels. Elsewhere a test that never rejects passes.
- At the 5% level with 120 replicates, a null that rejects at 11.4% passes half of the time.
- The rule is not a test at 0.27%: an exactly calibrated test fails with probability 0.002 to 0.018, depending on the count.
- The blind agent's table for 100 to 2 000 replicates agrees with these numbers where the counts coincide. At 2 000 replicates the rule accepts 3.6% to 6.4% at the 5% level and fails half of the time at 3.5% and 6.5%.

**Truth 3: exact levels.** With B draws and a continuous statistic under an exchangeable null, the probability of a p-value at or below a level is ⌊level × (B + 1)⌋/(B + 1). It equals the level at 99, 199 and 999 draws, as the docstring states. At the package default of 200 draws it is 0.995%, 4.975% and 9.950%; at 1 000 draws 0.999%, 4.995% and 9.990%. A Monte Carlo of 300 000 repetitions agrees within 2.3 of its standard errors in all 15 cases.

**Truth 4: the leave-one-out error of the resolution.** 400 000 repetitions per count, signals from a normal distribution and null variances with 20% scatter:

| Replicates | Scatter of the estimate | Root mean square of the leave-one-out error | Outside the margin |
|---|---|---|---|
| 8 | 0.628 | 0.633 | 0.00291 |
| 12 | 0.510 | 0.513 | 0.00285 |
| 60 | 0.2269 | 0.2268 | 0.00275 |

The error matches the scatter within 1%, and the share outside the margin lies within 0.0002 of its nominal 0.0027.

**The build (F-023).** 126 of the 142 claims carry the mark "full only": the claims on cases carry it by default. The quick build of the test suite evaluates the other 16: five of `tail-fit`, four of `threshold-basis`, five of `chordal-widths` and one each of `sliced-directions` and `sphere-width`. The verdicts of the 126 come from one full build with one seed. A rerun with the same seed repeats the same random numbers, so it shows that the code reproduces the page and adds no evidence for a claim.

**Design of `effect-recovery`.** Shifted Gaussians in four real parameters, 1 000 samples per set, 12 replicates per shift, shifts 0, 0.2, 0.5, 1 and 2. Each claim tests the mean of the paired difference, σ_eff minus the sample shift of the same replicate, at the shifts 0.5, 1 and 2, with a tolerance of 3% of the shift (6% for KS) plus 3.85 standard errors. The pairing is sound: the sample shift has the true shift as its expectation and scatters by 0.045, which the pairing removes. Each shift draws its sets from its own key, so the shifts are independent. The page says in its text that no claim covers the shift of 0.2 and names the metrics that exceed the tolerance there, so the gap of F-010 is visible to a reader.

**Baseline tests.** The unit tests of the harness in `tests/test_build_validation.py` pass on the frozen export (part of the 275 tests of this session); the quick build of about four minutes was left out.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/test_build_validation.py:243` (critical value) | Literals 235.8 and 19.2 | Confirmed with SciPy here |
| `:174` (rate at a level), `:182` (mean of replicates) | Hand-computed | |
| `:255`, `:326` (rate claims, allowance) | Hand-chosen counts | No count at a boundary |
| `:157`, `:383` (claims on cases) | Hand-computed | |
| `:416`, `:427` (resolution, ratio) | Hand-computed | Three replicates |
| `:264`, `:669` (full-only claims) | Property | |

## Choices that the documentation left open

The blind agent listed 38 points (`blind/open_choices.md`). Beyond the three of F-025:

- A claim "within" on a boundary depends on rounding: an observed 0.47 against 0.5 with a tolerance of 0.03 is not consistent in float64, in the code and in the blind script alike.
- Ties count as exceedances in the p-value (draws at or above the value), which the docstring of the package function states and that of the harness does not.
- "Three binomial errors" for an allowance above one are taken at the bound, as the docstring says; the three counts of a rate claim follow the order of the levels.
- The summary line of the build prints "claims ok" for every claim that did not fail, which in quick mode includes the claims that were not evaluated.

## Sources

| Source | Opened | Basis |
|---|---|---|
| None cited by the harness | | F-027 |
| Wilson (1927); Agresti and Coull (1998); Brown, Cai and DasGupta (2001) | No | Candidates for the binomial rules; each record confirmed in Crossref, content not read |
| Student (1908), "The probable error of a mean" | No | Candidate for the Student t factor; the record was not confirmed in this session |
| `efron1993introduction`, `shao1989general` (in the bibliography) | No | Candidates for the leave-one-out error |

No standard source was found for the rate "shifted by one success and one failure" of a single proportion; the interval of Agresti and Coull adds two of each.

## Findings

F-022 to F-027 in `review/findings.md`. The rules compute what they state. The doubt is about how much the rate claims can show at the replicate counts of the page.

## Decisions at the checkpoint (2026-12-03)

- **Seed of the review.** Full-mode reruns of the review use the seed 20261203, so that each rerun replicates the page instead of repeating it.
- **Calibration.** F-022 is recorded for the rebuild of the page. From session R6 on, the review proposes its own calibration runs of about 2 000 replicates per case, with their durations, on the cheap statistics first.
- **Citations.** The citation rule applies to `scripts/zoo_validation`. F-027 records the gaps; a source enters only after it is verified.

## Approved simple fixes

Approved by the developers on 2026-12-03 and applied when the work on the nearest-neighbour bias is committed. Each changes wording only.

**F-024, `DESIGN.md:299`.** "in about one hour on one CPU" becomes "in about an hour and a half on one CPU", and "a quick mode of about two minutes runs as a test" becomes "a quick mode of about four minutes runs as a test".

**F-025, `scripts/zoo_validation/report.py` and `common.py`.**

- `critical_value`, argument `replicates`: the description gains "Fewer than two replicates give three, because one value has no scatter."
- `Measurement.from_rate`: the clause "and otherwise that of the rate shifted towards one half by one success and one failure, so that a rate of zero still has an error" becomes "and otherwise √(p(1 − p)/trials) at the rate p = (successes + 1)/(trials + 2), which is shifted towards one half by one success and one failure, so that a rate of zero still has an error".
- `pooled_resolution` and `resolution_ratio`: each docstring gains "Replicates whose signal or null variance is not finite are left out."

## Notes for later sessions

- **R6:** the package default of 200 null draws gives levels of 0.995%, 4.975% and 9.950%; 199 draws give them exactly. Give the developers the numbers; the default is theirs to keep or change.
- **R14, R17 and R19:** some checks use 30, 39 or 100 null draws (`diagnostics.py:220`, `:382`, `:707` and `:1825`; `engines.py:1424`; `dataspace.py:163` and `:253`). With B draws no p-value lies below 1/(B + 1), so a rate at a level under that bound is zero by construction. Confirm that no such claim is made.
- **Every session with a rate claim:** read the claim against the table above, and propose a calibration run where the session's own construction depends on it.

## Not done

- No full-mode run of `effect-recovery`. It waits until the work on the nearest-neighbour bias, which changes `scripts/zoo_validation/effects.py`, is committed; it then runs once with the review seed and is kept for sessions R7 to R11.
- The quick build of the test suite (about four minutes).
- The 41 claims that a check evaluates itself, and the tolerances of the claims on cases: each session reads those of its own checks.

## Cost of the family

One blind agent of about eight minutes with a script of 6 s; the package side and the exact binomial table in seconds; reading of about 1 400 lines of the harness, 800 lines of `effects.py` and the committed results.
