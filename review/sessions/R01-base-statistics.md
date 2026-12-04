# R1, second family: base statistics

Date: 2026-12-03. Baseline: a frozen export of commit `7884c10`. The family holds the weighted statistics that every later method calls, with the topology, the parameter space and the random keys. The pilot on the Gaussian KL divergence has its own report; the validation harness follows in `R01-validation-harness.md`.

## Scope

| Place | Location |
|---|---|
| Kish effective sample size | `core/samples.py:118-140` |
| Weighted mean and covariance | `core/samples.py:143-181` |
| Effective size of a set, normalised weights | `core/samples.py:789-805` |
| Range of a given `n_eff` | `core/samples.py:972-1011`, `N_EFF_RELATIVE_TOLERANCE:84` |
| Bounds and sphere checks, reduction onto a circle | `core/topology.py:141-238` |
| Period and axis blocks | `core/space.py:121-126` and `:189-210` |
| Keys | `prng.py` (whole file), `PRNG_IMPLEMENTATION` in `_config.py:47` |
| Precision statements | `_config.py:1-9`, `core/samples.py:42-46` |
| Design text | `DESIGN.md` rows at lines 61, 70, 71, 119, 120, 124, 144, 153, 154 and 184; text at 485, 505, 507, 708 to 712; "Sources by method", lines 918, 985 and 998 to 1000 |
| Call sites | `engines/_common.py:313-340`, `engines/dataspace.py:444-457`, `engines/cost.py:985`, `report/tables.py:640`, `report/sections.py:653` and `:712`, `report/corner.py:159`, `:176`, `:345`, `:450` and `:511` |

The sphere coordinates and the circle statistics of the same files belong to session R2. The containers, readers and index helpers are not methods and are not reviewed.

## The seven checks

| Method | 1 Code against docstring | 2 Docstring against design | 3 Citation | 4 Numbers | 5 Validity | 6 Assumptions | 7 Call sites |
|---|---|---|---|---|---|---|---|
| Kish size | agrees | agrees | passes | agrees | textbook | none | agree |
| Weighted mean and covariance | F-019 | F-019 | passes | agrees | F-019 | none | agree |
| Default and range of `n_eff` | agrees | agrees | passes | agrees | F-020 | tolerance stated | agree |
| Normalised weights | agrees | agrees | none needed | agrees | textbook | none | agree |
| Reduction onto a circle | agrees | no design row | passes | agrees | holds on every input | none | listed only |
| Bounds and sphere checks | agrees | agrees | passes | agrees | not applicable | tolerance stated | agree |
| Period and axis blocks | agrees | agrees | none needed | agrees | not applicable | none | agree |
| Keys | agrees | agrees | passes | agrees | F-021 | none | agree |
| Precision statements | agrees | agrees | passes | agrees | not applicable | none | not applicable |

Notes on the table:

- **Check 3.** All 13 cited entries pass the title check, and the look-up of session R0 matched each of them. No source was opened for this check; every formula is at reference level 1.
- **Check 7, effective size.** The engines read `n_eff` when it is set and the Kish size of the samples with positive weight otherwise (`engines/_common.py:313`). The report shows the same value in its table of inputs. The bandwidth factors of the report and of the estimators take the Kish size also for a set with a given `n_eff`, as the design row on the KDE bandwidth states; session R5 judges that choice.
- **Check 7, reduction onto a circle.** The 16 calls of `wrap` outside `core/` are listed below and left to their sessions; this session compared no argument of them.

## Evidence

Scripts and data: `scripts/review/R01/base_statistics/` in the developers' workspace (`make_inputs.py`, `inputs.npz`, `cases.json`, `build_documentation.py`, `package_side.py`, `package_outputs.json`, `package_experiments.py`, `package_experiments.json`, and the blind agent's `blind/blind.py`, `blind/blind_outputs.json` and `blind/open_choices.md`), with `scripts/review/R01/compare_outputs.py`.

**Inputs.** Log weights of ordinary size, at offsets of +700 and −800, with zero weights, with 37 appended zero weights and in a batch of shape (2, 3, 40). Samples in four parameters with random weights, the same with 50 appended zero-weight copies, a 3 mHz frequency known to 10⁻¹¹ Hz next to a constant column, one and two samples with positive weight, and a batch of shape (2, 3, 100, 2). 41 values on four circles, among them values next to both ends and a circle that starts at 10⁶. 14 key paths from four seeds, with integers against their decimal text, an empty string, a non-ASCII name and seeds from 2³² up. Three parameter spaces, 26 bound and sphere checks and 16 candidate values of `n_eff`.

**Fidelity: the documented quantities, implemented blind, against the package**

| Quantity | Values | Worst difference |
|---|---|---|
| Kish size | 15 | 4 × 10⁻¹⁵ relative |
| Weighted mean and covariance, seven cases | 114 | 4 × 10⁻¹⁵ relative |
| Normalised log weights and weights | 360 | 4 × 10⁻¹⁵ absolute |
| Reduction onto a circle | 41 | identical |
| Root keys and derived keys, words and text | 18 keys | identical |
| Axis blocks, periods and counts of three spaces | 29 | identical |
| Verdicts of the bound, sphere and `n_eff` checks | 42 | identical |

The package gives identical bits eagerly and under `jax.jit` in all 18 comparisons, and for each row alone against the batch in all four.

The blind agent rebuilt the keys from the documentation alone: SHA-256 of the tagged element, the first eight bytes as two big-endian words, two folds per element. Its key for the seed 0 and the path "compare" is the pair of words that `tests/test_prng.py:53` holds as a record, so that record now has an independent origin.

**Truth: the quantities by another route**

| Quantity | Route | Result |
|---|---|---|
| Kish size | The definition in mpmath at 50 digits | Agrees to 1 × 10⁻¹⁵; 3 × 10⁻¹⁴ at log weights near −800, where the exponent of the documented form is near 1 600. Every row lies between 1 and its number of positive weights. |
| Weighted covariance | `numpy.cov` with `aweights` | Agrees to 4 × 10⁻¹⁵ in six cases; both give NaN for one positive weight. |
| Weighted covariance of the 3 mHz column | mpmath at 60 digits | The package errs by 2 × 10⁻¹⁶, `numpy.cov` by 4 × 10⁻¹⁵. The constant column gets exactly zero from the package and 3 × 10⁻³⁰ from `numpy.cov`. |
| Zero-weight padding | Padded against unpadded input | No value changes (Kish size and covariance). |
| Reduction onto a circle | Exact rational arithmetic | Every result lies in [lower, lower + period). Seven inputs differ from the rounded exact value: three tiny negative offsets go to the lower end, as the code comment states; two values within one float64 step of an end go to the lower end; the values ±100 on [−π, π) differ by 6 × 10⁻¹⁶ of a period. |
| Float32 spacing | All powers of two and 2 × 10⁶ random values | 5.96 × 10⁻⁸ to 1.19 × 10⁻⁷ of the magnitude, as stated. At 3 mHz one float32 step is 8 times a width of 3 × 10⁻¹¹ Hz. |
| Sibling keys | 2 000 keys of the paths ("draw", 0) to ("draw", 1999), 1 000 uniform values each | No repeated key; pooled Kolmogorov-Smirnov p = 0.08; correlations of neighbouring streams with mean −0.0007 and standard deviation 0.0318 against 0.0316 for independent streams. |
| Path properties | Direct test on four seeds | Paths compose; 3 differs from "3"; the order of elements matters. |

**Bias of the weighted variance under importance weights (F-019).** One parameter, a standard normal target, a normal proposal of the given width, weights of target over proposal, true variance 1. The package's `weighted_covariance` on 100 000 to 400 000 replicates (`package_experiments.py`):

| Proposal width | N | Bias | N × bias | Second-order expansion |
|---|---|---|---|---|
| 1.5 | 20 | +0.0453 ± 0.0004 | +0.91 | +0.86 |
| 1.5 | 50 | +0.0178 ± 0.0004 | +0.89 | +0.86 |
| 1.5 | 200 | +0.0046 ± 0.0002 | +0.92 | +0.86 |
| 0.9 | 20 | −0.0292 ± 0.0006 | −0.58 | −0.63 |
| 0.9 | 50 | −0.0119 ± 0.0006 | −0.59 | −0.63 |
| 0.9 | 200 | −0.0031 ± 0.0004 | −0.63 | −0.63 |

The blind agent measured the first three rows independently (+0.0454, +0.0176 and +0.0043) and +0.0008 ± 0.0001 at N = 1 000. With equal weights, and with fixed weights proportional to 1, 2, ..., N, its estimates lie within 1.8 standard errors of the truth at every N. The expansion is the reviewer's: the bias is (2/N)(σ² E[w²] − E[w²(x − μ)²]), with expectations under the proposal and weights of mean one. It vanishes when the weights do not depend on the values, is positive when the weights are largest near the centre (a wider proposal) and negative when they grow in the tails. At N = 1 000 the bias is below 0.1%, against a standard error of the variance of about 5%.

**Keys and JAX's partitionable flag (F-021).** `package_experiments.py` starts one process with `JAX_THREEFRY_PARTITIONABLE=1`, the default of JAX 0.11.2, and one with 0:

| Quantity | Flag on against flag off |
|---|---|
| `derive_key` and `jax.random.fold_in` | the same key |
| `jax.random.split(key, 200)[7]` | different; with the flag on it equals `jax.random.fold_in(key, 7)` |
| Normal draws, uniform draws and a permutation of one key | different |

The blind agent found the identity of `split` and `fold_in` in 21 of 21 tests with the flag on and in none with it off. The source never calls `jax.random.split` or `jax.random.fold_in` outside `derive_key` (text search), so no key of the package depends on the flag. Every sampled value does. No file of the repository names the flag, and the provenance records the JAX version and the key.

**Range of `n_eff` (F-020).** Thirty samples with log weights i/3 have a Kish size of 6.05. The constructor accepts `n_eff` = 5, 8, 20 and 30. The tools of the package give values at or below the Kish size: `reduce_chains` returns equal weights, and the reweighted size is the Kish size times a ratio of at most one.

**Baseline tests.** `tests/core/test_samples.py`, `test_topology.py`, `test_space.py`, `tests/test_prng.py` and `tests/test_build_validation.py` without its quick build: 275 passed on the frozen export, in 29 s.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/core/test_samples.py:173` (Kish, direct formula) | Independent (NumPy) | |
| `tests/core/test_samples.py:166`, `:181`, `:187` (Kish limits) | Property | |
| `tests/core/test_samples.py:193` (covariance) | Independent (`numpy.cov` with `aweights`) | |
| `tests/core/test_samples.py:216`, `:225` (equal weights, zero weights) | Independent (`numpy.cov`) | |
| `tests/core/test_samples.py:439` (3 mHz mean) | Independent (exact shift) | Mean only; the review adds the variance |
| `tests/core/test_samples.py:588`, `:596` (range of `n_eff`) | The documented rule | No case above the Kish size |
| `tests/core/test_topology.py:159` (`wrap`) | Property | One circle, five values |
| `tests/core/test_space.py:139`, `:146` (axis blocks) | Literal | |
| `tests/test_prng.py:53` (reference values) | A record of the code's own output | Confirmed blind in this session |
| `tests/test_prng.py:60` to `:94` (composition, order, types) | Property | |

No test covers the bias statement of the covariance or the identity of `split` and `fold_in`.

## Choices that the documentation left open

The blind agent listed 39 points (`blind/open_choices.md`). Those that a reader could decide differently:

- A row of weights without a positive weight: the Kish form gives NaN. The constructor rejects such a set for concrete input; inside `jax.jit` the value is NaN.
- The reduction onto a circle states the half-open interval, not what happens to a result that rounds to the upper end. The code moves it to the lower end.
- The order of the two folds of a path element (first word first) and the text of an element (UTF-8, the decimal text of an integer) are not stated; the natural reading reproduces the keys.
- The tolerance of the polar bounds is "relative" without a reference; the code takes the larger magnitude of the range ends.
- "The range of the Kish value" names the range that a Kish size can take, not the Kish size of the given weights: F-020.
- Seeds from 2³² up give distinct keys only with float64 enabled, which the package switches on at import.

## Sources

| Source | Opened | Basis |
|---|---|---|
| `kish1965survey`, `harris2020array`, `chan1983algorithms` | No | Title check; `numpy.cov` and high-precision arithmetic confirm the formulas |
| `salmon2011parallel`, `claessen2013splittable`, `jax2019prng`, `jax2022api`, `nist2015secure` | No | Title check; the keys were rebuilt from the documentation |
| `ieee2019ieee`, `mardia2000directional`, `schuster1985incorporating`, `jones1993simple`, `karnesis2023eryn` | No | Title check |
| Owen (2013), *Monte Carlo theory, methods and examples*, <https://artowen.su.domains/mc/> | Yes, Sections 2.7 and 9.2 | Proposed for F-019; not in the bibliography |

What the opened source states: Section 2.7 treats a weighted mean with self-normalised importance weights as a ratio of means, gives the bias of the ratio in Eq. (2.33) and says "the bias is O(1/n) while the root mean squared error is of order 1/√n"; its end notes say that the bias of a smooth function of means "is typically O(n⁻¹)". Section 9.2, Theorem 9.2, proves that the self-normalised estimate converges to the truth. Chapter 9 does not state the order of the bias itself. The page of the book gives its own entry: Owen, A. B. (2013), with the address as publisher; it calls the text a book in progress.

## Findings

F-019 to F-021 in `review/findings.md`. No error was found: the base statistics return the documented numbers.

## Decisions at the checkpoint (2026-12-03)

- F-019: the sentence is restricted and states the bias, with a verified source. The developers approved the wording below and Owen (2013) as a new bibliography entry.
- F-020: the developers decide after session R6 has measured what the nulls do with an `n_eff` above the Kish size.
- F-021: the module docstring of `prng.py` gains one sentence on `split` and `fold_in` and a clause that names JAX's setting, in the wording below. No code changes; the provenance stays as it is.
- The blind command of the review is corrected (see "Deviations").

## Approved simple fixes

Applied when the work on the nearest-neighbour bias is committed. Each changes wording or the bibliography only.

**F-019, `core/samples.py`, docstring of `weighted_covariance`.** The sentence "It is unbiased for independent samples and reduces to the usual 1/(N − 1) form for equal weights." becomes:

> It is unbiased for independent samples whose weights do not depend on their values, and reduces to the usual 1/(N − 1) form for equal weights. Importance weights depend on the values: the estimate is then consistent, with a bias of order 1/N (Owen 2013, Sections 2.7 and 9.2).

- The reference sections of the function and of the module gain `:cite:t:`owen2013monte``.
- `docs/references.bib` gains the entry `owen2013monte`: Owen, A. B. (2013), *Monte Carlo theory, methods and examples*, with the address <https://artowen.su.domains/mc/> as the author's own entry gives it.
- `DESIGN.md:184` reads: "The reliability-weight covariance of `numpy.cov` with `aweights`, unbiased for weights that do not depend on the sample values and consistent with a bias of order 1/N for importance weights, computed on samples shifted by the sample of largest weight; the package convention for widths". The row "Weighted covariance; shifted-data computation" of "Sources by method" gains "bias under importance weights: Owen (2013)", and the bibliography list of the design gains the entry.

**F-021, `prng.py`, module docstring.** The sentences from "Root keys always use Threefry-2x32" to the end of that paragraph become:

> Root keys always use Threefry-2x32, whatever the process default. Derive every key with :func:`derive_key`: in JAX's default mode ``jax.random.split(key, n)[i]`` equals ``jax.random.fold_in(key, i)``, so a parent key must not be both split and folded. For a fixed key, the values that JAX samplers return may change between JAX releases and with JAX's setting ``jax_threefry_partitionable``, which the package leaves at its default; result provenance records the JAX version next to the key.

## Deviations

- **The blind runs were not isolated.** The shell sets `VIRTUAL_ENV` to the environment of the developers' workspace, in which `mixed_signals` is installed. `uv run --no-project --with ...` therefore ran inside that environment, in the pilot too. Blindness was checked by reading: no blind script imports the package or opens a path of it, and the final run of this family's agent used `env -u VIRTUAL_ENV uv run --no-project --isolated`, with an assertion that the package cannot be found. From now on every blind brief uses the isolated command.
- **Load during a timed run of another session.** Both blind scripts and the package side ran while another session timed a validation check. The developers were told; later runs waited until the machine was free.

## Notes for later sessions

- **R5 and R21:** the bandwidth factor takes the Kish size also for a set with a given `n_eff`.
- **R6:** measure the side size and the rejection rate of a null whose `n_eff` lies above the Kish size (F-020).
- **R7:** the documented limitation that the weighted width ratio was 2.8 standard errors off at 200 samples may be the bias of F-019; compare it with ±0.9/N of the variance.
- **R9, R10, R11 and R17:** `median_bandwidth` (`metrics/kernel.py:166`), `cap_pair` (`metrics/_cap.py:181`) and `sliced_sinkhorn_epsilon` (`metrics/ot/sliced.py:539`) all derive their subsamples from the paths "first" and "second" of the key they receive. Check that the engines pass a different key to each, or that shared draws are documented.
- **R13:** the module docstring of `sigma/uncertainty.py` (line 14) names the path ("pair", i); the code at line 227 uses ("pair", i, side).
- **Sessions that own a validation script:** `scripts/zoo_validation/dataspace.py:434`, `:456` and `:516`, `transport.py:581` and `:2003` call `jax.random.split`, and `reweighting.py:156` calls `jax.random.fold_in`. Check that no parent key is both split and folded.
- **Calls of `wrap` to read with their methods:** `metrics/marginal.py:651`, `:653` and `:753`; `estimators/gaussian.py:147` and `:204`; `zoo/cases.py:953`; `zoo/distributions.py:521`; `dataspace/chart.py:188`; `gw/lisa/transforms.py:291`, `:457`, `:649`, `:650`, `:658` and `:659`; `gw/lisa/sources.py:1398`.

## Not done

- The arguments of the 16 calls of `wrap` (their sessions).
- The sphere coordinates, the circle statistics and `SPHERE_RELATIVE_TOLERANCE` as a constant (session R2); the tolerance was exercised here through the polar check.

## Cost of the family

One blind agent of about nine minutes with a script of 8 s; the package side, the two measurements and the baseline tests together under one minute of compute; reading of about 1 000 lines of source, 400 lines of tests and the design rows.
