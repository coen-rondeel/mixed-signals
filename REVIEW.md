# mixed signals: Review

This file holds the protocol of the correctness review of the mathematics and statistics of the package, its sessions and their status. The review checks, per method, that code, documentation and cited sources agree, and that the package's own statistical constructions are valid. Its record lives in `review/`.

## Status

| Session | Status |
|---|---|
| R0 Setup | Done (2026-12-03) |
| R1 Pilot and base statistics | Done (2026-12-03): the pilot, the base statistics and the validation harness. The full-mode run of `effect-recovery` with the review seed followed on 2026-12-04: 16 of 16 claims consistent, as on the page (`review/sessions/R01-effect-recovery.md`) |
| R2 Directional statistics | Done (2026-12-04): circle statistics, the wrapped Gaussian of the zoo, sphere statistics with the von Mises-Fisher sampler; `sphere-width` rerun in full mode with the review seed. Findings F-028 to F-037 |
| Housekeeping | Done (2026-12-04), one session after R2: the record moved into the repository; the ledger was regenerated on the tree of the commit that holds it; `effect-recovery` ran in full mode; the approved simple fixes of R0 and R1 (F-006, F-015, F-016, F-017, F-019, F-021, F-024, F-025) and of R2 (F-028, F-029, F-030, F-031, F-032, F-033, F-034, F-037) were applied, and the status row of `ROADMAP.md` was corrected (F-004, in part) |
| R3 Transforms and whitening | Done (2026-12-04): the transform base, the whitening from samples, the whitening from a Fisher matrix and the eryn coordinate map, each with a blind recomputation. Findings F-038 to F-051. One error (F-044, a Fisher whitening with its centre on a pole) was fixed in the session, in its own commit, by the developers' decision; ten wording fixes were applied |
| R4 to R22 | Open |

## Baseline

- Sessions R0 to R2 read commit `7884c10`, as a frozen export, because other work changed the repository at the time. Findings F-001 to F-037 and the reports of those sessions give line numbers of that commit.
- From session R3 on, each session reads the current commit of the main branch. It confirms a clean tree at its start and states the commit in its report. Its findings give line numbers of that commit, and each section of the findings register names its commit. Decided on 2026-12-04.
- The commit that brought this record into the repository (the housekeeping session of 2026-12-04) follows `7fd3612` and holds the approved simple fixes of R0 to R2. Until session R3 the ledger gave the line numbers of that commit.
- Between `7884c10` and `7fd3612` the work on the bias of the nearest-neighbour estimators changed `sigma/calibration.py`, `sigma/maps.py`, `engines/compare.py`, `engines/cost.py` and `metrics/divergence.py`. Session R10 (kNN) and session R17 (Engines I) review the current state. The housekeeping session compared the code of the 45 rows reviewed in R1 and R2 between `7884c10` and its own tree, with docstrings left out: none changed (`scripts/review/R00/compare_reviewed_code.py`). No ledger row changed its session; the rows `knn_curve`, `curve_lower_bound`, three constants of `sigma/calibration.py` and `_warn_lower_bound` are new, and `knn_kl_curve` with its replicate count is gone.
- Session R3 read commit `49520b8`. Its findings F-038 to F-051 give line numbers of that commit. The fix of F-044 is commit `806df9f`; the commit of the R3 record follows it, holds the wording fixes of the session, and is the tree whose line numbers the ledger gives.
- Evidence scripts (blind recomputations, their inputs, experiment scripts and the scripts that generate the ledger) live in the developers' workspace under `scripts/review/R<nn>/`, outside this repository. Each session report repeats the inputs and the numbers, so the record reads on its own.

## Agreed design

| Topic | Decision |
|---|---|
| Review bar | Fidelity (code, docstring, design text and source agree) plus statistical validity of the package's own constructions. |
| References | Judge from own knowledge and check that the title of each cited source plausibly covers the code. The difficulty of the function decides whether the source itself is opened. |
| Numerics | Independent recomputation outside the package. Nothing is added to the repository. |
| Recomputation author | A blind subagent (Claude Sonnet 5.5, xhigh effort) that sees the documentation only. |
| Reference packages | Allowed in a throwaway uv environment (ArviZ, scikit-learn, POT, statsmodels and similar). |
| Evidence scripts | Kept in the workspace under `scripts/review/R<nn>/`: the blind scripts, their inputs and the experiment scripts behind each finding. |
| Findings | Simple fixes at once, after developer approval. Everything that touches numerics is recorded for a later fix session. |
| Simple fixes | Written by a Claude Opus 5.5 subagent at low effort. The main session reviews every changed line. |
| Main reviewer | Claude Fable 5.2 runs every review session: it reads every line and briefs the subagents. It wrote none of the package's code. |
| Commit trailer | `Implemented-and-tested-by: Claude Fable 5.2 (Anthropic AI)`, the main review session, followed by the developers' trailer. |
| Session split | Method families, bottom-up along the dependency graph, in 23 sessions. Most hold three to four families; five merged sessions hold six to eight. |
| Interaction | A checkpoint with the developers after each method family (about 95 in total). |
| Record | Inside the package repository, committed per review session. |
| Extra scope | GW/LISA transforms; reports and tutorials; test quality (last, lowest priority). |
| Out of scope | Pipeline, CLI, file readers, eryn adapters and priors, except the statistical items listed under "Statistical items in out-of-scope modules". The script `examples/gb_sliced_w2.py` is recorded as not reviewed. |
| Timing | The review runs first; roadmap sessions 19c to 19f follow it. |
| Bibliography | All 161 entries are looked up in public indexes in the setup session, by a Claude Sonnet 5.5 subagent at medium effort. |
| Documented limitations | Verify each number and its visibility to the user, and give an opinion on whether the limitation is acceptable or deserves a remedy. |
| Pilot | The Gaussian KL divergence opens the first review session, through the full protocol. |
| Error in a lower layer | Decided at the checkpoint, per case: fix first or continue. The reviewer's default advice is to fix first when later numbers depend on it. |
| Experiments | Runs estimated under ten minutes of compute start directly. Longer runs, and every full-mode run of a validation check, are proposed first with their estimated duration. |
| Fresh sessions | Every review session starts in a fresh session and reads this file, its ledger rows and the open findings first. |
| Seed of the review | Full-mode reruns use the seed 20261203. A rerun with the seed of the page (20261117) repeats the same random numbers, so it shows only that the code reproduces the page; the review seed makes each rerun a replication. Decided on 2026-12-03. |
| Calibration runs | The rate claims of the page rest on 10 to 300 replicates and accept, at the 5% level with 120 replicates, 0 to 13 rejections. From session R6 on, the review therefore proposes its own calibration runs of about 2 000 replicates per case, with their durations, on the cheap statistics first. Decided on 2026-12-03. |
| Code that a session reads | The current commit of the main branch with a clean tree; the report states the commit. Sessions R0 to R2 read a frozen export of `7884c10`. Decided on 2026-12-04. |
| Citations in the validation scripts | The citation rule of the package applies to `scripts/zoo_validation`. A source enters only after it is verified. Decided on 2026-12-03. |

## The unit of review: one method, seven checks

A method is one row of the method ledger (see "Record in the repository"). For each method the session answers seven questions and records the evidence.

1. **Code against docstring.** Does the code compute what its docstring states, including conventions (natural logarithm or bits, biased or unbiased estimator, tie handling, which dimension a circle or sphere contributes)?
2. **Docstring against design.** Do the docstring, the rows of the decisions table, the "Statistical reporting" text and the "Sources by method" table of `DESIGN.md` say the same thing?
3. **Citation.** Does the title of each cited source plausibly cover the claim? (See "Reference rule" for when the source is opened.)
4. **Numbers.** Does the package reproduce a blind recomputation on the same inputs, and does it give the same number eagerly and under `jax.jit` or `jax.lax.map`? (See "Blind recomputation".)
5. **Validity** (adapted and derived methods only). Is the construction statistically sound in the regime where the package uses it? Which validation check supports it, do the claims of that check measure what the documentation states, and is each tolerance honest? Where no claim covers a regime that the engines reach, run one targeted experiment.
6. **Assumptions on record.** Does every default, threshold and constant state its justification? Do the three vintages of a recorded number agree: the docstring, the validation page of 2026-11-18 and a rerun on today's code?
7. **Call sites.** List every call of the method in `engines/` and `report/`. Do the arguments passed there (dimension, bandwidth, estimator, `pooled`, cap, whitening, log-determinant) match the documentation of the method?

For each test that the session reads, the ledger records the file, the test name and whether it looks circular or loose. The last session only triages these notes.

**Pitfalls of this code base that checks 1 and 4 probe on purpose**

- **Integer results.** Some JAX functions return int32 (for example `jnp.searchsorted`), and JAX divides int32 in float32 even with float64 enabled. The setup session lists these sites.
- **Traced values.** Value checks run only on concrete inputs. Null draws run under `jax.lax.map` and the observed value runs eagerly, so the two can take different branches.
- **Batch axes.** Kernels are mapped over the (B, K, N, D) axes; a statistic must give the same number alone and inside a batch.
- **Log weights.** Weights are natural-log weights, zero-weight samples carry −∞, n_eff defaults to the Kish size, and shorter sets are padded with zero-weight copies. Padding must change no number.
- **Two dimension counts.** D = E + C + 2S and n = E + 2C + 3S are both in use; the sphere radius is 1/s after whitening.
- **Topology.** A circle has a period and a cut; a sphere has a polar form with its own area element; a bounded axis has images.
- **Normalisation conventions.** Divisor N or N − 1 with weights, squared or unsquared distances, one-sided or two-sided p-values.
- **Keys.** Every random draw derives its key from a path of names. Two purposes must not share one path unless the documentation says that they share their draws.

## Reference rule

| Level | Applies to | Action |
|---|---|---|
| 1 | Textbook formulas that the reviewer knows with confidence | Own knowledge plus the title check. |
| 2 | Adapted methods, and any formula with constants, special cases or an equation that the docstring quotes | Own knowledge plus the blind recomputation; open the source when either leaves doubt. |
| 3 | Derived constructions, sources the reviewer does not know well, and every disagreement found by checks 1 to 4 | Open the source and record the equation or section. |

- A source that cannot be reached (a paywalled book or article) is marked "not consulted: not reachable", and the developers are asked for the text when the method is at level 3.
- Each session report lists the sources that were opened and those that were not.
- A citation is never repaired by guessing. A doubtful one becomes a finding.

## Blind recomputation

One blind subagent runs per method family (Claude Sonnet 5.5, xhigh effort). It makes two comparisons possible:

- **Fidelity:** the documented formula, implemented from the documentation alone, against the package.
- **Truth:** the quantity itself, from its definition and by another route (quadrature, Monte Carlo on distributions with known answers, or a third-party package), against the package. This guards against a formula that is wrong in the documentation and in the code alike.

**It receives**
- The documentation of the family as pasted text: module and function docstrings and the matching `DESIGN.md` paragraphs.
- The definition of each quantity (for example KL(p ‖ q) = ∫ p ln(p/q)) and the titles of the cited sources.
- Input arrays in its evidence folder, generated by the main session: an ordinary case; unequal weights; a zero-weight padded copy; a set with a given n_eff; a batch axis; and, for a family that claims circles, spheres or bounds, a wrapped-Gaussian case, a von Mises-Fisher case and a bounded case.

**It may not**
- Open anything inside `mixed-signals/` (source, tests, validation scripts, zoo), or import `mixed_signals`.
- Edit anything outside its evidence folder `scripts/review/R<nn>/<family>/`.

**It runs** its script from that folder with `env -u VIRTUAL_ENV uv run --no-project --isolated --with <packages>`, so the package is absent and both the repository environment and the workspace environment are untouched. The shell of the developers' workspace sets `VIRTUAL_ENV` to an environment in which the package is installed; without `env -u VIRTUAL_ENV` and `--isolated` the script runs inside that environment. The blind runs of the pilot and of the two other families of session R1 did so; their blindness was checked by reading the scripts. From session R2 on, every blind script also asserts at its start that `mixed_signals` cannot be found.

**It returns**
- The numbers and the script.
- Every point where the documentation left a choice open, and the choice it made.

**The main session then**
- Checks the script for forbidden imports and paths.
- Runs the package on the same inputs, eagerly and under `jit`, and compares.
- Resolves each disagreement to one of three causes: an error in the code, a gap or error in the documentation, or a mistake of the agent.
- Records each open choice that the agent reported as an ambiguity finding, since a reader of the documentation faces the same choice.

Methods without any validation check get a larger blind budget, because the recomputation is their only evidence: τ, the effective sample size, R-hat and the split-chain KS test; both constructors of the whitening; the two-sample Kuiper statistic and the circle W1 with their maps; the Jacobians of the transforms; all of `gw/lisa/`.

## Findings and fixes

**Classes**

| Class | Meaning | Handling |
|---|---|---|
| Error | The code returns a wrong number, or a statement about its statistics is false. | Record; fix in a later fix session. |
| Validity doubt | A construction may be invalid or weaker than documented. | Record with evidence and options; discuss at the checkpoint. |
| Documentation mismatch | Code and documentation disagree and the intent is clear. | Simple fix when only wording changes. |
| Citation problem | Wrong key, a title that does not cover the claim, wrong metadata, entry not found. | Simple fix when the right source is certain; otherwise record. |
| Ambiguity | The documentation admits more than one reading, or the intent is unclear. | Question to the developers at the checkpoint. |
| Verification gap | No independent check of the method exists. | Collect for the last session. |
| Note | An improvement without an error. | Record. |

Each finding carries: an identifier, the session, the method, file and line, the class, the evidence (what was run and the numbers), a flag "needs developer attention", and a status (open, fixed in session, to fix, accepted, deferred).

**Simple fix: definition.** A change that cannot alter any number that the package returns: the wording of a docstring or Markdown file, a citation key, a bibliography field, a broken cross-reference, a count in a document. Code, defaults, thresholds and expected values of tests are never simple fixes.

**Simple fix: routine**
1. The main session lists the exact edits and shows them at the checkpoint.
2. After approval, one Claude Opus 5.5 subagent at low effort applies the list.
3. The main session diffs every changed line against the list.
4. The repository checks run: `uv run ruff check`, `uv run ruff format --check`, `uv run python scripts/check_style.py`, and the docs build when a docstring or a page changed.
5. Nothing is committed without the developers' approval of that commit.

**Rules that the fixes follow**
- Code comments and commit messages state the reason for a change; they never point at a finding identifier.
- Optimal-transport method choices belong to the developers: the review offers options with measured numbers and does not pick one.
- A changed statistical decision is offered as options with citations and zoo numbers, and enters `DESIGN.md` only after the developers decide.

**Documented limitations.** About 40 biases and approximations are already documented (Appendix B). For each one the owning session:
- checks that the number is reproducible;
- checks that a user meets the statement where it matters (docstring, warning or validation page);
- gives an opinion at the checkpoint on whether the limitation is acceptable for the package's purpose or deserves a remedy, with the evidence.

A wrong or missing statement becomes a finding. A limitation that the developers want remedied becomes a "Validity doubt" entry with options.

**An error in a lower layer.** The checkpoint shows the error and the later sessions that depend on it. The developers decide per case whether a fix session comes first or the review continues with the error noted.

## Checkpoints

After each method family the session stops and shows:

1. A table of the methods and the result of each of the seven checks.
2. The findings, with class and evidence.
3. The documented limitations of the family, with the reviewer's opinion.
4. The proposed simple fixes.
5. The questions that need the developers' judgment (asked with the question tool).
6. The sources opened and not opened.

The session continues with the next family after the developers' answers. The pilot of 2026-12-03 confirmed this format.

## Record in the repository

| File | Content |
|---|---|
| `REVIEW.md` | The protocol of this plan, the session briefs and a status table, in the manner of `ROADMAP.md`. |
| `review/ledger.md` | The method ledger: one row per method with its code location, source type (textbook, wrapped, adapted, derived), docstring keys, design rows, zoo reference value, tests read, validation check, call sites, owning session and review status. |
| `review/findings.md` | The findings register. |
| `review/known-limitations.md` | The documented limitations, their check status and the decision on each. |
| `review/bibliography.md` | The result of the look-up of all bibliography entries. |
| `review/sessions/R<nn>-<name>.md` | One report per session: scope, the seven-check table, evidence with the paths of its scripts, sources opened, questions and answers. |

The record was staged in the developers' workspace during sessions R0 to R2 and moved into the repository on 2026-12-04. `CLAUDE.md` holds a pointer line and `ROADMAP.md` a status note, so that a fresh session finds the review. The pre-commit hooks apply to these files: `scripts/check_style.py` reads every `.md` file (no em-dashes, no emojis) and `ruff format` formats Markdown.

## Sessions

The review has 23 sessions. The order follows the dependency graph, with two corrections from the stress test of the split:

- **The core of the nulls comes before the metrics**, because every recovery check of a metric runs the permutation null, the null subtraction and σ_sig. The checks of the nulls use metrics that are reviewed later; a permutation null is calibrated for any statistic of the two sides, so a miscalibration found in R6 is read again after the session of that metric.
- **A validation check is owned by the session of the function that it supports**, which is not always the script that holds it. Three checks in the engines script never call an engine.

A star marks a check that is not on the validation page yet.

| Session | Method families | Main files | Validation checks |
|---|---|---|---|
| R0 Setup | Record, ledger, cross-checks, bibliography look-up | the record, the ledger and the cross-checks | none |
| R1 Pilot and base statistics | Pilot: Gaussian KL divergence; the validation harness (claim rules, critical values, rejection rates); weighted statistics with topology, space and keys | KL parts of `metrics/moments.py`, `zoo/closed_forms.py` and `sigma/maps.py`; `scripts/zoo_validation/report.py`, `common.py`; `core/samples.py` (Kish size, weighted covariance), `core/topology.py`, `core/space.py`, `prng.py` | `effect-recovery`, run once and kept for R7 to R11 |
| R2 Directional statistics | Circle statistics; sphere statistics with the von Mises-Fisher sampler; wrapped Gaussian sampler | Circle and sphere parts of `core/samples.py` and `core/topology.py`; `WrappedGaussian`, `VonMisesFisher`; resultant lengths and normaliser in the zoo | `sphere-width` |
| R3 Transforms and whitening | Transform base and Jacobians; whitening from samples; whitening from a Fisher matrix; the eryn coordinate map | `transforms/`, `ErynPhysical` in `priors/eryn_container.py` | none |
| R4 Zoo base | Samplers and log densities; quadrature infrastructure; case scaffolding | `zoo/distributions.py` (lines 1 to 449), quadrature parts of `zoo/closed_forms.py`, scaffolding of `zoo/cases.py`, `zoo/_checks.py` | none |
| R5 Density estimators | Covariance factor, circle unwrapping and images; Gaussian density; KDE with bounds; railing score | `estimators/base.py`, `estimators/gaussian.py`, `estimators/kde.py`, `diagnostics/railing.py` | `kde-railing` |
| R6 Nulls core | Null plan and permutation null with its side size; split-half null; p-value and σ_sig; null subtraction and signed dispatcher | `nulls/plan.py`, `nulls/permutation.py`, `nulls/split_half.py`, `sigma/significance.py` (lines 108 to 190), dispatcher of `sigma/maps.py` | `permutation-uniformity`, `permutation-weights`, `split-half` |
| R7 Moment metrics (merged, 8 families) | Gaussian W2; Gaussian Hellinger; mean shift; zoo cases of Gaussians; width ratio and r_eff maps; mixture KL and twisted Gaussian; truncated normal; zoo cases of scaled, banana, mixture and railed sets | `metrics/moments.py`, Gaussian part of `zoo/closed_forms.py`, `zoo/cases.py`, moment maps and `r_eff` in `sigma/maps.py` | moment rows of `effect-recovery`; `width-recovery` |
| R8 Marginal metrics (merged, 6 families) | KS; Kuiper; W1 on lines and circles; Anderson-Darling; KDE-based JS; KDE-based Hellinger with the shared bandwidth | `metrics/marginal.py`, normal, truncated and wrapped forms in `zoo/closed_forms.py`, marginal maps in `sigma/maps.py` | marginal rows of `effect-recovery` |
| R9 Kernel metrics | Chordal embedding; sample cap; MMD and median bandwidth; energy distance with the von Mises-Fisher forms | `metrics/kernel.py`, `metrics/_embedding.py`, `metrics/_cap.py`, MMD and energy maps | `chords-and-arcs`; kernel rows of `effect-recovery` |
| R10 kNN | kNN estimator; kNN KL with its calibration curve; kNN JS; kNN Hellinger | `estimators/knn.py`, `metrics/divergence.py`, `sigma/calibration.py` | `knn-ranks`, `knn-kl-calibration` |
| R11 Optimal transport (merged, 6 families) | Sinkhorn divergence and ε rule; Gaussian Sinkhorn closed form; sliced W2 and its directions; Gaussian sliced W2; sliced Sinkhorn; chordal width limits | `metrics/ot/`, transport part of `zoo/closed_forms.py`, transport maps and width limits in `sigma/maps.py` | `sinkhorn-epsilon`, `sliced-directions`, `gaussian-sliced-w2`, `chordal-widths`; transport rows of `effect-recovery` |
| R12 MCMC | Autocorrelation function and τ; ESS, thinning and chain reduction; split-chain KS and Kuiper; R-hat and chain health on circles | `mcmc/`, `diagnostics/chains.py`, chain logic of `core/chains.py`, AR(1) zoo case | `split-chain-kuiper`, `permutation-thinned-chains` |
| R13 Significance | Tail fit with the generalized Pareto fit; thresholds and verdict; half-sample error; capped effective size with the weighted joint null | `sigma/significance.py` (lines 191 to 367), `sigma/pareto.py`, `sigma/thresholds.py`, `sigma/uncertainty.py`, `subsample_effective_size` | `tail-fit`, `signed-maps`, `threshold-basis`, `half-sample-errors`*, `weighted-joint-null`*, `capped-effective-size`* |
| R14 Diagnostics I | Gaussian surrogates; shape; dependence; rejection subset | `nulls/surrogates.py`, `diagnostics/shape.py`, `diagnostics/dependence.py`, `diagnostics/_common.py`, `rejection_subset` | `surrogate-calibration`, `circle-drift`, `ksg-bananas`, `knn-weights`* |
| R15 Diagnostics II | Gaussian mixture estimator; GMM-BIC and modes; flags and their thresholds | `estimators/gmm.py`, `diagnostics/modes.py`, `diagnostics/flags.py` | `gmm-starts`, `bic-neff`, `mode-counting`, `diagnostic-flags` |
| R16 Reweighting | Pareto k and smoothing; evidence ratio, its error and the reweighted n_eff; engine logic with the eryn log prior | `reweight/`, `engines/reweight.py`, `ErynPrior` in `priors/eryn_container.py` | six reweighting checks* |
| R17 Engines I | `compare`: recipes, defaults and pair order; whitenings in modes A and B; shared null plan, settings and kNN subsets; evaluation of a row | `engines/compare.py`, `engines/_common.py`, `engines/_arguments.py` (lines 1 to 668) | `engine-recovery`* |
| R18 Engines II | `diagnose`: surrogate sizing; dependence input; rows and chain rows; chain reduction and seed use of the pipeline | `engines/diagnose.py`, `engines/_arguments.py` (lines 670 to 934), items of `pipeline/runner.py` | flag part of `engine-recovery`* |
| R19 Data space | Templates and distance matrix; Fisher chart; energy distance from distances; linear-order map and toy signals | `dataspace/`, `generators/`, `engines/dataspace.py`, `zoo/signals.py` | `dataspace-linear`*, `dataspace-linear-order`*, `dataspace-null`* |
| R20 GW/LISA (merged, 8 families) | Frame rotation; epoch shifts; phase combination; conventions and matching; mass pairs; chirp mass and distance; redshift; domain checks and padding | `gw/lisa/` against the SGS conventions document (arXiv:2603.22377v2), whose PDF the developers hold | none |
| R21 Reports and documents (merged, 7 families) | Tables (verdict recomputed outside the engines); figures and corner plots (contour masses, ellipses); report settings; tutorial statements; cross-read of `DESIGN.md`; prose of the validation page; README and the stated C2ST map | `report/tables.py`, `report/figures.py`, `report/corner.py`, `report/sections.py`, `report/folder.py`, `docs/tutorials/`, `DESIGN.md`, `docs/validation.md` | prose of all checks; `costs` recorded only |
| R22 Test quality and close-out | Triage of the test notes; triage of the register with the developers; plan of fix sessions; update of `DESIGN.md` and `ROADMAP.md` | `review/` | none |

**Reruns of the checks.** Each session reruns its own checks in full mode on today's code with `uv run python scripts/build_validation.py --seed 20261203 --only LABEL --output-dir <evidence folder>`, the review seed. At its start the session lists these runs with their durations and asks once. On the page the published checks take 1 to 460 s each; the engine checks take about 31 minutes together, the reweighting checks under one minute and the data-space checks under two.

**Merged sessions.** A merged session that proves too large stops at a family boundary and continues in a new session; the status table records where.

### Statistical items in out-of-scope modules

Each item joins the session of the method that it affects. The rest of these modules is not reviewed.

| Item | Location | Session |
|---|---|---|
| eryn coordinate map and the sign of its log-determinant; bounds, periods and polar forms of the mapped space | `priors/eryn_container.py:224-332, 616-735` | R3 |
| Fisher matrix mapped by a transform at the centre | `engines/_arguments.py:509-534, 564-595` | R3 (rule), R17 and R19 (call sites) |
| Default n_eff of flat files (the Kish size) | `pipeline/config.py:369-407` | R6 |
| Choice of the cold chain; range of β; counts against totals | `core/chains.py:347-395, 424-449` | R12 |
| Denominators of the acceptance and swap rates | `io/eryn_backend.py:127-139` | R12 |
| Pipeline defaults: burn-in 0, thinning by τ | `pipeline/config.py:342-357` | R12 |
| A config threshold keeps the side and tail of its default | `pipeline/runner.py:599-602` | R15 |
| eryn log prior and draws in physical coordinates | `priors/eryn_container.py:399-435` | R16 |
| Recipe table, default metric set, pair order of modes A and B, default whitening, `kuiper_ks` read as `ks` | `engines/_arguments.py:68-164, 398-458, 618-640` | R17 |
| Section defaults of the config, a second copy of the engine defaults | `pipeline/config.py:430-540` | R17, one mechanical comparison |
| One seed passed as the key of all three engines | `pipeline/runner.py:590, 617, 647` | R17 |
| Meaning of null against NaN in a row; `UncertaintyMethod` | `core/result.py:61-63, 162-186` | R17, R13 |
| Chains reduced by the pipeline for `compare` and again inside `diagnose` | `pipeline/runner.py:368-383, 418-425, 586-592` | R18 |
| Readers of burn-in and thinning | `engines/_arguments.py:843-877` | R18 |
| Padding with zero-weight copies; `match_indices` | `gw/lisa/sources.py:757-776, 1335-1433`; `gw/lisa/compare.py:63-108` | R20 |
| Significance level read from the config; ranking of problems by flags | `report/folder.py:264-303` | R21 |
| Verdict and diagnostic effect recomputed outside the engines | `report/tables.py:784-820` | R21 |
| Bandwidth factor, plot subsample, contour masses and Gaussian ellipses of the corner plots | `report/corner.py:142-160, 264-285, 632-693` | R21 |

Recorded as not reviewed: `examples/gb_sliced_w2.py` (it holds constructions of its own that the package does not contain; the developers decide at close-out whether it stays), the timing model of `engines/cost.py`, `io/arrays.py`, `io/files.py`, `io/hdf5.py`, `priors/protocol.py`, `generators/capabilities.py`, `report/writer.py`, `errors.py`, and the placeholders for the classifier test and the flow.

## Session routine

**Start**
1. Read `REVIEW.md`, the ledger rows of the session and the open findings that touch it.
2. Confirm the repository state (commit, clean tree) and run the tests of the session's modules once as a baseline.
3. Propose the full-mode reruns of the session's checks with their durations.
4. Order the method families bottom-up.

**Per family**
1. Read the code and its documentation in full (checks 1 and 2), then the citations (check 3).
2. Generate inputs and start the blind subagent (check 4).
3. For adapted and derived methods: read the claims of the supporting validation check and its script, compare the three vintages of each recorded number, and run a targeted experiment where needed (checks 5 and 6).
4. List the call sites and compare their arguments (check 7).
5. Hold the checkpoint.

**End**
1. Write the session report; update the ledger, the register and the status table.
2. Run the simple-fix routine.
3. Ask for approval of the commit.

## Verification

How to tell that the review does its job:

- **Pilot.** The first review session opens with the Gaussian KL divergence through the full protocol (scope below). It exercises all seven checks, including a zoo truth that calls the function under test. The pilot checkpoint settles the checkpoint format and the cost per method before the remaining families run. The pilot precedes the nulls core on purpose; its report states that its recovery rows rest on null machinery that R6 reviews.
- **Blindness.** Each blind script is read for forbidden imports and paths before its numbers are used.
- **Reproducibility.** Every number in a finding names the script and the command that produced it. The scripts stay in `scripts/review/R<nn>/`; the session report in the repository cites them by path and repeats the inputs and the numbers, so the record reads on its own.
- **No silent change.** `git status` shows only the `review/` files and approved simple fixes; the test suite and the docs build pass at the end of each session that changed a docstring.
- **Coverage.** At close-out every ledger row has a status, and every row without a completed check 4 states why.

## Notes per session from the survey

*From four survey agents; each item is verified when its session reaches it. A spot check of 46 line numbers in six files matched the inventory.*

**Circular or weak truths**
- `zoo/closed_forms.py` (`gaussian_kl`, `gaussian_w2`, `gaussian_hellinger`) delegates to `metrics/moments.py`; `tests/metrics/test_moments.py:133`, `tests/sigma/test_maps.py:44-79` and `tests/metrics/ot/test_sliced.py:381` compare one with the other.
- The JS and Anderson-Darling maps invert the zoo quadrature (`sigma/maps.py:171, 854-879`), and `threshold-basis` uses the same quadrature. Code, zoo value, map and check are then one computation.
- The location and shape split of the Gaussian Hellinger distance, the multi-dimensional shape term of `gaussian_sinkhorn` and `von_mises_fisher_log_normaliser` have no independent check.
- ott-jax is the engine and the reference of the Sinkhorn closed form (`tests/zoo/test_closed_forms.py:172`).
- "Record" claims of the validation scripts compare the code with numbers that the same code produced earlier (`significance.py:35,44`, `estimators.py:45-53`, `diagnostics.py:72-74`, `reweighting.py:65`).
- `gw/lisa/_cosmology.py` tabulates astropy's Planck15 and is tested against astropy.
- In-test re-implementations by the same authors: R-hat (`tests/mcmc/test_ess.py:34`), KSG (`tests/diagnostics/test_dependence.py:61`), kNN divergences (`tests/metrics/test_divergence.py:44-75`), Jones-Foster (`tests/estimators/test_kde.py:170-199`).

**Loose, shifted or missing claims**
- `tests/sigma/test_significance.py:201-204`: the band at a true 4σ is [3.1, 3.9] and excludes the truth.
- `tests/sigma/test_uncertainty.py:293` (relative 0.5); `tests/diagnostics/test_shape.py:234` (0.15); statistical bands of 5 standard errors in 20 test files, often from 8 to 20 replicates.
- `permutation-thinned-chains` accepts 1.5 times the level at φ = 0.9.
- 126 of the 142 claims of the page are marked `full_only` and never run in CI (F-023). The survey counted 34, the explicit marks; the claims on cases carry the mark by default.
- The rate claims of the page rest on 10 to 300 replicates (F-022); read every published rejection rate against the table of `review/sessions/R01-validation-harness.md`.
- No recovery claim covers a shift of 0.2σ, where the default threshold sits (`scripts/zoo_validation/effects.py:90-98`).
- `effect-recovery` uses four real parameters only; no recovery claim runs on circles or spheres.
- The `costs` check on the page predates session 14 (`engines/cost.py:40-44`).

**Pointers from session R1** (details in `review/sessions/R01-base-statistics.md` and `R01-validation-harness.md`)
- R5 and R21: the bandwidth factor takes the Kish size also for a set with a given `n_eff`.
- R6: measure a null whose `n_eff` lies above the Kish size (F-020). The default of 200 null draws gives levels of 0.995%, 4.975% and 9.950%; 199 draws give them exactly.
- R7: compare the documented offset of the weighted width ratio at 200 samples with the bias of the weighted variance under importance weights, about ±0.9/N (F-019).
- R9, R10, R11 and R17: `median_bandwidth`, `cap_pair` and `sliced_sinkhorn_epsilon` derive their subsamples from the same path names "first" and "second"; check that the engines pass a different key to each.
- R13: the module docstring of `sigma/uncertainty.py` names the path ("pair", i); the code uses ("pair", i, side).
- R14, R17 and R19: checks with 30, 39 or 100 null draws cannot give a p-value below 1/(draws + 1); confirm that no rate claim sits under that bound.
- Sessions that own a validation script: `dataspace.py`, `transport.py` and `reweighting.py` call `jax.random.split` or `jax.random.fold_in` directly; in JAX 0.11.2 `split(key, n)[i]` equals `fold_in(key, i)`, so no parent key may be both split and folded (F-021).

**Pointers from session R2** (details in `review/sessions/R02-circle-statistics.md`, `R02-wrapped-gaussian.md` and `R02-sphere-statistics.md`)
- R3: the whitening divides a circle by its circular standard deviation, which saturates near √(ln N_eff + 0.58) rad on a circle that is not resolved (F-031). Measure the scale, its scatter and whether a warning reaches the user.
- R3: the sample width of a sphere and the rule of the whitening from a Fisher matrix agree within 1% up to 0.20 rad (F-033). The width of a bimodal sky follows the separation of its modes.
- R5: on a uniform circle 2 N_eff R̄² has mean 2, the basis of the Rayleigh threshold.
- R7: the width ratio on circles compares plug-in widths (F-030) and follows the sample sizes on circles wider than about 2 rad (F-031); measure the row and its null. The rows `mean_shift` of `wrapped_gaussians` take the shorter arc beyond half a period (F-029).
- R9 and R10: the embedding and the nearest-neighbour distances ignore the range mask of `unit_vectors`.
- R14: about its mean, a wrapped normal keeps 99.7% of its linear standard deviation at 1 rad and 94.3% at 1.5 rad.
- R21: the page names the worst case of a claim by its absolute room to the allowance.
- Rebuild of the validation page: the first claim of `sphere-width` takes a tolerance of 0.1% (F-035).
- Fix session: `WrappedGaussian` reduces the mean of its circle coordinate onto the circle (F-028).
- Blind briefs of later sessions: include the module docstring of `zoo/cases.py`, which defines the reference rows; the briefs of R2 lacked it.

**Pointers from session R3** (details in `review/sessions/R03-transform-base.md`, `R03-whitening-samples.md`, `R03-whitening-fisher.md` and `R03-eryn-map.md`)
- R4: `SYMMETRY_TOLERANCE` is 10⁻¹⁰ in `zoo/_checks.py` and in `transforms/whiten.py`, without a stated reason (F-046). Measure the asymmetry of Fisher matrices from numerical derivatives and propose a reason or another value for both.
- R5: a sample exactly on a prior bound can lie one rounding step outside the physical bounds that `ErynPhysical.map_space` gives (F-042). Measure the bounded kernel estimate and the railing score for such a sample.
- R7: on a circle that is not resolved the row `width_ratio` read 1.20 for 1 000 against 10 000 samples, without a warning; the JS and Hellinger rows from kernel estimates carry none either (F-031).
- R9 and R11: a sphere takes one radius, so chordal rows read a move along the narrow axis of an elongated sky low (0.15 to 0.24 at an axis ratio of 10) and follow the mode separation of a sky with several modes (F-050). Measure each chordal row, the Sinkhorn divergence included, and bring options for the design item: whiten the tangent plane of a concentrated sphere, or warn on an elongated one.
- R10: spheres add nothing to the log-determinant of a whitening; a density per unit area of the whitened sphere differs from the density per coordinate by 2 ln s.
- R11: rerun the Sinkhorn numbers of the module docstring of `transforms/whiten.py`, with their part in radians (F-051). In R3 a shift of one width read 0.91 to 0.99 at 2 000 samples.
- R17 and R19: a Fisher matrix that an engine maps through a transform holds at linear order (F-039). With a Fisher whitening, the joint rows of `compare` raise for a centre on a pole; the per-parameter rows run in the flat space, where no centre is checked.
- R19: `FisherChart.from_fisher` has its own treatment of the centre of a sphere; R3 did not read it.
- R20: `map_sample_set` keeps the log weights and moves `log_prior` and `log_q`; R3 tested bijections only.
- Bibliography: the software entry `katz2026eryn` names the eryn branch `feat-jaxpriors` at commit `aae1549` (F-041). Replace it by the released version when eryn releases the branch.
- A `compare` run with the Sinkhorn divergence on two sets of 4 000 samples took 11 minutes; propose such runs first.

**Pointers from the side check of 2026-12-04** (the basis of the default threshold, at the developers' request; evidence in `scripts/review/R03/sources/` of the workspace)
- R8: the design and the docstring of the marginal metrics call nats "the unit of the bilby validation study"; the arXiv version of that study and GWTC-2 state bits (F-052). Read the published version and propose the wording.
- R13: the basis of `SIGMA_EFF_THRESHOLD` was checked. GWTC-2, Appendix A (arXiv:2010.14527v3, page 35 and Eq. A4b) reads: "We use a threshold of 0.007 bit to deem the differences significant, which for a Gaussian corresponds to a 20% shift in the mean, measured in units of one standard deviation." It applies the threshold to one-dimensional marginals of the mass ratio and the effective inspiral spin. By a quadrature outside the package (`js_of_a_shift.py`), a shift of 0.2σ between unit Gaussians has 0.007178 bit, 0.007 bit is a shift of 0.1975σ, and the width ratio of the same divergence is 1.1529 (ln = 0.1423), as the docstring of `sigma/thresholds.py` states. Cohen (1988) was not opened; R13 asks the developers for the passage that sets d = 0.2 as a small effect (Section 2.2.3 by the reviewer's memory).

**Pointers from the rerun of `effect-recovery`** (details in `review/sessions/R01-effect-recovery.md`)
- R8: W1 reads low in two independent builds and at both sample sizes, by about 1.7 to 3.5 in units of 1/(N × shift); the page names it at the shift 0.2 only. Read the W1 map and its subtraction in squares against these numbers.
- R8: KS reads 5.7% and 6.4% high at the shift 0.5, at the edge of the 6% tolerance of its claim, which passes on its standard-error part, and 12% to 15% high at 0.2. The JS and Hellinger rows from kernel estimates read 4% to 6% low at 0.2.
- R11: the Sinkhorn divergence reads 0.25% low at the shift 2 in both builds (8 and 11 standard errors); the empirical sliced W2 reads 0.06% and 0.09% low there.
- R13: at the shift 0.2, where the default threshold sits, 6 of 13 metrics exceed the 3% tolerance of the claims on the page and 4 of 13 in the rerun (F-010).

**Methods without a direct test of their value**
- `diagnostics/modes.py` (dip value), `nulls/plan.py`, `sigma/thresholds.verdict`, `diagnostics/flags.evaluate`, `core/topology.py` (round trip only), `core/samples.subsample_effective_size`.

**Highest-risk derived constructions, by session**
- R1: the pass rules of the harness; the n_eff rules.
- R2: `spherical_width`.
- R3: `Whitening.from_fisher` widths, the pooled widths of circles and spheres, the sign of the eryn log-determinant.
- R5: two-bound Jones-Foster correction, `MINIMUM_SAMPLE_SIZES` recomputed beyond Silverman's table, the Rayleigh test with N_eff, the railing score.
- R6: both side-size formulas, per-set weight normalisation, the null subtraction spaces.
- R7 and R8: every σ_eff and r_eff map, the pooled W2 relation, the Anderson-Darling cut on circles, the shared KDE bandwidth factor and the √(1+f²) factor.
- R9: the V-statistic bias assumed to cancel in the null, chords instead of arcs.
- R10: sphere term of the kNN density, max-norm ball volume, signed Hellinger root, JS subsampling, the run-time KL curve.
- R11: ε rules, the ¼ de-biasing factor, the Beta-mixture closed forms, the width limits.
- R12: thinning ⌈τ − 2ε⌉, n_eff = N/τ_k, τ floor.
- R13: the tail fit with support margin and its floor of 5 excesses, the half-sample correlation factor, both thresholds, `subsample_effective_size`.
- R14: excess-over-Gaussian dependence, surrogate sizing and truncation, `rejection_subset` with max w as bound.
- R15: weighted EM with k-means++ seeding, mode floor and merge rule, every flag threshold.
- R17: null positions built on unwhitened data and reused per whitening; the kNN family's own plan and size scaling; the width-ratio significance on the log scale.
- R18: one surrogate key for plain and truncated surrogates; chains reduced twice.
- R19: σ_eff dimension taken as the parameter count.
- R20: log-determinant 0 of the phase combination; mass-pair and chirp-mass Jacobians.
