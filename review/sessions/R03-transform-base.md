# R3, first family: the transform base and its Jacobians

Date: 2026-12-04. Code read: commit `49520b8` of the main branch, with a clean tree. The family holds the abstract `Transform`, its default Jacobian, the rule that maps a Fisher matrix, the map of a sample set, and `Compose`. The whitening and the eryn map have their own reports: `R03-whitening-samples.md`, `R03-whitening-fisher.md` and `R03-eryn-map.md`.

## Scope

| Place | Location |
|---|---|
| Module docstring: Jacobians, densities, Fisher matrices, composition | `transforms/base.py:1-30` |
| Description constants | `transforms/base.py:44-51` |
| `Transform`: `jacobian`, `map_fisher`, `map_space`, `map_sample_set` | `transforms/base.py:57-181` |
| `Compose` and its seven members | `transforms/base.py:184-278` |
| Rule of the engines: a Fisher matrix mapped at its centre | `engines/_arguments.py:509-534`, `:564-595` |
| Design text | `DESIGN.md` rows at lines 121, 182 and 481; text at 519; "Sources by method", lines 991 and 997 |
| Call sites | `engines/_common.py:176`; `engines/_arguments.py:234`, `:342`, `:532`, `:594`, `:791`; `engines/reweight.py:270-271`; `pipeline/runner.py:486`, `:776-779`; `gw/lisa/sources.py:799-800` |

The transforms of `gw/lisa/transforms.py` belong to session R20, and the Fisher chart of `dataspace/chart.py` to session R19.

## The seven checks

| Method | 1 Code against docstring | 2 Docstring against design | 3 Citation | 4 Numbers | 5 Validity | 6 Assumptions | 7 Call sites |
|---|---|---|---|---|---|---|---|
| `Transform.jacobian` | agrees | agrees | passes | agrees | textbook | none | agree |
| `Transform.map_fisher` | agrees | F-038 | passes | agrees | textbook; F-039 for the rule of the engines | none | agree |
| `Transform.map_sample_set` | agrees | agrees | passes | agrees | textbook | none | agree |
| `Compose` (all members) | agrees | agrees | passes | agrees | textbook | none | agree |
| `COMPOSITION_SEPARATOR`, `IDENTITY_DESCRIPTION` | agrees | agrees | not applicable | agrees | not applicable | none | agree |

Notes on the table:

- **Check 1, Fisher rule.** The code differentiates `inverse` at f(x) and forms Jᵀ Γ J with `einsum("...ki,...kl,...lj->...ij")`, which is the documented Γ_y = Jᵀ Γ_x J with J = ∂x/∂y.
- **Check 1, composition.** The log-determinant adds each member at its own input, the Jacobian multiplies the member Jacobians with the later member on the left, and the Fisher matrix is mapped member by member with the points moved forward. The member-by-member route is the accurate one: on the ill-conditioned test composition it agrees with the blind value to 5 × 10⁻¹⁵, while one automatic derivative of the whole inverse differs by 1.9 × 10⁻⁷.
- **Check 1, sample set.** `log_prior` and `log_q` lose ln of the absolute determinant at the original samples; `log_like`, `log_weights` and `n_eff` stay; fields that are absent stay absent.
- **Check 7.** `compare`, `diagnose`, `reweight`, the pipeline and the LISA holders map the samples and the space with the same transform. `_read_fisher` maps the Fisher matrix with the Jacobian at the centre in the input coordinates and maps the centre with `forward`; `compare` builds its whitening in the mapped space.

## Evidence

Scripts and data: `scripts/review/R03/` in the developers' workspace: `build_documentation.py`, `make_inputs.py`, `compare_outputs.py`, and under `transform_base/` the files `inputs.npz`, `cases.json`, `package_side.py`, `package_outputs.json` and the blind agent's `blind/blind.py`, `blind/blind_outputs.json`, `blind/open_choices.md` and `blind/task.md`.

**Inputs.** Three test transforms of three parameters, written by the reviewer as subclasses of `Transform` that define only the forward map, the inverse map and the log-determinant, so every reviewed method comes from the package:

- `shear`: y = A x + b.
- `warp`: y = (x₀ exp(x₁), x₁ + ½ x₂², sinh(x₂)).
- `logs`: y = (ln x₀, x₁/x₀, x₂³) for positive x₀ and x₂.

Three compositions (`shear | warp`, `warp | shear`, `logs | warp | shear`), 12 points and a batch of shape (2, 4, 3), 12 Fisher matrices, and a sample set of shape (2, 2, 6, 3) with every optional field and one zero weight. The blind agent implemented the transforms from their formulas with Jacobians derived by hand.

**The package against the blind values**

| Quantity | Values | Worst difference |
|---|---|---|
| Forward map, log-determinant, Jacobian of the three transforms | 12 points and the batch | below 1 × 10⁻¹², relative |
| The same for the three compositions; the descriptions | 12 points and the batch | below 1 × 10⁻¹²; texts identical |
| Round trip `inverse(forward(x))` | all | below 1 × 10⁻¹², except 1.3 × 10⁻⁹ (points) and 4.5 × 10⁻⁶ (batch) for `logs | warp | shear` |
| Mapped Fisher matrices, six maps | 12 matrices each | below 1 × 10⁻¹² |
| Mapped sample set, six fields | all | below 1 × 10⁻¹² |
| Eagerly against `jax.jit` | all of the above | identical bits, except 5.8 × 10⁻¹¹ absolute on the Jacobian of the triple composition |
| A row alone against the batch | one row per transform | identical bits |

The round trip of the triple composition passes through sinh(27) ≈ 2.6 × 10¹¹, where float64 loses the digits; the blind agent reports the same loss (1.8 × 10⁻⁹ and 3.8 × 10⁻⁶). This is the conditioning of the test case, not of the package.

**Truth by another route (blind agent)**

| Check | Result |
|---|---|
| Jacobians by numerical differentiation at 40 digits | within 9.7 × 10⁻¹⁶ of the analytic ones; log-determinants within 4.4 × 10⁻¹⁵ |
| Density of y = (x₀ exp(x₁), sinh(x₁)) for a normal x, integrated over the plane | 1.000 000 000 000 04 as documented; 1.59 without the Jacobian term; 3.05 with the wrong sign |
| A ratio of two densities at one point | unchanged to 1.8 × 10⁻¹⁵ |
| Fisher matrix of the signal h = M x, by differentiation of h(f⁻¹(y)) | within 5.5 × 10⁻¹⁵ of the rule, for the six maps |
| The rule with the forward Jacobian in place of the inverse one | wrong by factors of 4.8 to 6 × 10¹³ |
| Log-determinant of the triple composition with every member at the first input | wrong by up to 16.7 |

The invariance of dθᵀ Γ dθ holds for dy = J dx; for a finite displacement of size 10⁻² the two forms differ by 2% for `warp`, as expected of a differential form.

**The rule of the engines: a Fisher matrix mapped at its centre (F-039).** 200 000 draws of a normal with widths w relative to the centre values, mapped with `logs`, against the inverse of the Fisher matrix mapped at the centre:

| Relative width w | Largest relative difference of the standard deviations | Largest difference of the correlations |
|---|---|---|
| 0.001 | 0.0021 ± 0.0012 | 0.0007 ± 0.0013 |
| 0.01 | 0.0023 ± 0.0013 | 0.0006 ± 0.0013 |
| 0.1 | 0.025 ± 0.002 | 0.008 ± 0.002 |
| 0.3 | 1.18 ± 0.16 | 0.22 ± 0.02 |

At w = 0.3 the ratio x₁/x₀ has no finite variance; robust scales differ by 3%.

**Compilation (F-040).** `jax.jit(whitening.forward)` raises `TypeError: unhashable type`, because a bound method of a module with array fields does not hash. `jax.jit` of a function that takes the transform as an argument, `equinox.filter_jit` of the bound method, `jax.vmap` and `jax.grad` work. A transform with static fields only, such as `ErynPhysical`, compiles in either form.

**Baseline tests.** `uv run pytest tests/transforms tests/priors -q`: 137 passed in 20 s.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/transforms/test_base.py:104`, `:112` (default Jacobian; row and column order) | Closed form | |
| `tests/transforms/test_base.py:119`, `:127` (round trip; order of a composition) | Property; closed form | |
| `tests/transforms/test_base.py:145` (composition against `jax.jacfwd`) | Independent (automatic derivative of the whole map) | |
| `tests/transforms/test_base.py:167` (Fisher rule) | The inverse of the package's own forward Jacobian | Another route inside the package; the blind recomputation is the independent check |
| `tests/transforms/test_base.py:183` (information form) | Property | Step of 10⁻³ on an affine and a sinh map, relative 10⁻¹² |
| `tests/transforms/test_base.py:203` (sample set) | Independent (the image of a normal under an affine map, SciPy) | Affine map only; a map with a varying determinant is covered by the blind recomputation |
| `tests/transforms/test_base.py:242` (jit, vmap, grad) | Property | Compiles with the transform as an argument |

## Choices that the documentation left open

The blind agent listed 20 points (`blind/open_choices.md`). Those that a reader could decide differently:

- The J of "Γ′ = JᵀΓJ" in the design rows (F-038).
- The docstring of `Compose.log_abs_det_jacobian` says "the sum over the members" at points x; the module docstring adds "each at its own input". The agent followed the module docstring.
- Whether the intermediate points of a composed Fisher map come from the forward maps or from inverting the final point; the code moves forward, which is the accurate route.
- The log weights of a mapped set stay unnormalised.

## Sources

| Source | Opened | Basis |
|---|---|---|
| `papamakarios2021normalizing` | No | Title check; the change of variables and the sum of log-determinants are textbook formulas, confirmed by quadrature and differentiation |
| `jeffreys1946invariant` | No | Title check; the rule is confirmed by differentiation of a signal model |

## Documented limitations

None is listed for this family.

## Findings

F-038 to F-040 in `review/findings.md`. No error was found: the Jacobians, the log-determinants, the Fisher rule, the sample-set map and the compositions return the documented numbers.

## Decisions at the checkpoint (2026-12-04)

- F-038: the wording fix is approved.
- F-039: one sentence in the docstring of `compare`.
- F-040: one sentence in the module docstring of `transforms/base.py`.

## Approved simple fixes

Each changes wording only.

**F-038, `DESIGN.md`, row "Transforms track Jacobians".** "…and full Jacobians to map Fisher matrices: Γ′ = JᵀΓJ. The full Jacobian defaults to `jax.jacfwd` unless a transform supplies its own" becomes:

> …and full Jacobians to map Fisher matrices: Γ′ = JᵀΓJ, with J = ∂x/∂y the Jacobian of the inverse map. The full Jacobian of the forward map defaults to `jax.jacfwd` unless a transform supplies its own

**F-039, `engines/compare.py`, module docstring, paragraph "Transform".** After "…and the centres first, and the whitening follows it, so the ``space`` column reads ``<transform> | whiten(<source>)``." the paragraph gains:

> The Jacobian is taken at the centre, so the mapped matrix holds at linear order in the width of the posterior.

**F-040, `transforms/base.py`, module docstring.** After "A batch of B problems with one transform each uses ``jax.vmap`` over the transform and the points." the docstring gains:

> A transform is a pytree: pass it as an argument of a compiled function, or use ``equinox.filter_jit``, because ``jax.jit`` of a bound method needs hashable fields.

## Deviations

- The task of the blind agent wrote the covariance of its part B5 as w² diag(c)² R diag(c)², which contradicts its own sentence that w is the width relative to the centre value. The agent noticed it, used w² diag(c) R diag(c) and stored the literal reading as well. The table above follows the intended reading.

## Notes for later sessions

- **R17 and R19:** the Fisher matrix that an engine maps through a transform holds at linear order (F-039); the call sites pass the centre in the input coordinates.
- **R20:** `map_sample_set` subtracts the log-determinant from `log_prior` and `log_q` and keeps the log weights. A transform that is not one-to-one needs its own argument for that; this family tested bijections only.

## Not done

- No source was opened. No negative determinant and no weights that are consistent with the mapped densities were among the inputs.

## Cost of the family

One blind agent of 8 minutes with a script of 10 s; the package side under one minute; reading of 278 lines of source, 256 lines of tests and the design rows.
