# R1 pilot: the Gaussian KL divergence

Date: 2026-12-03. Baseline: a frozen export of commit `7884c10`. The pilot took one method family through the seven checks of `REVIEW.md`, to settle the format of a checkpoint and the cost of a family. The other families of session R1 (the validation harness and the base statistics) are open.

## Scope

| Place | Location |
|---|---|
| Implementation | `metrics/moments.py:107-146` (`gaussian_kl`), with `_mean_difference:421` and `_log_det:437` |
| Zoo reference value | `zoo/closed_forms.py:133-162`, a wrapper that returns `moments.gaussian_kl(...)` |
| σ_eff map | `sigma/maps.py:358` (`_kl_sigma`) and the signed dispatcher at `:509-516` |
| r_eff map | `sigma/maps.py:716-733` (`_kl_shape_ratio`, `_newton_step`) and `r_eff:656` |
| Null subtraction | `sigma/maps.py:224-241` (the KL rows subtract plainly); session R6 reviews `null_subtract` in full |
| Design text | `DESIGN.md` rows at lines 231, 290, 598 and 624; text at 517, 593 and 619; "Sources by method", row "Gaussian KL" |
| Call sites | `engines/compare.py:662-689` (`_gaussian_statistic`) and `:1505-1521` (`_evaluated_row`) |

## The seven checks

| Check | Result |
|---|---|
| 1. Code against docstring | Agrees. The code computes ½ ΔμᵀΣ_q⁻¹Δμ and ½ [tr(Σ_q⁻¹Σ_p) − D + ln(det Σ_q/det Σ_p)] through Cholesky factors, in nats, for KL(p ‖ q). The shape term is set to zero when both covariance arrays are identical. Wording findings: F-014. |
| 2. Docstring against design | Agrees. The map table gives √(2 KL) for the total and the location term, and the ratio of the KL between N(0, 1) and N(0, r²) for the shape term; the docstring of `sigma/maps.py` says the same. "Sources by method" names the two sources that the docstring cites. One loose sentence on reverse rows: F-017. |
| 3. Citation | Passes the title check. Kullback and Leibler (1951) define the divergence; Rasmussen and Williams (2006) give the Gaussian closed form in their appendix on Gaussian identities. Neither source was opened: the formula is a textbook result that the reviewer knows, and check 4 confirms it by another route. |
| 4. Numbers | Agrees. All 46 blind values match the package to rounding. Quadrature and Monte Carlo from the definition match the closed form. Single calls, a batch under `jax.vmap` and calls under `jax.jit` give identical numbers. |
| 5. Validity | Sound on real axes. On circles the value is the KL of the unwrapped normals, which holds for narrow circles only: F-013. The recovery claims that support the maps do not test the shift of 0.2σ: F-010. |
| 6. Assumptions on record | The three vintages of the recovery at 0.2σ agree (table below). `_NEWTON_STEPS = 64` states its reason, which holds: near the double root each step halves the error, and what remains after 64 steps is below the resolution of float64 in r. The docstring of `r_eff` does not point to the section of the page that supports it: F-016. |
| 7. Call sites | Agree with the documentation. `compare` passes the fitted means and covariances with the space, in the order (first, second) for the forward rows and (second, first) for the reverse rows; the shape row takes the log-determinant ratio of its own block. Consequence for reverse rows: F-017. |

## Evidence

Scripts and data: `scripts/review/R01/gaussian_kl/` in the developers' workspace (`make_inputs.py`, `inputs.npz`, `package_side.py`, `package_outputs.json`, `compare.py`, and the blind agent's `blind/blind.py`, `blind/blind_outputs.json` and `blind/open_choices.md`).

**Inputs.** Five pairs of Gaussians in three dimensions with random covariances, one pair in one and one in two dimensions, one pair with a shared covariance, one pair with a circular parameter of period 2π whose means lie on either side of the cut, one pair on a circle of period 1, nine values for each map (zero, tiny, large and negative ones), and four rows of null draws with NaN and infinite entries.

**Fidelity: the documented formulas, implemented blind, against the package**

| Quantity | Values | Worst relative difference |
|---|---|---|
| Total, location, shape, log-determinant ratio of eight pairs | 32 | 2.0 × 10⁻¹⁵ |
| The same for the two circle pairs | 8 | 1.6 × 10⁻¹⁶ |
| σ_eff of nine values | 9 | 0 |
| r_eff of nine values, both directions | 18 | 2.0 × 10⁻¹⁶ |
| Null subtraction of four rows | 4 | 8.0 × 10⁻¹⁶ |

Without the space, the circle pair gives a location term of 929.4; with it, 4.0025, the shortest arc of 0.283 rad. A covariance that is not positive definite gives NaN in all four fields.

**Truth: the definition KL(p ‖ q) = ∫ p ln(p/q), by another route**

| Case | Route | Result | Package |
|---|---|---|---|
| One dimension | Quadrature | 0.271 972 402 953 828 5 | differs by 1 × 10⁻¹⁶ |
| Two dimensions | Quadrature | 0.710 313 266 159 773 7 | differs by 7 × 10⁻¹⁶ |
| Two dimensions, shape term | Quadrature with equal means | 0.301 031 829 034 025 | differs by 4 × 10⁻¹⁶ |
| Three dimensions, five pairs | Monte Carlo, standard error 2 × 10⁻⁴ | pulls −0.73, +0.09, −1.03, −0.09, +0.51 | consistent |
| σ_eff map, shifts 0.2, 1 and 3, one and two dimensions | Quadrature of the KL, then the map | returns the shift to 4 × 10⁻¹⁶ | exact |
| r_eff map, positive values | Quadrature of KL(N(0, 1) ‖ N(0, r_eff²)) | returns the value to 1 × 10⁻¹³; to 2 × 10⁻¹¹ at the value 10⁻¹⁰, where the rounding of r limits it | exact |

**Recovery of a shift by the Gaussian KL row.** Unit Gaussians in four parameters, 1 000 samples per set, shift along one axis. The rerun uses a permutation null written in NumPy for this review (200 draws, 100 replicates), with the package called only for the comparison: the package's `gaussian_kl`, `null_subtract` and `sigma_eff` agree with the NumPy calculation to 1 × 10⁻¹⁵ on all 400 replicates.

| True shift | Docstring of `sigma/maps.py` | Page of 2026-11-18 (12 replicates) | Rerun of this session (100 replicates) | Scatter of one comparison |
|---|---|---|---|---|
| 0 | not stated | −0.014 ± 0.025 | 0.007 ± 0.009 | 0.086 |
| 0.2 | 0.19 to 0.20 | 0.199 ± 0.012 | 0.189 ± 0.006 | 0.059 |
| 0.5 | 0.50 | 0.493 ± 0.011 | 0.498 ± 0.004 | 0.042 |
| 1.0 | 1.00 | 0.988 ± 0.011 | 0.998 ± 0.005 | 0.046 |

The three vintages agree. At 0.2σ the row reads about 0.01 low. The concave map √(2v) of a noisy value explains a deficit of 0.009 at the measured scatter. The claim of the page tests the shifts 0.5, 1 and 2 with a tolerance of 3% plus 3.8 standard errors, which is ±0.036 at 0.5σ; the observed deviation is +0.002.

**Width ratio from the KL shape term** (committed results of the page, 60 replicates): 0.7999 ± 0.0036 at a true 0.8, 1.2406 ± 0.0060 at 1.25, 1.5042 ± 0.0068 at 1.5. Not rerun: the machine was shared with other work.

**Circles: the documented rule against the KL of wrapped normals** (quadrature over the circle)

| Width (rad) | Case | KL of the wrapped normals | Documented value | Documented over wrapped |
|---|---|---|---|---|
| 0.1 | Means 0.5σ apart | 0.125 000 | 0.125 000 | 1.000 |
| 0.1 | Means 2σ apart | 2.000 000 | 2.000 000 | 1.000 |
| 0.3 | Means 0.5σ apart | 0.125 000 | 0.125 000 | 1.000 |
| 0.3 | Second posterior 1.5 times wider | 0.183 243 | 0.183 243 | 1.000 |
| 1.0 | Means 0.5σ apart | 0.117 603 | 0.125 000 | 1.063 |
| 1.0 | Second posterior 1.5 times wider | 0.169 063 | 0.183 243 | 1.084 |
| 1.0 | Means 2σ apart | 1.553 156 | 2.000 000 | 1.288 |

At 0.1 and 0.3 rad both values agree to 1 × 10⁻¹⁵. No width between 0.3 and 1 rad was measured. The variance of the values unwrapped about the circular mean is 0.9942 for a wrapped normal of 1 rad, so a fit reads the width 0.3% low there.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/zoo/test_closed_forms.py:54` (quadrature in one dimension) | Independent (SciPy quadrature) | Tests the total; the split only through the sum |
| `tests/zoo/test_closed_forms.py:74` (affine invariance) | Property | |
| `tests/zoo/test_closed_forms.py:90` (identical covariances) | Independent for the location term (NumPy solve) | |
| `tests/metrics/test_moments.py:83` (short arc on circles) | The same function with a mean unwrapped by hand | Tests the arc rule, not the value |
| `tests/metrics/test_moments.py:96` (log-determinant ratio) | Literal ln 4 | |
| `tests/metrics/test_moments.py:133` (fits recover the zoo) | Self-comparison: the zoo value calls the function under test | F-012 |

## Choices that the documentation left open

The blind agent listed 27 points on the documented quantities (`blind/open_choices.md`). Those that a reader could decide differently:

- The sign of Δμ is not stated. It matters only at exactly half a period, where the arc can take either sign and the cross terms of Σ_q⁻¹ change the value.
- "Draws that are not finite leave the mean" can be read as "are left out of the mean" or as "remain in it": F-015.
- "Equal covariances give a shape term of exactly zero" holds for identical arrays; the bare formula leaves a residue of 2 × 10⁻¹⁶.
- The docstring states NaN for a covariance that is not positive definite "inside jax.jit". The function is always compiled, so it holds for every call; the zoo wrapper raises instead for concrete input.
- For a log-determinant ratio of exactly zero with a non-zero shape value, the map takes the root below one.
- For a negative shape value the map returns the reciprocal of the root, not the other root of the equation: F-018.
- On circles, no range of validity is stated: F-013.

## Sources

| Source | Opened | Basis |
|---|---|---|
| `kullback1951information` | No | Title check; textbook definition |
| `rasmussen2006gaussian` | No | Title check; the reviewer knows the closed form, and quadrature and Monte Carlo confirm it |
| `nakagawa2015meta` (cited by `r_eff`) | No | Belongs to the width ratio, session R7 |

## Findings

F-012 to F-018 in `review/findings.md`. No error was found in the Gaussian KL divergence, its zoo value or its two maps.

## Decisions at the checkpoint (2026-12-03)

- F-013: session R7 measures the three Gaussian divergences on circles between 0.3 and 1 rad; the developers decide then.
- F-017: the reciprocal r_eff of a reverse row is intended; the design text gains a clause.
- F-015 and F-016: approved as simple fixes, to apply when the repository is free.
- F-014: the wording waits for session R7.
- The format of this checkpoint (seven-check table, findings table, simple fixes, questions) holds for every family.

## Note added by the later families of session R1

The blind run of the pilot was not isolated. The shell of the developers' workspace sets `VIRTUAL_ENV` to an environment in which `mixed_signals` is installed, so `uv run --no-project --with ...` ran inside it. The blind script was read for forbidden imports and paths before its numbers were used, and it imports neither the package nor a path of it, so the comparison stands. From session R2 on the blind command is `env -u VIRTUAL_ENV uv run --no-project --isolated --with <packages>`.

## Not done in the pilot

- No full-mode rerun of `effect-recovery` and `width-recovery`; their committed results were read instead.
- The claim rules of the validation harness (second family of R1).
- The permutation null and `null_subtract` beyond the plain subtraction of the KL rows (R6).
- The weighted fit that feeds the means and covariances (`GaussianDensity.fit`, R5), and the Gaussian KL in the chart of a sphere (R3 and R7).

## Cost of the family

One blind agent of about eight minutes; the package side, the recovery experiment and the baseline tests together under two minutes of compute; reading of about 700 lines of source, tests and design text.
