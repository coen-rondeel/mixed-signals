# R3, second family: the whitening from samples

Date: 2026-12-04. Code read: commit `49520b8` of the main branch, with a clean tree. The family holds `Whitening.from_samples` (reference and pooled), the ZCA-cor rotation and the z-score, the scales of circles and spheres, the maps, the log-determinant and the whitened space. The constructor from a Fisher matrix has its own report, `R03-whitening-fisher.md`.

## Scope

| Place | Location |
|---|---|
| Module docstring: blocks, sources, rotation, conditioning, invalid inputs | `transforms/whiten.py:1-72` |
| `WhiteningSource`, `Whitening` and its fields | `transforms/whiten.py:124-195` |
| `Whitening.from_samples` | `transforms/whiten.py:197-287` |
| `forward`, `inverse`, `log_abs_det_jacobian`, `description`, `map_space` | `transforms/whiten.py:380-473` |
| Parts of a whitening; parts from samples | `transforms/whiten.py:510-610` |
| Checks and warnings of sample widths | `transforms/whiten.py:719-795` |
| Design text | `DESIGN.md` rows at lines 84, 172 to 174, 177 to 180, 256 and 257; text at 519, 675 and 711; "Sources by method", lines 993 to 995 |
| Call sites | `engines/compare.py:501-509`, `:519-537`, `:565-592`, `:595-615`; `engines/_common.py:213-219`; `sigma/maps.py:617-660` |

## The seven checks

| Method | 1 Code against docstring | 2 Docstring against design | 3 Citation | 4 Numbers | 5 Validity | 6 Assumptions | 7 Call sites |
|---|---|---|---|---|---|---|---|
| ZCA-cor and z-score of the Euclidean block | agrees; F-049 | agrees | passes; F-047 | agrees | sound | none | agree |
| Pooling of covariances, circles and spheres | agrees | agrees | F-048 | agrees | sound | none | agree |
| Circle scale | agrees | agrees | passes | agrees | follows the sample count on a circle that is not resolved (F-031) | none | agree |
| Sphere scale and radius | agrees | agrees | passes | agrees | sound for a round, single-mode, concentrated sky; F-050 | F-051 | agree |
| `forward`, `inverse`, log-determinant, `map_space` | agrees | agrees | passes | agrees | sound | none | agree |
| Singular and ill-conditioned widths | agrees; F-049 | agrees | passes | agrees | measured | stated | agree |

Notes on the table:

- **Check 1, rotation.** With P = U Λ Uᵀ the correlation matrix and V the variances, the code forms W = U Λ^(−1/2) Uᵀ V^(−1/2) and W⁻¹ = V^(1/2) U Λ^(1/2) Uᵀ, and the log-determinant −½ Σ ln λ − Σ ln σ minus the logs of the circle scales. Without decorrelation W = V^(−1/2).
- **Check 1, pooling.** The pooled covariance is the mean over the posteriors of the unbiased weighted covariances, the centre the mean of the posterior means, and the scales of circles and spheres the root mean square over the posteriors.
- **Check 1, whitened space.** A decorrelated axis becomes a real line without a unit; a z-scored axis keeps its topology with bounds (b − c)/σ; a circle keeps its topology with bounds divided by its scale; a sphere takes the radius 1/s. Spheres keep their coordinates and add nothing to the log-determinant, which holds for densities per coordinate; a density per unit area of the sphere of radius 1/s would differ by 2 ln s.
- **Check 7.** `compare` builds two whitenings per comparison: the decorrelated one in the space of the engine for joint rows, and a z-score in the flat space, where the azimuth of a sphere is a circle and its polar axis an interval, for per-parameter rows. Mode A passes the reference alone; mode B passes the two posteriors of the pair, the shorter one padded with zero-weight copies of its first sample. `sigma.maps.warn_wide_chordal_axes` reads the stored scales.

## Evidence

Scripts and data: `scripts/review/R03/whitening_samples/` in the developers' workspace (`inputs.npz`, `cases.json`, `package_outputs.json`, `package_experiments.py`, `package_experiments.json`, `package_experiments.log`, `package_elongated.py`, `package_elongated.json`, and the blind agent's `blind/blind.py`, `blind/blind_outputs.json`, `blind/open_choices.md` and `blind/task.md`), with `scripts/review/R03/make_inputs.py`, `package_whitening.py` and `compare_outputs.py`.

**Inputs.** 21 cases, each built with and without decorrelation: one and two posteriors of three real parameters; unequal weights; the same with 60 zero-weight copies per posterior; log weights shifted by +700 and −800; 400 samples against 100; GW scales; interval bounds, one of them half open; two circles of periods 2π and 1, with a phase that straddles its cut; one sky in the four polar forms next to two real parameters; a circle and a sphere without a Euclidean block; a mixed order with the polar axis before its azimuth; and five degenerate sets (a constant parameter, collinear parameters, one positive weight, two parameters that differ by 10⁻⁵ of their width, coinciding circle values).

**The package against the blind values**

| Quantity | Cases | Worst difference |
|---|---|---|
| Centre, matrix, inverse matrix, circle and sphere scales, log-determinant, maps | 16 regular cases, both flags | 1.7 × 10⁻¹³ |
| Source and description texts, whitened spaces, radii | the same | identical; bounds to 7 × 10⁻¹⁶, radii to 4 × 10⁻¹⁶ |
| Zero-weight padding against the set without it | 1 | 2 × 10⁻¹⁴ |
| The four polar forms of one sky | 4 | 3 × 10⁻¹⁷ |
| Nearly singular set, κ = 3.9 × 10¹⁰ | 1 | 9 × 10⁻⁶ on the matrix, the documented loss of digits |
| Outcome of the degenerate sets | 5, both flags | identical (4 NaN with a warning, 1 builds with a warning), except the z-score of collinear parameters (F-049) |
| Eagerly against `jax.jit` | all that build | identical bits |

**Truth by another route (blind agent)**

| Check | Result |
|---|---|
| Whiteness after a reference whitening | covariance within 3.3 × 10⁻¹⁵ of the identity; whitened circles with a circular standard deviation of 1 to 1.3 × 10⁻¹⁵; sphere width times radius 1 to 10⁻¹⁴ |
| Log-determinant against a numerical Jacobian | 1.1 × 10⁻¹², four cases, both flags |
| Rescaling the parameters by 1 000, 10⁻⁶ and 3 | whitened points change by 1.3 × 10⁻¹⁵ |
| Sum of the correlations of each whitened axis with its own parameter | ZCA-cor 2.8127, equal to tr(P^½); the largest of 5 000 random rotations 2.7651; a numerical maximisation returns to ZCA-cor |
| The same, per axis | random rotations beat ZCA-cor on axis 0, 1 and 2 in 4.7%, 3.6% and 1.4% of the draws (F-047) |
| z-score bounds of the interval case | all 500 whitened samples inside the mapped bounds |
| Decorrelated bounds | the bound of an axis is a plane tilted by 8.2° and 1.2° from the axis |

**Pooling and shifts.** Whitened distance between the means of two equal Gaussians a Mahalanobis distance d apart:

| d | d/√(1 + d²/4) | Covariance of all samples together, population | Pooled whitening, population | All samples together, 100 000 draws | Pooled, 100 000 draws |
|---|---|---|---|---|---|
| 0.5 | 0.4851 | 0.4851 | 0.5000 | 0.4778 | 0.4921 |
| 1 | 0.8944 | 0.8944 | 1.0000 | 0.8884 | 0.9916 |
| 2 | 1.4142 | 1.4142 | 2.0000 | 1.4109 | 1.9907 |
| 4 | 1.7889 | 1.7889 | 4.0000 | 1.7879 | 3.9889 |
| 10 | 1.9612 | 1.9612 | 10.0000 | 1.9610 | 9.9837 |

- With 400 samples against 100 the first rule becomes d/√(1 + 0.16 d²), with a limit of 2.5 (F-048).
- For unequal covariances the pooled whitening states a shift in units of the mean covariance: for Σ₂ = cΣ₁ a shift of d against Σ₁ reads d/√((1 + c)/2). The design states this as the root mean square of the two widths.
- The textbook pooled covariance weights each group by n − 1. For 400 samples against 100 it puts 0.80 on the first posterior where the package puts 0.50; the two matrices differ by up to 0.60 in an entry, and the whitening matrices by up to 0.26 (F-048).

**Conditioning**

| Check | Result |
|---|---|
| Condition number at unit diagonal over the smallest over all diagonal scalings, 200 random matrices per size and an adversarial search | largest ratios 1.00, 1.50, 1.93 and 2.36 for D of 2, 3, 4 and 6; the bound D was never exceeded |
| Whitening matrix in float64 against 60-digit arithmetic | 3.2, 7.6, 11.5 and 14.7 digits lost at κ of 10⁴, 10⁸, 10¹² and 10¹⁵ |
| Collinear set | smallest over largest eigenvalue 1.2 × 10⁻¹⁶, below 3ε = 6.7 × 10⁻¹⁶: NaN with a warning |
| Nearly singular set | ratio 2.6 × 10⁻¹¹: builds with the warning of the condition number |

**A circle that is not resolved (F-031).** Scale of a reference whitening, package, 1 000 replicates per cell, mean ± scatter in radians; the blind agent's 2 000 replicates agree within 0.02:

| Circle | N = 100 | N = 1 000 | N = 10 000 |
|---|---|---|---|
| Wrapped normal, 0.3 rad | 0.298 ± 0.022 | 0.300 ± 0.007 | 0.300 ± 0.002 |
| Wrapped normal, 1 rad | 0.998 ± 0.073 | 1.001 ± 0.024 | 1.000 ± 0.007 |
| Wrapped normal, 2 rad | 1.960 ± 0.232 | 1.996 ± 0.081 | 1.999 ± 0.025 |
| Wrapped normal, 3 rad | 2.260 ± 0.273 | 2.703 ± 0.233 | 2.960 ± 0.190 |
| Uniform | 2.260 ± 0.282 | 2.731 ± 0.232 | 3.124 ± 0.203 |
| √(ln N + 0.577) | 2.276 | 2.736 | 3.129 |

- The whitened period of a uniform circle is 2.8, 2.3 and 2.0 at these sample counts.
- The scale leaves the width of the posterior near σ = √(ln N): 2.15, 2.63 and 3.03 rad.
- The pooled scale of two uniform circles with 1 000 and 10 000 samples is 2.93 ± 0.15 (blind agent).
- Through `compare` with the default recipes, a real axis and a uniform circle, 1 000 against 10 000 samples (`package_experiments.py`): the whitening raises no warning. The warning that the mean direction is not resolved (the Rayleigh statistic) reaches the rows of the mean shift, KS, Kuiper, AD, W1 and of the Gaussian KL, W2 and Hellinger distance. The warning of wide circles reaches the MMD, energy and sliced W2 rows and names the circle at 2.97 rad. The row `width_ratio` of the circle reads 1.196 with r_eff 1.198 and no warning; the JS and Hellinger rows from kernel estimates carry no warning either. No row is flagged.

**Spheres (F-050).** Chord between two mean directions times the radius 1/s of a pooled whitening, for von Mises-Fisher posteriors a rotation of δ/√κ apart (blind agent, population):

| κ | Scale s | δ = 1 | δ = 2 |
|---|---|---|---|
| 2 500 | 0.0200 | 1.000 | 2.000 |
| 100 | 0.1000 | 1.000 | 1.997 |
| 10 | 0.3162 | 0.996 | 1.967 |
| 1 | 0.8288 | 1.157 | 2.031 |

A sky with two modes of width 0.05 rad, 1.94 rad apart, 4 000 samples, the second posterior with one mode moved by its own width; and one such mode alone with the same move (package, `package_experiments.py`, reference whitening):

| Row | σ_eff, two modes | Flagged | σ_eff, one mode | Flagged |
|---|---|---|---|---|
| Gaussian KL | 0.70 | yes | 1.05 | yes |
| MMD | 0.04 | no | 1.05 | yes |
| Energy | 0.13 | no | 1.05 | yes |
| Sinkhorn | −0.07 | no | 1.05 | yes |
| Sliced W2, empirical and Gaussian | −0.19 and 0.04 | no | 1.05 | yes |

The scale of the two-mode sky is 0.660 and its radius 1.51, so the move of 0.05 rad is 0.076 scales. The chordal rows of the two-mode sky carry the warning of wide spheres (0.66 rad).

An elongated sky, normal in the tangent plane with widths of 0.1 and 0.01 rad, 2 000 samples, moved by one minor width along its minor axis; and a round sky of width 0.01 rad with the same move (package, `package_elongated.py`, pooled whitening):

| Row | σ_eff, elongated | Flagged | σ_eff, round | Flagged |
|---|---|---|---|---|
| Gaussian KL, both directions | 1.00 and 0.98 | yes | 1.03 and 1.05 | yes |
| MMD | 0.24 | yes | 1.04 | yes |
| Energy | 0.23 | yes | 1.04 | yes |
| Sliced W2 | 0.15 | no | 1.04 | yes |
| Mean shift of the longitude and of the latitude | −0.08 and 0.12 | no | −0.76 and 0.71 | yes |

The pooled scale of the elongated sky is 0.070, the root mean square of its two widths, so the move is 0.14 scales. No row carries a warning about the shape of the sky.

**The Sinkhorn numbers of the module docstring (F-051).** The docstring states, for sky posteriors of widths 0.02 and 0.1 rad next to four whitened axes, √(S_ε − null mean) of 1.00 and 1.98 to 1.99 at shifts of one and two widths, 91 to 356 null widths above the null. Through `compare` on the zoo case `von_mises_fisher` with four Euclidean parameters, 2 000 samples, pooled whitening, three keys each:

| Width | Shift | √(S_ε − null mean) | Excess in null widths |
|---|---|---|---|
| 0.02 | 1 | 0.977, 0.917, 0.994 | 190, 156, 191 |
| 0.02 | 2 | 2.000, 2.003, 1.989 | 645, 654, 727 |
| 0.1 | 1 | 0.969, 0.909, 0.986 | 188, 154, 188 |
| 0.1 | 2 | 1.983, 1.985, 1.971 | 637, 645, 718 |

The statement holds in kind. The values differ, and the docstring records neither the sample count nor the key. The part "in radians they gave 0.05 to 0.19" was not rerun.

**Baseline tests.** As for the first family: 137 passed in 20 s.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/transforms/test_whiten.py:83` (whiteness) | Independent (`numpy.cov`) | |
| `tests/transforms/test_whiten.py:95` (cross-correlation is P^½) | Independent (NumPy) | Tests the property behind the sum criterion |
| `tests/transforms/test_whiten.py:112` (zoo shift under both sources) | The zoo row `mahalanobis_shift` | Tolerance of several standard errors |
| `tests/transforms/test_whiten.py:129`, `:145` (pooled covariance, pooled z-score) | An in-test ZCA-cor in NumPy | A second implementation by the same authors; equal sample counts only |
| `tests/transforms/test_whiten.py:156` (z-score of collinear parameters) | Property | States the behaviour that the module docstring omits (F-049) |
| `tests/transforms/test_whiten.py:195`, `:212` (circle scales) | `circular_standard_deviation` of the package | Tests the pooling, not the width |
| `tests/transforms/test_whiten.py:254` (sphere radius) | `spherical_width` of the package | Tests the pooling, not the width |
| `tests/transforms/test_whiten.py:336` (Jacobian and log-determinant) | Independent (automatic derivative) | |
| `tests/transforms/test_whiten.py:513`, `:538` (singular and ill-conditioned sets) | Literal messages | |

No test builds a pooled whitening from posteriors of unequal size, a sky with two modes or an elongated sky.

## Choices that the documentation left open

The blind agent listed 27 points (`blind/open_choices.md`). Those that a reader could decide differently:

- Whether the checks of collinearity and of conditioning also run for a z-score (F-049); the agent applied them.
- D in D·ε and in "within a factor D": the agent took the size of the Euclidean block, as the code does.
- The contents of a NaN whitening: every array is NaN, the centre included.
- A circle is divided by its scale without centring or wrapping, and its bounds are divided without a shift.
- Which matrix the conditioning check reads for a pooled whitening: the pooled covariance.

## Sources

| Source | Opened | Basis |
|---|---|---|
| `kessy2018optimal` | No | Title check; the sum criterion, tr(P^½) and the invariance under units were confirmed numerically |
| `mahalanobis1936generalised`, `johnson2007applied` | No | Title check; the blind agent states the textbook pooled covariance from its own knowledge of Section 6.3, and the comparison with the package is numerical (F-048) |
| `vandersluis1969condition` | No | Title check; the bound was tested on 800 random matrices |
| `mardia2000directional` | No | A book, not reachable; reviewed in session R2 |

## Documented limitations

| Limitation | Stated at | Number reproduced | Visible to the user | Opinion |
|---|---|---|---|---|
| The covariance of all samples together shrinks a shift d to d/√(1 + d²/4) | Module docstring of `transforms/whiten.py`; `DESIGN.md` rows 172 and 675 | Yes, to four digits in the population and within 1.5% on draws | Yes | Acceptable: the statement describes the alternative that the package avoids; it holds for equal sample counts (F-048) |
| A sphere takes one radius: an elongated sky or a sky with several modes reads moves low in the chordal rows (new in this session) | After the approved wording: module docstring of `transforms/whiten.py` and `DESIGN.md` row 180 | 0.15 to 0.24 for an axis ratio of 10; 0.04 to 0.13 for two modes | After the wording fix; the two-mode case also through the warning of wide spheres | Deserves a design decision: see F-050 |

## Findings

F-047 to F-051 in `review/findings.md`, and the measurements for F-031. No error was found: the whitening returns the documented numbers in every case, eagerly and compiled, with and without weights and padding.

## Decisions at the checkpoint (2026-12-04)

- F-047, F-048, F-049: the three wording fixes are approved.
- F-050: document the limitation now. A design item is recorded for the developers to decide after sessions R9 and R11: whiten the tangent plane of a concentrated sphere, or warn on an elongated sphere.
- F-031: the decision on a warning or another scale waits for session R7, as agreed on 2026-12-04.
- F-051: recorded for the rebuild of the validation page; session R11 reruns the measurement with its part in radians.

## Approved simple fixes

Each changes wording only.

**F-047, `transforms/whiten.py`, module docstring, paragraph "Rotation".** "…of all whitenings, its axes correlate most with their own parameters, and it does not depend on the units of the parameters (Kessy, Lewin and Strimmer 2018)." becomes:

> …of all whitenings, it gives the largest sum of the correlations between each whitened axis and its own parameter, and it does not depend on the units of the parameters (Kessy, Lewin and Strimmer 2018).

**F-048, same docstring, paragraph "Sources".** "``pooled``: the mean of the covariances of the posteriors given, each weighted equally, which is the pooled within-group covariance of the Mahalanobis distance between groups (Mahalanobis 1936; Johnson and Wichern 2007, Section 6.3); circles take…" becomes:

> ``pooled``: the mean of the covariances of the posteriors given, each weighted equally, so that the scale does not follow the sample counts. For posteriors of equal size it is the pooled within-group covariance of the Mahalanobis distance between groups (Mahalanobis 1936; Johnson and Wichern 2007, Section 6.3), which weights each group by its degrees of freedom; circles take…

and "…which shrinks a Mahalanobis shift d between two equal Gaussians to d/√(1 + d²/4)…" becomes "…between two equal Gaussians with equal sample counts to d/√(1 + d²/4)…". In `DESIGN.md`, row "Pooled whitening": "…each posterior weighted equally, the pooled within-group covariance of the Mahalanobis distance; …" becomes "…each posterior weighted equally, for equal sample counts the pooled within-group covariance of the Mahalanobis distance; …".

**F-049, same docstring, paragraph "Invalid inputs".** "…too few samples with positive weight or collinear parameters, gives a whitening of NaN…" becomes:

> …too few samples with positive weight or, when the block is decorrelated, collinear parameters, gives a whitening of NaN…

**F-050, same docstring, paragraph "Blocks".** After "…so that its distances, like those of a whitened circle, come in units of its width." the paragraph gains:

> The radius is one number for both tangent directions: the width of a round posterior with one mode, the root mean square of the two widths of an elongated one, and a scale that follows the separation of the modes of a posterior with several.

In `DESIGN.md`, row "Spheres in whitening": "…so its distances come in units of that width, as on a whitened circle" gains "; one radius serves both tangent directions, so an elongated sky reads moves along its narrow axis low, and the width of a sky with several modes follows their separation".

## Deviations

- **The experiments ran longer than estimated.** `package_experiments.py` was started as a run of under ten minutes and took 30 minutes: one `compare` run with the Sinkhorn divergence on two sets of 4 000 samples took 11 minutes, and the twelve Sinkhorn runs of the docstring numbers took 9 minutes. The protocol asks that a run over ten minutes is proposed first. No other session was timing on the machine.
- **A first run failed after 105 s** on a wrong metric name and was restarted.

## Notes for later sessions

- **R7:** on a circle that is not resolved the row `width_ratio` reads 1.20 from 1 000 against 10 000 samples and carries no warning; the JS and Hellinger rows from kernel estimates carry none either (F-031).
- **R9 and R11:** the chordal rows read a move along the narrow axis of an elongated sky low by the ratio of the narrow width to the root mean square width, and follow the mode separation of a sky with several modes (F-050). The Gaussian rows resolve the elongated case. Measure the Sinkhorn rows, which this session ran only for the two-mode sky.
- **R10:** spheres add nothing to the log-determinant of a whitening, and the radius scales distances; a density per unit area of the whitened sphere differs from the density per coordinate by 2 ln s.
- **R11:** rerun the Sinkhorn numbers of the whitening docstring with the part "in radians" (F-051). In the rerun of this session a shift of one width read 0.91 to 0.99.
- **R17:** per-parameter rows run in the flat space, where the azimuth of a sphere is scaled by its own circular standard deviation and the polar axis by its own width; near a pole the longitude width grows as 1/cos β.

## Not done

- No source was opened for this family.
- The Sinkhorn part "in radians" of the docstring numbers; pooled whitenings of more than two posteriors.

## Cost of the family

One blind agent of 23 minutes with a script of 98 s; the package side under one minute; the experiments 30 minutes and 2 minutes; reading of 839 lines of source, about 640 lines of tests and the design rows.
