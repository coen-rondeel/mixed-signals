# R3, third family: the whitening from a Fisher matrix

Date: 2026-12-04. Code read: commit `49520b8` of the main branch, with a clean tree. The family holds `Whitening.from_fisher`: the inverse of a Fisher matrix in the scaled basis, the marginal Euclidean block, the scales of circles and spheres, and the checks of the matrix. The parts that both constructors share (`forward`, `inverse`, the log-determinant, `map_space`, the ZCA-cor rotation) are reported in `R03-whitening-samples.md`.

## Scope

| Place | Location |
|---|---|
| Module docstring: sources (``fisher``), conditioning, invalid inputs | `transforms/whiten.py:36-42`, `:51-66` |
| Constants `FLOAT64_EPSILON`, `CONDITION_NUMBER_LIMIT`, `SYMMETRY_TOLERANCE` | `transforms/whiten.py:99-117` |
| `Whitening.from_fisher` | `transforms/whiten.py:289-358` |
| Spectrum of the scaled matrix, tangent width, parts from a Fisher matrix | `transforms/whiten.py:613-682` |
| Checks of a concrete matrix | `transforms/whiten.py:798-839` |
| Design text | `DESIGN.md` rows at lines 176 to 180, 256 and 257; text at 519; "Sources by method", lines 990, 993 and 995 |
| Call sites | `engines/compare.py:512-516`, `:554-562`; `pipeline/runner.py:505-522` |

## The seven checks

| Method | 1 Code against docstring | 2 Docstring against design | 3 Citation | 4 Numbers | 5 Validity | 6 Assumptions | 7 Call sites |
|---|---|---|---|---|---|---|---|
| Γ⁻¹ in the scaled basis, Euclidean block, circle scales | agrees | agrees | passes | agrees | sound | none | agree |
| Sphere scale (`_tangent_width`) | agrees; F-044 for the centre | agrees | passes | agrees | sound for a concentrated posterior away from the poles; F-045 | none | agree |
| Checks of Γ: finite, symmetric, positive definite, conditioning | agrees | agrees | passes; Vallisneri (2008) opened | agrees | sound | F-046 | agree |
| `FLOAT64_EPSILON`, `CONDITION_NUMBER_LIMIT` | agrees | agrees | passes | agrees | measured | stated | agree |

Notes on the table:

- **Check 1, inverse.** With S the diagonal scaling to unit diagonal and U Λ Uᵀ the spectrum of the scaled matrix, the code forms Γ⁻¹ = S U Λ⁻¹ Uᵀ S. The Euclidean block of that inverse is the marginal covariance; each circle takes the root of its diagonal entry.
- **Check 1, tangent width.** The covariance of a sphere in the tangent plane has the trace cos²β C_λλ + C_ββ in latitude, sin²θ C_λλ + C_θθ in colatitude, and (1 − z²) C_λλ + C_zz/(1 − z²) in the two height forms, because dβ = dz/√(1 − z²). The code returns the root of half that trace.
- **Check 1, checks.** A concrete matrix must be finite, have a positive diagonal, an asymmetry below 10⁻¹⁰ after scaling to unit diagonal, and a smallest scaled eigenvalue above D·ε times the largest; a scaled condition number above 1/√ε warns. Inside `jax.jit` nothing is checked and an invalid matrix gives NaN.
- **Check 7.** `compare` builds the Fisher whitening per problem from the matrix and the centre in the coordinates of the engine, in the joint space with decorrelation and in the flat space as a z-score. The pipeline builds every Fisher whitening once before the run, to reject a bad matrix early.

## Evidence

Scripts and data: `scripts/review/R03/whitening_fisher/` in the developers' workspace (`inputs.npz`, `cases.json`, `package_outputs.json`, `package_edges.py`, `package_edges.json`, and the blind agent's `blind/blind.py`, `blind/blind_outputs.json`, `blind/open_choices.md` and `blind/task.md`), with `scripts/review/R03/make_inputs.py`, `package_whitening.py` and `compare_outputs.py`; the paper of Vallisneri (2008) and the script that reads it in `scripts/review/R03/sources/`.

**Inputs.** 19 Fisher matrices with their centres, each built with and without decorrelation: three real parameters; GW scales (a frequency of 3 mHz known to 10⁻⁹, an amplitude of 10⁻²², a parameter near 10⁵); two circles correlated with real parameters; one sky covariance at a latitude of 0.6 rad in the four polar forms; a centre at a latitude of 1.45 rad; a mixed parameter order with the polar axis before its azimuth; a space without a Euclidean block; asymmetries of 10⁻¹² and 10⁻⁸; an indefinite matrix; a zero diagonal; four matrices with smallest eigenvalues of 10⁻⁶, 10⁻¹⁰, 10⁻¹⁴ and 10⁻¹⁷; and a centre on the pole in the form `sin_latitude`.

**The package against the blind values**

| Quantity | Cases | Worst difference |
|---|---|---|
| Centre, matrix, inverse matrix, circle and sphere scales, log-determinant, maps | 12 well-conditioned cases | below 2 × 10⁻¹⁰ (the largest at κ = 4.1 × 10⁵); 5 × 10⁻¹⁵ typical |
| The same | κ = 4.1 × 10⁹ | 4.2 × 10⁻⁷ |
| The same | κ = 4.1 × 10¹³ | 2.1 × 10⁻³ |
| Source and description texts, whitened spaces, radii | all that build | identical; radii to 4 × 10⁻¹⁶ |
| Outcome (builds, warns, raises) | 18 cases | identical: 4 raise, 2 warn, 12 build |
| Eagerly against `jax.jit` | all that build | identical bits |

The two differences at large κ equal the documented loss of digits; both implementations are then about equally far from the 60-digit value.

**Truth by another route (blind agent)**

| Check | Result |
|---|---|
| Whitening matrix against 60-digit arithmetic | relative error 2.9 × 10⁻¹⁵ to 9.7 × 10⁻¹⁵ for the four well-conditioned cases; 1.5 × 10⁻¹¹, 2.5 × 10⁻⁷ and 2.9 × 10⁻³ at scaled κ of 4.1 × 10⁵, 4.1 × 10⁹ and 4.1 × 10¹³ |
| Digits lost against log₁₀ κ | 5.2, 9.4 and 13.5 against 5.6, 9.6 and 13.6 |
| 200 000 draws of N(centre, Γ⁻¹), whitened | covariance within 0.006 of the identity (two standard errors); whitened circles with a standard deviation of 1.002 |
| Log-determinant against −½ ln det of the Euclidean block minus the logs of the circle scales | 5 × 10⁻¹⁵ |
| The other reading, the inverse of the Euclidean block of Γ | leaves the draws with the covariance [[2.90, −0.76], [−0.76, 1.38]] |
| Sphere scale of one sky covariance in the four polar forms | 0.060 415 229 867 97, equal to 1.1 × 10⁻¹⁶ |
| Circle: the circular standard deviation of a wrapped normal of width σ | equals σ below 10⁻³⁰ for σ of 0.1 to 3 rad, so the Fisher rule and the sample rule agree for every width |

The loss of digits is tight: "up to log₁₀ κ digits" is reached within 0.3 digits, and at the limit 1/√ε = 2²⁶ the whitening has lost 7.8 of its 16 digits.

**The Fisher rule against the sample width of a sphere (F-045).** A posterior that is normal in (longitude, latitude) with tangent-plane widths (a, b), 400 000 draws; the entries are the Fisher scale over the sample width:

| Centre latitude | (0.01, 0.01) | (0.05, 0.02) | (0.1, 0.1) | (0.2, 0.1) | (0.3, 0.3) | (0.5, 0.2) |
|---|---|---|---|---|---|---|
| 0 | 0.998 | 0.998 | 1.001 | 1.004 | 1.021 | 1.034 |
| 0.6 | 0.998 | 0.999 | 1.001 | 1.008 | 1.026 | 1.061 |
| 1.2 | 0.999 | 1.002 | 1.009 | 1.057 | 1.089 | 1.378 |
| 1.45 | 0.999 | 1.035 | 1.077 | 1.455 | 1.327 | 2.316 |

The draws carry a noise of 0.1% to 0.2%. Near a pole the condition is that the longitude width a/cos β stays small, not only the tangent width.

**The centre of a sphere (F-044), package, `package_edges.py`.**

| Polar form | Polar centre | Sphere scale at commit `49520b8` | Message |
|---|---|---|---|
| `latitude` | 0.6 | 0.0604 | none |
| `latitude` | π/2 | 0.0212 | none |
| `latitude` | 2.0 | 0.0355 | none |
| `colatitude` | 0 | 0.0212 | none |
| `colatitude` | −0.3 | 0.0293 | none |
| `sin_latitude` | 1.0 | NaN | none |
| `sin_latitude` | 1.2 | NaN | none |
| `cos_colatitude` | −1.0 | NaN | none |

Through `compare` with `whitening="fisher"` and the centre on the pole in the form `sin_latitude`, the rows of the Gaussian KL and of the energy distance read no value and an empty warnings column; the per-parameter rows, which run in the flat space, are not affected.

**Near the singular limit.** Six matrices with scaled condition numbers between the warning limit and the singular limit (smallest eigenvalues of 10⁻¹⁴ to 5 × 10⁻¹⁶) all gave a finite whitening with the warning; none gave a NaN without a message.

**Baseline tests.** As for the first family: 137 passed in 20 s.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/transforms/test_whiten.py:286` (sphere scale in the four polar forms) | The formula of the code, on a diagonal sky covariance | Not independent of the rule; the blind draws are the independent check |
| `tests/transforms/test_whiten.py:383` (ZCA-cor of Σ at GW scales) | An in-test ZCA-cor in NumPy | A second implementation by the same authors |
| `tests/transforms/test_whiten.py:410` (density maps to a unit normal) | Independent (closed form) | |
| `tests/transforms/test_whiten.py:426` (marginal block) | Independent (the covariance that built Γ) | |
| `tests/transforms/test_whiten.py:443`, `:458`, `:479` (warning, refusals, NaN inside jit) | Literal values | No case of a centre on a pole before this session |

## Choices that the documentation left open

The blind agent listed 32 points (`blind/open_choices.md`). Those that a reader could decide differently:

- A centre on a pole or outside the polar range (F-044). The agent kept an infinite scale and let `map_space` refuse the radius.
- The asymmetry is the largest entry of the scaled matrix minus its transpose; "symmetric to working precision" in the docstring stands next to a tolerance of 10⁻¹⁰ (F-046).
- D in D·ε is the size of the full matrix for the check of Γ, and the size of the Euclidean block for the check of its correlation matrix.
- The route of the inverse (after scaling to unit diagonal) decides the digits kept at GW scales; the docstring states it only in a code comment.
- The centre entries of circles and of sphere azimuths are not used.

## Sources

| Source | Opened | Basis |
|---|---|---|
| `vallisneri2008use` | Yes, page 12 of arXiv:gr-qc/0703086v2 (Section IV B, below Eq. 46), and the introduction | The arXiv PDF |
| `vandersluis1969condition` | No | Title check; the bound was tested numerically (see `R03-whitening-samples.md`) |
| `kessy2018optimal`, `ieee2019ieee` | No | Title check |

What Vallisneri (2008) states.

- **Loss of digits (Section IV B, below Eq. 46).** "…the gist of Eq. (46) is that, roughly speaking, matrix inversion can amplify roundoff error by a factor κ, leading to the loss of up to log10 κ digits of precision." This is the sentence that the module docstring and `CONDITION_NUMBER_LIMIT` cite. The same section adds that "It may also be possible to improve the condition number by changing the units of source parameters", which the scaling to unit diagonal does.
- **Covariance at high signal-to-noise ratio (introduction).** The inverse Fisher matrix "represents the covariance (i.e., the multidimensional spread around the mode) of the posterior probability distribution" "in the high-SNR limit (or in the LSA)".

Both citations of the paper in this family pass against its text.

## Documented limitations

| Limitation | Stated at | Number reproduced | Visible to the user | Opinion |
|---|---|---|---|---|
| The Fisher rule of a sphere holds for a concentrated posterior away from the poles (new in this session) | Module docstring of `transforms/whiten.py`, after the approved wording | Within 1% up to a scale of 0.16 rad at latitudes up to 0.6 rad; 3.5% off at widths of (0.05, 0.02) rad at 1.45 rad | After the wording fix | Acceptable: near a pole a Fisher matrix in (longitude, latitude) is itself a poor description, and the chordal rows warn above 0.2 rad |

## Findings

F-044 to F-046 in `review/findings.md`. One error was found (F-044); it concerns a centre on a pole or outside its range and no number of a valid input.

## Decisions at the checkpoint (2026-12-04)

- F-044: fixed in this session, in its own commit, which precedes the commit of this record. A concrete centre that puts a sphere on a pole or outside the range of its polar form raises `ValueError` in all four forms; inside `jax.jit` such a centre gives a NaN sphere scale. A Claude Sonnet 5.5 subagent at xhigh effort implemented the change from the specification `scripts/review/R03/fix_polar_centre/specification.md`; the main session reviewed every line and reran every check.
- F-045: the wording fix is approved.
- F-046: session R4 judges the tolerance, with the zoo constant of the same value.

## The fix of F-044

Commit `806df9f`, "Check the polar centre of a Fisher whitening", four files.

- **Code.** `_check_fisher` raises `ValueError` for the first sphere whose polar centre does not lie strictly inside the range of its form; `_tangent_width` returns NaN for such a centre, so a traced centre gives a NaN scale in all four forms.
- **Texts.** The module docstring, the docstring of `from_fisher`, the `Raises` section of `compare` and the row "Fisher whitening" of `DESIGN.md`.
- **Tests.** 37 new cases in `tests/transforms/test_whiten.py`: 16 centres on a pole or outside the range raise; the message names the failing sphere of two; 16 centres one eryn margin inside a pole build; under `jax.jit` the scale is NaN off the range and equals the closed form inside.

Checks rerun by the main session on the fixed tree:

| Check | Result |
|---|---|
| `pytest tests/transforms tests/priors` | 174 passed (137 before) |
| `pytest tests/engines/test_compare.py tests/pipeline/test_pipeline_runner.py` | 131 passed |
| Coverage of `transforms/whiten.py` by its test file | no missed line or branch |
| `ruff check`, `ruff format --check`, `check_style.py`, `mypy`, `ty`, docs build with `-W` | pass |
| The 18 other Fisher cases and the 21 sample cases of this session, before against after | identical output files; the case with the centre on the pole now raises |

The subagent reports the same checks, and in addition identical bytes on 800 random valid centres against the module of commit `49520b8`; the main session did not rerun that comparison.

The subagent also pointed at the docstring of `_check_fisher_whitenings` in `pipeline/runner.py`, which named only a bad matrix; it gained the clause "or a centre that puts a sphere on a pole or outside its range" in the commit of this record, with the developers' approval.

Two points that the subagent raised and that stay open:

- The message ends "because the tangent plane has no east direction at a pole" also for a centre beyond a pole, where the reason is that the value is no coordinate of the sphere.
- `FisherChart.from_fisher` takes the same centre and has no such check (session R19).

The commit was made after the main session's own checks and the developers' approval, while the subagent was still running its checks; its report arrived afterwards and agrees.

## Approved simple fixes

**F-045, `transforms/whiten.py`, module docstring, paragraph "Sources".** "…which is the angular width of a concentrated posterior, so a Fisher whitening matches the covariance whitening of such a posterior." becomes:

> …which is the angular width of a concentrated posterior that lies several widths from the poles, so a Fisher whitening matches the covariance whitening of such a posterior.

## Notes for later sessions

- **R4:** `SYMMETRY_TOLERANCE` of `zoo/_checks.py` and of `transforms/whiten.py` is 10⁻¹⁰ without a stated reason (F-046). Measure the asymmetry that Fisher matrices from numerical derivatives show and propose a reason or another value for both.
- **R17:** with a Fisher whitening the joint rows of `compare` raise for an invalid centre after the fix; the per-parameter rows run in the flat space, where a sphere axis is a circle or an interval and no centre is checked.
- **R19:** `FisherChart.from_fisher` has its own treatment of the centre; this session did not read it.

## Not done

- The Fisher chart of the data space (session R19).
- No case with a matrix whose asymmetry lies between 10⁻¹² and 10⁻⁸.

## Cost of the family

One blind agent of 10 minutes with a script of 2 s; the package side and the edge cases under one minute; one page of Vallisneri (2008); the fix of F-044 by one subagent, with its review.
