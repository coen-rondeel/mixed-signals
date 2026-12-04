# R3, fourth family: the eryn coordinate map

Date: 2026-12-04. Code read: commit `49520b8` of the main branch, with a clean tree; eryn 1.2.6 at commit `aae1549` of its branch `feat-jaxpriors`, as `uv.lock` pins it. The family holds `ErynPhysical`, the map from eryn's sampling coordinates u to the physical parameters x, and the spaces on both sides of it. The rest of `priors/eryn_container.py` is outside the review, except `ErynPrior`, which session R16 reads.

## Scope

| Place | Location |
|---|---|
| Module docstring: spaces, topology, fixed parameters, physical parameters | `priors/eryn_container.py:1-57` |
| `from_eryn_priors` and its helpers for bounds, periods and spheres | `priors/eryn_container.py:133-181`, `:616-710` |
| `ErynPhysical`: maps, log-determinant, `map_space` | `priors/eryn_container.py:184-332` |
| Physical polar forms and spheres | `priors/eryn_container.py:95-101`, `:713-734` |
| Fixed parameters put back for eryn's calls | `priors/eryn_container.py:737-798` |
| Design text | `DESIGN.md` rows at lines 215, 219 and 225; text at 525, 707 and 709 |
| Call sites | `pipeline/_sources.py:286`; the engines take the transform as `transform=` |

## The seven checks

| Method | 1 Code against docstring | 2 Docstring against design | 3 Citation | 4 Numbers | 5 Validity | 6 Assumptions | 7 Call sites |
|---|---|---|---|---|---|---|---|
| Sampling space (`from_eryn_priors`: bounds, circles, spheres) | agrees | agrees | F-041 | agrees | not applicable | period tolerance stated | agree |
| `ErynPhysical.forward`, `inverse` | agrees | agrees | F-041 | agrees | wrapped library | none | agree |
| `ErynPhysical.log_abs_det_jacobian` | agrees | agrees | passes | agrees | sound: ln of the absolute value of dx/du | none | agree |
| `ErynPhysical.map_space` | F-043 | agrees | passes | agrees; F-042 | sound | none | agree |
| Fisher matrix and log prior through the map | agrees | agrees | passes | agrees | sound | none | agree |

Notes on the table:

- **Check 1, statements about eryn.** Read in eryn's source at the pinned commit: `log_jacobian` returns ln of the absolute value of du/dx at physical points (`priors/probdist.py:503`), so the package's sign is right; `forward_transform` goes from physical to sampling coordinates; a periodic coordinate is wrapped as x mod P (`utils/periodic.py:117`), so a periodic prior without finite bounds spans [0, P); `SineUniform` and `CosineUniform` shrink [−1, 1] by 10⁻¹² at each end (`priors/analytical.py:21`).
- **Check 1, fixed parameters.** A `DeltaFunction` in the middle of the vector is put back at its container position for eryn's calls and left out of the points; it adds nothing to the log-determinant.
- **Check 7.** The pipeline builds `ErynPhysical(priors)` for `transform: physical`, and the engines map the sets and the space with it.

## Evidence

Scripts and data: `scripts/review/R03/eryn_map/` in the developers' workspace (`inputs.npz`, `cases.json`, `package_side.py`, `package_outputs.json`, and the blind agent's `blind/blind.py`, `blind/blind_outputs.json`, `blind/open_choices.md` and `blind/task.md`), with `scripts/review/R03/make_inputs.py` and `compare_outputs.py`.

**Inputs.** Three containers with 17 priors:

- `galactic`: `LogUniform`, a uniform frequency, a `DeltaFunction` in third position, two uniform angles made periodic by the sampler dict, `SineUniform` and `CosineUniform`; one sphere in the form `sin_latitude`.
- `massive`: `Log10Uniform`, `InverseUniform`, `UniformInVolume`, `PowerLaw` with index −0.5, `PowerLaw` with index 2 on [−2, 3], `Gaussian`, a periodic longitude and `CosineUniform`; one sphere in the form `cos_colatitude`.
- `integer_keys`: `LogUniform` and a uniform prior under the keys 0 and 1, without names.

Per container 10 points and a batch of shape (2, 3) in the sampling coordinates, and a Fisher matrix with its centre. The blind agent had the class docstrings of eryn's priors and no eryn; it implemented every map from those docstrings.

**The package against the blind values**

| Quantity | Worst difference |
|---|---|
| Sampling space: names, topologies, units, bounds, spheres | identical |
| Physical parameters x = g(u), points and batch | 2.4 × 10⁻¹⁶, relative |
| Round trip to u | 5.2 × 10⁻¹⁵, relative |
| Log-determinant | 5.3 × 10⁻¹⁵, absolute |
| Jacobian | 1.1 × 10⁻¹⁵, relative |
| Mapped Fisher matrix | 7.8 × 10⁻¹⁶, relative |
| Physical space: names, labels, units, topologies, polar forms | identical |
| Physical bounds | 1.8 × 10⁻¹⁶, relative |
| Log prior before and after `map_sample_set` | 7.1 × 10⁻¹⁵, absolute |
| Eagerly against `jax.jit` | 3.6 × 10⁻¹⁵, absolute |
| A row alone against the batch | identical bits |

The mapped `log_prior` equals eryn's own `logpdf_physical` at the physical points exactly.

**Truth by another route (blind agent)**

| Check | Result |
|---|---|
| ln of the absolute value of dx/du by differentiation at 40 digits, per transformed prior | within 1.8 × 10⁻¹⁵ of the log-determinant; the other sign differs by 1.3 to 105 |
| Density of u moved by the Jacobian, against the shape that each eryn docstring states | constant ratio to 4 × 10⁻⁴¹ for the ten transformed priors; integral over the physical bounds 1 to 5 × 10⁻⁴¹ |
| Mapped log prior against closed forms in x | 7.1 × 10⁻¹⁵ |
| 200 000 draws about the centre with 10⁻⁶ times the inverse Fisher matrix, mapped | standard deviations within 0.39% of the mapped matrix (2.5 standard errors), correlations within 0.0022 |
| Unit vectors from the sampling coordinates and from the physical ones | 2.8 × 10⁻¹⁷ (`sin_latitude` against `latitude`) and 6.9 × 10⁻¹⁷ (`cos_colatitude` against `colatitude`) |

**Bounds of the physical space (F-042).** The physical bounds are the floating-point images of the sampling bounds:

| Prior | Bounds of the prior | Physical bounds of the mapped space |
|---|---|---|
| `LogUniform(1e-23, 1e-21)` | [1 × 10⁻²³, 1 × 10⁻²¹] | [9.999999999999995 × 10⁻²⁴, 1.0000000000000016 × 10⁻²¹] |
| `LogUniform(0.1, 50)` | [0.1, 50] | [0.10000000000000002, 49.99999999999999] |
| `UniformInVolume(0.5, 20)` | [0.5, 20] | [0.5, 19.999999999999996] |
| `SineUniform` | (−π/2, π/2) | ±1.5707949125969767, which is 1.414 × 10⁻⁶ rad inside the poles |
| `CosineUniform` | (0, π) | [1.414 × 10⁻⁶, π − 1.414 × 10⁻⁶] |

Samples that pass through the same map stay inside these bounds. The distance from a pole is the root of twice the margin of 10⁻¹².

**Baseline tests.** As for the first family: 137 passed in 20 s.

## Tests read

| Test | Truth | Note |
|---|---|---|
| `tests/priors/test_eryn_container.py:416` (maps) | eryn's own transforms | The wrapped library, as intended |
| `tests/priors/test_eryn_container.py:432` (log-determinant) | eryn's `log_jacobian`, and the determinant of the automatic Jacobian | The second is independent of eryn's `log_jacobian` |
| `tests/priors/test_eryn_container.py:459` (Fisher matrix) | Independent (closed-form derivatives) | |
| `tests/priors/test_eryn_container.py:489` (log prior of a mapped set) | eryn's physical density | |
| `tests/priors/test_eryn_container.py:519` to `:648` (physical space) | Literal values | Renaming, order of bounds, polar forms and the four refusals |

No test compares the maps with closed forms that are independent of eryn; the blind recomputation of this session does.

## Choices that the documentation left open

The blind agent listed 25 points (`blind/open_choices.md`). Those that a reader could decide differently:

- The name of a transformed parameter without a `name_phys` (F-043).
- The sampling bounds of the power-law priors are sorted in increasing order ([0.1, 1] for an `InverseUniform` on [1, 10]).
- A negative sampling coordinate of an odd power takes the real root.
- The module docstring says that a density "moves with" ln of the determinant, without the sign; the base class states that it loses that term.
- The space of a transformed prior with one infinite bound is not described; no input has one.

## Sources

| Source | Opened | Basis |
|---|---|---|
| eryn at commit `aae1549` | Yes: `priors/probdist.py:474-545`, `priors/analytical.py` (the transforms of each class), `priors/base.py:417-470`, `:504-560`, `utils/periodic.py:117` | The installed package |
| `karnesis2023eryn` | No | See F-041 |
| `papamakarios2021normalizing`, `jeffreys1946invariant` | No | Title check; confirmed by differentiation and by draws |

## Documented limitations

None is listed for this family.

## Findings

F-041 to F-043 in `review/findings.md`. No error was found: the maps, the sign of the log-determinant, the mapped Fisher matrix, the mapped prior density and both spaces agree with a recomputation that does not use eryn.

## Decisions at the checkpoint (2026-12-04)

- F-041: the transforms are defined only in the branch of eryn. A software entry for that branch joins the bibliography and is cited for the transforms. The developers confirmed the drafted entry at the end of the session.
- F-042: recorded; session R5 measures what a sample one rounding step outside a bound does to the bounded kernel estimate and to the railing score.
- F-043: the wording fix is approved.

## Approved simple fixes

**F-043, `priors/eryn_container.py`, docstring of `ErynPhysical.map_space`.** "A transformed parameter takes eryn's ``name_phys`` as its name and label and has no unit, because eryn's label and unit describe the sampled coordinate." becomes:

> A transformed parameter takes eryn's ``name_phys`` as its name and label, or keeps its sampling name when the prior has none, and has no unit, because eryn's label and unit describe the sampled coordinate.

**F-041, `docs/references.bib` and the reference list of `DESIGN.md`.** The new entry `katz2026eryn`: M. L. Katz (2026), "Eryn: an omni-MCMC sampling package", software, version 1.2.6, branch `feat-jaxpriors`, commit `aae15495e8a1f848f81b9181dc009a28d0289225`, accessed 2026-12-04; its note states that the branch is not released, so the year is that of access. Author, title and version come from the metadata of the installed package, the branch and the commit from `uv.lock`. It is cited next to `karnesis2023eryn` in the module docstring of `priors/eryn_container.py`, in the docstrings of `from_eryn_priors`, `ErynPhysical`, `ErynPrior`, `PolarForm` and `ParamSpace.from_eryn_priors`, and in the eryn paragraph and the table "Sources by method" of `DESIGN.md`.

## Notes for later sessions

- **R5:** a posterior stated in physical parameters by another sampler can hold a sample exactly on a prior bound, which lies one rounding step outside the mapped bounds (F-042). Measure the bounded kernel estimate and the railing score for such a sample.
- **R16:** the mapped `log_prior` equals eryn's `logpdf_physical`; `ErynPrior(coordinates="physical")` rests on the same sign.

## Not done

- Joint priors, nested containers, priors over several parameters and a transformed prior with a periodic boundary were read and not run.
- Karnesis et al. (2023) was not opened.

## Cost of the family

One blind agent of 8 minutes with a script under 1 s; the package side under one minute; reading of about 520 lines of source, 240 lines of tests and about 300 lines of eryn.
