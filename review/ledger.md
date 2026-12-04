# Method ledger

One row per method of the review, at the commit that holds the record of session R3 (2026-12-04; it follows the commit that checks the polar centre of a Fisher whitening). The file is generated: line numbers come from the parsed source, and the session of each row follows the session table of `REVIEW.md`. Regenerate it with `scripts/review/R00/cross_checks.py` and `build_ledger.py` of the workspace after the source changes.

- **Type:** T textbook formula, W wrapped library call, A published method adapted by the package, D construction derived by the package. An empty cell is classified when its session reviews the method.
- **Sources cited:** the citation keys of the docstring of the definition; "(module docstring)" means that only the module docstring cites.
- **Checks:** the validation checks that name the method under "Supports". A star marks a check that is not on the validation page.
- **Status:** open, or the session report that holds the seven checks, the design rows, the tests read and the call sites of the method.

## R1 Pilot and base statistics

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `COST_BUDGET` | constant | `_config.py:39` |  | (module docstring) |  | R1 base statistics: not a method |
| `PRNG_IMPLEMENTATION` | constant | `_config.py:47` |  | salmon2011parallel, jax2019prng |  | R1 base statistics: reviewed |
| `enable_float64` | function | `_config.py:58` |  | (module docstring) |  | R1 base statistics: not a method |
| `float64_enabled` | function | `_config.py:67` |  | (module docstring) |  | R1 base statistics: not a method |
| `N_EFF_RELATIVE_TOLERANCE` | constant | `core/samples.py:84` |  | (module docstring) |  | R1 base statistics: reviewed |
| `SampleShape` | class | `core/samples.py:105` |  | (module docstring) |  | R1 base statistics: not a method |
| `kish_effective_sample_size` | function | `core/samples.py:118` | T | kish1965survey |  | R1 base statistics: reviewed |
| `weighted_covariance` | function | `core/samples.py:143` | T | harris2020array, chan1983algorithms, owen2013monte |  | R1 base statistics: reviewed |
| `SampleSet` (from_npz:668, to_npz:698, from_table:720, from_hdf5:757, shape:800, effective_sample_size:804, normalized_log_weights:814, normalized_weights:818, select:822, take_samples:867, to_arrays:900) | class | `core/samples.py:555` |  | kish1965survey |  | R1 base statistics: reviewed (effective size, normalised weights, range of n_eff; the container is not a method) |
| `AxisBlocks` | class | `core/space.py:56` |  | (module docstring) |  | R1 base statistics: reviewed |
| `Parameter` (period:122) | class | `core/space.py:72` |  | (module docstring) |  | R1 base statistics: reviewed |
| `ParamSpace` (names:185, axis_blocks:190, index:220, from_eryn_priors:241, from_yaml_text:281, from_yaml:293, to_yaml_text:304, to_yaml:318) | class | `core/space.py:129` |  | karnesis2023eryn, katz2026eryn |  | R1 base statistics: reviewed (axis blocks; the readers are not methods) |
| `AZIMUTH_PERIOD` | constant | `core/topology.py:48` |  | (module docstring) |  | R1 base statistics: reviewed |
| `Topology` | class | `core/topology.py:55` |  | (module docstring) |  | R1 base statistics: not a method |
| `Sphere` | class | `core/topology.py:101` |  | (module docstring) |  | R1 base statistics: not a method |
| `check_bounds` | function | `core/topology.py:142` |  | (module docstring) |  | R1 base statistics: reviewed |
| `check_sphere_azimuth` | function | `core/topology.py:179` |  | (module docstring) |  | R1 base statistics: reviewed |
| `check_sphere_polar` | function | `core/topology.py:198` |  | (module docstring) |  | R1 base statistics: reviewed |
| `wrap` | function | `core/topology.py:224` | T | (module docstring) |  | R1 base statistics: reviewed |
| `gaussian_kl` | function | `metrics/moments.py:108` | T, A on circles | kullback1951information, rasmussen2006gaussian |  | R1 pilot: reviewed |
| `SEED_LIMIT` | constant | `prng.py:46` |  | (module docstring) |  | R1 base statistics: reviewed |
| `KEY_TEXT_PATTERN` | constant | `prng.py:49` |  | (module docstring) |  | R1 base statistics: reviewed |
| `root_key` | function | `prng.py:60` |  | salmon2011parallel, jax2019prng |  | R1 base statistics: reviewed |
| `derive_key` | function | `prng.py:83` |  | claessen2013splittable, nist2015secure |  | R1 base statistics: reviewed |
| `format_key` | function | `prng.py:115` |  | (module docstring) |  | R1 base statistics: reviewed |
| `parse_key` | function | `prng.py:130` |  | (module docstring) |  | R1 base statistics: reviewed |
| `_kl_sigma` | function | `sigma/maps.py:374` |  | (module docstring) |  | R1 pilot: reviewed |
| `_kl_shape_ratio` | function | `sigma/maps.py:744` |  | (module docstring) |  | R1 pilot: reviewed |
| `gaussian_kl` | function | `zoo/closed_forms.py:133` | T, A on circles | kullback1951information, rasmussen2006gaussian |  | R1 pilot: reviewed |

## R2 Directional statistics

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `circular_standard_deviation` | function | `core/samples.py:188` | T | mardia2000directional |  | R2 circle statistics: reviewed |
| `mean_resultant_length` | function | `core/samples.py:231` | T | mardia2000directional |  | R2 circle statistics: reviewed |
| `circular_mean` | function | `core/samples.py:260` | T | mardia2000directional |  | R2 circle statistics: reviewed |
| `unwrap_about` | function | `core/samples.py:301` | T | mardia2000directional |  | R2 circle statistics: reviewed |
| `spherical_width` | function | `core/samples.py:325` | D | mardia2000directional, fisher1953dispersion | `sphere-width` | R2 sphere statistics: reviewed |
| `SPHERE_RELATIVE_TOLERANCE` | constant | `core/topology.py:51` |  | (module docstring) |  | R2 sphere statistics: reviewed |
| `PolarForm` (bounds:86) | class | `core/topology.py:63` | T | mardia2000directional, karnesis2023eryn, katz2026eryn |  | R2 sphere statistics: reviewed |
| `sphere_coordinates` | function | `core/topology.py:242` | T | (module docstring) |  | R2 sphere statistics: reviewed |
| `unit_vectors` | function | `core/topology.py:266` | T | mardia2000directional |  | R2 sphere statistics: reviewed |
| `von_mises_fisher` | function | `zoo/cases.py:1016` | T | fisher1953dispersion, mardia2000directional |  | R2 sphere statistics: reviewed (sphere rows; the KL and Hellinger rows belong to R9) |
| `SMALL_CONCENTRATION` | constant | `zoo/closed_forms.py:95` | D | (module docstring) |  | R2 sphere statistics: reviewed |
| `wrapped_normal_resultant_length` | function | `zoo/closed_forms.py:989` | T | mardia2000directional |  | R2 wrapped Gaussian: reviewed |
| `von_mises_fisher_resultant_length` | function | `zoo/closed_forms.py:1192` | T | fisher1953dispersion, mardia2000directional |  | R2 sphere statistics: reviewed |
| `von_mises_fisher_log_normaliser` | function | `zoo/closed_forms.py:1216` | T | fisher1953dispersion, mardia2000directional |  | R2 sphere statistics: reviewed |
| `WrappedGaussian` (param_count:516, sample:520, log_prob:528) | class | `zoo/distributions.py:450` | T | mardia2000directional |  | R2 wrapped Gaussian: reviewed |
| `VonMisesFisher` (param_count:615, sample:619, log_prob:644) | class | `zoo/distributions.py:538` | T | fisher1953dispersion, fisher1987statistical, mardia2000directional |  | R2 sphere statistics: reviewed |

## R3 Transforms and whitening

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `ErynPhysical` (forward:225, inverse:232, log_abs_det_jacobian:239, description:252, map_space:256) | class | `priors/eryn_container.py:185` | W | karnesis2023eryn, katz2026eryn, papamakarios2021normalizing, jeffreys1946invariant |  | R3 eryn map: reviewed |
| `COMPOSITION_SEPARATOR` | constant | `transforms/base.py:47` |  | (module docstring) |  | R3 transform base: not a method |
| `IDENTITY_DESCRIPTION` | constant | `transforms/base.py:50` |  | (module docstring) |  | R3 transform base: not a method |
| `Transform` (forward:72, inverse:78, log_abs_det_jacobian:84, description:91, jacobian:94, map_fisher:113, map_space:142, map_sample_set:159) | class | `transforms/base.py:60` | T, W | papamakarios2021normalizing, jeffreys1946invariant |  | R3 transform base: reviewed |
| `Compose` (forward:222, inverse:230, log_abs_det_jacobian:238, description:249, jacobian:255, map_fisher:266, map_space:277) | class | `transforms/base.py:187` | T | papamakarios2021normalizing |  | R3 transform base: reviewed |
| `FLOAT64_EPSILON` | constant | `transforms/whiten.py:107` | T | ieee2019ieee |  | R3 whitening from a Fisher matrix: reviewed |
| `CONDITION_NUMBER_LIMIT` | constant | `transforms/whiten.py:114` | A | vallisneri2008use |  | R3 whitening from a Fisher matrix: reviewed |
| `SYMMETRY_TOLERANCE` | constant | `transforms/whiten.py:124` |  | (module docstring) |  | R3 whitening from a Fisher matrix: reviewed (the reason of its value waits for R4) |
| `WhiteningSource` | class | `transforms/whiten.py:132` |  | (module docstring) |  | R3 whitening from samples: not a method |
| `Whitening` (from_samples:206, from_fisher:298, forward:391, inverse:401, log_abs_det_jacobian:411, description:418, map_space:423) | class | `transforms/whiten.py:168` | A, D | kessy2018optimal, mardia2000directional, mahalanobis1936generalised, johnson2007applied, vandersluis1969condition, vallisneri2008use |  | R3 whitening from samples and from a Fisher matrix: reviewed |
| `_sample_parts_kernel` | function | `transforms/whiten.py:575` | A | (module docstring) |  | R3 whitening from samples: reviewed |
| `_tangent_width` | function | `transforms/whiten.py:635` | D | (module docstring) |  | R3 whitening from a Fisher matrix: reviewed |
| `_fisher_parts_kernel` | function | `transforms/whiten.py:661` | A | (module docstring) |  | R3 whitening from a Fisher matrix: reviewed |

## R4 Zoo base

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `SYMMETRY_TOLERANCE` | constant | `zoo/_checks.py:16` |  | (module docstring) |  | open |
| `require` | function | `zoo/_checks.py:20` |  | (module docstring) |  | open |
| `require_covariance` | function | `zoo/_checks.py:32` |  | (module docstring) |  | open |
| `cholesky` | function | `zoo/_checks.py:46` |  | (module docstring) |  | open |
| `vector` | function | `zoo/_checks.py:52` |  | (module docstring) |  | open |
| `matrix` | function | `zoo/_checks.py:63` |  | (module docstring) |  | open |
| `check_finite` | function | `zoo/_checks.py:73` |  | (module docstring) |  | open |
| `check_positive` | function | `zoo/_checks.py:79` |  | (module docstring) |  | open |
| `check_count` | function | `zoo/_checks.py:85` |  | (module docstring) |  | open |
| `REFERENCE_SCHEMA` | constant | `zoo/cases.py:138` |  | (module docstring) |  | open |
| `ReferenceBasis` | class | `zoo/cases.py:179` |  | (module docstring) |  | open |
| `ZooCase` (sample:227, log_prob:253, reference_value:270) | class | `zoo/cases.py:187` |  | (module docstring) |  | open |
| `QUADRATURE_REACH` | constant | `zoo/closed_forms.py:86` |  | (module docstring) |  | open |
| `PANELS_PER_FEATURE` | constant | `zoo/closed_forms.py:89` |  | (module docstring) |  | open |
| `GAUSS_LEGENDRE_ORDER` | constant | `zoo/closed_forms.py:92` |  | (module docstring) |  | open |
| `CROSSING_RESOLUTION` | constant | `zoo/closed_forms.py:104` |  | (module docstring) |  | open |
| `log_normal_mass` | function | `zoo/closed_forms.py:940` |  | (module docstring) |  | open |
| `_quadrature` | function | `zoo/closed_forms.py:1889` |  | (module docstring) |  | open |
| `_crossings` | function | `zoo/closed_forms.py:1906` |  | (module docstring) |  | open |
| `_quadratic_roots` | function | `zoo/closed_forms.py:1943` |  | (module docstring) |  | open |
| `_window_quadrature` | function | `zoo/closed_forms.py:2040` |  | (module docstring) |  | open |
| `WRAPPING_REACH` | constant | `zoo/distributions.py:69` |  | (module docstring) |  | open |
| `ZooDistribution` (param_count:81, sample:85, log_prob:99) | class | `zoo/distributions.py:76` |  | (module docstring) |  | open |
| `Gaussian` (param_count:149, sample:153, log_prob:160) | class | `zoo/distributions.py:112` |  | (module docstring) |  | open |
| `TwistedGaussian` (param_count:211, sample:215, log_prob:223) | class | `zoo/distributions.py:172` |  | haario1999adaptive, sejdinovic2014kernel |  | open |
| `GaussianMixture` (param_count:309, sample:313, log_prob:327) | class | `zoo/distributions.py:239` |  | (module docstring) |  | open |
| `TruncatedGaussian` (param_count:408, sample:412, log_prob:437) | class | `zoo/distributions.py:344` |  | devroye1986non, barr1999mean |  | open |

## R5 Density estimators

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `GRID_POINTS` | constant | `diagnostics/railing.py:43` |  | (module docstring) |  | open |
| `RailingScores` | class | `diagnostics/railing.py:50` |  | (module docstring) |  | open |
| `railed_parameters` | function | `diagnostics/railing.py:59` |  | (module docstring) |  | open |
| `railing_scores` | function | `diagnostics/railing.py:76` | D | jones1996simple | `kde-railing` | open |
| `IMAGE_REACH` | constant | `estimators/base.py:73` |  | (module docstring) |  | open |
| `RAYLEIGH_THRESHOLD` | constant | `estimators/base.py:80` |  | mardia2000directional |  | open |
| `WIDTH_MARGIN` | constant | `estimators/base.py:92` |  | (module docstring) |  | open |
| `CHUNK_ENTRIES` | constant | `estimators/base.py:94` |  | (module docstring) |  | open |
| `EstimatorSettings` (to_json:110) | class | `estimators/base.py:98` |  | (module docstring) |  | open |
| `Estimator` (log_density:125, resolved_settings:137) | class | `estimators/base.py:115` |  | (module docstring) |  | open |
| `_unwrap_circles` | function | `estimators/base.py:259` | A | (module docstring) |  | open |
| `_warn_about_unresolved_circles` | function | `estimators/base.py:283` | A | (module docstring) |  | open |
| `_image_count` | function | `estimators/base.py:318` | D | (module docstring) |  | open |
| `_image_table` | function | `estimators/base.py:353` | D | (module docstring) |  | open |
| `_winding_images` | function | `estimators/base.py:374` | D | (module docstring) |  | open |
| `CovarianceFactor` | class | `estimators/base.py:405` |  | (module docstring) |  | open |
| `factor_covariance` | function | `estimators/base.py:418` | T, threshold D | vandersluis1969condition |  | open |
| `GaussianSettings` | class | `estimators/gaussian.py:67` |  | (module docstring) |  | open |
| `GaussianDensity` (fit:101, log_density:165, sample:184) | class | `estimators/gaussian.py:73` | A | harris2020array, mardia2000directional, efron1993introduction |  | open |
| `SILVERMAN` | constant | `estimators/kde.py:114` |  | (module docstring) |  | open |
| `MINIMUM_SAMPLE_SIZES` | constant | `estimators/kde.py:117` | D | silverman1986density |  | open |
| `KernelDensitySettings` | class | `estimators/kde.py:162` |  | silverman1986density |  | open |
| `KernelDensity` (fit:214, log_density:309, resolved_settings:332) | class | `estimators/kde.py:179` | W, A | jax2022gaussian, silverman1986density, jones1996simple | `kde-railing` | open |
| `_corrected_log_density_kernel` | function | `estimators/kde.py:580` | A | (module docstring) |  | open |
| `_corrected_mass_kernel` | function | `estimators/kde.py:596` | A | (module docstring) |  | open |
| `railing_score` | function | `zoo/closed_forms.py:965` |  | (module docstring) |  | open |

## R6 Nulls core

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `NULL_DRAWS` | constant | `_config.py:15` |  | phipson2010permutation, cowan2011asymptotic |  | open |
| `permutation_side_size` | function | `nulls/permutation.py:73` | D | kish1965survey, good2005permutation | `permutation-thinned-chains` | open |
| `permutation_null` | function | `nulls/permutation.py:127` | A | good2005permutation, kish1965survey | `permutation-uniformity`, `permutation-weights`, `weighted-joint-null*` | open |
| `Construction` | class | `nulls/plan.py:63` |  | (module docstring) |  | open |
| `NullPlan` (recipe:94) | class | `nulls/plan.py:80` |  | (module docstring) |  | open |
| `random_sides` | function | `nulls/plan.py:118` | T | good2005permutation |  | open |
| `null_draws` | function | `nulls/plan.py:164` |  | (module docstring) |  | open |
| `split_half_side_size` | function | `nulls/split_half.py:55` | D | kish1965survey, good2005permutation | `split-half` | open |
| `split_half_null` | function | `nulls/split_half.py:116` | A | good2005permutation, kish1965survey | `split-half` | open |
| `SubtractionSpace` | class | `sigma/maps.py:222` |  | (module docstring) |  | open |
| `SUBTRACTION_SPACES` | constant | `sigma/maps.py:240` | D | (module docstring) | `effect-recovery` | open |
| `null_subtract` | function | `sigma/maps.py:290` | D | (module docstring) | `effect-recovery` | open |
| `SIGMA_EFF_MAPS` | constant | `sigma/maps.py:392` |  | (module docstring) |  | open |
| `sigma_eff` | function | `sigma/maps.py:460` | D | kullback1951information, smirnov1948table, kuiper1960tests, bhattacharyya1943measure, fukunaga1990introduction, gretton2012kernel, szekely2013energy, johnson1995continuous, janati2020entropic, lin1991divergence, pettitt1976two, scholz1987k, silverman1986density, wang2009divergence | `effect-recovery`, `signed-maps` | open |
| `_magnitude_sigma` | function | `sigma/maps.py:541` |  | (module docstring) |  | open |
| `Tail` | class | `sigma/significance.py:108` |  | (module docstring) |  | open |
| `empirical_p_value` | function | `sigma/significance.py:123` | T | phipson2010permutation |  | open |
| `sigma_sig` | function | `sigma/significance.py:164` | T | cowan2011asymptotic |  | open |

## R7 Moment metrics

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `Terms` | class | `metrics/moments.py:94` |  | (module docstring) |  | open |
| `gaussian_w2` | function | `metrics/moments.py:150` | T, A on circles | dowson1982frechet, givens1984class |  | open |
| `gaussian_hellinger` | function | `metrics/moments.py:198` | T, A on circles | hellinger1909neue, bhattacharyya1943measure, fukunaga1990introduction |  | open |
| `mean_shift` | function | `metrics/moments.py:248` | A | glass1981meta, cohen1988statistical, mardia2000directional |  | open |
| `width_ratio` | function | `metrics/moments.py:305` | A | nakagawa2015meta, harris2020array, mardia2000directional |  | open |
| `_distance` | function | `sigma/maps.py:370` |  | (module docstring) |  | open |
| `_hellinger_sigma` | function | `sigma/maps.py:383` |  | (module docstring) |  | open |
| `r_eff` | function | `sigma/maps.py:680` | D | nakagawa2015meta, kullback1951information, givens1984class, bhattacharyya1943measure | `width-recovery` | open |
| `_w2_shape_ratio` | function | `sigma/maps.py:764` |  | (module docstring) |  | open |
| `_w2_shape_pooled_ratio` | function | `sigma/maps.py:769` |  | (module docstring) |  | open |
| `_hellinger_shape_ratio` | function | `sigma/maps.py:779` |  | (module docstring) |  | open |
| `gaussians` | function | `zoo/cases.py:397` |  | kullback1951information, dowson1982frechet, bhattacharyya1943measure |  | open |
| `shifted_gaussians` | function | `zoo/cases.py:445` |  | (module docstring) |  | open |
| `scaled_gaussians` | function | `zoo/cases.py:496` |  | (module docstring) |  | open |
| `rotated_gaussians` | function | `zoo/cases.py:548` |  | (module docstring) |  | open |
| `banana` | function | `zoo/cases.py:632` |  | haario1999adaptive, sejdinovic2014kernel, cover2006elements |  | open |
| `gaussian_mixture` | function | `zoo/cases.py:680` |  | schilling2002human, kullback1951information |  | open |
| `railed_gaussians` | function | `zoo/cases.py:781` |  | barr1999mean |  | open |
| `gaussian_w2` | function | `zoo/closed_forms.py:165` | T, A on circles | dowson1982frechet, givens1984class |  | open |
| `gaussian_hellinger` | function | `zoo/closed_forms.py:201` | T, A on circles | hellinger1909neue, bhattacharyya1943measure, fukunaga1990introduction |  | open |
| `mahalanobis_shift` | function | `zoo/closed_forms.py:386` |  | (module docstring) |  | open |
| `normal_mixture_kl` | function | `zoo/closed_forms.py:568` |  | kullback1951information, davis1984methods |  | open |
| `twisted_gaussian_moments` | function | `zoo/closed_forms.py:614` |  | haario1999adaptive, sejdinovic2014kernel |  | open |
| `twisted_gaussian_kl` | function | `zoo/closed_forms.py:655` |  | haario1999adaptive, cover2006elements |  | open |
| `truncated_normal_moments` | function | `zoo/closed_forms.py:687` |  | barr1999mean |  | open |
| `truncated_normal_kl` | function | `zoo/closed_forms.py:721` |  | kullback1951information, barr1999mean |  | open |

## R8 Marginal metrics

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `PANEL_COUNT` | constant | `metrics/marginal.py:97` |  | (module docstring) |  | open |
| `PANEL_BANDWIDTHS` | constant | `metrics/marginal.py:104` |  | (module docstring) |  | open |
| `MarginalDistances` | class | `metrics/marginal.py:114` |  | (module docstring) |  | open |
| `KdeDivergences` | class | `metrics/marginal.py:125` |  | (module docstring) |  | open |
| `ks_statistic` | function | `metrics/marginal.py:157` | A | smirnov1948table, virtanen2020scipy |  | open |
| `kuiper_statistic` | function | `metrics/marginal.py:188` | A | kuiper1960tests, maag1968vnm |  | open |
| `anderson_darling_distance` | function | `metrics/marginal.py:222` | A, circle cut D | pettitt1976two, scholz1987k, linden2026weighted |  | open |
| `wasserstein_distance` | function | `metrics/marginal.py:256` | T | vallender1974calculation, virtanen2020scipy |  | open |
| `circle_wasserstein_distance` | function | `metrics/marginal.py:287` | T | rabin2011transportation |  | open |
| `ks_metric_names` | function | `metrics/marginal.py:323` |  | (module docstring) |  | open |
| `marginal_distances` | function | `metrics/marginal.py:338` | A | smirnov1948table, kuiper1960tests, maag1968vnm, pettitt1976two, scholz1987k, vallender1974calculation, rabin2011transportation, mardia2000directional |  | open |
| `shared_bandwidth_factor` | function | `metrics/marginal.py:400` | D | silverman1986density, kish1965survey |  | open |
| `kde_divergences` | function | `metrics/marginal.py:430` | A | lin1991divergence, hellinger1909neue, davis1984methods |  | open |
| `marginal_kde_divergences` | function | `metrics/marginal.py:470` | A | silverman1986density, jones1996simple, lin1991divergence, hellinger1909neue |  | open |
| `_distribution_steps` | function | `metrics/marginal.py:544` |  | (module docstring) |  | open |
| `_anderson_darling_from_steps` | function | `metrics/marginal.py:584` |  | (module docstring) |  | open |
| `_circle_wasserstein_from_steps` | function | `metrics/marginal.py:608` |  | (module docstring) |  | open |
| `_kde_divergences_kernel` | function | `metrics/marginal.py:739` |  | (module docstring) |  | open |
| `_ks_sigma` | function | `sigma/maps.py:378` |  | (module docstring) |  | open |
| `QUADRATURE_METRICS` | constant | `sigma/maps.py:456` |  | (module docstring) |  | open |
| `_quadrature_shift` | function | `sigma/maps.py:882` |  | (module docstring) |  | open |
| `wrapped_gaussians` | function | `zoo/cases.py:901` |  | mardia2000directional |  | open |
| `TRACED_WINDINGS` | constant | `zoo/closed_forms.py:107` |  | (module docstring) |  | open |
| `normal_ks` | function | `zoo/closed_forms.py:415` |  | smirnov1948table |  | open |
| `normal_w1` | function | `zoo/closed_forms.py:446` |  | vallender1974calculation, leone1961folded |  | open |
| `normal_hellinger` | function | `zoo/closed_forms.py:477` |  | hellinger1909neue, bhattacharyya1943measure |  | open |
| `normal_js` | function | `zoo/closed_forms.py:506` |  | lin1991divergence, davis1984methods |  | open |
| `normal_anderson_darling` | function | `zoo/closed_forms.py:536` |  | pettitt1976two, scholz1987k, davis1984methods |  | open |
| `truncated_normal_ks` | function | `zoo/closed_forms.py:761` |  | smirnov1948table, barr1999mean |  | open |
| `truncated_normal_w1` | function | `zoo/closed_forms.py:798` |  | vallender1974calculation, barr1999mean |  | open |
| `truncated_normal_hellinger` | function | `zoo/closed_forms.py:833` |  | hellinger1909neue, bhattacharyya1943measure |  | open |
| `truncated_normal_js` | function | `zoo/closed_forms.py:868` |  | lin1991divergence, davis1984methods |  | open |
| `truncated_normal_anderson_darling` | function | `zoo/closed_forms.py:902` |  | pettitt1976two, scholz1987k, davis1984methods |  | open |
| `wrapped_normal_kuiper` | function | `zoo/closed_forms.py:1023` |  | kuiper1960tests, mardia2000directional |  | open |
| `wrapped_normal_w1` | function | `zoo/closed_forms.py:1059` |  | rabin2011transportation, mardia2000directional |  | open |
| `wrapped_normal_anderson_darling` | function | `zoo/closed_forms.py:1096` |  | pettitt1976two, scholz1987k, mardia2000directional, davis1984methods |  | open |
| `wrapped_normal_js` | function | `zoo/closed_forms.py:1130` |  | lin1991divergence, mardia2000directional |  | open |
| `wrapped_normal_hellinger` | function | `zoo/closed_forms.py:1161` |  | hellinger1909neue, mardia2000directional |  | open |
| `_wrapped_quadrature` | function | `zoo/closed_forms.py:2155` |  | (module docstring) |  | open |

## R9 Kernel metrics

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `SAMPLE_CAP` | constant | `_config.py:27` |  | (module docstring) | `costs` | open |
| `cap_samples` | function | `metrics/_cap.py:40` | D | politis1999subsampling |  | open |
| `cap_pair` | function | `metrics/_cap.py:99` | D | politis1999subsampling |  | open |
| `read_and_cap_pair` | function | `metrics/_cap.py:187` |  | (module docstring) |  | open |
| `embedding_size` | function | `metrics/_embedding.py:27` |  | (module docstring) |  | open |
| `embed` | function | `metrics/_embedding.py:33` | D | (module docstring) |  | open |
| `BANDWIDTH_SAMPLE_SIZE` | constant | `metrics/kernel.py:97` |  | gretton2012kernel |  | open |
| `median_bandwidth` | function | `metrics/kernel.py:110` | A | gretton2012kernel, garreau2017large |  | open |
| `maximum_mean_discrepancy` | function | `metrics/kernel.py:172` | A | gretton2012kernel | `chords-and-arcs` | open |
| `energy_distance` | function | `metrics/kernel.py:235` | A | baringhaus2004new, szekely2013energy | `chords-and-arcs` | open |
| `_weighted_median` | function | `metrics/kernel.py:482` |  | (module docstring) |  | open |
| `KERNEL_METRICS` | constant | `sigma/maps.py:417` |  | (module docstring) |  | open |
| `_mmd_sigma` | function | `sigma/maps.py:798` |  | (module docstring) |  | open |
| `_chi_mean_excess` | function | `sigma/maps.py:816` |  | (module docstring) |  | open |
| `_energy_of_shift` | function | `sigma/maps.py:844` |  | (module docstring) |  | open |
| `_energy_sigma_kernel` | function | `sigma/maps.py:862` |  | (module docstring) |  | open |
| `von_mises_fisher_kl` | function | `zoo/closed_forms.py:1239` |  | kullback1951information, fisher1953dispersion, mardia2000directional |  | open |
| `von_mises_fisher_hellinger` | function | `zoo/closed_forms.py:1274` |  | hellinger1909neue, bhattacharyya1943measure, fisher1953dispersion |  | open |

## R10 kNN

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `WEIGHT_TOLERANCE` | constant | `estimators/knn.py:92` |  | (module docstring) |  | open |
| `EUCLIDEAN_NORM` | constant | `estimators/knn.py:95` |  | (module docstring) |  | open |
| `MAXIMUM_NORM` | constant | `estimators/knn.py:98` |  | (module docstring) |  | open |
| `NearestNeighbourSettings` | class | `estimators/knn.py:102` |  | loftsgaarden1965nonparametric, kraskov2004mutual |  | open |
| `NearestNeighbours` (fit:146, dimension:213, neighbour_distance:218, leave_one_out_distance:237, log_density:247, leave_one_out_log_density:280, count_within:304, leave_one_out_count:334) | class | `estimators/knn.py:122` | A | loftsgaarden1965nonparametric, kozachenko1987sample, wang2009divergence, smith1992bayesian, ashton2019bilby, kraskov2004mutual |  | open |
| `_log_unit_ball` | function | `estimators/knn.py:560` |  | (module docstring) |  | open |
| `KL_NEIGHBOURS` | constant | `metrics/divergence.py:104` | D | (module docstring) | `knn-ranks` | open |
| `JS_NEIGHBOURS` | constant | `metrics/divergence.py:112` | D | (module docstring) | `knn-ranks` | open |
| `HELLINGER_NEIGHBOURS` | constant | `metrics/divergence.py:120` | D | poczos2011estimation | `knn-ranks` | open |
| `knn_kl_divergence` | function | `metrics/divergence.py:134` | A | wang2009divergence |  | open |
| `knn_js_divergence` | function | `metrics/divergence.py:199` | A | lin1991divergence, kozachenko1987sample, kraskov2004mutual |  | open |
| `knn_hellinger_distance` | function | `metrics/divergence.py:286` | A | poczos2011estimation, renyi1961measures, hellinger1909neue, bhattacharyya1943measure |  | open |
| `_bhattacharyya` | function | `metrics/divergence.py:520` |  | (module docstring) |  | open |
| `_hellinger_from_distances_kernel` | function | `metrics/divergence.py:542` |  | (module docstring) |  | open |
| `KNN_KL_SHIFTS` | constant | `sigma/calibration.py:140` |  | (module docstring) | `knn-kl-calibration` | open |
| `KNN_BOUNDED_SHIFTS` | constant | `sigma/calibration.py:149` |  | (module docstring) | `knn-bounded-calibration*` | open |
| `KNN_REPLICATES` | constant | `sigma/calibration.py:161` |  | (module docstring) |  | open |
| `KNN_CURVE_METRICS` | constant | `sigma/calibration.py:170` |  | (module docstring) |  | open |
| `CalibrationCurve` | class | `sigma/calibration.py:191` |  | (module docstring) |  | open |
| `knn_curve` | function | `sigma/calibration.py:200` | D | wang2009divergence, lin1991divergence, kozachenko1987sample, kraskov2004mutual, poczos2011estimation, good2005permutation | `knn-kl-calibration`, `knn-bounded-calibration*` | open |
| `_curve_sigma` | function | `sigma/maps.py:923` |  | (module docstring) |  | open |
| `curve_lower_bound` | function | `sigma/maps.py:955` | D | (module docstring) | `knn-bounded-calibration*` | open |

## R11 Optimal transport

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `SINKHORN_EPSILON_FACTOR` | constant | `metrics/ot/sinkhorn.py:86` | D | (module docstring) | `sinkhorn-epsilon` | open |
| `SINKHORN_THRESHOLD` | constant | `metrics/ot/sinkhorn.py:97` |  | (module docstring) |  | open |
| `SINKHORN_MAX_ITERATIONS` | constant | `metrics/ot/sinkhorn.py:106` |  | (module docstring) |  | open |
| `sinkhorn_divergence` | function | `metrics/ot/sinkhorn.py:110` | W, A | genevay2018learning, feydy2019interpolating, cuturi2022optimal | `sinkhorn-epsilon` | open |
| `SLICED_DIRECTIONS` | constant | `metrics/ot/sliced.py:125` |  | (module docstring) | `sliced-directions` | open |
| `SLICED_SINKHORN_DIRECTIONS` | constant | `metrics/ot/sliced.py:136` |  | (module docstring) | `sliced-directions` | open |
| `SLICED_SINKHORN_CAP` | constant | `metrics/ot/sliced.py:145` |  | (module docstring) | `costs` | open |
| `EPSILON_SAMPLE_SIZE` | constant | `metrics/ot/sliced.py:156` |  | (module docstring) |  | open |
| `sliced_directions` | function | `metrics/ot/sliced.py:164` | T | mezzadri2007random, muller1959note, rowland2019orthogonal | `sliced-directions` | open |
| `sliced_wasserstein_distance` | function | `metrics/ot/sliced.py:234` | W | rabin2012wasserstein, bonneel2015sliced, cuturi2022optimal |  | open |
| `sliced_wasserstein_of_gaussians` | function | `metrics/ot/sliced.py:277` | T | dowson1982frechet, gelbrich1990formula, rabin2012wasserstein | `gaussian-sliced-w2` | open |
| `gaussian_sliced_wasserstein_distance` | function | `metrics/ot/sliced.py:344` | A | dowson1982frechet, gelbrich1990formula, rabin2012wasserstein | `gaussian-sliced-w2` | open |
| `sliced_sinkhorn_divergence` | function | `metrics/ot/sliced.py:405` | W, A | nadjahi2020statistical, feydy2019interpolating, cuturi2022optimal |  | open |
| `sliced_sinkhorn_epsilon` | function | `metrics/ot/sliced.py:483` | D | (module docstring) |  | open |
| `_root` | function | `sigma/maps.py:388` |  | (module docstring) |  | open |
| `SLICED_METRICS` | constant | `sigma/maps.py:420` |  | (module docstring) |  | open |
| `CHORDAL_METRICS` | constant | `sigma/maps.py:423` |  | (module docstring) |  | open |
| `CHORDAL_CIRCLE_WIDTH` | constant | `sigma/maps.py:435` |  | (module docstring) | `chordal-widths` | open |
| `CHORDAL_SPHERE_WIDTH` | constant | `sigma/maps.py:447` |  | (module docstring) | `chordal-widths` | open |
| `warn_wide_chordal_axes` | function | `sigma/maps.py:617` | D | (module docstring) | `chordal-widths` | open |
| `SLICED_PANELS` | constant | `zoo/closed_forms.py:98` |  | (module docstring) |  | open |
| `gaussian_sinkhorn` | function | `zoo/closed_forms.py:235` | T | janati2020entropic, mallasto2022entropy, genevay2018learning, feydy2019interpolating |  | open |
| `gaussian_sliced_w2` | function | `zoo/closed_forms.py:287` | D | rabin2012wasserstein, dowson1982frechet, johnson1995continuous |  | open |
| `gaussian_sliced_sinkhorn` | function | `zoo/closed_forms.py:333` | D | nadjahi2020statistical, janati2020entropic, johnson1995continuous |  | open |

## R12 MCMC

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `Chains` (from_eryn:257, from_npz:315, shape:343, cold_index:347, cold:371) | class | `core/chains.py:82` |  | karnesis2023eryn, vousden2016dynamic, foremanmackey2013emcee |  | open |
| `ChainHealth` | class | `diagnostics/chains.py:61` |  | (module docstring) |  | open |
| `split_chain_metric_names` | function | `diagnostics/chains.py:82` |  | (module docstring) |  | open |
| `chain_health` | function | `diagnostics/chains.py:99` | A | goodman2010ensemble, kuiper1960tests, vehtari2021rank |  | open |
| `MINIMUM_LENGTH_IN_TAU` | constant | `mcmc/autocorr.py:75` |  | foremanmackey2017autocorrelation |  | open |
| `MINIMUM_STEPS` | constant | `mcmc/autocorr.py:85` |  | (module docstring) |  | open |
| `autocorrelation_function` | function | `mcmc/autocorr.py:119` | T | foremanmackey2017autocorrelation, geyer1992practical |  | open |
| `integrated_autocorrelation_time` | function | `mcmc/autocorr.py:155` | T, A | geyer1992practical, vehtari2021rank, goodman2010ensemble, foremanmackey2017autocorrelation |  | open |
| `_thinning_kernel` | function | `mcmc/autocorr.py:371` | D | (module docstring) |  | open |
| `MINIMUM_SPLIT_EFFECTIVE_SAMPLE_SIZE` | constant | `mcmc/ess.py:89` |  | vehtari2021rank |  | open |
| `MINIMUM_RHAT_STEPS` | constant | `mcmc/ess.py:99` |  | (module docstring) |  | open |
| `SplitChainTest` | class | `mcmc/ess.py:116` |  | (module docstring) |  | open |
| `effective_sample_size` | function | `mcmc/ess.py:137` | T | geyer1992practical, vehtari2021rank |  | open |
| `split_chain_ks` | function | `mcmc/ess.py:168` | A | brooks2003nonparametric, hall2026ks, smirnov1948table |  | open |
| `split_chain_kuiper` | function | `mcmc/ess.py:208` | A | kuiper1960tests, maag1968vnm, brooks2003nonparametric | `split-chain-kuiper` | open |
| `rank_normalized_split_rhat` | function | `mcmc/ess.py:268` | T | vehtari2021rank, gelman1992inference, blom1958statistical, foremanmackey2017autocorrelation |  | open |
| `TAU_THINNING` | constant | `mcmc/reduce.py:61` |  | (module docstring) |  | open |
| `ReductionRecord` | class | `mcmc/reduce.py:67` |  | geyer1992practical, nist2015secure |  | open |
| `Reduction` | class | `mcmc/reduce.py:110` |  | (module docstring) |  | open |
| `reduce_chains` | function | `mcmc/reduce.py:119` | D for n_eff | vousden2016dynamic, foremanmackey2013emcee, geyer1992practical |  | open |
| `hash_chains` | function | `mcmc/reduce.py:218` |  | nist2015secure |  | open |
| `DEFAULT_WALKER_COUNT` | constant | `zoo/cases.py:152` |  | (module docstring) |  | open |
| `ChainCase` (sample:337, reference_value:376) | class | `zoo/cases.py:299` |  | thompson2010comparison, foremanmackey2017autocorrelation |  | open |
| `ar1_chains` | function | `zoo/cases.py:1127` |  | thompson2010comparison, foremanmackey2017autocorrelation |  | open |
| `ar1_autocorrelation_time` | function | `zoo/closed_forms.py:1310` |  | thompson2010comparison, foremanmackey2017autocorrelation |  | open |

## R13 Significance

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `UncertaintyMethod` | class | `core/result.py:162` |  | politis1999subsampling, vehtari2024pareto, dax2023neural |  | open |
| `subsample_effective_size` | function | `core/samples.py:493` | D | kish1965survey | `capped-effective-size*` | open |
| `ParetoFit` | class | `sigma/pareto.py:86` |  | (module docstring) |  | open |
| `generalized_pareto_fit` | function | `sigma/pareto.py:96` | T, A | zhang2009new, peschel2026permapprox, vehtari2024pareto, burkner2026posterior | `pareto-k-exact*` | open |
| `generalized_pareto_log_survival` | function | `sigma/pareto.py:171` | T | pickands1975statistical |  | open |
| `TAIL_FRACTION` | constant | `sigma/significance.py:72` |  | (module docstring) | `tail-fit` | open |
| `MINIMUM_EXCEEDANCES` | constant | `sigma/significance.py:81` |  | (module docstring) |  | open |
| `SUPPORT_MARGIN` | constant | `sigma/significance.py:87` |  | (module docstring) | `tail-fit` | open |
| `Significance` | class | `sigma/significance.py:191` |  | (module docstring) |  | open |
| `null_significance` | function | `sigma/significance.py:205` | A | phipson2010permutation, knijnenburg2009fewer, peschel2026permapprox, zhang2009new | `permutation-uniformity`, `tail-fit` | open |
| `SIGMA_EFF_THRESHOLD` | constant | `sigma/thresholds.py:57` |  | abbott2021gwtc, cohen1988statistical | `threshold-basis` | open |
| `LOG_R_EFF_THRESHOLD` | constant | `sigma/thresholds.py:71` |  | abbott2021gwtc | `threshold-basis` | open |
| `SIGNIFICANCE_LEVEL` | constant | `sigma/thresholds.py:81` |  | phipson2010permutation, cowan2011asymptotic |  | open |
| `R_EFF_METRICS` | constant | `sigma/thresholds.py:92` |  | (module docstring) |  | open |
| `SIGNED_METRICS` | constant | `sigma/thresholds.py:95` |  | (module docstring) |  | open |
| `THRESHOLDS` | constant | `sigma/thresholds.py:98` | D | (module docstring) |  | open |
| `Verdict` | class | `sigma/thresholds.py:122` |  | (module docstring) |  | open |
| `comparison_tail` | function | `sigma/thresholds.py:133` | D | (module docstring) |  | open |
| `verdict` | function | `sigma/thresholds.py:148` | D | abbott2021gwtc, cohen1988statistical |  | open |
| `HALF_SAMPLE_PAIRS` | constant | `sigma/uncertainty.py:55` |  | (module docstring) |  | open |
| `half_sample_draws` | function | `sigma/uncertainty.py:64` | T | politis1999subsampling, shao1989general | `half-sample-errors*` | open |
| `half_sample_error` | function | `sigma/uncertainty.py:156` | D | shao1989general, politis1999subsampling, mcmurry2012subsampling, kish1965survey | `half-sample-errors*` | open |

## R14 Diagnostics I

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `rejection_subset` | function | `core/samples.py:397` | A | smith1992bayesian, ashton2019bilby, kish1965survey | `knn-weights*` | open |
| `CIRCLE_WIDTH_LIMIT` | constant | `diagnostics/_common.py:18` |  | (module docstring) | `circle-drift` | open |
| `circle_positions` | function | `diagnostics/_common.py:48` |  | (module docstring) |  | open |
| `period_of` | function | `diagnostics/_common.py:57` |  | (module docstring) |  | open |
| `parameter_pairs` | function | `diagnostics/_common.py:63` |  | (module docstring) |  | open |
| `wide_circles` | function | `diagnostics/_common.py:68` |  | (module docstring) |  | open |
| `warn_about_wide_circles` | function | `diagnostics/_common.py:95` |  | (module docstring) |  | open |
| `MUTUAL_INFORMATION_NEIGHBOURS` | constant | `diagnostics/dependence.py:95` |  | (module docstring) | `ksg-bananas` | open |
| `PAIR_CAP` | constant | `diagnostics/dependence.py:105` |  | (module docstring) | `ksg-bananas`, `costs` | open |
| `Dependence` | class | `diagnostics/dependence.py:117` |  | (module docstring) |  | open |
| `gaussian_spearman` | function | `diagnostics/dependence.py:130` | T | pearson1907mathematical, moran1948rank |  | open |
| `gaussian_distance_correlation` | function | `diagnostics/dependence.py:142` | T | szekely2007measuring |  | open |
| `gaussian_mutual_information` | function | `diagnostics/dependence.py:165` | T | cover2006elements |  | open |
| `dependence_statistics` | function | `diagnostics/dependence.py:177` | A, D | spearman1904proof, szekely2007measuring, kraskov2004mutual, smith1992bayesian, ashton2019bilby | `surrogate-calibration` | open |
| `MarginalMoments` | class | `diagnostics/shape.py:103` |  | (module docstring) |  | open |
| `MardiaMoments` | class | `diagnostics/shape.py:112` |  | (module docstring) |  | open |
| `moment_metric_names` | function | `diagnostics/shape.py:121` |  | (module docstring) |  | open |
| `marginal_moments` | function | `diagnostics/shape.py:139` | A | joanes1998comparing, rimoldini2014weighted, fisher1993statistical, mardia2000directional |  | open |
| `anderson_darling_normality` | function | `diagnostics/shape.py:174` | A | anderson1954test, stephens1974edf |  | open |
| `mardia_moments` | function | `diagnostics/shape.py:215` | A | mardia1970measures, mahalanobis1936generalised |  | open |
| `CONSTRUCTION` | constant | `nulls/surrogates.py:52` |  | (module docstring) |  | open |
| `gaussian_surrogates` | function | `nulls/surrogates.py:56` | D | efron1993introduction | `surrogate-calibration` | open |
| `surrogate_size` | function | `nulls/surrogates.py:137` | D | (module docstring) |  | open |

## R15 Diagnostics II

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `Side` | class | `diagnostics/flags.py:66` |  | (module docstring) |  | open |
| `Threshold` | class | `diagnostics/flags.py:78` |  | (module docstring) |  | open |
| `THRESHOLDS` | constant | `diagnostics/flags.py:89` | D | (module docstring) | `diagnostic-flags` | open |
| `Evaluation` | class | `diagnostics/flags.py:116` |  | (module docstring) |  | open |
| `evaluate` | function | `diagnostics/flags.py:132` | D | phipson2010permutation, cowan2011asymptotic, knijnenburg2009fewer | `diagnostic-flags` | open |
| `MAX_COMPONENTS` | constant | `diagnostics/modes.py:92` |  | (module docstring) |  | open |
| `MODE_FLOOR` | constant | `diagnostics/modes.py:95` |  | (module docstring) | `mode-counting` | open |
| `MODE_SEPARATION` | constant | `diagnostics/modes.py:104` |  | (module docstring) | `mode-counting` | open |
| `GRID_POINTS` | constant | `diagnostics/modes.py:116` |  | (module docstring) |  | open |
| `GmmBic` | class | `diagnostics/modes.py:123` |  | (module docstring) |  | open |
| `ModeCounts` | class | `diagnostics/modes.py:136` |  | (module docstring) |  | open |
| `gmm_bic` | function | `diagnostics/modes.py:145` | A | schwarz1978dimension, kass1995bayes, fraley2002model, jones2011bayesian | `bic-neff` | open |
| `discriminant_directions` | function | `diagnostics/modes.py:247` | T | hennig2010methods |  | open |
| `circle_centres` | function | `diagnostics/modes.py:282` |  | (module docstring) |  | open |
| `marginal_modes` | function | `diagnostics/modes.py:301` | D | silverman1981using, silverman1986density, jones1996simple |  | open |
| `projection_modes` | function | `diagnostics/modes.py:347` | D | silverman1981using, hennig2010methods |  | open |
| `DEFAULT_STARTS` | constant | `estimators/gmm.py:96` | D | (module docstring) | `gmm-starts` | open |
| `MixtureSettings` | class | `estimators/gmm.py:110` |  | pedregosa2011scikitlearn, arthur2007kmeans |  | open |
| `MixtureDensity` (fit:187, parameter_count:308, log_density:320) | class | `estimators/gmm.py:151` | A | dempster1977maximum, mclachlan2000finite, arthur2007kmeans, pedregosa2011scikitlearn, schwarz1978dimension |  | open |

## R16 Reweighting

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `TARGET_SUFFIX` | constant | `engines/reweight.py:130` |  | (module docstring) |  | open |
| `_MINIMUM_DRAWS` | constant | `engines/reweight.py:140` |  | (module docstring) |  | open |
| `Proposal` | class | `engines/reweight.py:143` |  | (module docstring) |  | open |
| `Reweighting` | class | `engines/reweight.py:156` |  | (module docstring) |  | open |
| `reweight` | function | `engines/reweight.py:188` |  | vehtari2024pareto, payne2019higher, thrane2019introduction, dax2023neural | `reweighting-recovery*` | open |
| `_new_log_weights` | function | `engines/reweight.py:535` |  | (module docstring) |  | open |
| `_assess_weight_set` | function | `engines/reweight.py:581` |  | (module docstring) |  | open |
| `ErynPrior` (logpdf:401, rvs:420) | class | `priors/eryn_container.py:336` |  | karnesis2023eryn, katz2026eryn, papamakarios2021normalizing |  | open |
| `EvidenceRatio` | class | `reweight/importance.py:69` |  | (module docstring) |  | open |
| `relative_efficiency` | function | `reweight/importance.py:78` | T, A | vehtari2024pareto, vehtari2026loo, kish1965survey | `reweighted-n-eff*` | open |
| `log_evidence_ratio` | function | `reweight/importance.py:109` | T | vehtari2024pareto, dax2023neural, payne2019higher | `evidence-error*` | open |
| `reweighted_effective_sample_size` | function | `reweight/importance.py:152` | T | vehtari2024pareto, vehtari2026loo, kish1965survey | `reweighted-n-eff*` | open |
| `PARETO_K_LIMIT` | constant | `reweight/psis.py:77` |  | (module docstring) | `pareto-k-flags*` | open |
| `MINIMUM_TAIL_DRAWS` | constant | `reweight/psis.py:80` |  | (module docstring) |  | open |
| `ParetoTail` | class | `reweight/psis.py:93` |  | (module docstring) |  | open |
| `SmoothedWeights` | class | `reweight/psis.py:104` |  | (module docstring) |  | open |
| `pareto_tail_length` | function | `reweight/psis.py:113` | T, A | vehtari2024pareto, vehtari2026loo | `pareto-k-exact*` | open |
| `pareto_k_threshold` | function | `reweight/psis.py:158` | T | vehtari2024pareto | `pareto-k-flags*` | open |
| `pareto_tail` | function | `reweight/psis.py:188` | T, D | vehtari2024pareto, zhang2009new | `pareto-k-exact*`, `pareto-k-gaussians*` | open |
| `pareto_smooth` | function | `reweight/psis.py:240` | T | vehtari2024pareto, blom1958statistical |  | open |

## R17 Engines I

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `Scope` | class | `engines/_arguments.py:48` |  | (module docstring) |  | open |
| `Recipe` | class | `engines/_arguments.py:57` |  | (module docstring) |  | open |
| `RECIPES` | constant | `engines/_arguments.py:91` |  | (module docstring) |  | open |
| `DEFAULT_METRICS` | constant | `engines/_arguments.py:102` |  | (module docstring) |  | open |
| `FAMILIES` | constant | `engines/_arguments.py:137` |  | (module docstring) |  | open |
| `SETTINGS_OF_FAMILY` | constant | `engines/_arguments.py:155` |  | (module docstring) |  | open |
| `CompareArguments` | class | `engines/_arguments.py:167` |  | (module docstring) |  | open |
| `read_compare_arguments` | function | `engines/_arguments.py:195` |  | (module docstring) |  | open |
| `SignalArguments` | class | `engines/_arguments.py:272` |  | (module docstring) |  | open |
| `read_signal_arguments` | function | `engines/_arguments.py:305` |  | (module docstring) |  | open |
| `comparison_pairs` | function | `engines/_arguments.py:398` |  | (module docstring) |  | open |
| `read_count` | function | `engines/_arguments.py:461` |  | (module docstring) |  | open |
| `read_number` | function | `engines/_arguments.py:470` |  | (module docstring) |  | open |
| `select_recipes` | function | `engines/_arguments.py:598` |  | (module docstring) |  | open |
| `Posterior` | class | `engines/_common.py:45` |  | (module docstring) |  | open |
| `read_key` | function | `engines/_common.py:63` |  | (module docstring) |  | open |
| `unique_names` | function | `engines/_common.py:90` |  | (module docstring) |  | open |
| `gather_posteriors` | function | `engines/_common.py:122` |  | (module docstring) |  | open |
| `problem_samples` | function | `engines/_common.py:193` |  | (module docstring) |  | open |
| `flat_space` | function | `engines/_common.py:213` |  | (module docstring) |  | open |
| `settings_text` | function | `engines/_common.py:222` |  | (module docstring) |  | open |
| `null_moments` | function | `engines/_common.py:227` |  | (module docstring) |  | open |
| `space_text` | function | `engines/_common.py:244` |  | (module docstring) |  | open |
| `data_space_text` | function | `engines/_common.py:249` |  | (module docstring) |  | open |
| `provenance` | function | `engines/_common.py:261` |  | (module docstring) |  | open |
| `_effective_sizes` | function | `engines/_common.py:313` |  | (module docstring) |  | open |
| `RECIPES` | constant | `engines/compare.py:222` |  | (module docstring) |  | open |
| `DEFAULT_METRICS` | constant | `engines/compare.py:232` |  | (module docstring) |  | open |
| `compare` | function | `engines/compare.py:358` |  | good2005permutation, phipson2010permutation, cowan2011asymptotic, kessy2018optimal | `knn-weights*`, `weighted-joint-null*`, `engine-recovery*` | open |
| `_build_whitenings` | function | `engines/compare.py:522` |  | (module docstring) |  | open |
| `_padded_pair` | function | `engines/compare.py:581` |  | (module docstring) |  | open |
| `_knn_statistic` | function | `engines/compare.py:845` |  | (module docstring) |  | open |
| `_family_statistic` | function | `engines/compare.py:920` |  | (module docstring) |  | open |
| `_compute_settings` | function | `engines/compare.py:1165` |  | (module docstring) |  | open |
| `_shared_plan` | function | `engines/compare.py:1251` |  | (module docstring) |  | open |
| `_prepare_set` | function | `engines/compare.py:1287` |  | (module docstring) |  | open |
| `_cut_set` | function | `engines/compare.py:1303` |  | (module docstring) |  | open |
| `_prepare_knn` | function | `engines/compare.py:1312` |  | (module docstring) |  | open |
| `_evaluate` | function | `engines/compare.py:1410` |  | (module docstring) |  | open |
| `_warn_lower_bound` | function | `engines/compare.py:1510` |  | (module docstring) |  | open |
| `_evaluated_row` | function | `engines/compare.py:1529` |  | (module docstring) |  | open |

## R18 Engines II

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `DIAGNOSTIC_FAMILIES` | constant | `engines/_arguments.py:672` |  | (module docstring) |  | open |
| `DiagnoseSource` | class | `engines/_arguments.py:692` |  | (module docstring) |  | open |
| `DiagnoseArguments` | class | `engines/_arguments.py:707` |  | (module docstring) |  | open |
| `read_diagnose_arguments` | function | `engines/_arguments.py:730` |  | (module docstring) |  | open |
| `DIAGNOSTIC_FAMILIES` | constant | `engines/diagnose.py:143` |  | (module docstring) |  | open |
| `Diagnosis` | class | `engines/diagnose.py:166` |  | (module docstring) |  | open |
| `diagnose` | function | `engines/diagnose.py:204` |  | efron1993introduction, phipson2010permutation, cowan2011asymptotic | `engine-recovery*` | open |
| `_chain_rows` | function | `engines/diagnose.py:344` |  | (module docstring) |  | open |
| `_row` | function | `engines/diagnose.py:505` |  | (module docstring) |  | open |
| `_dependence_input` | function | `engines/diagnose.py:632` |  | (module docstring) |  | open |
| `_surrogates` | function | `engines/diagnose.py:652` |  | (module docstring) |  | open |

## R19 Data space

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `CHART_CUT_WIDTHS` | constant | `dataspace/chart.py:58` |  | (module docstring) |  | open |
| `CHART_DESCRIPTION` | constant | `dataspace/chart.py:68` |  | (module docstring) |  | open |
| `FisherChart` (from_fisher:104, forward:176, inverse:182, log_abs_det_jacobian:190, description:197, map_space:201, warn_wide_axes:241) | class | `dataspace/chart.py:74` | D | vallisneri2008use, kessy2018optimal | `dataspace-linear*` | open |
| `distance_matrix` | function | `dataspace/distances.py:37` | T | chan1983algorithms |  | open |
| `whitened_templates` | function | `dataspace/templates.py:30` |  | finn1992detection, cutler1994gravitational, dataapis2021python |  | open |
| `compare_signals` | function | `engines/dataspace.py:253` |  | szekely2013energy, lindblom2008model, vallisneri2008use, good2005permutation, phipson2010permutation, cowan2011asymptotic | `dataspace-linear*`, `dataspace-linear-order*`, `dataspace-null*` | open |
| `_prepare_posterior` | function | `engines/dataspace.py:430` |  | (module docstring) |  | open |
| `_side_rows` | function | `engines/dataspace.py:531` |  | (module docstring) |  | open |
| `_pair_sides` | function | `engines/dataspace.py:575` |  | (module docstring) |  | open |
| `_energy_values` | function | `engines/dataspace.py:608` |  | (module docstring) |  | open |
| `_energy_row` | function | `engines/dataspace.py:727` |  | (module docstring) |  | open |
| `SignalGenerator` (generate_template:41) | class | `generators/protocol.py:35` |  | (module docstring) |  | open |
| `NoiseModel` (whiten:66) | class | `generators/protocol.py:56` |  | (module docstring) |  | open |
| `FisherGenerator` (information_matrix:92) | class | `generators/protocol.py:86` |  | (module docstring) |  | open |
| `energy_distance_from_distances` | function | `metrics/kernel.py:289` | D | baringhaus2004new, szekely2013energy |  | open |
| `WhiteNoise` (whiten:103) | class | `zoo/signals.py:81` |  | (module docstring) |  | open |
| `LinearSignal` (generate_template:158, information_matrix:163) | class | `zoo/signals.py:126` |  | (module docstring) |  | open |
| `SinusoidSignal` (generate_template:200, information_matrix:205) | class | `zoo/signals.py:180` |  | (module docstring) |  | open |
| `SignalCase` (fisher_gaussians:271) | class | `zoo/signals.py:232` |  | vallisneri2008use |  | open |
| `linear_signal` | function | `zoo/signals.py:326` |  | vallisneri2008use, finn1992detection |  | open |
| `sinusoid_signal` | function | `zoo/signals.py:391` |  | rife1974single, vallisneri2008use |  | open |

## R20 GW/LISA

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `redshift_from_luminosity_distance` | function | `gw/lisa/_cosmology.py:45` | W, D | ade2016planck, astropy2022astropy |  | open |
| `SourceComparison` | class | `gw/lisa/compare.py:53` |  | (module docstring) |  | open |
| `match_indices` | function | `gw/lisa/compare.py:63` |  | (module docstring) |  | open |
| `compare_sources` | function | `gw/lisa/compare.py:109` |  | (module docstring) |  | open |
| `SkyFrame` | class | `gw/lisa/conventions.py:95` |  | (module docstring) |  | open |
| `SourceFrame` | class | `gw/lisa/conventions.py:104` |  | (module docstring) |  | open |
| `MassFrame` | class | `gw/lisa/conventions.py:126` |  | (module docstring) |  | open |
| `LisaConventions` (differences:155) | class | `gw/lisa/conventions.py:133` |  | baghi2026lisa |  | open |
| `ParameterSpec` | class | `gw/lisa/conventions.py:164` |  | (module docstring) |  | open |
| `GALACTIC_BINARY_SPECS` | constant | `gw/lisa/conventions.py:274` |  | (module docstring) |  | open |
| `GALACTIC_BINARY_SPHERES` | constant | `gw/lisa/conventions.py:294` |  | (module docstring) |  | open |
| `MBHB_SPECS` | constant | `gw/lisa/conventions.py:297` |  | (module docstring) |  | open |
| `MBHB_SPHERES` | constant | `gw/lisa/conventions.py:329` |  | (module docstring) |  | open |
| `EMRI_SPECS` | constant | `gw/lisa/conventions.py:341` |  | (module docstring) |  | open |
| `EMRI_SPHERES` | constant | `gw/lisa/conventions.py:359` |  | (module docstring) |  | open |
| `SOBBH_SPECS` | constant | `gw/lisa/conventions.py:362` |  | (module docstring) |  | open |
| `SOBBH_SPHERES` | constant | `gw/lisa/conventions.py:382` |  | (module docstring) |  | open |
| `GALACTIC_BINARY_ALIASES` | constant | `gw/lisa/conventions.py:401` |  | (module docstring) |  | open |
| `MBHB_ALIASES` | constant | `gw/lisa/conventions.py:429` |  | (module docstring) |  | open |
| `EMRI_ALIASES` | constant | `gw/lisa/conventions.py:461` |  | (module docstring) |  | open |
| `SOBBH_ALIASES` | constant | `gw/lisa/conventions.py:507` |  | (module docstring) |  | open |
| `rename_to_frame` | function | `gw/lisa/conventions.py:556` |  | (module docstring) |  | open |
| `rename_label` | function | `gw/lisa/conventions.py:585` |  | (module docstring) |  | open |
| `rename_parameter` | function | `gw/lisa/conventions.py:596` |  | (module docstring) |  | open |
| `frame_parameter` | function | `gw/lisa/conventions.py:606` |  | (module docstring) |  | open |
| `frame_sphere` | function | `gw/lisa/conventions.py:626` |  | (module docstring) |  | open |
| `frame_aliases` | function | `gw/lisa/conventions.py:636` |  | (module docstring) |  | open |
| `require_equal_conventions` | function | `gw/lisa/conventions.py:660` |  | (module docstring) |  | open |
| `ExtremeMassRatioInspirals` | class | `gw/lisa/extreme_mass_ratio_inspirals.py:26` |  | baghi2026lisa |  | open |
| `GalacticBinaries` (chirp_mass:67, distance:80, gw_period:96, orbital_period:101, orbital_frequency:106, to_chirp_mass_and_distance:110, to_frequency_dot_and_amplitude:139, to_phase_combinations:154, to_initial_phase_and_polarisation:171, at_epoch:185) | class | `gw/lisa/galactic_binaries.py:47` |  | baghi2026lisa, peters1964gravitational, bayle2026jaxgb |  | open |
| `MassiveBlackHoleBinaries` (at_epoch:53) | class | `gw/lisa/massive_black_hole_binaries.py:34` |  | baghi2026lisa |  | open |
| `LisaSources` (parameter_names:246, space:251, sample_set:275, settings:281, sample_counts:297, to_icrs:303, to_ecliptic:316, at_epoch:327, with_bounds:356, from_arrays:427, from_posteriors:508, from_catalog:633) | class | `gw/lisa/sources.py:130` |  | (module docstring) |  | open |
| `BlackHoleBinarySources` (total_mass:839, mass_ratio:845, inverted_mass_ratio:851, reduced_mass:857, symmetric_mass_ratio:863, chirp_mass:869, redshift:875, source_frame_primary_mass:885, source_frame_secondary_mass:890, source_frame_total_mass:895, source_frame_chirp_mass:900, to_total_mass_and_mass_ratio:904, to_chirp_mass_and_mass_ratio:926, to_component_masses:945) | class | `gw/lisa/sources.py:821` |  | baghi2026lisa, ade2016planck, astropy2022astropy |  | open |
| `StellarOriginBinaryBlackHoles` | class | `gw/lisa/stellar_origin_binary_black_holes.py:28` |  | baghi2026lisa |  | open |
| `SkyFrameTransform` (from_space:192, touched_names:256, forward:311, inverse:317, log_abs_det_jacobian:323, description:330, map_space:334) | class | `gw/lisa/transforms.py:161` | T, A | baghi2026lisa, bayle2026lisa |  | open |
| `GalacticBinaryEpochShift` (from_space:416, touched_names:443, forward:461, inverse:467, log_abs_det_jacobian:473, description:480, map_space:484) | class | `gw/lisa/transforms.py:389` | T | bayle2026jaxgb, baghi2026lisa |  | open |
| `CoalescenceTimeShift` (from_space:508, touched_names:512, forward:516, inverse:522, log_abs_det_jacobian:528, description:535, map_space:539) | class | `gw/lisa/transforms.py:489` | T | baghi2026lisa |  | open |
| `PhaseCombinationTransform` (from_space:596, touched_names:640, forward:667, inverse:673, log_abs_det_jacobian:679, description:686, map_space:694) | class | `gw/lisa/transforms.py:544` | D | baghi2026lisa, bayle2026lisa |  | open |
| `MassPairTransform` (touched_names:766, forward:813, inverse:819, log_abs_det_jacobian:825, description:834, map_space:842) | class | `gw/lisa/transforms.py:721` | T, D | papamakarios2021normalizing, baghi2026lisa |  | open |
| `chirp_mass_from_frequency_dot` | function | `gw/lisa/transforms.py:865` |  | peters1964gravitational |  | open |
| `distance_from_amplitude` | function | `gw/lisa/transforms.py:884` |  | baghi2026lisa |  | open |
| `frequency_dot_from_chirp_mass` | function | `gw/lisa/transforms.py:908` |  | (module docstring) |  | open |
| `amplitude_from_distance` | function | `gw/lisa/transforms.py:922` |  | (module docstring) |  | open |
| `ChirpMassAndDistanceTransform` (from_space:973, touched_names:995, forward:1046, inverse:1056, log_abs_det_jacobian:1066, description:1075, map_space:1083) | class | `gw/lisa/transforms.py:939` | T, D | peters1964gravitational, baghi2026lisa, bayle2026jaxgb, bayle2026lisa |  | open |

## R21 Reports and documents

| Method | Kind | Location | Type | Sources cited | Checks | Status |
|---|---|---|---|---|---|---|
| `CONTOUR_LEVELS` | constant | `report/corner.py:119` |  | (module docstring) |  | open |
| `OVERVIEW_LIMIT` | constant | `report/corner.py:122` |  | (module docstring) |  | open |
| `silverman_factor` | function | `report/corner.py:142` |  | silverman1986density |  | open |
| `overview_factor` | function | `report/corner.py:162` |  | silverman1986density |  | open |
| `row_bandwidth` | function | `report/corner.py:182` |  | (module docstring) |  | open |
| `pair_factor` | function | `report/corner.py:207` |  | silverman1986density |  | open |
| `bounded_parameters` | function | `report/corner.py:240` |  | (module docstring) |  | open |
| `plot_subsample` | function | `report/corner.py:264` |  | (module docstring) |  | open |
| `corner_plot` | function | `report/corner.py:286` |  | santini2026cantuccio, hyndman1996computing, jones1996simple, schuster1985incorporating, johnson2007applied |  | open |
| `HEATMAP_CEILING` | constant | `report/figures.py:70` |  | (module docstring) |  | open |
| `HISTOGRAM_COLUMNS` | constant | `report/figures.py:73` |  | (module docstring) |  | open |
| `MAXIMUM_BINS` | constant | `report/figures.py:74` |  | (module docstring) |  | open |
| `effect_heatmap` | function | `report/figures.py:88` |  | (module docstring) |  | open |
| `null_histograms` | function | `report/figures.py:166` |  | (module docstring) |  | open |
| `epsilon_plot` | function | `report/figures.py:217` |  | cowan2011asymptotic, feydy2019interpolating |  | open |
| `DEFAULT_PROBLEMS` | constant | `report/folder.py:64` |  | (module docstring) |  | open |
| `RESULT_FILE` | constant | `report/folder.py:67` |  | (module docstring) |  | open |
| `SETTINGS_FILE` | constant | `report/folder.py:68` |  | (module docstring) |  | open |
| `ReportSettings` | class | `report/folder.py:73` |  | (module docstring) |  | open |
| `PosteriorSamples` | class | `report/folder.py:107` |  | (module docstring) |  | open |
| `RunFolder` | class | `report/folder.py:116` |  | (module docstring) |  | open |
| `read_run_folder` | function | `report/folder.py:144` |  | (module docstring) |  | open |
| `open_run_folder` | function | `report/folder.py:209` |  | (module docstring) |  | open |
| `check_problems` | function | `report/folder.py:229` |  | (module docstring) |  | open |
| `samples_for` | function | `report/folder.py:250` |  | (module docstring) |  | open |
| `significance_level` | function | `report/folder.py:264` |  | (module docstring) |  | open |
| `select_problems` | function | `report/folder.py:282` |  | (module docstring) |  | open |
| `plot_key` | function | `report/folder.py:306` |  | (module docstring) |  | open |
| `overview_section` | function | `report/sections.py:103` |  | (module docstring) |  | open |
| `batch_section` | function | `report/sections.py:138` |  | (module docstring) |  | open |
| `problem_sections` | function | `report/sections.py:186` |  | (module docstring) |  | open |
| `diagnostics_section` | function | `report/sections.py:212` |  | (module docstring) |  | open |
| `comparison_section` | function | `report/sections.py:248` |  | (module docstring) |  | open |
| `reweighting_section` | function | `report/sections.py:297` |  | (module docstring) |  | open |
| `warnings_section` | function | `report/sections.py:326` |  | (module docstring) |  | open |
| `inputs_section` | function | `report/sections.py:351` |  | (module docstring) |  | open |
| `cost_section` | function | `report/sections.py:377` |  | (module docstring) |  | open |
| `config_section` | function | `report/sections.py:402` |  | (module docstring) |  | open |
| `REWEIGHT_METRICS` | constant | `report/tables.py:68` |  | (module docstring) |  | open |
| `DIAGNOSTIC_FAMILY_METRICS` | constant | `report/tables.py:71` |  | (module docstring) |  | open |
| `row_engines` | function | `report/tables.py:119` |  | (module docstring) |  | open |
| `comparison_pairs` | function | `report/tables.py:152` |  | (module docstring) |  | open |
| `with_effects` | function | `report/tables.py:173` |  | (module docstring) |  | open |
| `comparison_table` | function | `report/tables.py:225` |  | (module docstring) |  | open |
| `diagnostic_table` | function | `report/tables.py:281` |  | (module docstring) |  | open |
| `chain_health_table` | function | `report/tables.py:319` |  | (module docstring) |  | open |
| `rate_table` | function | `report/tables.py:370` |  | (module docstring) |  | open |
| `dataspace_table` | function | `report/tables.py:413` |  | (module docstring) |  | open |
| `reweighting_table` | function | `report/tables.py:481` |  | vehtari2024pareto |  | open |
| `warnings_table` | function | `report/tables.py:552` |  | (module docstring) |  | open |
| `flag_counts` | function | `report/tables.py:585` |  | (module docstring) |  | open |
| `inputs_table` | function | `report/tables.py:607` |  | (module docstring) |  | open |
| `timings_table` | function | `report/tables.py:679` |  | (module docstring) |  | open |
| `cost_table` | function | `report/tables.py:721` |  | (module docstring) |  | open |
| `pair_rows` | function | `report/tables.py:744` |  | (module docstring) |  | open |
| `posterior_rows` | function | `report/tables.py:769` |  | (module docstring) |  | open |
