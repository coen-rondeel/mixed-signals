"""Run-time calibration of the σ_eff map of the kNN KL, JS and Hellinger rows.

The nearest-neighbour estimate of the KL divergence (Wang, Kulkarni and Verdú
2009) reads low from four dimensions on in the zoo check below, by a ratio that
depends on the dimension, the sample counts and the shift. At N = 1 000, in 11
and 16 dimensions, the closed-form map of the null-subtracted kNN JS estimate
(Lin 1991; Kozachenko and Leonenko 1987; Kraskov, Stögbauer and Grassberger
2004) reads too high, because its null bias vanishes with the separation of the
posteriors, and that of the kNN Hellinger estimate (Póczos and Schneider 2011)
reads too low, as the last paragraph gives in numbers. The developers chose to
measure the curve of a row at its own dimension, sample counts and neighbour
rank at run time, instead of storing a table over those three.

Curve
    :func:`knn_curve` runs the estimator of the metric on unit Gaussians
    N(0, I) at the dimension, the sample counts and the neighbour rank of the
    row, for a few shifts δ along one axis, and gives the mean estimate at each
    shift minus its baseline. The mean is taken in the subtraction space of the
    metric, the space in which
    :func:`~mixed_signals.sigma.maps.null_subtract` subtracts: plainly for KL and
    JS, in signed squares for Hellinger, with the signed root of the result. A
    curve value is therefore the null-subtracted value that a row compares with
    its own, and :func:`~mixed_signals.sigma.maps.sigma_eff` inverts the curve to
    find the shift that gives the value of the row.
Baseline
    The KL curve subtracts the mean estimate at δ = 0, the bias under the null
    (``baseline="zero"``). A row subtracts the mean of its own permutation null,
    which pools both sets. At a large shift the pool holds two separated clouds,
    whose kNN bias differs from that of one Gaussian, so a curve with the
    baseline of zero shift can mismatch the null that its row subtracts. The
    JS curves therefore subtract a matched split (``baseline="split"``): at
    each shift, the estimate of one random split of that shift's own pooled
    pair, with the same permutation at every shift and the sides of the null of
    the row. With the split-half null of a row, which cuts the reference alone,
    the split takes two disjoint sides of the null's size from the first set,
    so it does not depend on δ and runs once per replicate. The Hellinger
    curves take the same construction, so that both rows share one, although
    the zoo check below finds that only JS needs it. Both baselines are
    available for every metric.
Common random numbers
    Every replicate draws two sets of normal deviates, and every shift moves
    the same second set, so the curve is smooth in δ and its noise does not
    scatter the order of the points.
Monotone curve
    The mean estimate is not monotone in δ at small shifts, where noise
    outweighs the shift. The values take a running maximum over the grid, which
    starts at the point (0, 0), so that the curve can be inverted.
Saturation
    The JS estimate approaches ln 2 and the Hellinger distance one once two
    clouds separate, so the top of a curve is the largest shift that it
    resolves. Where the magnitude of a null-subtracted value lies above the
    top of the curve of its row, :func:`~mixed_signals.sigma.maps.sigma_eff`
    gives a lower bound: the first grid shift at which the curve reaches its
    top, with the sign of the value. :func:`compare
    <mixed_signals.engines.compare.compare>` gives such a row a
    :class:`~mixed_signals.errors.ValidityWarning`, and the verdict acts on that
    σ_eff as on any other.
Dimension
    The dimension is E + C + 2S for E Euclidean axes, C circles and S spheres.
    The calibration runs on that many real parameters, so it does not carry
    the topology of the row's space.
Cost
    With the defaults, a KL curve takes (shifts + 1) · replicates = 28
    evaluations of the estimator, and a JS or Hellinger curve 2 · shifts ·
    replicates = 64 under the permutation null, one evaluation of the pair and
    one of its split per shift, or (shifts + 1) · replicates = 36 under the
    split-half null, next to the 200 evaluations of the null draws. The
    evaluations of a replicate run in one compiled call.
Zoo check, KL
    On unit Gaussians shifted by 0.5, 1, 2 and 3σ, with k = 3, the
    null-subtracted estimate over the truth δ²/2 was, in one dimension,
    1.01 / 0.99 / 0.93 / 0.81 at N = 1 000 and 1.01 / 0.99 / 0.97 / 0.90 at
    N = 10 000. In four dimensions it was 0.89 / 0.83 / 0.77 / 0.68 at
    N = 1 000, 0.95 / 0.90 / 0.83 / 0.74 at N = 3 000 and
    0.90 / 0.91 / 0.87 / 0.80 at N = 10 000. In 16 dimensions it was
    0.80 / 0.71 / 0.66 / 0.62 at N = 1 000, 0.64 / 0.68 / 0.66 / 0.63 at
    N = 3 000 and 0.72 / 0.71 / 0.69 / 0.66 at N = 10 000. So √(2 KL) reads 5
    to 20% low in σ_eff, and the ratio depends on the dimension, the sample
    count and the shift. One curve of four replicates at D = 4 and N = 1 000
    read 0.75 of the true KL at a shift of 1, where the average over 24
    replicates is 0.83. With such a curve, the calibrated σ_eff of six
    comparisons was 1.028 ± 0.044 and 2.071 ± 0.028 at shifts of 1 and 2,
    against 0.920 ± 0.039 and 1.772 ± 0.023 for √(2 KL) (see
    :ref:`validation-knn-kl-calibration`).
Zoo check, JS and Hellinger
    On unit Gaussians shifted along a random direction, with N = 1 000 per
    set, four replicates per case, 20 permutation draws and the pooled
    whitening, through :func:`~mixed_signals.engines.compare.compare` (the check
    ``knn-bounded-calibration`` of ``scripts/zoo_validation/effects.py``), the
    closed-form map of the JS value read σ_eff over the shift as 1.06 and 1.14
    at 2σ and 1.21 and 1.41 at 3σ in 11 and 16 dimensions, and gave NaN from
    4σ, where the value exceeds ln 2; in four dimensions it read 0.97 to 1.05
    from 2σ to 6σ. The Hellinger map read 0.81 to 0.98 from 2σ to 6σ at D = 4,
    0.92 to 0.96 at D = 11 and 0.94 to 1.08 at D = 16, and gave NaN at 8σ for
    D ≥ 11. With the curves, σ_eff over the shift was 0.95 to 1.06 for JS and
    0.98 to 1.05 for Hellinger from 2σ to 6σ at all three dimensions. Of the
    168 rows from 1σ to 8σ, none was NaN and 31 were lower bounds, 11 of the 24
    rows at 6σ and 20 of the 24 at 8σ, none of them above its true shift. With
    the split-half null of mode A at D = 11, the curves gave 0.93 to 0.98 for
    JS and 0.99 for Hellinger at 2σ and 6σ. In the same check, a JS curve with
    the baseline of zero shift, on the key path of the row's own curve, read
    1.14 and 1.10 times a true 4σ and 1.19 and 1.20 times a true 5σ at D = 11
    and 16, and 3 of the 4 rows of 5σ at each dimension were lower bounds of
    6σ, above the truth; the matched split read 1.02 and 1.02 at 4σ and 1.01
    and 0.98 at 5σ, with no bound above the truth. A Hellinger curve with the
    baseline of zero shift read 0.99 to 1.03 times the shift from 4σ to 6σ, as
    the matched split did. A KL curve with the split baseline read within 0.05
    of the KL curve with the zero baseline from 1σ to 6σ at D = 4, 11 and 16,
    and both read 0.82 to 0.91 at 6σ, past the 4σ at which the KL grid ends.

References:
    :cite:t:`wang2009divergence`; :cite:t:`lin1991divergence`;
    :cite:t:`kozachenko1987sample`; :cite:t:`kraskov2004mutual`;
    :cite:t:`poczos2011estimation`; :cite:t:`good2005permutation`.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import MappingProxyType
from typing import Final, NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mixed_signals._config import SAMPLE_CAP
from mixed_signals.core.space import ParamSpace
from mixed_signals.estimators.base import _jit
from mixed_signals.metrics.divergence import (
    HELLINGER_NEIGHBOURS,
    JS_NEIGHBOURS,
    KL_NEIGHBOURS,
    knn_hellinger_distance,
    knn_js_divergence,
    knn_kl_divergence,
)
from mixed_signals.nulls.plan import Construction
from mixed_signals.prng import derive_key

KNN_KL_SHIFTS: Final = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0)
"""Shifts δ, in the σ of the unit Gaussians, at which the KL curve is measured.

The grid runs from near the default σ_eff threshold of 0.2 to 4σ, one point
beyond the largest shift of the zoo check of the module description; past the
last point :func:`~mixed_signals.sigma.maps.sigma_eff` carries the last ratio
of shift to √value on.
"""

KNN_BOUNDED_SHIFTS: Final = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
"""Shifts δ, in the σ of the unit Gaussians, of the JS and Hellinger curves.

The grid runs from near the default σ_eff threshold of 0.2 to 6σ. Both
estimates saturate once two clouds separate, JS near ln 2 and the Hellinger
distance near one, so the top of the curve is the largest shift that it
resolves. In the zoo check of the module description, 11 of 24 rows at a true
6σ and 20 of 24 rows at 8σ were lower bounds. Beyond the top of the curve
:func:`~mixed_signals.sigma.maps.sigma_eff` gives the first grid shift that
reaches it, as a lower bound.
"""

KNN_REPLICATES: Final = 4
"""Replicates of the unit Gaussians that each point of a curve averages.

With the default shifts, a KL curve costs (shifts + 1) · replicates = 28
evaluations of the estimator, and a JS or Hellinger curve of the permutation
null 2 · shifts · replicates = 64, next to the 200 evaluations of the null
draws.
"""

KNN_CURVE_METRICS: Final = ("kl", "js", "hellinger")
"""The metrics whose kNN rows have a calibration curve."""

_ESTIMATORS: Final[Mapping[str, Callable[..., Float[Array, ""]]]] = MappingProxyType(
    {
        "kl": knn_kl_divergence,
        "js": knn_js_divergence,
        "hellinger": knn_hellinger_distance,
    }
)
_NEIGHBOURS: Final = MappingProxyType(
    {"kl": KL_NEIGHBOURS, "js": JS_NEIGHBOURS, "hellinger": HELLINGER_NEIGHBOURS}
)
_SHIFT_GRIDS: Final = MappingProxyType(
    {"kl": KNN_KL_SHIFTS, "js": KNN_BOUNDED_SHIFTS, "hellinger": KNN_BOUNDED_SHIFTS}
)
_BASELINES: Final = ("zero", "split")
# * The kNN Hellinger value is a root, subtracted in squares as null_subtract does.
_SQUARED_METRICS: Final = ("hellinger",)


class CalibrationCurve(NamedTuple):
    """The null-subtracted estimate of a metric against the shift that it measures."""

    shifts: Float[Array, " grid"]
    """The shifts δ, increasing, starting at 0."""
    values: Float[Array, " grid"]
    """The mean estimate at each shift minus its baseline, non-decreasing, from 0."""


def knn_curve(
    metric: str,
    dimension: int,
    first_count: int,
    second_count: int,
    *,
    key: PRNGKeyArray,
    construction: Construction | str = Construction.PERMUTATION,
    side_sizes: tuple[int, int] | None = None,
    neighbours: int | None = None,
    shifts: Sequence[float] | None = None,
    replicates: int = KNN_REPLICATES,
    baseline: str | None = None,
    cap: int = SAMPLE_CAP,
) -> CalibrationCurve:
    """Measure the null-subtracted kNN estimate of unit Gaussians by shift.

    Replicate r draws ``first_count`` samples of N(0, I) from
    ``derive_key(key, "first", r)`` and ``second_count`` samples ``base`` from
    ``derive_key(key, "second", r)``, and the estimator of the metric reads
    the pair (first, base + δ e₁) at each shift δ, with e₁ the first axis. The
    estimates are averaged in the subtraction space of the metric, the space
    of :func:`~mixed_signals.sigma.maps.null_subtract`: linear for ``kl`` and
    ``js``, signed squares for ``hellinger``. The values then take a running
    maximum, with the point (0, 0) at its head. Call it outside
    :func:`jax.jit`.

    ``baseline="zero"`` subtracts the mean estimate at δ = 0, the bias under
    the null, so the value at δ is the mean over the replicates of the
    estimate at δ minus the mean at 0. ``baseline="split"`` subtracts, at each
    shift and replicate, the estimate of one random split of that shift's own
    pooled pair, with the same permutation at every shift: the null of a row
    pools its two sets, and at a large shift the pool holds two separated
    clouds, whose kNN bias differs from that of one Gaussian. The value at δ
    is then the mean over the replicates of the difference of the estimates
    of the pair and of its split, and the estimator is not evaluated at δ = 0.
    The permutation construction splits the union of both sets: the first
    ``side_sizes[0]`` positions of the permutation
    ``derive_key(key, "split", r)`` form one side and the next
    ``side_sizes[1]`` positions the other. The split-half construction cuts
    the reference alone: the split takes two disjoint sides of one size from
    the first set, which do not depend on δ, so it runs once per replicate.
    The sides mirror those of the null of the row, which are smaller than the
    sets when the effective sample size is below the count, because the kNN
    bias depends on the sample count.

    The evaluations run in one compiled call per replicate, which maps the
    shifts with :func:`jax.lax.map`, and agree with the eager evaluation of
    the estimator to rounding. The curve falls back to the eager evaluation,
    which raises the estimator's own warnings, where a count exceeds the cap,
    where JS needs unequal counts, and where a value is NaN.

    Args:
        metric: ``"kl"``, ``"js"`` or ``"hellinger"``.
        dimension: Dimension E + C + 2S of the row's space, E Euclidean axes,
            C circles and S spheres; the estimator runs on that many real
            parameters.
        first_count: Number of samples of the first posterior of the row.
        second_count: Number of samples of the second posterior of the row.
        key: JAX PRNG key, derived with :func:`~mixed_signals.prng.derive_key`
            from the path of the row, ending in ``"calibration"``.
        construction: The null construction of the row, ``"permutation"`` or
            ``"split_half"``, which sets the split of the ``"split"``
            baseline. The ``"zero"`` baseline ignores it.
        side_sizes: The numbers of samples of the two sides of the null of
            the row, as its null plan holds them. For the permutation
            construction, ``None`` means (``first_count``, ``second_count``),
            and the sum may not exceed ``first_count + second_count``. For the
            split-half construction the entries are equal, because the null
            cuts the reference into two sides of one size, and twice that
            size may not exceed ``first_count``; they are required. The
            ``"zero"`` baseline reads them only to check them.
        neighbours: The rank k of the estimator of the row; the default of the
            metric, :data:`~mixed_signals.metrics.divergence.KL_NEIGHBOURS`,
            :data:`~mixed_signals.metrics.divergence.JS_NEIGHBOURS` or
            :data:`~mixed_signals.metrics.divergence.HELLINGER_NEIGHBOURS`,
            when ``None``.
        shifts: Positive, strictly increasing shifts δ at which to measure;
            :data:`KNN_KL_SHIFTS` for ``kl`` and :data:`KNN_BOUNDED_SHIFTS`
            for ``js`` and ``hellinger`` when ``None``.
        replicates: Replicates to average.
        baseline: ``"zero"`` or ``"split"``; ``"zero"`` for ``kl`` and
            ``"split"`` for ``js`` and ``hellinger`` when ``None``.
        cap: Largest number of samples per posterior of the estimator.

    Returns:
        The shifts and the values, each shaped (len(shifts) + 1,). A value is
        NaN where the estimator is undefined, for example for fewer samples
        than neighbours.

    Raises:
        TypeError: If the dimension, a count, a side size or the number of
            replicates is not an integer.
        ValueError: If the metric, the baseline or the construction is unknown,
            the dimension, a count, a side size or the number of replicates is
            below one, the shifts are not positive, finite and strictly
            increasing, the side sizes are missing or unequal with the
            split-half construction, or two sides do not fit in the first set
            (split-half) or in both (permutation).

    Warns:
        SubsamplingWarning: If a count exceeds the cap, as the estimator
            subsamples it.
        ValidityWarning: If the estimator is undefined, for example for no
            more samples than neighbours, as the estimator warns.

    References:
        :cite:t:`wang2009divergence`; :cite:t:`lin1991divergence`;
        :cite:t:`kozachenko1987sample`; :cite:t:`kraskov2004mutual`;
        :cite:t:`poczos2011estimation`; :cite:t:`good2005permutation`.
    """
    if metric not in _ESTIMATORS:
        raise ValueError(
            f"metric must be one of {', '.join(KNN_CURVE_METRICS)}, got {metric!r}"
        )
    baseline = ("zero" if metric == "kl" else "split") if baseline is None else baseline
    if baseline not in _BASELINES:
        raise ValueError(
            f"baseline must be one of {', '.join(_BASELINES)}, got {baseline!r}"
        )
    for name, count in (
        ("dimension", dimension),
        ("first_count", first_count),
        ("second_count", second_count),
        ("replicates", replicates),
    ):
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"{name} must be an integer, got {type(count).__name__}")
        if count < 1:
            raise ValueError(f"{name} must be at least 1, got {count}")
    kind = Construction(construction)
    sides = _read_side_sizes(kind, side_sizes, first_count, second_count)
    full_shifts = _read_shifts(_SHIFT_GRIDS[metric] if shifts is None else shifts)
    rank = _NEIGHBOURS[metric] if neighbours is None else neighbours
    mode = "zero" if baseline == "zero" else kind.value
    settings = _Settings(metric, dimension, rank, cap, mode, sides)
    grid = full_shifts if baseline == "zero" else full_shifts[1:]
    differences = _differences(
        key, replicates, first_count, second_count, grid, settings
    )
    means = jnp.mean(differences, axis=0)
    if baseline == "zero":
        # * The first entry of the grid is δ = 0, which every later value subtracts.
        values = _from_subtraction_space(metric, means - means[0])
    else:
        values = jnp.concatenate([jnp.zeros(1), _from_subtraction_space(metric, means)])
    # * The running maximum starts at the point (0, 0), so no value is negative.
    return CalibrationCurve(shifts=full_shifts, values=jax.lax.cummax(values, axis=0))


def _read_shifts(shifts: Sequence[float]) -> Float[Array, " grid"]:
    """Return the shifts with the point δ = 0 in front, after checking them."""
    grid = jnp.asarray(shifts, dtype=jnp.float64)
    if (
        grid.ndim != 1
        or grid.size == 0
        or not bool(jnp.all(jnp.isfinite(grid) & (grid > 0)))
        or not bool(jnp.all(jnp.diff(grid) > 0))
    ):
        raise ValueError(
            f"shifts must be positive, finite and strictly increasing, got {shifts!r}"
        )
    return jnp.concatenate([jnp.zeros(1), grid])


def _read_side_sizes(
    construction: Construction,
    side_sizes: tuple[int, int] | None,
    first_count: int,
    second_count: int,
) -> tuple[int, int]:
    """Return the sides of the split, after checking them against the sets."""
    if construction not in (Construction.PERMUTATION, Construction.SPLIT_HALF):
        raise ValueError(
            "construction must be permutation or split_half, got"
            f" {construction.value!r}"
        )
    split_half = construction is Construction.SPLIT_HALF
    if side_sizes is None:
        if split_half:
            raise ValueError(
                "the split-half construction needs the side_sizes of its null"
            )
        return first_count, second_count
    for size in side_sizes:
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"side_sizes must be integers, got {type(size).__name__}")
        if size < 1:
            raise ValueError(f"side_sizes must be at least 1, got {side_sizes}")
    first_side, second_side = side_sizes
    if split_half:
        if first_side != second_side:
            raise ValueError(
                "the split-half construction cuts the reference into two sides"
                f" of one size, got side_sizes = {side_sizes}"
            )
        if 2 * first_side > first_count:
            raise ValueError(
                f"two disjoint sides of {first_side} samples need a first set of"
                f" at least {2 * first_side}, got {first_count}"
            )
    elif first_side + second_side > first_count + second_count:
        raise ValueError(
            f"sides of {first_side} and {second_side} samples need a union of at"
            f" least {first_side + second_side}, got {first_count + second_count}"
        )
    return first_side, second_side


def _to_subtraction_space(
    metric: str, values: Float[Array, " *leading"]
) -> Float[Array, " *leading"]:
    """Return the values in the space of ``null_subtract`` for the metric."""
    return values * jnp.abs(values) if metric in _SQUARED_METRICS else values


def _from_subtraction_space(
    metric: str, values: Float[Array, " *leading"]
) -> Float[Array, " *leading"]:
    """Map values of the subtraction space back, as ``null_subtract`` does."""
    if metric in _SQUARED_METRICS:
        return jnp.sign(values) * jnp.sqrt(jnp.abs(values))
    return values


class _Settings(NamedTuple):
    """What one curve fixes for every replicate and shift."""

    metric: str
    dimension: int
    neighbours: int
    cap: int
    mode: str
    """``zero``, or the construction of the split: ``permutation`` or ``split_half``."""
    sides: tuple[int, int]


class _Draws(NamedTuple):
    """The deviates of one replicate, common to all of its shifts."""

    first: Float[Array, "sample param"]
    base: Float[Array, "other param"]
    order: Int[Array, " _"] | None
    """The permutation of the split, ``None`` for the zero baseline."""
    subsample_key: PRNGKeyArray


def _draw_replicate(
    key: PRNGKeyArray,
    replicate: int,
    first_count: int,
    second_count: int,
    settings: _Settings,
) -> _Draws:
    """Draw the two sets and the permutation of one replicate from its key paths."""
    dimension = settings.dimension
    order = None
    if settings.mode == Construction.PERMUTATION:
        order = jax.random.permutation(
            derive_key(key, "split", replicate), first_count + second_count
        )
    elif settings.mode == Construction.SPLIT_HALF:
        order = jax.random.permutation(derive_key(key, "split", replicate), first_count)
    return _Draws(
        jax.random.normal(
            derive_key(key, "first", replicate), (first_count, dimension)
        ),
        jax.random.normal(
            derive_key(key, "second", replicate), (second_count, dimension)
        ),
        order,
        derive_key(key, "subsample", replicate),
    )


def _can_be_compiled(settings: _Settings, first_count: int, second_count: int) -> bool:
    """Return whether the compiled evaluation reads the same estimator as the eager one.

    Above the cap the estimator subsamples and warns, and the JS estimate takes
    equal counts only inside a compiled call, so those cases run eagerly.
    """
    if max(first_count, second_count) > settings.cap:
        return False
    if settings.metric != "js":
        return True
    equal_sides = settings.mode == "zero" or settings.sides[0] == settings.sides[1]
    return first_count == second_count and equal_sides


def _split_estimate(
    estimate: Callable[..., Float[Array, ""]],
    draws: _Draws,
    second: Float[Array, "other param"],
    mode: str,
    sides: tuple[int, int],
) -> Float[Array, ""]:
    """Return the estimate of two random sides of the pooled pair or reference."""
    assert draws.order is not None
    if mode == Construction.SPLIT_HALF:
        pool, size = draws.first, sides[0]
        first_side = pool[draws.order[:size]]
        second_side = pool[draws.order[size : 2 * size]]
    else:
        pool = jnp.concatenate([draws.first, second])
        first_side = pool[draws.order[: sides[0]]]
        second_side = pool[draws.order[sides[0] : sides[0] + sides[1]]]
    return estimate(first_side, None, second_side, None, key=draws.subsample_key)


def _value_at_shift(
    shift: Float[Array, ""],
    *,
    estimate: Callable[..., Float[Array, ""]],
    metric: str,
    draws: _Draws,
    mode: str,
    sides: tuple[int, int],
    half_split: Float[Array, ""] | None,
) -> Float[Array, ""]:
    """Return the value of one replicate at a shift, in the subtraction space.

    It is the estimate itself for the ``zero`` baseline, and the estimate minus
    that of the split of the same pair for a split baseline; the split of a
    split-half null does not depend on the shift, so it comes in as
    ``half_split``.
    """
    second = draws.base.at[:, 0].add(shift)
    observed = _to_subtraction_space(
        metric, estimate(draws.first, None, second, None, key=draws.subsample_key)
    )
    if mode == "zero":
        return observed
    if half_split is not None:
        return observed - half_split
    split = _split_estimate(estimate, draws, second, mode, sides)
    return observed - _to_subtraction_space(metric, split)


def _replicate_values_eager(
    draws: _Draws, shifts: Float[Array, " grid"], settings: _Settings
) -> Float[Array, " grid"]:
    """Return one replicate's values at every shift, estimate by estimate."""
    estimate = partial(
        _ESTIMATORS[settings.metric],
        space=_real_space(settings.dimension),
        neighbours=settings.neighbours,
        cap=settings.cap,
    )
    half_split = _half_split(
        estimate, draws, settings.metric, settings.mode, settings.sides
    )
    return jnp.stack(
        [
            _value_at_shift(
                shift,
                estimate=estimate,
                metric=settings.metric,
                draws=draws,
                mode=settings.mode,
                sides=settings.sides,
                half_split=half_split,
            )
            for shift in shifts
        ]
    )


def _half_split(
    estimate: Callable[..., Float[Array, ""]],
    draws: _Draws,
    metric: str,
    mode: str,
    sides: tuple[int, int],
) -> Float[Array, ""] | None:
    """Return the split of a split-half null in the subtraction space, or ``None``."""
    if mode != Construction.SPLIT_HALF:
        return None
    return _to_subtraction_space(
        metric, _split_estimate(estimate, draws, draws.base, mode, sides)
    )


def _real_space(dimension: int) -> ParamSpace:
    """Return a space of ``dimension`` real parameters."""
    return ParamSpace.model_validate(
        {"parameters": [{"name": f"x{index}"} for index in range(dimension)]}
    )


def _replicate_values_kernel(
    first: Float[Array, "sample param"],
    base: Float[Array, "other param"],
    order: Int[Array, " _"] | None,
    subsample_key: PRNGKeyArray,
    shifts: Float[Array, " grid"],
    *,
    metric: str,
    dimension: int,
    neighbours: int,
    cap: int,
    mode: str,
    sides: tuple[int, int],
) -> Float[Array, " grid"]:
    """Return one replicate's values at every shift, mapped over the shifts."""
    estimate = partial(
        _ESTIMATORS[metric],
        space=_real_space(dimension),
        neighbours=neighbours,
        cap=cap,
    )
    draws = _Draws(first, base, order, subsample_key)
    value: Float[Array, " grid"] = jax.lax.map(
        partial(
            _value_at_shift,
            estimate=estimate,
            metric=metric,
            draws=draws,
            mode=mode,
            sides=sides,
            half_split=_half_split(estimate, draws, metric, mode, sides),
        ),
        shifts,
    )
    return value


_replicate_values_compiled = _jit(
    _replicate_values_kernel,
    "metric",
    "dimension",
    "neighbours",
    "cap",
    "mode",
    "sides",
)


def _differences(
    key: PRNGKeyArray,
    replicates: int,
    first_count: int,
    second_count: int,
    grid: Float[Array, " grid"],
    settings: _Settings,
) -> Float[Array, "replicate grid"]:
    """Return the values of every replicate at every shift, compiled where possible."""
    if _can_be_compiled(settings, first_count, second_count):
        compiled = jnp.stack(
            [
                _replicate_values_compiled(
                    *_draw_replicate(
                        key, replicate, first_count, second_count, settings
                    ),
                    grid,
                    metric=settings.metric,
                    dimension=settings.dimension,
                    neighbours=settings.neighbours,
                    cap=settings.cap,
                    mode=settings.mode,
                    sides=settings.sides,
                )
                for replicate in range(replicates)
            ]
        )
        # * A NaN is rerun eagerly: only the eager estimator raises its warnings.
        if not bool(jnp.any(jnp.isnan(compiled))):
            return compiled
    return jnp.stack(
        [
            _replicate_values_eager(
                _draw_replicate(key, replicate, first_count, second_count, settings),
                grid,
                settings,
            )
            for replicate in range(replicates)
        ]
    )
