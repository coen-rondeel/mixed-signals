"""Tests for the run-time calibration curves of the kNN KL, JS and Hellinger maps."""

import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mixed_signals import zoo
from mixed_signals.core.space import ParamSpace
from mixed_signals.errors import SubsamplingWarning, ValidityWarning
from mixed_signals.metrics.divergence import (
    HELLINGER_NEIGHBOURS,
    JS_NEIGHBOURS,
    KL_NEIGHBOURS,
    knn_hellinger_distance,
    knn_js_divergence,
    knn_kl_divergence,
)
from mixed_signals.nulls import null_draws, permutation_null
from mixed_signals.prng import derive_key
from mixed_signals.sigma import calibration
from mixed_signals.sigma.calibration import (
    KNN_BOUNDED_SHIFTS,
    KNN_CURVE_METRICS,
    KNN_KL_SHIFTS,
    KNN_REPLICATES,
    CalibrationCurve,
    _draw_replicate,
    _from_subtraction_space,
    _replicate_values_compiled,
    _replicate_values_eager,
    _Settings,
    _to_subtraction_space,
    knn_curve,
)
from mixed_signals.sigma.maps import (
    SUBTRACTION_SPACES,
    SubtractionSpace,
    null_subtract,
    sigma_eff,
)

KEY = jax.random.key(11)
STANDARD_ERRORS = 3.0
SAMPLE_COUNT = 1_000
PARAM_COUNT = 4
REPLICATES = 6
DRAWS = 20

ESTIMATORS: dict[str, Callable[..., jax.Array]] = {
    "kl": knn_kl_divergence,
    "js": knn_js_divergence,
    "hellinger": knn_hellinger_distance,
}
NEIGHBOURS = {
    "kl": KL_NEIGHBOURS,
    "js": JS_NEIGHBOURS,
    "hellinger": HELLINGER_NEIGHBOURS,
}


@functools.cache
def default_curve() -> CalibrationCurve:
    """Return the KL curve of 4 parameters and 1 000 samples per side, with defaults."""
    return knn_curve("kl", PARAM_COUNT, SAMPLE_COUNT, SAMPLE_COUNT, key=KEY)


def real_space(dimension: int) -> ParamSpace:
    """Return a space of ``dimension`` real parameters."""
    return ParamSpace.model_validate(
        {"parameters": [{"name": f"x{index}"} for index in range(dimension)]}
    )


def test_defaults_are_the_documented_ones() -> None:
    """The KL grid is unchanged, JS and Hellinger run to 6σ, all with 4 replicates."""
    assert KNN_KL_SHIFTS == (0.25, 0.5, 1.0, 2.0, 3.0, 4.0)
    assert KNN_BOUNDED_SHIFTS == (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert KNN_REPLICATES == 4
    assert KNN_CURVE_METRICS == ("kl", "js", "hellinger")
    assert (KL_NEIGHBOURS, JS_NEIGHBOURS, HELLINGER_NEIGHBOURS) == (3, 10, 5)


def test_curve_starts_at_zero_and_does_not_decrease() -> None:
    """The grid leads with δ = 0 and value 0, and the values are non-decreasing."""
    curve = default_curve()
    assert curve.shifts.shape == curve.values.shape == (len(KNN_KL_SHIFTS) + 1,)
    assert curve.shifts.dtype == curve.values.dtype == jnp.float64
    np.testing.assert_array_equal(curve.shifts, [0.0, *KNN_KL_SHIFTS])
    assert float(curve.values[0]) == 0.0
    assert bool(jnp.all(jnp.diff(curve.values) >= 0))
    assert bool(jnp.all(jnp.isfinite(curve.values)))
    # * The estimate rises as the shift squared over two, below it at D = 4.
    assert 0.5 * 4.0**2 > float(curve.values[-1]) > 0.5 * 1.0**2


# * The KL curve is the one of the committed release, to the last digits


# * Values of knn_kl_curve at commit 7884c10, key 11, as exact hexadecimal floats.
KL_REFERENCE = {
    "default": (
        (4, 1_000, 1_000, {}),
        [
            "0x0.0p+0",
            "0x1.8e13a90e09f80p-6",
            "0x1.b5294ffb5e0c0p-4",
            "0x1.81b80c443e958p-2",
            "0x1.76a74e462ec87p+0",
            "0x1.7b8d6c1fe5f84p+1",
            "0x1.2246f289a3cfdp+2",
        ],
    ),
    "unequal rank two": (
        (3, 90, 70, {"shifts": (0.5, 2.0), "replicates": 2, "neighbours": 2}),
        [
            "0x0.0p+0",
            "0x1.069073567db70p-3",
            "0x1.b50dadb07cd10p+0",
        ],
    ),
    "unequal counts": (
        (2, 80, 160, {"replicates": 2}),
        [
            "0x0.0p+0",
            "0x1.2c8562a7b7d80p-5",
            "0x1.eac721a9efd00p-5",
            "0x1.745fc5824e3b8p-2",
            "0x1.7e1d0c601782ep+0",
            "0x1.61ac9ce978a90p+1",
            "0x1.ef4a13b869e36p+1",
        ],
    ),
    "rank five": (
        (2, 80, 80, {"replicates": 2, "neighbours": 5}),
        [
            "0x0.0p+0",
            "0x1.4d336d26fa400p-5",
            "0x1.1872fba072080p-3",
            "0x1.7cd03a184fa28p-2",
            "0x1.51744a41a2c00p+0",
            "0x1.2e3b36bb8623fp+1",
            "0x1.9a47e5a16bb0fp+1",
        ],
    ),
}


@pytest.mark.parametrize("name", sorted(KL_REFERENCE))
def test_kl_curve_keeps_the_values_of_the_function_that_it_replaced(
    name: str,
) -> None:
    """The KL curve keeps its keys, its baseline and its arithmetic."""
    (dimension, first_count, second_count, options), expected = KL_REFERENCE[name]
    curve = knn_curve(
        "kl",
        dimension,
        first_count,
        second_count,
        key=KEY,
        **options,  # type: ignore[arg-type]
    )
    reference = [float.fromhex(entry) for entry in expected]
    np.testing.assert_allclose(curve.values, reference, rtol=1e-12, atol=1e-14)


# * Values of the eager curves of the first round, key 11, as hexadecimal floats.
BOUNDED_REFERENCE = {
    "js_perm_unequal": (
        (
            "js",
            3,
            50,
            40,
            {"shifts": (0.5, 2.0, 5.0), "replicates": 2, "neighbours": 3},
        ),
        [
            "0x0.0p+0",
            "0x0.0p+0",
            "0x1.7bbaac9b336b8p-2",
            "0x1.31bd0996e38e8p-1",
        ],
    ),
    "hellinger_perm_unequal": (
        (
            "hellinger",
            3,
            50,
            40,
            {"shifts": (0.5, 2.0, 5.0), "replicates": 2, "neighbours": 3},
        ),
        [
            "0x0.0p+0",
            "0x1.d5d059f814246p-4",
            "0x1.45281d3ab6a2cp-1",
            "0x1.cc0a9efc443a6p-1",
        ],
    ),
    "js_perm_equal": (
        (
            "js",
            3,
            60,
            60,
            {"shifts": (0.5, 2.0, 5.0), "replicates": 2, "neighbours": 3},
        ),
        [
            "0x0.0p+0",
            "0x0.0p+0",
            "0x1.489dda3c9ab90p-2",
            "0x1.380a2dacaa9d8p-1",
        ],
    ),
    "hellinger_perm_equal": (
        (
            "hellinger",
            3,
            60,
            60,
            {"shifts": (0.5, 2.0, 5.0), "replicates": 2, "neighbours": 3},
        ),
        [
            "0x0.0p+0",
            "0x0.0p+0",
            "0x1.401801e26c807p-1",
            "0x1.db7c46a2d21ecp-1",
        ],
    ),
    "js_half": (
        (
            "js",
            3,
            60,
            50,
            {
                "shifts": (0.5, 2.0, 5.0),
                "replicates": 2,
                "neighbours": 3,
                "construction": "split_half",
                "side_sizes": (20, 20),
            },
        ),
        [
            "0x0.0p+0",
            "0x1.64276f1743120p-5",
            "0x1.11f4473689c14p-1",
            "0x1.8f02b322f3024p-1",
        ],
    ),
    "hellinger_half": (
        (
            "hellinger",
            3,
            60,
            50,
            {
                "shifts": (0.5, 2.0, 5.0),
                "replicates": 2,
                "neighbours": 3,
                "construction": "split_half",
                "side_sizes": (20, 20),
            },
        ),
        [
            "0x0.0p+0",
            "0x1.a57f7043ba5adp-3",
            "0x1.6eb1fa302fc78p-1",
            "0x1.f02a113840f44p-1",
        ],
    ),
    "js_zero": (
        (
            "js",
            2,
            50,
            50,
            {
                "shifts": (0.5, 2.0),
                "replicates": 2,
                "neighbours": 3,
                "baseline": "zero",
            },
        ),
        [
            "0x0.0p+0",
            "0x1.1f858116d7420p-4",
            "0x1.b9bccb60bd09cp-2",
        ],
    ),
    "hellinger_zero": (
        (
            "hellinger",
            2,
            50,
            50,
            {
                "shifts": (0.5, 2.0),
                "replicates": 2,
                "neighbours": 3,
                "baseline": "zero",
            },
        ),
        [
            "0x0.0p+0",
            "0x1.d6f64d96ca44fp-3",
            "0x1.564cef0e76330p-1",
        ],
    ),
    "js_default_d4_n1000": (
        ("js", 4, 1_000, 1_000, {}),
        [
            "0x0.0p+0",
            "0x1.3d31cb7f00080p-7",
            "0x1.dd4233c897a80p-6",
            "0x1.ba140a8e442b0p-4",
            "0x1.50fb9c256e2c4p-2",
            "0x1.0e2797ba6d9d6p-1",
            "0x1.44a9238f56a4cp-1",
            "0x1.5a035cfa90d96p-1",
            "0x1.5f533b841a7c0p-1",
        ],
    ),
    "hellinger_default_d4_n1000": (
        ("hellinger", 4, 1_000, 1_000, {}),
        [
            "0x0.0p+0",
            "0x1.45ff85232a197p-4",
            "0x1.453997c0f597dp-3",
            "0x1.58a2674f8f73ap-2",
            "0x1.351413853122dp-1",
            "0x1.96f90e20dc8a8p-1",
            "0x1.cd250e1872718p-1",
            "0x1.e778b76313160p-1",
            "0x1.f2d64c99e8efbp-1",
        ],
    ),
}


@pytest.mark.parametrize("name", sorted(BOUNDED_REFERENCE))
def test_js_and_hellinger_curves_equal_their_eager_values_of_the_first_round(
    name: str,
) -> None:
    """The compiled evaluation reads the estimator as the eager one did, to rounding."""
    (metric, dimension, first_count, second_count, options), expected = (
        BOUNDED_REFERENCE[name]
    )
    curve = knn_curve(
        metric,
        dimension,
        first_count,
        second_count,
        key=KEY,
        **options,  # type: ignore[arg-type]
    )
    reference = [float.fromhex(entry) for entry in expected]
    np.testing.assert_allclose(curve.values, reference, rtol=1e-12, atol=1e-14)


def test_the_construction_leaves_the_zero_baseline_alone() -> None:
    """Both constructions give the KL curve of the permutation default."""
    plain = knn_curve("kl", 2, 60, 60, key=KEY, replicates=2)
    permuted = knn_curve(
        "kl", 2, 60, 60, key=KEY, replicates=2, construction="permutation"
    )
    halved = knn_curve(
        "kl",
        2,
        60,
        60,
        key=KEY,
        replicates=2,
        construction="split_half",
        side_sizes=(20, 20),
    )
    np.testing.assert_array_equal(plain.values, permuted.values)
    np.testing.assert_array_equal(plain.values, halved.values)


# * Defaults of each metric


@pytest.mark.parametrize(
    ("metric", "grid", "baseline"),
    [
        ("kl", KNN_KL_SHIFTS, "zero"),
        ("js", KNN_BOUNDED_SHIFTS, "split"),
        ("hellinger", KNN_BOUNDED_SHIFTS, "split"),
    ],
)
def test_each_metric_has_its_own_rank_grid_and_baseline(
    metric: str, grid: tuple[float, ...], baseline: str
) -> None:
    """``None`` takes the rank, the grid and the baseline that fit the metric."""
    settings = {"key": KEY, "replicates": 1}
    default = knn_curve(metric, 2, 60, 60, **settings)  # type: ignore[arg-type]
    np.testing.assert_array_equal(default.shifts, [0.0, *grid])
    explicit = knn_curve(
        metric,
        2,
        60,
        60,
        shifts=grid,
        baseline=baseline,
        neighbours=NEIGHBOURS[metric],
        **settings,  # type: ignore[arg-type]
    )
    np.testing.assert_array_equal(default.values, explicit.values)
    other = "split" if baseline == "zero" else "zero"
    swapped = knn_curve(metric, 2, 60, 60, baseline=other, **settings)  # type: ignore[arg-type]
    assert not np.array_equal(default.values, swapped.values)
    other_rank = knn_curve(metric, 2, 60, 60, neighbours=2, **settings)  # type: ignore[arg-type]
    assert not np.array_equal(default.values, other_rank.values)


@pytest.mark.parametrize("metric", ["js", "hellinger"])
def test_split_curves_start_at_zero_and_do_not_decrease(metric: str) -> None:
    """The point (0, 0) leads, nothing evaluates at δ = 0, and the values never fall."""
    curve = knn_curve(metric, 4, 200, 200, key=KEY)
    assert curve.shifts.shape == curve.values.shape == (len(KNN_BOUNDED_SHIFTS) + 1,)
    np.testing.assert_array_equal(curve.shifts, [0.0, *KNN_BOUNDED_SHIFTS])
    assert float(curve.values[0]) == 0.0
    assert bool(jnp.all(jnp.diff(curve.values) >= 0))
    assert bool(jnp.all(jnp.isfinite(curve.values)))
    # * Two clouds 6σ apart are far apart: the estimate is near its bound.
    assert float(curve.values[-1]) > {"js": 0.5, "hellinger": 0.8}[metric]


@pytest.mark.parametrize("metric", ["js", "hellinger"])
def test_noise_at_small_shifts_cannot_make_the_split_curve_decrease(
    metric: str,
) -> None:
    """With few samples the estimate is noise; the running maximum keeps it monotone."""
    curve = knn_curve(
        metric,
        2,
        30,
        30,
        key=KEY,
        shifts=(0.01, 0.02, 0.03, 0.04),
        replicates=2,
        neighbours=2,
    )
    assert float(curve.values[0]) == 0.0
    assert bool(jnp.all(jnp.diff(curve.values) >= 0))
    assert bool(jnp.all(curve.values >= 0))


def test_noise_at_small_shifts_cannot_make_the_kl_curve_decrease() -> None:
    """With few samples the estimate is noise; the running maximum keeps it monotone."""
    curve = knn_curve(
        "kl", 2, 12, 12, key=KEY, shifts=(0.01, 0.02, 0.03, 0.04), replicates=2
    )
    assert float(curve.values[0]) == 0.0
    assert bool(jnp.all(jnp.diff(curve.values) >= 0))
    assert bool(jnp.all(curve.values >= 0))


# * The documented construction, recomputed from the same keys


def manual_estimates(
    metric: str,
    dimension: int,
    counts: tuple[int, int],
    *,
    shifts: tuple[float, ...],
    replicates: int,
    neighbours: int,
    split: str | None,
    side_sizes: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the estimates of each replicate and shift, and those of their splits.

    The estimates run over (replicates, 0 and the shifts) for the zero baseline,
    and over (replicates, shifts) with their splits for the split baseline.
    """
    space = real_space(dimension)
    estimator = ESTIMATORS[metric]
    grid = shifts if split is not None else (0.0, *shifts)
    observed = np.zeros((replicates, len(grid)))
    splits = np.zeros((replicates, len(grid))) if split is not None else None
    for replicate in range(replicates):
        first = jax.random.normal(
            derive_key(KEY, "first", replicate), (counts[0], dimension)
        )
        base = jax.random.normal(
            derive_key(KEY, "second", replicate), (counts[1], dimension)
        )
        subsample_key = derive_key(KEY, "subsample", replicate)
        order_key = derive_key(KEY, "split", replicate)
        for position, shift in enumerate(grid):
            second = base.at[:, 0].add(shift)
            observed[replicate, position] = float(
                estimator(
                    first,
                    None,
                    second,
                    None,
                    space,
                    key=subsample_key,
                    neighbours=neighbours,
                )
            )
            if splits is None:
                continue
            if split == "split_half":
                assert side_sizes is not None
                size = side_sizes[0]
                order = jax.random.permutation(order_key, counts[0])
                sides = (first[order[:size]], first[order[size : 2 * size]])
            else:
                first_side, second_side = side_sizes or counts
                order = jax.random.permutation(order_key, counts[0] + counts[1])
                union = jnp.concatenate([first, second])
                sides = (
                    union[order[:first_side]],
                    union[order[first_side : first_side + second_side]],
                )
            splits[replicate, position] = float(
                estimator(
                    sides[0],
                    None,
                    sides[1],
                    None,
                    space,
                    key=subsample_key,
                    neighbours=neighbours,
                )
            )
    return observed, splits


def squared(values: np.ndarray, metric: str) -> np.ndarray:
    """Return the values in the space where the metric is subtracted."""
    return values * np.abs(values) if metric == "hellinger" else values


def unsquared(values: np.ndarray, metric: str) -> np.ndarray:
    """Invert :func:`squared`, with the signed root."""
    return (
        np.sign(values) * np.sqrt(np.abs(values)) if metric == "hellinger" else values
    )


@pytest.mark.parametrize("metric", ["js", "hellinger"])
@pytest.mark.parametrize(
    ("construction", "counts", "side_sizes"),
    [
        ("permutation", (50, 40), None),
        ("permutation", (60, 60), (45, 45)),
        ("permutation", (60, 50), (30, 35)),
        ("split_half", (60, 50), (20, 20)),
        ("split_half", (60, 60), (25, 25)),
    ],
)
def test_split_baseline_follows_its_documented_construction(
    metric: str,
    construction: str,
    counts: tuple[int, int],
    side_sizes: tuple[int, int] | None,
) -> None:
    """Estimate minus the estimate of one split at the same permutation, per shift.

    The sides may be smaller than the sets, as those of the null of a weighted
    or correlated row are.
    """
    shifts, replicates, neighbours = (0.5, 2.0, 5.0), 2, 3
    curve = knn_curve(
        metric,
        3,
        *counts,
        key=KEY,
        construction=construction,
        side_sizes=side_sizes,
        neighbours=neighbours,
        shifts=shifts,
        replicates=replicates,
        baseline="split",
    )
    observed, splits = manual_estimates(
        metric,
        3,
        counts,
        shifts=shifts,
        replicates=replicates,
        neighbours=neighbours,
        split=construction,
        side_sizes=side_sizes,
    )
    assert splits is not None
    means = (squared(observed, metric) - squared(splits, metric)).mean(axis=0)
    expected = np.maximum.accumulate(np.maximum(unsquared(means, metric), 0.0))
    np.testing.assert_allclose(curve.values[1:], expected, rtol=1e-12, atol=1e-14)
    assert float(curve.values[0]) == 0.0
    np.testing.assert_array_equal(curve.shifts, [0.0, *shifts])


def test_hellinger_values_are_averaged_in_signed_squares() -> None:
    """The zero baseline subtracts the mean of v·abs(v) and takes the signed root."""
    shifts, replicates = (0.5, 2.0), 3
    curve = knn_curve(
        "hellinger",
        2,
        50,
        50,
        key=KEY,
        shifts=shifts,
        replicates=replicates,
        neighbours=3,
        baseline="zero",
    )
    observed, splits = manual_estimates(
        "hellinger",
        2,
        (50, 50),
        shifts=shifts,
        replicates=replicates,
        neighbours=3,
        split=None,
    )
    assert splits is None
    squares = (observed * np.abs(observed)).mean(axis=0)
    difference = squares - squares[0]
    expected = np.maximum.accumulate(np.sign(difference) * np.sqrt(np.abs(difference)))
    np.testing.assert_allclose(curve.values, expected, rtol=1e-12, atol=1e-14)
    # * The mean of the roots would differ: the space of the curve is the squares.
    root_means = observed.mean(axis=0)
    assert not np.allclose(curve.values[1:], root_means[1:] - root_means[0], rtol=1e-3)


@pytest.mark.parametrize("metric", KNN_CURVE_METRICS)
def test_curve_values_live_in_the_subtraction_space_of_null_subtract(
    metric: str,
) -> None:
    """Mapping a value to the space, subtracting a mean and back is null_subtract."""
    assert SUBTRACTION_SPACES["kl"] is SubtractionSpace.LINEAR
    assert SUBTRACTION_SPACES["js"] is SubtractionSpace.LINEAR
    assert SUBTRACTION_SPACES["hellinger"] is SubtractionSpace.SQUARED
    draws = jnp.array([0.30, 0.34, -0.05, 0.32])
    for value in (0.6, 0.1, -0.2):
        mean = jnp.mean(_to_subtraction_space(metric, draws))
        by_hand = _from_subtraction_space(
            metric, _to_subtraction_space(metric, jnp.asarray(value)) - mean
        )
        assert float(by_hand) == pytest.approx(
            float(null_subtract(metric, value, draws)), rel=1e-14
        )


@pytest.mark.parametrize(
    ("metric", "construction", "side_sizes", "baseline", "evaluations"),
    [
        ("kl", "permutation", None, None, (6 + 1) * 3),
        ("kl", "split_half", (10, 10), None, (6 + 1) * 3),
        ("js", "permutation", None, None, 2 * 8 * 3),
        ("hellinger", "permutation", None, None, 2 * 8 * 3),
        ("js", "split_half", (10, 10), None, (8 + 1) * 3),
        ("hellinger", "split_half", (10, 10), None, (8 + 1) * 3),
        ("js", "permutation", None, "zero", (8 + 1) * 3),
    ],
)
def test_the_evaluations_of_a_curve_are_those_of_the_cost_model(
    monkeypatch: pytest.MonkeyPatch,
    metric: str,
    construction: str,
    side_sizes: tuple[int, int] | None,
    baseline: str | None,
    evaluations: int,
) -> None:
    """The split of a split-half row runs once per replicate, not once per shift.

    Without compilation every call of the estimator runs, so the wrapper counts them.
    """
    calls: list[int] = []
    original = ESTIMATORS[metric]

    def counted(*arguments: object, **options: object) -> jax.Array:
        calls.append(1)
        return original(*arguments, **options)

    monkeypatch.setattr(calibration, "_ESTIMATORS", {metric: counted})
    with jax.disable_jit():
        knn_curve(
            metric,
            2,
            30,
            30,
            key=KEY,
            construction=construction,
            side_sizes=side_sizes,
            baseline=baseline,
            neighbours=2,
            replicates=3,
        )
    assert len(calls) == evaluations


# * Dependence on the inputs


@pytest.mark.parametrize("metric", KNN_CURVE_METRICS)
@pytest.mark.parametrize(
    ("mode", "sides"),
    [("zero", (40, 40)), ("permutation", (30, 30)), ("split_half", (15, 15))],
)
def test_the_compiled_replicate_equals_the_eager_one(
    metric: str, mode: str, sides: tuple[int, int]
) -> None:
    """One call of the estimators per shift, or one compiled call, give one value."""
    settings = _Settings(metric, 3, 3, 10_000, mode, sides)
    draws = _draw_replicate(KEY, 1, 40, 40, settings)
    shifts = jnp.array([0.0, 0.5, 2.0, 5.0])
    eager = _replicate_values_eager(draws, shifts, settings)
    compiled = _replicate_values_compiled(
        *draws,
        shifts,
        metric=metric,
        dimension=3,
        neighbours=3,
        cap=10_000,
        mode=mode,
        sides=sides,
    )
    np.testing.assert_allclose(compiled, eager, rtol=1e-12, atol=1e-14)
    assert bool(jnp.all(jnp.isfinite(compiled)))


@pytest.mark.parametrize("metric", KNN_CURVE_METRICS)
def test_a_count_above_the_cap_is_subsampled_with_the_warning(metric: str) -> None:
    """A compiled call cannot warn once outside it, so the eager estimator runs."""
    with pytest.warns(SubsamplingWarning, match="exceed the cap of 30"):
        curve = knn_curve(
            metric,
            2,
            40,
            40,
            key=KEY,
            shifts=(0.5, 2.0),
            replicates=1,
            neighbours=2,
            cap=30,
        )
    assert bool(jnp.all(jnp.isfinite(curve.values)))


@pytest.mark.parametrize("metric", KNN_CURVE_METRICS)
def test_curve_depends_only_on_its_inputs(metric: str) -> None:
    """The same inputs give the same curve, whatever ran before; another key differs."""
    first = knn_curve(metric, 2, 60, 60, key=KEY, replicates=2)
    knn_curve(metric, 3, 40, 50, key=jax.random.key(99), replicates=2)
    again = knn_curve(metric, 2, 60, 60, key=KEY, replicates=2)
    np.testing.assert_array_equal(first.values, again.values)
    other = knn_curve(metric, 2, 60, 60, key=jax.random.key(12), replicates=2)
    assert not np.array_equal(first.values, other.values)
    more = knn_curve(metric, 2, 60, 60, key=KEY, replicates=3)
    assert not np.array_equal(first.values, more.values)


@pytest.mark.parametrize("metric", KNN_CURVE_METRICS)
def test_unequal_counts_and_other_ranks_are_used(metric: str) -> None:
    """The counts and the rank k are those of the row: they change the curve."""
    base = knn_curve(metric, 2, 80, 80, key=KEY, replicates=2)
    unequal = knn_curve(metric, 2, 80, 160, key=KEY, replicates=2)
    other_rank = knn_curve(metric, 2, 80, 80, key=KEY, replicates=2, neighbours=2)
    assert not np.array_equal(base.values, unequal.values)
    assert not np.array_equal(base.values, other_rank.values)


@pytest.mark.parametrize("metric", KNN_CURVE_METRICS)
def test_too_few_samples_give_nan_with_the_estimators_warning(metric: str) -> None:
    """With no more samples than neighbours the estimator, and the curve, are NaN."""
    with pytest.warns(ValidityWarning, match="need more than k samples"):
        curve = knn_curve(metric, 2, 3, 3, key=KEY, replicates=1, neighbours=3)
    assert bool(jnp.all(jnp.isnan(curve.values[1:])))
    assert math.isnan(float(sigma_eff(metric, 0.1, estimator="knn", curve=curve)))


# * Arguments


def call_with(arguments: dict[str, object]) -> CalibrationCurve:
    """Call ``knn_curve`` with small valid settings, some of them replaced."""
    settings: dict[str, object] = {
        "metric": "kl",
        "dimension": 2,
        "first_count": 30,
        "second_count": 30,
        "replicates": 1,
        "shifts": (0.5, 1.0),
    }
    settings.update(arguments)
    extras = {
        name: settings[name]
        for name in ("construction", "side_sizes", "baseline", "neighbours")
        if name in settings
    }
    return knn_curve(
        settings["metric"],  # type: ignore[arg-type]
        settings["dimension"],  # type: ignore[arg-type]
        settings["first_count"],  # type: ignore[arg-type]
        settings["second_count"],  # type: ignore[arg-type]
        key=KEY,
        replicates=settings["replicates"],  # type: ignore[arg-type]
        shifts=settings["shifts"],  # type: ignore[arg-type]
        **extras,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"dimension": 0},
        {"first_count": 0},
        {"second_count": -1},
        {"replicates": 0},
    ],
)
def test_counts_below_one_are_rejected(arguments: dict[str, object]) -> None:
    """The dimension, the counts and the replicates are at least one."""
    with pytest.raises(ValueError, match="must be at least 1"):
        call_with(arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {"dimension": 2.0},
        {"dimension": "2"},
        {"first_count": 30.0},
        {"second_count": 2.5},
        {"replicates": 1.0},
    ],
)
def test_counts_that_are_not_integers_are_rejected(
    arguments: dict[str, object],
) -> None:
    """A float or a string is not a count; the type check of the test hook may speak."""
    with pytest.raises(TypeError):
        call_with(arguments)


@pytest.mark.parametrize(
    "name", ["dimension", "first_count", "second_count", "replicates"]
)
def test_a_bool_is_not_a_count(name: str) -> None:
    """True is an int to Python, so the package's own check names the argument."""
    with pytest.raises(TypeError, match=f"{name} must be an integer, got bool"):
        call_with({name: True})


@pytest.mark.parametrize(
    "shifts",
    [
        (),
        (0.0, 1.0),
        (-0.5, 1.0),
        (1.0, 0.5),
        (0.5, 0.5),
        (0.5, math.nan),
        (0.5, math.inf),
    ],
)
def test_shifts_must_be_positive_finite_and_increasing(
    shifts: tuple[float, ...],
) -> None:
    """Shifts that cannot be inverted, or are not shifts, are rejected."""
    with pytest.raises(
        ValueError, match="shifts must be positive, finite and strictly"
    ):
        call_with({"shifts": shifts})


def test_an_unknown_metric_is_rejected() -> None:
    """Only the three kNN metrics have a curve."""
    with pytest.raises(ValueError, match="metric must be one of kl, js, hellinger"):
        call_with({"metric": "energy"})


def test_an_unknown_baseline_is_rejected() -> None:
    """The baseline is zero or split."""
    with pytest.raises(ValueError, match="baseline must be one of zero, split"):
        call_with({"baseline": "matched"})


def test_the_split_half_construction_needs_its_side_sizes() -> None:
    """The split cuts the reference into two sides of the size of the row's null."""
    with pytest.raises(
        ValueError, match="split-half construction needs the side_sizes"
    ):
        call_with({"construction": "split_half"})
    # * The check holds for every baseline, so a row has one rule.
    with pytest.raises(
        ValueError, match="split-half construction needs the side_sizes"
    ):
        call_with({"construction": "split_half", "baseline": "zero"})


def test_the_split_half_sides_have_one_size() -> None:
    """The null cuts the reference into two sides of one size."""
    with pytest.raises(ValueError, match="two sides of one size"):
        call_with({"construction": "split_half", "side_sizes": (10, 12)})


def test_the_split_half_sides_must_fit_two_disjoint_sides_of_the_first_set() -> None:
    """Two sides of 15 samples fit in a first set of 30, two of 16 do not."""
    call_with({"construction": "split_half", "side_sizes": (15, 15)})
    with pytest.raises(ValueError, match="two disjoint sides of 16 samples"):
        call_with({"construction": "split_half", "side_sizes": (16, 16)})


@pytest.mark.parametrize("construction", ["permutation", "split_half"])
@pytest.mark.parametrize("side_sizes", [(0, 0), (0, 5), (5, -1)])
def test_the_sides_are_at_least_one(
    construction: str, side_sizes: tuple[int, int]
) -> None:
    """A side of no sample has no estimate."""
    with pytest.raises(ValueError, match="side_sizes must be at least 1"):
        call_with({"construction": construction, "side_sizes": side_sizes})


def test_the_permutation_sides_must_fit_in_the_union() -> None:
    """The union of two sets of 30 holds sides of 40 and 20 but not of 40 and 21."""
    call_with({"side_sizes": (40, 20)})
    with pytest.raises(ValueError, match="sides of 40 and 21 samples need a union"):
        call_with({"side_sizes": (40, 21)})


def test_the_permutation_sides_default_to_the_counts() -> None:
    """``None`` is the sides of the sample counts."""
    plain = call_with({"first_count": 30, "second_count": 24})
    explicit = call_with(
        {"first_count": 30, "second_count": 24, "side_sizes": (30, 24)}
    )
    np.testing.assert_array_equal(plain.values, explicit.values)


def test_smaller_sides_than_the_counts_change_the_curve() -> None:
    """The kNN bias depends on the sample count, so the split reads its own size."""
    full = call_with({"metric": "hellinger", "first_count": 60, "second_count": 60})
    smaller = call_with(
        {
            "metric": "hellinger",
            "first_count": 60,
            "second_count": 60,
            "side_sizes": (30, 30),
        }
    )
    assert not np.array_equal(full.values, smaller.values)


@pytest.mark.parametrize("side_sizes", [(True, 5), (5, True)])
def test_a_bool_is_not_a_side_size(side_sizes: tuple[int, int]) -> None:
    """True is an int to Python, so the package's own check names the argument."""
    with pytest.raises(TypeError, match="side_sizes must be integers, got bool"):
        call_with({"side_sizes": side_sizes})


def test_surrogate_sets_are_not_a_null_of_two_sets() -> None:
    """Only the permutation and split-half constructions cut sets of a comparison."""
    with pytest.raises(ValueError, match="construction must be permutation or split_"):
        call_with({"construction": "gaussian_surrogate"})


def test_an_unknown_construction_is_rejected() -> None:
    """The name must be a value of the enumeration of nulls."""
    with pytest.raises(ValueError, match="'pooled' is not a valid Construction"):
        call_with({"construction": "pooled"})


# * Recovery of a shift


def mean_and_standard_error(effects: list[float]) -> tuple[float, float]:
    """Return the mean of the replicates and its standard error."""
    return float(np.mean(effects)), float(np.std(effects, ddof=1)) / math.sqrt(
        len(effects)
    )


@pytest.mark.parametrize("shift", [1.0, 2.0])
def test_calibrated_sigma_eff_recovers_the_shift_where_the_plain_root_reads_low(
    shift: float,
) -> None:
    """At D = 4 and N = 1 000, a shift of 1σ or 2σ comes back within 3 SE plus 5%."""
    curve = default_curve()
    case = zoo.shifted_gaussians(shift, param_count=PARAM_COUNT)
    sets = case.sample(
        derive_key(KEY, "sets", int(shift)), SAMPLE_COUNT, batch_size=REPLICATES
    ).samples

    def statistic(
        first: jax.Array,
        first_log_weights: jax.Array,
        second: jax.Array,
        second_log_weights: jax.Array,
    ) -> jax.Array:
        return knn_kl_divergence(
            first, first_log_weights, second, second_log_weights, case.space, key=KEY
        )

    calibrated, plain = [], []
    for replicate in range(REPLICATES):
        first, second = sets[replicate]
        plan = permutation_null(
            first,
            None,
            second,
            None,
            key=derive_key(KEY, "null", int(shift), replicate),
            draws=DRAWS,
        )
        zeros = (jnp.zeros(first.shape[0]), jnp.zeros(second.shape[0]))
        value = statistic(first, zeros[0], second, zeros[1])
        subtracted = null_subtract("kl", value, null_draws(statistic, plan))
        calibrated.append(
            float(sigma_eff("kl", subtracted, estimator="knn", curve=curve))
        )
        plain.append(float(sigma_eff("kl", subtracted)))
    mean, standard_error = mean_and_standard_error(calibrated)
    assert abs(mean - shift) <= STANDARD_ERRORS * standard_error + 0.05 * shift
    plain_mean, plain_error = mean_and_standard_error(plain)
    assert plain_mean < mean
    assert abs(plain_mean - shift) > abs(mean - shift)
    if shift == 2.0:
        assert plain_mean < shift - STANDARD_ERRORS * plain_error
