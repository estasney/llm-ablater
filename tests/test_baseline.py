import math

import pytest

from llm_ablater.scorers.baseline import (
    BaselineFit,
    DeviationFit,
    fit_baseline,
    fit_deviation,
    measure_at_deviations,
)
from llm_ablater.scorers.kinds import Scale


@pytest.mark.parametrize(
    ("baseline", "percentile", "expected"),
    [
        pytest.param(
            [10.0, math.inf, 20.0],
            99,
            BaselineFit(threshold=19.9, percentile=99, count=2, lowest=10.0, median=15.0, highest=20.0),
            id="high percentile",
        ),
        pytest.param(
            [10.0, math.inf, 20.0],
            1,
            BaselineFit(threshold=10.1, percentile=1, count=2, lowest=10.0, median=15.0, highest=20.0),
            id="low percentile",
        ),
    ],
)
def test_baseline_fit_ignores_infinite_values(baseline: list[float], percentile: float, expected: BaselineFit) -> None:
    """
    Arrange: baseline with an infinite value.
    Act: fit a percentile.
    Assert: the infinite value is ignored in threshold, count, lowest, median and highest.
    """
    fit = fit_baseline(baseline, percentile)

    assert (fit.percentile, fit.count, fit.lowest, fit.highest) == (
        expected.percentile,
        expected.count,
        expected.lowest,
        expected.highest,
    ), f"Got {fit}."
    assert (fit.threshold, fit.median) == pytest.approx((expected.threshold, expected.median)), f"Got {fit}."


@pytest.mark.parametrize(("baseline", "percentile"), [([math.inf], 99), ([], 99)])
def test_baseline_fit_needs_a_finite_value(baseline: list[float], percentile: float) -> None:
    """
    Arrange: baseline with no finite value.
    Act: fit.
    Assert: fails and names the fixed threshold.
    """
    with pytest.raises(ValueError, match="Use a fixed threshold"):
        fit_baseline(baseline, percentile)


@pytest.mark.parametrize(
    ("baseline", "scale", "expected"),
    [
        pytest.param(
            [1.0, math.inf, 3.0],
            Scale.linear,
            DeviationFit(scale=Scale.linear, count=2, mean=2.0, deviation=math.sqrt(2)),
            id="linear",
        ),
        pytest.param(
            [1.0, math.inf, math.e**2],
            Scale.log,
            DeviationFit(scale=Scale.log, count=2, mean=1.0, deviation=math.sqrt(2)),
            id="log",
        ),
    ],
)
def test_deviation_fit_is_on_the_scale_and_ignores_infinite_values(
    baseline: list[float], scale: Scale, expected: DeviationFit
) -> None:
    """
    Arrange: baseline with an infinite value.
    Act: fit the deviation on the scale.
    Assert: mean and sample standard deviation are on the scale. The infinite value is ignored.
    """
    fit = fit_deviation(baseline, scale)

    assert (fit.scale, fit.count) == (expected.scale, expected.count), f"Got {fit}."
    assert (fit.mean, fit.deviation) == pytest.approx((expected.mean, expected.deviation)), f"Got {fit}."


@pytest.mark.parametrize(("baseline", "scale"), [([1.0, math.inf], Scale.linear), ([], Scale.linear)])
def test_deviation_fit_needs_two_finite_values(baseline: list[float], scale: Scale) -> None:
    """
    Arrange: baseline with under two finite values.
    Act: fit the deviation.
    Assert: fails and names the fixed threshold.
    """
    with pytest.raises(ValueError, match="Use a fixed threshold"):
        fit_deviation(baseline, scale)


@pytest.mark.parametrize(
    ("fit", "deviations", "expected"),
    [
        pytest.param(DeviationFit(scale=Scale.linear, count=2, mean=2.0, deviation=1.0), 3, 5.0, id="linear over"),
        pytest.param(DeviationFit(scale=Scale.linear, count=2, mean=2.0, deviation=1.0), -3, -1.0, id="linear under"),
        pytest.param(DeviationFit(scale=Scale.log, count=2, mean=1.0, deviation=1.0), -1, 1.0, id="log under"),
    ],
)
def test_measure_at_deviations_is_in_the_unit_of_the_baseline(
    fit: DeviationFit, deviations: float, expected: float
) -> None:
    """
    Arrange: fit on a scale.
    Act: measure at a count of deviations from the mean.
    Assert: the value is converted back from the scale. A negative count is under the mean.
    """
    value = measure_at_deviations(fit, deviations)

    assert value == pytest.approx(expected), f"Expected {expected}, got {value}."
