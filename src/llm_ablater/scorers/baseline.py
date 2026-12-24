import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import assert_never

import torch

from llm_ablater.scorers.kinds import Scale


@dataclass(frozen=True)
class BaselineFit:
    threshold: float
    percentile: float
    count: int
    lowest: float
    median: float
    highest: float


def fit_baseline(baseline: Sequence[float], percentile: float) -> BaselineFit:
    """Percentile of the finite baseline values."""
    finite = [value for value in baseline if math.isfinite(value)]
    if not finite:
        raise ValueError("The base model gave no response with a finite value. Use a fixed threshold.")
    values = torch.tensor(finite, dtype=torch.float64)
    return BaselineFit(
        threshold=torch.quantile(values, percentile / 100).item(),
        percentile=percentile,
        count=len(finite),
        lowest=min(finite),
        median=torch.quantile(values, 0.5).item(),
        highest=max(finite),
    )


@dataclass(frozen=True)
class DeviationFit:
    """`mean` and `deviation` are on the scale."""

    scale: Scale
    count: int
    mean: float
    deviation: float


def fit_deviation(baseline: Sequence[float], scale: Scale) -> DeviationFit:
    """Mean and sample standard deviation of the finite baseline values, on the scale."""
    finite = [value for value in baseline if math.isfinite(value)]
    if len(finite) < 2:
        raise ValueError("The base model gave under two responses with a finite value. Use a fixed threshold.")
    match scale:
        case Scale.linear:
            scaled = finite
        case Scale.log:
            scaled = [math.log(value) for value in finite]
        case unknown:
            assert_never(unknown)
    return DeviationFit(
        scale=scale, count=len(finite), mean=statistics.fmean(scaled), deviation=statistics.stdev(scaled)
    )


def measure_at_deviations(fit: DeviationFit, deviations: float) -> float:
    """Value at a count of deviations from the mean, in the unit of the baseline. A negative count is under the mean."""
    scaled = fit.mean + deviations * fit.deviation
    match fit.scale:
        case Scale.linear:
            return scaled
        case Scale.log:
            return math.exp(scaled)
        case unknown:
            assert_never(unknown)
