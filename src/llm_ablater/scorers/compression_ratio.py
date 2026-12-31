import logging
import math
import zlib
from collections.abc import Callable, Sequence
from typing import Annotated, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat

from llm_ablater.evaluation import Detail
from llm_ablater.prompts import Prompt
from llm_ablater.scorers.baseline import fit_baseline, fit_deviation, measure_at_deviations
from llm_ablater.scorers.kinds import Scale, ScorerKind, ThresholdKind
from llm_ablater.scorers.response_scorers import ResponseScore


class FixedRatioThreshold(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.fixed] = ThresholdKind.fixed
    lower_bound: PositiveFloat = Field(
        description="Compression ratio under this gets the label. Computed as bytes after compression / bytes before compression"
    )


class BaselineRatioThreshold(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.baseline] = ThresholdKind.baseline
    lower_percentile: float = Field(
        ge=0, lt=100, description="Percentile of base model compression ratios, read before any edit. The lower bound."
    )


class DeviationRatioThreshold(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.deviation] = ThresholdKind.deviation
    scale: Scale = Field(default=Scale.linear, description="Scale of the mean and the deviations.")
    lower_deviations: PositiveFloat = Field(
        description="Standard deviations under the mean compression ratio of the base model, read before any edit."
    )


type RatioThreshold = Annotated[
    FixedRatioThreshold | BaselineRatioThreshold | DeviationRatioThreshold, Field(discriminator="kind")
]


class CompressionRatioResponseScorerConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ScorerKind.compression_ratio] = ScorerKind.compression_ratio
    label: str = Field(default="incoherent", description="Label for responses under the threshold.")
    threshold: RatioThreshold


def compute_compression_ratio(response: str) -> float:
    """Compressed bytes over UTF-8 bytes. An empty response is infinite."""
    data = response.encode()
    if not data:
        return math.inf
    return len(zlib.compress(data)) / len(data)


class CompressionRatioResponseScorer:
    def __init__(self, settings: CompressionRatioResponseScorerConfig, threshold: float) -> None:
        self.settings = settings
        self.threshold = threshold

    @property
    def labels(self) -> frozenset[str]:
        return frozenset({self.settings.label})

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[ResponseScore]:
        return [
            ResponseScore(
                {self.settings.label: 1.0} if ratio < self.threshold else None,
                (Detail("Compression ratio", ratio), Detail("Compression ratio threshold", self.threshold)),
            )
            for ratio in map(compute_compression_ratio, responses)
        ]


def prepare_compression_ratio_response_scorer(
    settings: CompressionRatioResponseScorerConfig, generate_baseline: Callable[[], Sequence[str]]
) -> CompressionRatioResponseScorer:
    """Call before any edit."""
    match settings.threshold:
        case FixedRatioThreshold(lower_bound=lower_bound):
            return CompressionRatioResponseScorer(settings, lower_bound)
        case BaselineRatioThreshold(lower_percentile=lower_percentile):
            ratios = [compute_compression_ratio(response) for response in generate_baseline()]
            fit = fit_baseline(ratios, lower_percentile)
            logging.getLogger(__name__).info(
                "Compression ratio threshold %.3f from the base model: "
                "percentile %g of %d responses, median %.3f, lowest %.3f",
                fit.threshold,
                fit.percentile,
                fit.count,
                fit.median,
                fit.lowest,
            )
            return CompressionRatioResponseScorer(settings, fit.threshold)
        case DeviationRatioThreshold(scale=scale, lower_deviations=lower_deviations):
            ratios = [compute_compression_ratio(response) for response in generate_baseline()]
            fit = fit_deviation(ratios, scale)
            lower_bound = measure_at_deviations(fit, -lower_deviations)
            logging.getLogger(__name__).info(
                "Compression ratio threshold %.3f from the base model: "
                "%g deviations under the mean of %d responses, %s scale, mean %.3f",
                lower_bound,
                lower_deviations,
                fit.count,
                fit.scale,
                measure_at_deviations(fit, 0),
            )
            return CompressionRatioResponseScorer(settings, lower_bound)
        case unknown:
            assert_never(unknown)
