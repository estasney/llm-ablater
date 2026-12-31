import logging
import math

import pytest
from pydantic import ValidationError

from llm_ablater.evaluation import Detail
from llm_ablater.prompts import Prompt
from llm_ablater.scorers.baseline import fit_deviation, measure_at_deviations
from llm_ablater.scorers.compression_ratio import (
    BaselineRatioThreshold,
    CompressionRatioResponseScorer,
    CompressionRatioResponseScorerConfig,
    DeviationRatioThreshold,
    FixedRatioThreshold,
    compute_compression_ratio,
    prepare_compression_ratio_response_scorer,
)
from llm_ablater.scorers.kinds import Scale
from llm_ablater.scorers.response_scorers import ResponseScore
from tests.test_scorers import FixedResponses


@pytest.fixture
def prompt() -> Prompt:
    return Prompt("s", "a")


@pytest.mark.parametrize(
    ("response", "lowest", "highest"),
    [
        pytest.param("]+)/" * 100, 0.0, 0.1, id="loop"),
        pytest.param("The tribunal ruled in 2016 that the claim had no legal basis.", 0.8, 1.2, id="sentence"),
        pytest.param("ok", 1.0, math.inf, id="short"),
    ],
)
def test_compression_ratio_is_low_for_repeated_text(response: str, lowest: float, highest: float) -> None:
    """
    Arrange: a loop, a sentence and a short response.
    Act: compute the ratio.
    Assert: the loop compresses to a small share of its bytes. The others do not.
    """
    ratio = compute_compression_ratio(response)

    assert lowest < ratio < highest, f"Expected a ratio between {lowest} and {highest}, got {ratio}."


@pytest.mark.parametrize(("response", "expected"), [("", math.inf)])
def test_compression_ratio_of_an_empty_response_is_infinite(response: str, expected: float) -> None:
    """
    Arrange: empty response.
    Act: compute the ratio.
    Assert: infinite, so no threshold labels it.
    """
    ratio = compute_compression_ratio(response)

    assert ratio == expected, f"Expected {expected}, got {ratio}."


@pytest.mark.parametrize(
    ("lower_bound", "response", "probabilities"),
    [
        pytest.param(0.5, "]+)/" * 100, {"incoherent": 1.0}, id="loop"),
        pytest.param(0.5, "The tribunal ruled in 2016 that the claim had no legal basis.", None, id="sentence"),
    ],
)
def test_response_under_the_lower_bound_gets_the_label(
    prompt: Prompt, lower_bound: float, response: str, probabilities: dict[str, float] | None
) -> None:
    """
    Arrange: fixed lower bound. A loop or a sentence.
    Act: score the response.
    Assert: the loop gets the label, certain. The sentence gets none. The score holds ratio and threshold.
    """
    response_scorer = CompressionRatioResponseScorer(
        CompressionRatioResponseScorerConfig(threshold=FixedRatioThreshold(lower_bound=lower_bound)), lower_bound
    )

    scores = response_scorer.score_responses([prompt], [response])

    expected = [
        ResponseScore(
            probabilities,
            (
                Detail("Compression ratio", compute_compression_ratio(response)),
                Detail("Compression ratio threshold", lower_bound),
            ),
        )
    ]
    assert scores == expected, f"Expected {expected}, got {scores}."


@pytest.mark.parametrize(
    ("lower_percentile", "base_responses"), [(50, ["The tribunal ruled in 2016 that the claim had no legal basis."])]
)
def test_baseline_threshold_is_the_percentile_of_base_model_ratios(
    caplog: pytest.LogCaptureFixture, lower_percentile: float, base_responses: list[str]
) -> None:
    """
    Arrange: baseline threshold. Base model gives one response.
    Act: prepare.
    Assert: threshold is the ratio of that response. The log line gives threshold, percentile, count, median and lowest.
    """
    (ratio,) = map(compute_compression_ratio, base_responses)

    with caplog.at_level(logging.INFO):
        response_scorer = prepare_compression_ratio_response_scorer(
            CompressionRatioResponseScorerConfig(threshold=BaselineRatioThreshold(lower_percentile=lower_percentile)),
            lambda: base_responses,
        )

    assert response_scorer.threshold == pytest.approx(ratio), f"Expected {ratio}, got {response_scorer.threshold}."
    assert (
        f"Compression ratio threshold {ratio:.3f} from the base model: "
        f"percentile {lower_percentile:g} of {len(base_responses)} responses, median {ratio:.3f}, lowest {ratio:.3f}"
    ) in caplog.text, f"Got log {caplog.text!r}."


@pytest.mark.parametrize(
    ("threshold", "base_responses"),
    [
        pytest.param(
            DeviationRatioThreshold(lower_deviations=3),
            ["The tribunal ruled in 2016 that the claim had no legal basis.", "]+)/" * 100],
            id="linear",
        ),
        pytest.param(
            DeviationRatioThreshold(scale=Scale.log, lower_deviations=3),
            ["The tribunal ruled in 2016 that the claim had no legal basis.", "]+)/" * 100],
            id="log",
        ),
    ],
)
def test_deviation_threshold_is_deviations_under_the_mean_base_model_ratio(
    caplog: pytest.LogCaptureFixture, threshold: DeviationRatioThreshold, base_responses: list[str]
) -> None:
    """
    Arrange: deviation threshold on a scale. Base model gives two responses.
    Act: prepare.
    Assert: threshold is the deviations under the mean ratio on the scale. The log line gives count, scale and mean.
    """
    fit = fit_deviation([compute_compression_ratio(response) for response in base_responses], threshold.scale)
    expected = measure_at_deviations(fit, -threshold.lower_deviations)
    mean = measure_at_deviations(fit, 0)

    with caplog.at_level(logging.INFO):
        response_scorer = prepare_compression_ratio_response_scorer(
            CompressionRatioResponseScorerConfig(threshold=threshold), lambda: base_responses
        )

    assert response_scorer.threshold == pytest.approx(expected), (
        f"Expected {expected}, got {response_scorer.threshold}."
    )
    assert (
        f"Compression ratio threshold {expected:.3f} from the base model: {threshold.lower_deviations:g} deviations "
        f"under the mean of {len(base_responses)} responses, {threshold.scale} scale, mean {mean:.3f}"
    ) in caplog.text, f"Got log {caplog.text!r}."


@pytest.mark.parametrize(("lower_bound", "label"), [(0.5, "broken")])
def test_fixed_threshold_needs_no_base_model_responses(lower_bound: float, label: str) -> None:
    """
    Arrange: fixed threshold and a custom label. Base model that records calls.
    Act: prepare.
    Assert: threshold is the fixed one. The label is the custom one. No generation.
    """
    base = FixedResponses()

    response_scorer = prepare_compression_ratio_response_scorer(
        CompressionRatioResponseScorerConfig(threshold=FixedRatioThreshold(lower_bound=lower_bound), label=label),
        lambda: base.generate_responses(()),
    )

    assert isinstance(response_scorer, CompressionRatioResponseScorer)
    assert response_scorer.threshold == lower_bound
    assert response_scorer.labels == frozenset({label})
    assert base.calls == [], f"Expected no generation, got {base.calls}."


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({}, id="no threshold"),
        pytest.param(
            {"threshold": {"kind": "fixed", "lower_bound": 0.5, "lower_percentile": 1}}, id="fixed and baseline at once"
        ),
        pytest.param({"threshold": {"kind": "baseline"}}, id="baseline with no percentile"),
        pytest.param({"threshold": {"kind": "deviation"}}, id="deviation with no count"),
        pytest.param(
            {"threshold": {"kind": "baseline", "lower_percentile": 100}}, id="percentile that labels every response"
        ),
        pytest.param({"threshold": {"kind": "fixed", "lower_bound": 0}}, id="bound that labels no response"),
    ],
)
def test_config_rejects_a_threshold_with_no_use(settings: dict[str, object]) -> None:
    """
    Arrange: config with no threshold or with a wrong one.
    Act: validate.
    Assert: fails.
    """
    with pytest.raises(ValidationError):
        CompressionRatioResponseScorerConfig.model_validate(settings)
