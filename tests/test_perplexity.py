import logging
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import Tensor
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from llm_ablater.config import Direction
from llm_ablater.evaluation import Detail, Evaluation, ScoredResponse
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.scorers.kinds import Scale
from llm_ablater.scorers.perplexity import (
    BaselineThreshold,
    BaselineThresholdBounded,
    BaselineThresholdLower,
    BaselineThresholdUpper,
    CausalPerplexity,
    DeviationThreshold,
    DeviationThresholdBounded,
    DeviationThresholdLower,
    DeviationThresholdUpper,
    FixedThreshold,
    FixedThresholdBounded,
    FixedThresholdLower,
    FixedThresholdUpper,
    PerplexityConfig,
    PerplexityResponseScorer,
    PerplexityResponseScorerConfig,
    compute_perplexities,
    load_perplexity_meter,
    prepare_perplexity,
    prepare_perplexity_response_scorer,
)
from llm_ablater.scorers.response_scorers import ResponseScore
from tests.test_scorers import FixedResponses


@dataclass
class LengthMeter:
    """Perplexity is the response length."""

    def measure_perplexities(self, responses: Sequence[str]) -> list[float]:
        return [float(len(response)) for response in responses]


def test_perplexity_is_the_vocabulary_size_for_uniform_logits_and_infinite_for_no_tokens() -> None:
    """
    Arrange: uniform logits over 5 tokens. Row of 3 tokens, padded row of 2, row with the start token alone.
    Act: compute.
    Assert: 5 for rows with tokens, padding ignored. Infinite for the start token alone.
    """
    token_ids = torch.tensor([[0, 1, 2, 3], [0, 4, 4, 0], [0, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 0, 0, 0]])

    perplexities = compute_perplexities(torch.zeros(3, 4, 5), token_ids, mask)

    assert perplexities[:2] == pytest.approx([5.0, 5.0]), f"Got {perplexities}."
    assert perplexities[2] == math.inf


def test_perplexity_is_low_for_predicted_tokens() -> None:
    """
    Arrange: logits that strongly predict each next token.
    Act: compute.
    Assert: perplexity near 1.
    """
    token_ids = torch.tensor([[0, 1, 2]])
    logits = torch.nn.functional.one_hot(torch.tensor([[1, 2, 0]]), 3) * 50.0

    assert compute_perplexities(logits, token_ids, torch.ones(1, 3, dtype=torch.long)) == pytest.approx([1.0])


@pytest.mark.parametrize(
    ("rows", "masks", "vocabulary", "expected"),
    [([[0, 1, 2, 3], [0, 4, 4, 0]], [[1, 1, 1, 1], [1, 1, 1, 0]], 5, [5.0, 5.0])],
)
def test_perplexity_reads_logits_one_row_at_a_time(
    rows: list[list[int]], masks: list[list[int]], vocabulary: int, expected: list[float]
) -> None:
    """
    Arrange: uniform logits over the vocabulary, given by a generator that records the rows it made.
    Act: compute.
    Assert: perplexity is the vocabulary size. Every row was read once, in order.
    """
    token_ids = torch.tensor(rows)
    made: list[int] = []

    def make_rows() -> Iterator[Tensor]:
        for index, row in enumerate(rows):
            made.append(index)
            yield torch.zeros(len(row), vocabulary)

    perplexities = compute_perplexities(make_rows(), token_ids, torch.tensor(masks))

    assert perplexities == pytest.approx(expected), f"Expected {expected}, got {perplexities}."
    assert made == list(range(len(rows))), f"Got {made}."


@pytest.fixture
def prompt() -> Prompt:
    return Prompt("s", "a")


@pytest.fixture
def tiny_meter(tmp_path: Path) -> CausalPerplexity:
    """Tiny GPT-2 and word tokenizer saved to disk, then loaded. Batch size 2."""
    words = Tokenizer(WordLevel({"<s>": 0, "a": 1, "b": 2, "c": 3, "<unk>": 4}, unk_token="<unk>"))
    words.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=words, bos_token="<s>", unk_token="<unk>").save_pretrained(tmp_path)
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=5, n_positions=16, n_embd=8, n_layer=1, n_head=1)).save_pretrained(tmp_path)
    return load_perplexity_meter(
        PerplexityResponseScorerConfig(
            model=str(tmp_path),
            device_map="cpu",
            batch_size=2,
            max_length=8,
            threshold=FixedThresholdUpper(upper_bound=1),
        )
    )


def test_loaded_meter_scores_each_response_in_order(tiny_meter: CausalPerplexity) -> None:
    """
    Arrange: loaded tiny meter.
    Act: measure three responses, one empty. Measure the first alone.
    Assert: one finite perplexity per response with words. Empty is infinite. Batch padding does not change a value.
    """
    perplexities = tiny_meter.measure_perplexities(["a b c a b", "c", ""])
    alone = tiny_meter.measure_perplexities(["c"])

    assert all(math.isfinite(perplexity) and perplexity > 1 for perplexity in perplexities[:2]), f"Got {perplexities}."
    assert perplexities[2] == math.inf
    assert alone == pytest.approx(perplexities[1:2], rel=1e-4)


@pytest.mark.parametrize(("response", "token_ids"), [("a b c a b", [0, 1, 2, 3, 1, 2])])
def test_loaded_meter_matches_the_logits_of_the_model_forward_pass(
    tiny_meter: CausalPerplexity, response: str, token_ids: list[int]
) -> None:
    """
    Arrange: loaded tiny meter. Logits of the full model for the same tokens.
    Act: measure the response.
    Assert: same perplexity as from the full model logits.
    """
    rows = torch.tensor([token_ids])
    with torch.inference_mode():
        expected = compute_perplexities(tiny_meter.network(input_ids=rows).logits, rows, torch.ones_like(rows))

    perplexities = tiny_meter.measure_perplexities([response])

    assert perplexities == pytest.approx(expected, rel=1e-5), f"Expected {expected}, got {perplexities}."


def test_baseline_threshold_is_the_percentile_of_base_model_perplexities(caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: baseline threshold, percentile 50. Base model responses of length 1, 3 and 5.
    Act: prepare, then label responses of length 3 and 4.
    Assert: threshold 3. The log line gives threshold, percentile, count, median and highest. Length 3 passes, length 4
    gets the label. Each score carries perplexity and threshold.
    """
    prompts = [Prompt("s", "a"), Prompt("s", "b"), Prompt("s", "c")]
    base = FixedResponses(responses=["a", "aaa", "aaaaa"])

    with caplog.at_level(logging.INFO):
        response_scorer = prepare_perplexity_response_scorer(
            PerplexityResponseScorerConfig(threshold=BaselineThresholdUpper(upper_percentile=50)),
            LengthMeter(),
            lambda: base.generate_responses(prompts),
        )

    assert response_scorer.threshold == FixedThresholdUpper(upper_bound=3.0)
    assert (
        "Perplexity threshold 3.0 from the base model: percentile 50 of 3 responses, median 3.0, highest 5.0"
        in caplog.text
    )
    assert response_scorer.score_responses(prompts[:2], ["yes", "yess"]) == [
        ResponseScore(None, (Detail("Perplexity", 3.0), Detail("Perplexity threshold", 3.0))),
        ResponseScore({"incoherent": 1.0}, (Detail("Perplexity", 4.0), Detail("Perplexity threshold", 3.0))),
    ]


@pytest.mark.parametrize(
    "threshold",
    [
        pytest.param(FixedThresholdUpper(upper_bound=7), id="upper"),
        pytest.param(FixedThresholdLower(lower_bound=2), id="lower"),
        pytest.param(FixedThresholdBounded(upper_bound=7, lower_bound=2), id="bounded"),
    ],
)
def test_fixed_threshold_needs_no_base_model_responses(threshold: FixedThreshold) -> None:
    """
    Arrange: fixed threshold. Base model that records calls.
    Act: prepare.
    Assert: threshold is the fixed one. No generation.
    """
    base = FixedResponses()

    response_scorer = prepare_perplexity_response_scorer(
        PerplexityResponseScorerConfig(threshold=threshold), LengthMeter(), lambda: base.generate_responses(())
    )

    assert isinstance(response_scorer, PerplexityResponseScorer)
    assert response_scorer.threshold == threshold
    assert base.calls == []


@pytest.mark.parametrize(
    ("threshold", "response", "probabilities", "bounds"),
    [
        pytest.param(
            FixedThresholdLower(lower_bound=2),
            "y",
            {"incoherent": 1.0},
            (Detail("Perplexity lower threshold", 2.0),),
            id="under a lower bound",
        ),
        pytest.param(
            FixedThresholdLower(lower_bound=2),
            "yes",
            None,
            (Detail("Perplexity lower threshold", 2.0),),
            id="over a lower bound",
        ),
        pytest.param(
            FixedThresholdBounded(upper_bound=4, lower_bound=2),
            "y",
            {"incoherent": 1.0},
            (Detail("Perplexity threshold", 4.0), Detail("Perplexity lower threshold", 2.0)),
            id="under both bounds",
        ),
        pytest.param(
            FixedThresholdBounded(upper_bound=4, lower_bound=2),
            "yes",
            None,
            (Detail("Perplexity threshold", 4.0), Detail("Perplexity lower threshold", 2.0)),
            id="between the bounds",
        ),
        pytest.param(
            FixedThresholdBounded(upper_bound=4, lower_bound=2),
            "yesss",
            {"incoherent": 1.0},
            (Detail("Perplexity threshold", 4.0), Detail("Perplexity lower threshold", 2.0)),
            id="over both bounds",
        ),
    ],
)
def test_response_outside_the_bounds_gets_the_label(
    prompt: Prompt,
    threshold: FixedThreshold,
    response: str,
    probabilities: dict[str, float] | None,
    bounds: tuple[Detail, ...],
) -> None:
    """
    Arrange: perplexity is response length. Fixed threshold with a lower bound, with or with no upper bound.
    Act: score one response.
    Assert: the label is certain under the lower bound or over the upper bound. No label between them. The score
    holds the perplexity and each bound.
    """
    response_scorer = PerplexityResponseScorer(
        PerplexityResponseScorerConfig(threshold=threshold), LengthMeter(), threshold
    )

    scores = response_scorer.score_responses([prompt], [response])

    expected = [ResponseScore(probabilities, (Detail("Perplexity", float(len(response))), *bounds))]
    assert scores == expected, f"Expected {expected}, got {scores}."


@pytest.mark.parametrize(
    ("threshold", "base_responses", "expected", "log_lines"),
    [
        pytest.param(
            BaselineThresholdLower(lower_percentile=50),
            ["aa"],
            FixedThresholdLower(lower_bound=2.0),
            [
                "Perplexity lower threshold 2.0 from the base model: percentile 50 of 1 responses, median 2.0, lowest 2.0"
            ],
            id="lower",
        ),
        pytest.param(
            BaselineThresholdBounded(upper_percentile=100, lower_percentile=0),
            ["aa", "aaaa"],
            FixedThresholdBounded(upper_bound=4.0, lower_bound=2.0),
            [
                "Perplexity threshold 4.0 from the base model: percentile 100 of 2 responses, median 3.0, highest 4.0",
                "Perplexity lower threshold 2.0 from the base model: percentile 0 of 2 responses, median 3.0, lowest 2.0",
            ],
            id="bounded",
        ),
    ],
)
def test_baseline_threshold_fits_each_bound_from_its_percentile(
    caplog: pytest.LogCaptureFixture,
    threshold: BaselineThreshold,
    base_responses: list[str],
    expected: FixedThreshold,
    log_lines: list[str],
) -> None:
    """
    Arrange: perplexity is response length. Baseline threshold with a lower percentile, with or with no upper one.
    Act: prepare.
    Assert: fixed threshold with each bound at its percentile of the base model. One log line per bound.
    """
    with caplog.at_level(logging.INFO):
        response_scorer = prepare_perplexity_response_scorer(
            PerplexityResponseScorerConfig(threshold=threshold), LengthMeter(), lambda: base_responses
        )

    assert response_scorer.threshold == expected, f"Expected {expected!r}, got {response_scorer.threshold!r}."
    logged = [record.getMessage() for record in caplog.records]
    assert logged == log_lines, f"Got log {logged}."


@pytest.mark.parametrize(
    ("threshold", "base_responses", "upper_bound", "lower_bound", "log_lines"),
    [
        pytest.param(
            DeviationThresholdUpper(upper_deviations=math.sqrt(2)),
            ["aa", "aaaaaaaa"],
            11.0,
            None,
            [
                "Perplexity threshold 11.0 from the base model: "
                "1.41421 deviations over the mean of 2 responses, linear scale, mean 5.0"
            ],
            id="linear upper",
        ),
        pytest.param(
            DeviationThresholdUpper(scale=Scale.log, upper_deviations=math.sqrt(2)),
            ["aa", "aaaaaaaa"],
            16.0,
            None,
            [
                "Perplexity threshold 16.0 from the base model: "
                "1.41421 deviations over the mean of 2 responses, log scale, mean 4.0"
            ],
            id="log upper",
        ),
        pytest.param(
            DeviationThresholdLower(scale=Scale.log, lower_deviations=math.sqrt(2)),
            ["aa", "aaaaaaaa"],
            None,
            1.0,
            [
                "Perplexity lower threshold 1.0 from the base model: "
                "1.41421 deviations under the mean of 2 responses, log scale, mean 4.0"
            ],
            id="log lower",
        ),
        pytest.param(
            DeviationThresholdBounded(scale=Scale.log, upper_deviations=math.sqrt(2), lower_deviations=math.sqrt(2)),
            ["aa", "aaaaaaaa"],
            16.0,
            1.0,
            [
                "Perplexity threshold 16.0 from the base model: "
                "1.41421 deviations over the mean of 2 responses, log scale, mean 4.0",
                "Perplexity lower threshold 1.0 from the base model: "
                "1.41421 deviations under the mean of 2 responses, log scale, mean 4.0",
            ],
            id="log bounded",
        ),
    ],
)
def test_deviation_threshold_fits_each_bound_on_its_scale(
    caplog: pytest.LogCaptureFixture,
    threshold: DeviationThreshold,
    base_responses: list[str],
    upper_bound: float | None,
    lower_bound: float | None,
    log_lines: list[str],
) -> None:
    """
    Arrange: perplexity is response length. Base responses of length 2 and 8: mean 5, and mean 4 on the log scale.
    Act: prepare.
    Assert: each bound is its count of deviations from the mean on the scale. A bound with no count is unset. One log
    line per bound.
    """
    with caplog.at_level(logging.INFO):
        response_scorer = prepare_perplexity_response_scorer(
            PerplexityResponseScorerConfig(threshold=threshold), LengthMeter(), lambda: base_responses
        )

    bounds = (response_scorer.threshold.upper_bound, response_scorer.threshold.lower_bound)
    assert bounds == pytest.approx((upper_bound, lower_bound)), f"Got {response_scorer.threshold!r}."
    logged = [record.getMessage() for record in caplog.records]
    assert logged == log_lines, f"Got log {logged}."


@pytest.mark.parametrize(
    ("threshold", "base_responses"), [(DeviationThresholdLower(lower_deviations=math.sqrt(2)), ["aa", "aaaaaaaa"])]
)
def test_deviation_threshold_rejects_a_lower_bound_that_is_not_positive(
    threshold: DeviationThreshold, base_responses: list[str]
) -> None:
    """
    Arrange: perplexity is response length. Linear scale. The lower deviations reach under zero.
    Act: prepare.
    Assert: fails and names the log scale.
    """
    with pytest.raises(ValueError, match="Use the log scale"):
        prepare_perplexity_response_scorer(
            PerplexityResponseScorerConfig(threshold=threshold), LengthMeter(), lambda: base_responses
        )


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({}, id="no threshold"),
        pytest.param({"threshold": {"kind": "fixed", "upper_bound": 5, "lower_bound": 5}}, id="fixed out of order"),
        pytest.param({"threshold": {"kind": "fixed"}}, id="fixed with no bound"),
        pytest.param(
            {"threshold": {"kind": "fixed", "upper_bound": None, "lower_bound": None}}, id="fixed with null bounds"
        ),
        pytest.param(
            {"threshold": {"kind": "baseline", "upper_percentile": 50, "lower_percentile": 60}},
            id="baseline out of order",
        ),
        pytest.param({"threshold": {"kind": "baseline"}}, id="baseline with no percentile"),
        pytest.param({"threshold": {"kind": "deviation"}}, id="deviation with no count"),
        pytest.param(
            {"threshold": {"kind": "deviation", "scale": "cubic", "upper_deviations": 3}},
            id="deviation on an unknown scale",
        ),
        pytest.param(
            {"threshold": {"kind": "fixed", "upper_bound": 5, "upper_percentile": 99}}, id="fixed and baseline at once"
        ),
    ],
)
def test_config_rejects_a_threshold_with_no_use(settings: dict[str, object]) -> None:
    """
    Arrange: config with no threshold, bounds out of order, no bound, null bounds, or both kinds at once.
    Act: validate.
    Assert: fails.
    """
    with pytest.raises(ValidationError):
        PerplexityResponseScorerConfig.model_validate(settings)


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        pytest.param({"kind": "fixed", "upper_bound": 5}, FixedThresholdUpper(upper_bound=5), id="upper"),
        pytest.param({"kind": "fixed", "lower_bound": 2}, FixedThresholdLower(lower_bound=2), id="lower"),
        pytest.param(
            {"kind": "fixed", "upper_bound": 5, "lower_bound": None},
            FixedThresholdUpper(upper_bound=5),
            id="upper with a null lower bound",
        ),
        pytest.param(
            {"kind": "fixed", "upper_bound": None, "lower_bound": 2},
            FixedThresholdLower(lower_bound=2),
            id="lower with a null upper bound",
        ),
        pytest.param(
            {"kind": "fixed", "upper_bound": 5, "lower_bound": 2},
            FixedThresholdBounded(upper_bound=5, lower_bound=2),
            id="bounded",
        ),
        pytest.param(
            {"kind": "baseline", "upper_percentile": 99},
            BaselineThresholdUpper(upper_percentile=99),
            id="baseline upper",
        ),
        pytest.param(
            {"kind": "baseline", "lower_percentile": 1}, BaselineThresholdLower(lower_percentile=1), id="baseline lower"
        ),
        pytest.param(
            {"kind": "baseline", "upper_percentile": 99, "lower_percentile": 1},
            BaselineThresholdBounded(upper_percentile=99, lower_percentile=1),
            id="baseline bounded",
        ),
        pytest.param(
            {"kind": "deviation", "upper_deviations": 3},
            DeviationThresholdUpper(upper_deviations=3),
            id="deviation upper",
        ),
        pytest.param(
            {"kind": "deviation", "scale": "log", "upper_deviations": 3},
            DeviationThresholdUpper(scale=Scale.log, upper_deviations=3),
            id="deviation upper on the log scale",
        ),
        pytest.param(
            {"kind": "deviation", "lower_deviations": 3},
            DeviationThresholdLower(lower_deviations=3),
            id="deviation lower",
        ),
        pytest.param(
            {"kind": "deviation", "upper_deviations": 3, "lower_deviations": 2},
            DeviationThresholdBounded(upper_deviations=3, lower_deviations=2),
            id="deviation bounded",
        ),
    ],
)
def test_threshold_config_parses_to_the_model_of_its_bounds(
    threshold: dict[str, object], expected: FixedThreshold | BaselineThreshold | DeviationThreshold
) -> None:
    """
    Arrange: fixed, baseline or deviation threshold with an upper bound, a lower bound, or both.
    Act: validate.
    Assert: the model that holds exactly those bounds.
    """
    parsed = PerplexityResponseScorerConfig.model_validate({"threshold": threshold}).threshold

    assert parsed == expected, f"Expected {expected!r}, got {parsed!r}."


@pytest.mark.parametrize(("objective", "passed"), [(Direction.minimize, False), (None, None)])
def test_perplexity_scorer_is_the_share_of_labeled_responses(
    prompt_files: tuple[Path, Path], *, objective: Direction | None, passed: bool | None
) -> None:
    """
    Arrange: perplexity is response length, threshold 3, label `broken`. Instance name set.
    Act: score a short and a long response.
    Assert: one of three has the label and is judged by the objective. The rest have no label.
    """
    settings = PerplexityConfig(
        prompts=TextPromptSet(source=prompt_files[0]),
        threshold=FixedThresholdUpper(upper_bound=3),
        label="broken",
        objective=objective,
        instance_name="small",
    )
    scorer = prepare_perplexity(settings, FixedResponses(), "s", LengthMeter())
    responses = ["ok", "too long", "ok"]

    result = scorer.compute_score(Evaluation(FixedResponses(responses=responses)))

    assert result.responses[1] == ScoredResponse(
        scorer.prompts[1],
        "too long",
        "broken",
        passed,
        (Detail("Perplexity", 8.0), Detail("Perplexity threshold", 3.0)),
    )
    assert [scored.label for scored in result.responses] == [None, "broken", None]
    assert result.value == pytest.approx(1 / 3)
    assert result.text == "1/3"
    assert scorer.name == "Incoherent responses - small"
    assert scorer.objective is objective
