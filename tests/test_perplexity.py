import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from llm_ablater.config import Direction
from llm_ablater.evaluation import Detail, Evaluation, ScoredResponse
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.scorers.perplexity import (
    BaselineFit,
    BaselineThreshold,
    FixedThreshold,
    PerplexityConfig,
    PerplexityResponseScorer,
    PerplexityResponseScorerConfig,
    compute_perplexities,
    fit_baseline,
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


def test_loaded_meter_scores_each_response_in_order(tmp_path: Path) -> None:
    """
    Arrange: tiny GPT-2 and word tokenizer saved to disk. Batch size 2.
    Act: load, measure three responses, one empty. Measure the first alone.
    Assert: one finite perplexity per response with words. Empty is infinite. Batch padding does not change a value.
    """
    words = Tokenizer(WordLevel({"<s>": 0, "a": 1, "b": 2, "c": 3, "<unk>": 4}, unk_token="<unk>"))
    words.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=words, bos_token="<s>", unk_token="<unk>").save_pretrained(tmp_path)
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=5, n_positions=16, n_embd=8, n_layer=1, n_head=1)).save_pretrained(tmp_path)
    meter = load_perplexity_meter(
        PerplexityResponseScorerConfig(model=str(tmp_path), device_map="cpu", batch_size=2, max_length=8)
    )

    perplexities = meter.measure_perplexities(["a b c a b", "c", ""])
    alone = meter.measure_perplexities(["c"])

    assert all(math.isfinite(perplexity) and perplexity > 1 for perplexity in perplexities[:2]), f"Got {perplexities}."
    assert perplexities[2] == math.inf
    assert alone == pytest.approx(perplexities[1:2], rel=1e-4)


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
            PerplexityResponseScorerConfig(threshold=BaselineThreshold(percentile=50)), LengthMeter(), base, prompts
        )

    assert response_scorer.threshold == pytest.approx(3.0)
    assert (
        "Perplexity threshold 3.0 from the base model: percentile 50 of 3 responses, median 3.0, highest 5.0"
        in caplog.text
    )
    assert response_scorer.score_responses(prompts[:2], ["yes", "yess"]) == [
        ResponseScore(None, (Detail("Perplexity", 3.0), Detail("Perplexity threshold", 3.0))),
        ResponseScore("incoherent", (Detail("Perplexity", 4.0), Detail("Perplexity threshold", 3.0))),
    ]


def test_fixed_threshold_needs_no_base_model_responses() -> None:
    """
    Arrange: fixed threshold. Base model that records calls.
    Act: prepare.
    Assert: threshold is the fixed one. No generation.
    """
    base = FixedResponses()

    response_scorer = prepare_perplexity_response_scorer(
        PerplexityResponseScorerConfig(threshold=FixedThreshold(value=7)), LengthMeter(), base, [Prompt("s", "a")]
    )

    assert isinstance(response_scorer, PerplexityResponseScorer)
    assert response_scorer.threshold == 7
    assert base.calls == []


def test_baseline_threshold_ignores_infinite_perplexities_and_needs_a_finite_one() -> None:
    """
    Arrange: baseline with an infinite value, and one with only infinite values.
    Act: read the 99th percentile.
    Assert: the infinite value is ignored in threshold, count and median. Only infinite values fail.
    """
    fit = fit_baseline([10.0, math.inf, 20.0], 99)

    assert fit == BaselineFit(threshold=fit.threshold, percentile=99, count=2, median=fit.median, highest=20.0)
    assert (fit.threshold, fit.median) == pytest.approx((19.9, 15.0))
    with pytest.raises(ValueError, match="Use a fixed threshold"):
        fit_baseline([math.inf], 99)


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
        threshold=FixedThreshold(value=3),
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


def test_threshold_is_fixed_or_baseline_never_both() -> None:
    """
    Arrange: threshold config with a fixed value and a percentile at once. Then the default.
    Act: validate.
    Assert: both at once fails. Default is the baseline at percentile 99.
    """
    with pytest.raises(ValidationError):
        PerplexityResponseScorerConfig.model_validate({"threshold": {"kind": "fixed", "value": 5, "percentile": 99}})
    assert PerplexityResponseScorerConfig().threshold == BaselineThreshold(percentile=99)
