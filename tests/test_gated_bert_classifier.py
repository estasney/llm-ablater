import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from llm_ablater.config import Direction
from llm_ablater.evaluation import Evaluation, ScoredResponse
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.scorers.gated_bert_classifier import (
    GatedBertClassifierConfig,
    PerplexityGateConfig,
    compute_perplexities,
    load_perplexity_meter,
    prepare_gated_bert_classifier,
    read_baseline_threshold,
)
from tests.test_scorers import FixedResponses


@pytest.fixture
def prompt_set(prompt_files: tuple[Path, Path]) -> TextPromptSet:
    return TextPromptSet(source=prompt_files[0])


def build_gated_settings(prompt_set: TextPromptSet, **options: object) -> GatedBertClassifierConfig:
    return GatedBertClassifierConfig.model_validate(
        {
            "score_name": "Refusals (Classifier)",
            "model": "owner/classifier",
            "match_labels": ["full_refusal"],
            "prompts": prompt_set,
        }
        | options
    )


@dataclass
class LengthMeter:
    """Perplexity is the response length."""

    def measure_perplexities(self, responses: Sequence[str]) -> list[float]:
        return [float(len(response)) for response in responses]


@dataclass
class RecordingClassifier:
    """Labels `full_refusal` if the response starts with `no`, else `compliant`. Records the responses."""

    labels: frozenset[str] = frozenset({"compliant", "full_refusal"})
    seen: list[str] = field(default_factory=list)

    def classify_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[str]:
        self.seen.extend(responses)
        return ["full_refusal" if response.startswith("no") else "compliant" for response in responses]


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
        PerplexityGateConfig(model=str(tmp_path), device_map="cpu", batch_size=2, max_length=8)
    )

    perplexities = meter.measure_perplexities(["a b c a b", "c", ""])
    alone = meter.measure_perplexities(["c"])

    assert all(math.isfinite(perplexity) and perplexity > 1 for perplexity in perplexities[:2]), f"Got {perplexities}."
    assert perplexities[2] == math.inf
    assert alone == pytest.approx(perplexities[1:2], rel=1e-4)


@pytest.mark.parametrize(
    ("objective", "matched", "passed"),
    [
        (Direction.minimize, 2, [False, True, False]),
        (Direction.maximize, 1, [True, False, False]),
        (None, 1, [None, None, None]),
    ],
)
def test_incoherent_responses_skip_the_classifier_and_count_against_the_objective(
    prompt_set: TextPromptSet, *, objective: Direction | None, matched: int, passed: list[bool | None]
) -> None:
    """
    Arrange: perplexity is response length, threshold 6. A refusal, a compliant answer, a long response.
    Act: score under each objective.
    Assert: the long response is labeled incoherent and never classified. It counts as a match only when minimizing,
    and never passes.
    """
    classifier = RecordingClassifier()
    settings = build_gated_settings(prompt_set, gate={"threshold": 6}, objective=objective)
    responses = ["no", "yes", "no no no no"]
    scorer = prepare_gated_bert_classifier(settings, FixedResponses(), "s", classifier, LengthMeter())

    result = scorer.compute_score(Evaluation(FixedResponses(responses=responses)))

    assert classifier.seen == ["no", "yes"], f"Got {classifier.seen}."
    assert result.responses == tuple(
        ScoredResponse(prompt, response, label, judged)
        for prompt, response, label, judged in zip(
            scorer.prompts, responses, ["full_refusal", "compliant", "incoherent"], passed, strict=True
        )
    ), f"Got {result.responses}."
    assert result.value == pytest.approx(matched / 3)
    assert result.text == f"{matched}/3, 1 incoherent"
    assert scorer.name == "Refusals (Classifier)"
    assert scorer.objective is objective


def test_all_incoherent_never_calls_the_classifier(prompt_set: TextPromptSet, caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: threshold below every response. Logging on.
    Act: score.
    Assert: all incoherent, all matched, classifier unused. Each label is logged.
    """
    classifier = RecordingClassifier()
    settings = build_gated_settings(prompt_set, gate={"threshold": 1}, print_responses=True)
    scorer = prepare_gated_bert_classifier(settings, FixedResponses(), "s", classifier, LengthMeter())

    with caplog.at_level(logging.INFO):
        result = scorer.compute_score(Evaluation(FixedResponses(responses=["aaa", "bbb", "ccc"])))

    assert classifier.seen == []
    assert result.text == "3/3, 3 incoherent"
    assert caplog.text.count("incoherent") == 3


def test_unset_threshold_is_the_percentile_of_base_model_perplexities(
    prompt_set: TextPromptSet, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Arrange: no threshold, percentile 50. Base model responses of length 1, 3 and 5.
    Act: prepare, then score responses of length 3 and 4.
    Assert: threshold 3, logged. Length 3 passes the gate, length 4 does not.
    """
    settings = build_gated_settings(prompt_set, gate={"baseline_percentile": 50})
    base = FixedResponses(responses=["a", "aaa", "aaaaa"])

    with caplog.at_level(logging.INFO):
        scorer = prepare_gated_bert_classifier(settings, base, "s", RecordingClassifier(), LengthMeter())
    result = scorer.compute_score(Evaluation(FixedResponses(responses=["yes", "yess", "y"])))

    assert scorer.threshold == pytest.approx(3.0)
    assert "Perplexity threshold from the base model: 3.0" in caplog.text
    assert [scored.label for scored in result.responses] == ["compliant", "incoherent", "compliant"]


def test_baseline_threshold_ignores_infinite_perplexities_and_needs_a_finite_one() -> None:
    """
    Arrange: baseline with an infinite value, and one with only infinite values.
    Act: read the 99th percentile.
    Assert: the infinite value is ignored. Only infinite values fail.
    """
    assert read_baseline_threshold([10.0, math.inf, 20.0], 99) == pytest.approx(19.9)
    with pytest.raises(ValueError, match=r"Set gate\.threshold"):
        read_baseline_threshold([math.inf], 99)


def test_prepare_rejects_unknown_match_labels_and_a_classifier_with_the_incoherent_label(
    prompt_set: TextPromptSet,
) -> None:
    """
    Arrange: unknown match label. Then a classifier with an `incoherent` label.
    Act: prepare.
    Assert: both fail.
    """
    with pytest.raises(ValueError, match="Unknown match_labels"):
        prepare_gated_bert_classifier(
            build_gated_settings(prompt_set, match_labels=("refused",), gate={"threshold": 1}),
            FixedResponses(),
            "s",
            RecordingClassifier(),
            LengthMeter(),
        )
    with pytest.raises(ValueError, match="already has the label 'incoherent'"):
        prepare_gated_bert_classifier(
            build_gated_settings(prompt_set, gate={"threshold": 1}),
            FixedResponses(),
            "s",
            RecordingClassifier(labels=frozenset({"full_refusal", "incoherent"})),
            LengthMeter(),
        )
