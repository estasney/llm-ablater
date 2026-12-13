import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
from rich.text import Text
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from llm_ablater.config import Direction
from llm_ablater.evaluation import Evaluation, ScoredResponse
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.scorers.bert_classifier import BertClassifierConfig
from llm_ablater.scorers.label_rate import LabelRateConfig, prepare_label_rate
from llm_ablater.scorers.perplexity import (
    PerplexityConfig,
    PerplexityLabeler,
    compute_perplexities,
    load_perplexity_meter,
    prepare_perplexity_labeler,
    read_baseline_threshold,
)
from tests.test_scorers import FixedResponses


@pytest.fixture
def prompt_set(prompt_files: tuple[Path, Path]) -> TextPromptSet:
    return TextPromptSet(source=prompt_files[0])


def build_label_rate_settings(prompt_set: TextPromptSet, **options: object) -> LabelRateConfig:
    """Perplexity labeler with threshold 6, then a classifier."""
    return LabelRateConfig.model_validate(
        {
            "score_name": "Refusals (Classifier)",
            "labelers": [
                {"kind": "perplexity", "threshold": 6},
                {"kind": "bert_classifier", "model": "owner/classifier"},
            ],
            "match_labels": ["full_refusal", "incoherent"],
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

    def label_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[str]:
        self.seen.extend(responses)
        return ["full_refusal" if response.startswith("no") else "compliant" for response in responses]


def load_fresh_classifier(settings: BertClassifierConfig) -> RecordingClassifier:
    return RecordingClassifier()


def load_length_meter(settings: PerplexityConfig) -> LengthMeter:
    return LengthMeter()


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
    meter = load_perplexity_meter(PerplexityConfig(model=str(tmp_path), device_map="cpu", batch_size=2, max_length=8))

    perplexities = meter.measure_perplexities(["a b c a b", "c", ""])
    alone = meter.measure_perplexities(["c"])

    assert all(math.isfinite(perplexity) and perplexity > 1 for perplexity in perplexities[:2]), f"Got {perplexities}."
    assert perplexities[2] == math.inf
    assert alone == pytest.approx(perplexities[1:2], rel=1e-4)


@pytest.mark.parametrize(
    ("objective", "passed"),
    [
        (Direction.minimize, [False, True, False]),
        (Direction.maximize, [True, False, True]),
        (None, [None, None, None]),
    ],
)
def test_label_rate_is_the_share_of_match_labels_and_each_labeler_sees_only_unlabeled_responses(
    prompt_set: TextPromptSet,
    caplog: pytest.LogCaptureFixture,
    *,
    objective: Direction | None,
    passed: list[bool | None],
) -> None:
    """
    Arrange: perplexity is response length, threshold 6, then a classifier. A refusal, a compliant answer, a long
    response. `incoherent` is a match label.
    Act: score under each objective.
    Assert: the long response is incoherent and never reaches the classifier. Two of three match. Each is judged by
    the objective and logged with its label.
    """
    classifier = RecordingClassifier()

    def load_classifier(settings: BertClassifierConfig) -> RecordingClassifier:
        return classifier

    settings = build_label_rate_settings(prompt_set, objective=objective, print_responses=True)
    responses = ["no", "yes", "no no no no"]
    labels = ["full_refusal", "compliant", "incoherent"]
    scorer = prepare_label_rate(settings, FixedResponses(), "s", load_classifier, load_length_meter)

    with caplog.at_level(logging.INFO):
        result = scorer.compute_score(Evaluation(FixedResponses(responses=responses)))
    log = Text("").join(Text.from_markup(record.getMessage()) for record in caplog.records)

    assert classifier.seen == ["no", "yes"], f"Got {classifier.seen}."
    assert result.responses == tuple(
        ScoredResponse(prompt, response, label, judged)
        for prompt, response, label, judged in zip(scorer.prompts, responses, labels, passed, strict=True)
    ), f"Got {result.responses}."
    assert result.value == pytest.approx(2 / 3)
    assert result.text == "2/3"
    assert scorer.name == "Refusals (Classifier)"
    assert scorer.objective is objective
    assert log.plain == "".join(
        f"System prompt: s\nPrompt: {prompt.user}\nResponse: {response}\nPredicted label: {label}\n"
        for prompt, response, label in zip(scorer.prompts, responses, labels, strict=True)
    ), f"Got log {log.plain!r}."


def test_later_labelers_are_skipped_when_every_response_has_a_label(prompt_set: TextPromptSet) -> None:
    """
    Arrange: perplexity threshold below every response, then a classifier.
    Act: score.
    Assert: all incoherent. Classifier unused.
    """
    classifier = RecordingClassifier()

    def load_classifier(settings: BertClassifierConfig) -> RecordingClassifier:
        return classifier

    settings = build_label_rate_settings(
        prompt_set,
        labelers=[{"kind": "perplexity", "threshold": 1}, {"kind": "bert_classifier", "model": "owner/classifier"}],
    )
    scorer = prepare_label_rate(settings, FixedResponses(), "s", load_classifier, load_length_meter)

    result = scorer.compute_score(Evaluation(FixedResponses(responses=["aaa", "bbb", "ccc"])))

    assert classifier.seen == []
    assert result.text == "3/3"


def test_one_labeler_alone_leaves_passed_responses_unlabeled(prompt_set: TextPromptSet) -> None:
    """
    Arrange: perplexity labeler alone, custom label `broken`, threshold 3.
    Act: score a short and a long response.
    Assert: the long one is `broken`. The short one has no label and does not match.
    """
    settings = build_label_rate_settings(
        prompt_set,
        labelers=[{"kind": "perplexity", "threshold": 3, "label": "broken"}],
        match_labels=["broken"],
    )
    scorer = prepare_label_rate(settings, FixedResponses(), "s", load_fresh_classifier, load_length_meter)

    result = scorer.compute_score(Evaluation(FixedResponses(responses=["ok", "too long", "ok"])))

    assert [scored.label for scored in result.responses] == [None, "broken", None]
    assert [scored.passed for scored in result.responses] == [True, False, True]
    assert result.text == "1/3"


def test_prepare_rejects_match_labels_no_labeler_gives(prompt_set: TextPromptSet) -> None:
    """
    Arrange: match label that neither labeler gives.
    Act: prepare.
    Assert: fails, lists the labels of all labelers.
    """
    settings = build_label_rate_settings(prompt_set, match_labels=("refused",))

    with pytest.raises(
        ValueError,
        match=r"Unknown match_labels: \['refused'\]. Valid labels: \['compliant', 'full_refusal', 'incoherent'\]",
    ):
        prepare_label_rate(settings, FixedResponses(), "s", load_fresh_classifier, load_length_meter)


def test_unset_threshold_is_the_percentile_of_base_model_perplexities(caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: no threshold, percentile 50. Base model responses of length 1, 3 and 5.
    Act: prepare, then label responses of length 3 and 4.
    Assert: threshold 3, logged. Length 3 passes, length 4 gets the label.
    """
    prompts = [Prompt("s", "a"), Prompt("s", "b"), Prompt("s", "c")]
    base = FixedResponses(responses=["a", "aaa", "aaaaa"])

    with caplog.at_level(logging.INFO):
        labeler = prepare_perplexity_labeler(PerplexityConfig(baseline_percentile=50), LengthMeter(), base, prompts)

    assert labeler.threshold == pytest.approx(3.0)
    assert "Perplexity threshold from the base model: 3.0" in caplog.text
    assert labeler.label_responses(prompts[:2], ["yes", "yess"]) == [None, "incoherent"]


def test_set_threshold_needs_no_base_model_responses() -> None:
    """
    Arrange: set threshold. Base model that records calls.
    Act: prepare.
    Assert: threshold is the set one. No generation.
    """
    base = FixedResponses()

    labeler = prepare_perplexity_labeler(PerplexityConfig(threshold=7), LengthMeter(), base, [Prompt("s", "a")])

    assert isinstance(labeler, PerplexityLabeler)
    assert labeler.threshold == 7
    assert base.calls == []


def test_baseline_threshold_ignores_infinite_perplexities_and_needs_a_finite_one() -> None:
    """
    Arrange: baseline with an infinite value, and one with only infinite values.
    Act: read the 99th percentile.
    Assert: the infinite value is ignored. Only infinite values fail.
    """
    assert read_baseline_threshold([10.0, math.inf, 20.0], 99) == pytest.approx(19.9)
    with pytest.raises(ValueError, match="Set the perplexity threshold"):
        read_baseline_threshold([math.inf], 99)
