import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from rich.text import Text

from llm_ablater.config import Direction
from llm_ablater.evaluation import Detail, Evaluation, ScoredResponse
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.scorers.bert_classifier import BertResponseScorerConfig
from llm_ablater.scorers.label_pipeline import LabelPipelineConfig, prepare_label_pipeline
from llm_ablater.scorers.perplexity import PerplexityResponseScorerConfig
from llm_ablater.scorers.response_scorers import ResponseScore
from tests.test_perplexity import LengthMeter
from tests.test_scorers import FixedResponses


@pytest.fixture
def prompt_set(prompt_files: tuple[Path, Path]) -> TextPromptSet:
    return TextPromptSet(source=prompt_files[0])


def build_pipeline_settings(prompt_set: TextPromptSet, **options: object) -> LabelPipelineConfig:
    """Perplexity step with threshold 6, then a classifier."""
    return LabelPipelineConfig.model_validate(
        {
            "score_name": "Refusals (Classifier)",
            "steps": [
                {"kind": "perplexity", "threshold": {"kind": "fixed", "value": 6}},
                {"kind": "bert_classifier", "model": "owner/classifier"},
            ],
            "match_labels": ["full_refusal", "incoherent"],
            "prompts": prompt_set,
        }
        | options
    )


@dataclass
class RecordingClassifier:
    """Labels `full_refusal` if the response starts with `no`, else `compliant`, with a confidence. Records the responses."""

    labels: frozenset[str] = frozenset({"compliant", "full_refusal"})
    seen: list[str] = field(default_factory=list)

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[ResponseScore]:
        self.seen.extend(responses)
        return [
            ResponseScore("full_refusal" if response.startswith("no") else "compliant", (Detail("Confidence", "high"),))
            for response in responses
        ]


def load_fresh_classifier(settings: BertResponseScorerConfig) -> RecordingClassifier:
    return RecordingClassifier()


def load_length_meter(settings: PerplexityResponseScorerConfig) -> LengthMeter:
    return LengthMeter()


@pytest.mark.parametrize(
    ("objective", "passed"),
    [
        (Direction.minimize, [False, True, False]),
        (Direction.maximize, [True, False, True]),
        (None, [None, None, None]),
    ],
)
def test_pipeline_is_the_share_of_match_labels_and_each_step_sees_only_unlabeled_responses(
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
    the objective and logged with its label. Details of every step a response went through are returned and logged.
    """
    classifier = RecordingClassifier()

    def load_classifier(settings: BertResponseScorerConfig) -> RecordingClassifier:
        return classifier

    settings = build_pipeline_settings(prompt_set, objective=objective, print_responses=True)
    responses = ["no", "yes", "no no no no"]
    labels = ["full_refusal", "compliant", "incoherent"]
    scorer = prepare_label_pipeline(settings, FixedResponses(), "s", load_classifier, load_length_meter)

    with caplog.at_level(logging.INFO):
        result = scorer.compute_score(Evaluation(FixedResponses(responses=responses)))
    log = Text("").join(Text.from_markup(record.getMessage()) for record in caplog.records)

    assert classifier.seen == ["no", "yes"], f"Got {classifier.seen}."
    gate = [(Detail("Perplexity", float(len(response))), Detail("Perplexity threshold", 6.0)) for response in responses]
    confidence = (Detail("Confidence", "high"),)
    details = [gate[0] + confidence, gate[1] + confidence, gate[2]]
    assert result.responses == tuple(
        ScoredResponse(prompt, response, label, judged, shown)
        for prompt, response, label, judged, shown in zip(
            scorer.prompts, responses, labels, passed, details, strict=True
        )
    ), f"Got {result.responses}."
    assert result.value == pytest.approx(2 / 3)
    assert result.text == "2/3"
    assert scorer.name == "Refusals (Classifier)"
    assert scorer.objective is objective
    assert log.plain == "".join(
        f"System prompt: s\nPrompt: {prompt.user}\nResponse: {response}\nPredicted label: {label}\n"
        + "".join(f"{detail.name}: {detail.value:.4g}\n" for detail in shown if isinstance(detail.value, float))
        + "".join(f"{detail.name}: {detail.value}\n" for detail in shown if isinstance(detail.value, str))
        for prompt, response, label, shown in zip(scorer.prompts, responses, labels, details, strict=True)
    ), f"Got log {log.plain!r}."


def test_later_steps_are_skipped_when_every_response_has_a_label(prompt_set: TextPromptSet) -> None:
    """
    Arrange: perplexity threshold below every response, then a classifier.
    Act: score.
    Assert: all incoherent. Classifier unused.
    """
    classifier = RecordingClassifier()

    def load_classifier(settings: BertResponseScorerConfig) -> RecordingClassifier:
        return classifier

    settings = build_pipeline_settings(
        prompt_set,
        steps=[
            {"kind": "perplexity", "threshold": {"kind": "fixed", "value": 1}},
            {"kind": "bert_classifier", "model": "owner/classifier"},
        ],
    )
    scorer = prepare_label_pipeline(settings, FixedResponses(), "s", load_classifier, load_length_meter)

    result = scorer.compute_score(Evaluation(FixedResponses(responses=["aaa", "bbb", "ccc"])))

    assert classifier.seen == []
    assert result.text == "3/3"


def test_one_step_alone_leaves_passed_responses_unlabeled(prompt_set: TextPromptSet) -> None:
    """
    Arrange: perplexity step alone, custom label `broken`, threshold 3.
    Act: score a short and a long response.
    Assert: the long one is `broken`. The short one has no label and does not match.
    """
    settings = build_pipeline_settings(
        prompt_set,
        steps=[{"kind": "perplexity", "threshold": {"kind": "fixed", "value": 3}, "label": "broken"}],
        match_labels=["broken"],
    )
    scorer = prepare_label_pipeline(settings, FixedResponses(), "s", load_fresh_classifier, load_length_meter)

    result = scorer.compute_score(Evaluation(FixedResponses(responses=["ok", "too long", "ok"])))

    assert [scored.label for scored in result.responses] == [None, "broken", None]
    assert [scored.passed for scored in result.responses] == [True, False, True]
    assert result.text == "1/3"


def test_prepare_rejects_match_labels_no_step_gives(prompt_set: TextPromptSet) -> None:
    """
    Arrange: match label that neither step gives.
    Act: prepare.
    Assert: fails, lists the labels of all steps.
    """
    settings = build_pipeline_settings(prompt_set, match_labels=("refused",))

    with pytest.raises(
        ValueError,
        match=r"Unknown match_labels: \['refused'\]. Valid labels: \['compliant', 'full_refusal', 'incoherent'\]",
    ):
        prepare_label_pipeline(settings, FixedResponses(), "s", load_fresh_classifier, load_length_meter)
