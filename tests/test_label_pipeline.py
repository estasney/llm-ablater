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


def build_gated_steps(upper_bound: float) -> list[dict[str, object]]:
    """Perplexity step with a fixed upper bound, then a classifier."""
    return [
        {"kind": "perplexity", "threshold": {"kind": "fixed", "upper_bound": upper_bound}},
        {"kind": "bert_classifier", "model": "owner/classifier"},
    ]


def build_pipeline_settings(
    prompt_set: TextPromptSet, steps: list[dict[str, object]], **options: object
) -> LabelPipelineConfig:
    return LabelPipelineConfig.model_validate(
        {
            "score_name": "Refusals (Classifier)",
            "steps": steps,
            "match_labels": ["full_refusal", "incoherent"],
            "prompts": prompt_set,
        }
        | options
    )


@dataclass
class RecordingClassifier:
    """Gives `full_refusal` 0.75 if the response starts with `no`, else 0.25. Records the responses."""

    labels: frozenset[str] = frozenset({"compliant", "full_refusal"})
    seen: list[str] = field(default_factory=list)

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[ResponseScore]:
        self.seen.extend(responses)
        return [
            ResponseScore({"full_refusal": refusal, "compliant": 1 - refusal}, (Detail("Confidence", "high"),))
            for refusal in (0.75 if response.startswith("no") else 0.25 for response in responses)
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
@pytest.mark.parametrize("upper_bound", [6.0])
def test_pipeline_is_the_share_of_match_labels_and_each_step_sees_only_unlabeled_responses(
    prompt_set: TextPromptSet,
    caplog: pytest.LogCaptureFixture,
    *,
    upper_bound: float,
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

    settings = build_pipeline_settings(
        prompt_set, build_gated_steps(upper_bound), objective=objective, print_responses=True
    )
    responses = ["no", "yes", "no no no no"]
    labels = ["full_refusal", "compliant", "incoherent"]
    scorer = prepare_label_pipeline(settings, FixedResponses(), "s", load_classifier, load_length_meter)

    with caplog.at_level(logging.INFO):
        result = scorer.compute_score(Evaluation(FixedResponses(responses=responses)))
    log = Text("").join(Text.from_markup(record.getMessage()) for record in caplog.records)

    assert classifier.seen == ["no", "yes"], f"Got {classifier.seen}."
    gate = [
        (Detail("Perplexity", float(len(response))), Detail("Perplexity threshold", upper_bound))
        for response in responses
    ]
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
        f"System prompt: s\nPrompt: {prompt.user}\nResponse: {response}\nPredicted label: {label}"
        + (" (high)\n" if confidence[0] in shown else "\n")
        + "".join(f"{detail.name}: {detail.value:.4g}\n" for detail in shown if isinstance(detail.value, float))
        for prompt, response, label, shown in zip(scorer.prompts, responses, labels, details, strict=True)
    ), f"Got log {log.plain!r}."


@pytest.mark.parametrize(
    ("objective", "value"),
    [(Direction.minimize, (2 + 0.612) / 3), (Direction.maximize, (2 - 0.612) / 3), (None, 2 / 3)],
)
def test_confidence_scoring_counts_a_threshold_label_as_certain(
    prompt_set: TextPromptSet, *, objective: Direction | None, value: float
) -> None:
    """
    Arrange: confidence scoring. Perplexity threshold 6, then a classifier that gives a refusal 0.75 or 0.25. A
    refusal, a compliant answer, a long response. `incoherent` is a match label.
    Act: score under each objective.
    Assert: the long response is a certain match, so 2 of 3 are expected. Only the classifier adds to the standard
    error, which counts against the objective. Each response keeps its most probable label.
    """
    settings = build_pipeline_settings(
        prompt_set, build_gated_steps(6.0), objective=objective, scoring={"kind": "confidence"}
    )
    scorer = prepare_label_pipeline(settings, FixedResponses(), "s", load_fresh_classifier, load_length_meter)

    result = scorer.compute_score(Evaluation(FixedResponses(responses=["no", "yes", "no no no no"])))

    assert result.value == pytest.approx(value, abs=0.001)
    assert result.text == "2.0/3 ± 0.6"
    assert [scored.label for scored in result.responses] == ["full_refusal", "compliant", "incoherent"]


def test_confidence_scoring_counts_a_response_with_no_label_as_no_match(prompt_set: TextPromptSet) -> None:
    """
    Arrange: confidence scoring. A perplexity step with threshold 6 and no classifier. Two short responses, a long
    one.
    Act: score.
    Assert: the short responses get no label and add nothing. One certain match of three, with no standard error.
    """
    settings = build_pipeline_settings(
        prompt_set,
        [{"kind": "perplexity", "threshold": {"kind": "fixed", "upper_bound": 6.0}}],
        match_labels=["incoherent"],
        scoring={"kind": "confidence"},
    )
    scorer = prepare_label_pipeline(settings, FixedResponses(), "s", load_fresh_classifier, load_length_meter)

    result = scorer.compute_score(Evaluation(FixedResponses(responses=["no", "yes", "no no no no"])))

    assert result.value == pytest.approx(1 / 3)
    assert result.text == "1.0/3 ± 0.0"
    assert [scored.label for scored in result.responses] == [None, None, "incoherent"]


@pytest.mark.parametrize("upper_bound", [1.0])
def test_later_steps_are_skipped_when_every_response_has_a_label(prompt_set: TextPromptSet, upper_bound: float) -> None:
    """
    Arrange: perplexity threshold below every response, then a classifier.
    Act: score.
    Assert: all incoherent. Classifier unused.
    """
    classifier = RecordingClassifier()

    def load_classifier(settings: BertResponseScorerConfig) -> RecordingClassifier:
        return classifier

    settings = build_pipeline_settings(prompt_set, build_gated_steps(upper_bound))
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
        [{"kind": "perplexity", "threshold": {"kind": "fixed", "upper_bound": 3}, "label": "broken"}],
        match_labels=["broken"],
    )
    scorer = prepare_label_pipeline(settings, FixedResponses(), "s", load_fresh_classifier, load_length_meter)

    result = scorer.compute_score(Evaluation(FixedResponses(responses=["ok", "too long", "ok"])))

    assert [scored.label for scored in result.responses] == [None, "broken", None]
    assert [scored.passed for scored in result.responses] == [True, False, True]
    assert result.text == "1/3"


@pytest.mark.parametrize(
    ("steps", "system_prompt", "responses", "labels", "classified"),
    [
        (
            [
                {"kind": "compression_ratio", "threshold": {"kind": "fixed", "lower_bound": 0.5}},
                {"kind": "bert_classifier", "model": "owner/classifier"},
            ],
            "s",
            ["no", "]+)/" * 100, "yes"],
            ["full_refusal", "incoherent", "compliant"],
            ["no", "yes"],
        )
    ],
)
def test_compression_ratio_step_labels_a_loop_ahead_of_the_classifier(
    prompt_set: TextPromptSet,
    steps: list[dict[str, object]],
    system_prompt: str,
    responses: list[str],
    labels: list[str],
    classified: list[str],
) -> None:
    """
    Arrange: compression ratio step with a fixed threshold, then a classifier. A refusal, a loop, a compliant answer.
    Act: score.
    Assert: the loop is incoherent and does not reach the classifier. The others get the classifier label.
    """
    classifier = RecordingClassifier()

    def load_classifier(settings: BertResponseScorerConfig) -> RecordingClassifier:
        return classifier

    settings = build_pipeline_settings(prompt_set, steps)
    scorer = prepare_label_pipeline(settings, FixedResponses(), system_prompt, load_classifier, load_length_meter)

    result = scorer.compute_score(Evaluation(FixedResponses(responses=responses)))

    assert [scored.label for scored in result.responses] == labels, f"Got {result.responses}."
    assert classifier.seen == classified, f"Got {classifier.seen}."


@pytest.mark.parametrize(
    ("steps", "match_labels", "system_prompt", "base_responses", "calls"),
    [
        (
            [
                {"kind": "compression_ratio", "threshold": {"kind": "baseline", "lower_percentile": 1}},
                {"kind": "perplexity", "threshold": {"kind": "baseline", "upper_percentile": 99}},
            ],
            ["incoherent"],
            "s",
            ["a"],
            ["responses"],
        )
    ],
)
def test_steps_with_baseline_thresholds_share_one_base_model_generation(
    prompt_set: TextPromptSet,
    steps: list[dict[str, object]],
    match_labels: list[str],
    system_prompt: str,
    base_responses: list[str],
    calls: list[str],
) -> None:
    """
    Arrange: compression ratio step and perplexity step, each with a baseline threshold. Base model that records calls.
    Act: prepare.
    Assert: one generation.
    """
    base = FixedResponses(responses=base_responses)
    settings = build_pipeline_settings(prompt_set, steps, match_labels=match_labels)

    prepare_label_pipeline(settings, base, system_prompt, load_fresh_classifier, load_length_meter)

    assert base.calls == calls, f"Expected one generation, got {base.calls}."


@pytest.mark.parametrize("upper_bound", [6.0])
def test_prepare_rejects_match_labels_no_step_gives(prompt_set: TextPromptSet, upper_bound: float) -> None:
    """
    Arrange: match label that neither step gives.
    Act: prepare.
    Assert: fails, lists the labels of all steps.
    """
    settings = build_pipeline_settings(prompt_set, build_gated_steps(upper_bound), match_labels=("refused",))

    with pytest.raises(
        ValueError,
        match=r"Unknown match_labels: \['refused'\]. Valid labels: \['compliant', 'full_refusal', 'incoherent'\]",
    ):
        prepare_label_pipeline(settings, FixedResponses(), "s", load_fresh_classifier, load_length_meter)
