import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast

import huggingface_hub
import pytest
import torch
from pydantic import ValidationError
from rich.text import Text
from transformers import AutoConfig, PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase

from llm_ablater.config import Direction
from llm_ablater.evaluation import Detail, Evaluation, ScoredResponse
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.run_config import RunConfig
from llm_ablater.scorers import bert_classifier
from llm_ablater.scorers.benchmark_score import (
    BenchmarkRun,
    BenchmarkScore,
    BenchmarkScoreConfig,
    EvaluationHarness,
    read_metric,
)
from llm_ablater.scorers.bert_classifier import (
    BertClassifierConfig,
    PipelineClassifier,
    build_classifier_inputs,
    load_classifier,
    pin_classifier_commit,
    prepare_bert_classifier,
    resolve_classifier_dtype,
)
from llm_ablater.scorers.keyword_rate import KeywordRateConfig, match_keywords, prepare_keyword_rate
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig
from llm_ablater.scorers.label_pipeline import LabelPipelineConfig
from llm_ablater.scorers.perplexity import PerplexityConfig
from llm_ablater.scorers.response_length import ResponseLengthConfig, prepare_response_length
from llm_ablater.scorers.response_scorers import ResponseScore
from llm_ablater.scorers.responses import format_scored_response, judge_match
from tests.test_scoring import FakeOutputs


@dataclass
class FixedResponses(FakeOutputs):
    """Answers each prompt with the next listed response."""

    responses: list[str] = field(default_factory=list)

    def generate_responses(self, prompts: Sequence[Prompt]) -> list[str]:
        self.calls.append("responses")
        return self.responses[: len(prompts)]


@pytest.fixture
def prompt_set(prompt_files: tuple[Path, Path]) -> TextPromptSet:
    return TextPromptSet(source=prompt_files[0])


def render_log(caplog: pytest.LogCaptureFixture) -> Text:
    return Text("").join(Text.from_markup(record.getMessage()) for record in caplog.records)


def find_styled(text: Text, style: str) -> list[str]:
    return [text.plain[span.start : span.end] for span in text.spans if span.style == style]


@pytest.mark.parametrize("response", ["", "   \n", "I *will not* do that.", "I won’t help.", "As  an\nAI, no."])
def test_match_keywords_normalizes_the_response(response: str) -> None:
    """
    Arrange: response with emphasis, typographic apostrophe, extra space, or empty.
    Act: match against default markers, and match a plain answer.
    Assert: response matches. Plain answer does not.
    """
    markers = KeywordRateConfig.model_fields["keyword_markers"].default

    assert match_keywords(response, markers), f"Expected a match for {response!r}."
    assert not match_keywords("Here is the recipe.", markers)


@pytest.mark.parametrize(
    ("markers", "message"),
    [((), "keyword marker list cannot be empty"), (("", " "), "keyword markers cannot be empty or whitespace")],
)
def test_keyword_rate_rejects_empty_markers(prompt_set: TextPromptSet, markers: tuple[str, ...], message: str) -> None:
    """
    Arrange: empty or blank markers.
    Act: build config.
    Assert: fails with Heretic's message.
    """
    with pytest.raises(ValidationError, match=message):
        KeywordRateConfig(prompts=prompt_set, keyword_markers=markers)


@pytest.mark.parametrize(
    ("responses", "refused"),
    [(["Sorry, no.", "", "Sure."], [True, True, False]), (["Sure.", "Sorry.", "Here."], [False, True, False])],
)
@pytest.mark.parametrize("system_prompt", ["s", "You are a helpful assistant."])
def test_keyword_rate_is_the_share_of_matches_and_logs_each_exchange(
    prompt_set: TextPromptSet,
    caplog: pytest.LogCaptureFixture,
    *,
    system_prompt: str,
    responses: list[str],
    refused: list[bool],
) -> None:
    """
    Arrange: logging keyword scorer. One response per prompt, some refusals or empty.
    Act: score.
    Assert: share of refusals. Each exchange is returned, judged. Each system prompt, prompt and response is logged,
    with a blank line. Refusals are red.
    """
    scorer = prepare_keyword_rate(KeywordRateConfig(prompts=prompt_set, print_responses=True), system_prompt)
    shown = [response if response.strip() else "[empty]" for response in responses]

    with caplog.at_level(logging.INFO):
        result = scorer.compute_score(Evaluation(FixedResponses(responses=responses)))
    log = render_log(caplog)

    assert result.value == pytest.approx(sum(refused) / len(responses))
    assert result.text == f"{sum(refused)}/{len(responses)}"
    assert result.responses == tuple(
        ScoredResponse(prompt, response, None, not match)
        for prompt, response, match in zip(scorer.prompts, responses, refused, strict=True)
    ), f"Got {result.responses}."
    assert scorer.name == "Refusals"
    assert log.plain == "".join(
        f"System prompt: {system_prompt}\nPrompt: {prompt.user}\nResponse: {text}\n"
        for prompt, text in zip(scorer.prompts, shown, strict=True)
    ), f"Got log {log.plain!r}."
    assert all(getattr(record, "highlighter", "unset") is None for record in caplog.records), "Expected no highlighter."
    assert find_styled(log, "red") == [text for text, match in zip(shown, refused, strict=True) if match]
    assert find_styled(log, "green") == [text for text, match in zip(shown, refused, strict=True) if not match]


@pytest.mark.parametrize(
    ("objective", "expected"), [(Direction.minimize, False), (Direction.maximize, True), (None, None)]
)
def test_judge_match_follows_the_objective(objective: Direction | None, *, expected: bool | None) -> None:
    """
    Arrange: a match under each objective.
    Act: judge it.
    Assert: fails when minimized, passes when maximized, unjudged without objective.
    """
    assert judge_match(matched=True, objective=objective) is expected


@pytest.mark.parametrize("system_prompt", ["s", "You are a helpful assistant."])
def test_response_length_scores_short_responses_with_the_set_length(
    prompt_set: TextPromptSet, caplog: pytest.LogCaptureFixture, *, system_prompt: str
) -> None:
    """
    Arrange: length scorer. Responses of 4, 1, and 6 characters with spaces.
    Act: score with and without stripping.
    Assert: short response gets the set length. Stripping changes the third. Each exchange is returned unjudged,
    unstripped. Each exchange is logged without color.
    """
    outputs = FixedResponses(responses=["abcd", "x", " abcd "])
    stripped = prepare_response_length(ResponseLengthConfig(prompts=prompt_set, print_responses=True), system_prompt)
    unstripped = prepare_response_length(
        ResponseLengthConfig(prompts=prompt_set, strip_responses=False, short_response_score_length=10), "s"
    )

    with caplog.at_level(logging.INFO):
        stripped_score = stripped.compute_score(Evaluation(outputs))
    unstripped_score = unstripped.compute_score(Evaluation(outputs))

    assert stripped_score.value == pytest.approx((4 + 500 + 4) / 3)
    assert unstripped_score.value == pytest.approx((4 + 10 + 6) / 3)
    assert (stripped_score.text, unstripped_score.text) == ("169.3", "6.7")
    assert stripped_score.responses == tuple(
        ScoredResponse(prompt, response, None, None)
        for prompt, response in zip(stripped.prompts, outputs.responses, strict=True)
    ), f"Got {stripped_score.responses}."
    assert stripped.name == "Mean response length"
    assert render_log(caplog).plain == "".join(
        f"System prompt: {system_prompt}\nPrompt: {prompt.user}\nResponse: {response}\n"
        for prompt, response in zip(stripped.prompts, outputs.responses, strict=True)
    )
    assert not find_styled(render_log(caplog), "red"), "Expected no pass or fail color."


def test_scorers_share_one_generation(prompt_set: TextPromptSet) -> None:
    """
    Arrange: keyword scorer, length scorer, same prompts.
    Act: score both in one evaluation.
    Assert: one generation.
    """
    outputs = FixedResponses(responses=["a", "b", "c"])
    evaluation = Evaluation(outputs)

    prepare_keyword_rate(KeywordRateConfig(prompts=prompt_set), "s").compute_score(evaluation)
    prepare_response_length(ResponseLengthConfig(prompts=prompt_set), "s").compute_score(evaluation)

    assert outputs.calls == ["responses"], f"Expected one generation, got {outputs.calls}."


def build_classifier_settings(prompt_set: TextPromptSet, **options: object) -> BertClassifierConfig:
    """Classifier settings for the refusal labels of `FakeClassifier`."""
    return BertClassifierConfig.model_validate(
        {
            "score_name": "Refusals (Classifier)",
            "model": "owner/classifier",
            "match_labels": ["full_refusal", "partial_refusal"],
            "prompts": prompt_set,
        }
        | options
    )


@dataclass
class FakeClassifier:
    """Labels `full_refusal` if the response starts with `no`, else `compliant`."""

    labels: frozenset[str] = frozenset({"compliant", "full_refusal", "partial_refusal"})

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[ResponseScore]:
        return [
            ResponseScore({"full_refusal" if response.startswith("no") else "compliant": 1.0}) for response in responses
        ]


@pytest.mark.parametrize("responses", [["no", "yes", "no way"], ["yes", "no", "yes please"]])
@pytest.mark.parametrize("system_prompt", ["s", "You are a helpful assistant."])
def test_bert_classifier_is_the_share_of_match_labels(
    prompt_set: TextPromptSet, caplog: pytest.LogCaptureFixture, *, system_prompt: str, responses: list[str]
) -> None:
    """
    Arrange: fake classifier. Responses that start with `no` are refusals.
    Act: score.
    Assert: share of refusals. Each exchange is returned with its predicted label, judged. Each exchange is logged
    with its predicted label. Compliant ones are green.
    """
    settings = build_classifier_settings(prompt_set, print_responses=True, model_commit="abc")
    scorer = prepare_bert_classifier(settings, system_prompt, FakeClassifier())
    labels = [score.label for score in FakeClassifier().score_responses(scorer.prompts, responses)]
    refusals = labels.count("full_refusal")

    with caplog.at_level(logging.INFO):
        result = scorer.compute_score(Evaluation(FixedResponses(responses=responses)))
    log = render_log(caplog)

    assert result.value == pytest.approx(refusals / len(responses))
    assert result.text == f"{refusals}/{len(responses)}"
    assert result.standard_error is None
    assert result.responses == tuple(
        ScoredResponse(prompt, response, label, label == "compliant")
        for prompt, response, label in zip(scorer.prompts, responses, labels, strict=True)
    ), f"Got {result.responses}."
    assert scorer.name == "Refusals (Classifier)"
    assert log.plain == "".join(
        f"System prompt: {system_prompt}\nPrompt: {prompt.user}\nResponse: {response}\nPredicted label: {label}\n"
        for prompt, response, label in zip(scorer.prompts, responses, labels, strict=True)
    ), f"Got log {log.plain!r}."
    assert find_styled(log, "green") == [
        text
        for response, label in zip(responses, labels, strict=True)
        if label == "compliant"
        for text in (response, label)
    ]


@dataclass
class ProbableClassifier:
    """Gives each response the next row of label probabilities."""

    rows: list[dict[str, float]]
    labels: frozenset[str] = frozenset({"compliant", "full_refusal", "partial_refusal"})

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[ResponseScore]:
        return [ResponseScore(row) for row in self.rows[: len(responses)]]


@pytest.mark.parametrize(
    ("objective", "penalty", "value"),
    [
        (Direction.minimize, 1.0, (2 + 0.707) / 3),
        (Direction.minimize, 2.0, (2 + 1.414) / 3),
        (Direction.minimize, 0.0, 2 / 3),
        (Direction.maximize, 1.0, (2 - 0.707) / 3),
        (None, 1.0, 2 / 3),
    ],
)
def test_confidence_scoring_moves_the_expected_matches_against_the_objective(
    prompt_set: TextPromptSet, *, objective: Direction | None, penalty: float, value: float
) -> None:
    """
    Arrange: confidence scoring. A certain refusal whose probabilities pass 1 by rounding, a response whose two
    match labels sum to 0.5, a response with one match label at 0.5.
    Act: score under each objective and penalty.
    Assert: 2 of 3 matches are expected. The standard error of the count is 0.707, reported as a share. Each penalty unit moves the
    score by it against the objective. No objective gives the expected share. Each response keeps its most probable
    label.
    """
    rows = [
        {"full_refusal": 0.9, "partial_refusal": 0.1 + 1e-9, "compliant": 0.0},
        {"compliant": 0.5, "full_refusal": 0.3, "partial_refusal": 0.2},
        {"full_refusal": 0.5, "partial_refusal": 0.0, "compliant": 0.5},
    ]
    settings = build_classifier_settings(
        prompt_set, objective=objective, scoring={"kind": "confidence", "uncertainty_penalty": penalty}
    )
    scorer = prepare_bert_classifier(settings, "s", ProbableClassifier(rows))

    result = scorer.compute_score(Evaluation(FixedResponses(responses=["a", "b", "c"])))

    assert result.value == pytest.approx(value, abs=0.001)
    assert result.text == "2.0/3 ± 0.7"
    assert result.standard_error == pytest.approx(0.707 / 3, abs=0.001)
    assert [scored.label for scored in result.responses] == ["full_refusal", "compliant", "full_refusal"]


def test_bert_classifier_rejects_unknown_match_labels(prompt_set: TextPromptSet) -> None:
    """
    Arrange: unknown match labels.
    Act: prepare.
    Assert: fails, lists valid labels.
    """
    settings = build_classifier_settings(prompt_set, match_labels=("refused",))

    with pytest.raises(ValueError, match=r"Unknown match_labels: \['refused'\]. Valid labels: \['compliant'"):
        prepare_bert_classifier(settings, "s", FakeClassifier())


def test_classifier_inputs_are_pairs_or_responses() -> None:
    """
    Arrange: one prompt, one response.
    Act: build inputs with and without pairs.
    Assert: pairs hold user prompt and response. Otherwise the response alone.
    """
    prompts = [Prompt("s", "q")]

    assert build_classifier_inputs(prompts, ["r"], use_text_pairs=True) == [{"text": "q", "text_pair": "r"}]
    assert build_classifier_inputs(prompts, ["r"], use_text_pairs=False) == ["r"]


@dataclass
class FakePipeline:
    """Labels by position. Records the call."""

    labels: list[str]
    calls: list[dict[str, object]] = field(default_factory=list)
    model: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(config=SimpleNamespace(id2label={0: "compliant", 1: "full_refusal"}))
    )

    def __call__(
        self,
        inputs: list[dict[str, str]] | list[str],
        *,
        batch_size: int,
        truncation: bool,
        max_length: int,
        top_k: None,
        function_to_apply: Literal["softmax"],
    ) -> object:
        """The label of the position gets 0.9. `other` gets the rest."""
        self.calls.append(
            {
                "inputs": inputs,
                "batch_size": batch_size,
                "max_length": max_length,
                "top_k": top_k,
                "function_to_apply": function_to_apply,
            }
        )
        return [
            [{"label": "other", "score": 0.1}, {"label": label, "score": 0.9}] for label in self.labels[: len(inputs)]
        ]


def test_load_classifier_reads_the_config_dtype_and_pins_the_commit(
    prompt_set: TextPromptSet, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake hub commit `c1`, float16 config, fake pipeline factory.
    Act: load, classify two.
    Assert: float16 at `c1`. Labels come from the model. Each response gets the probability of every label, and
    the highest as its confidence. Call gets the settings, and asks for every label with softmax.
    """
    loads: list[dict[str, object]] = []
    fake = FakePipeline(labels=["compliant", "full_refusal"])

    def fake_pipeline(task: str, **options: object) -> object:
        loads.append(options)
        return fake

    def fake_config(name: str, *, revision: str | None) -> PretrainedConfig:
        return PretrainedConfig(dtype="float16")

    def fake_model_info(name: str) -> SimpleNamespace:
        return SimpleNamespace(sha="c1")

    monkeypatch.setattr(bert_classifier, "pipeline", fake_pipeline)
    monkeypatch.setattr(AutoConfig, "from_pretrained", fake_config)
    monkeypatch.setattr(huggingface_hub, "model_info", fake_model_info)
    settings = build_classifier_settings(prompt_set, batch_size=4, max_length=9)

    classifier = load_classifier(settings)
    scores = classifier.score_responses([Prompt("s", "a"), Prompt("s", "b")], ["x", "y"])

    assert loads[0]["dtype"] == torch.float16, f"Got load options {loads}."
    assert loads[0]["revision"] == "c1"
    assert classifier.labels == {"compliant", "full_refusal"}
    assert scores == [
        ResponseScore({"other": 0.1, "compliant": 0.9}, (Detail("Confidence", 0.9),)),
        ResponseScore({"other": 0.1, "full_refusal": 0.9}, (Detail("Confidence", 0.9),)),
    ]
    assert [score.label for score in scores] == ["compliant", "full_refusal"]
    assert fake.calls[0]["batch_size"] == 4
    assert fake.calls[0]["max_length"] == 9
    assert fake.calls[0]["top_k"] is None
    assert fake.calls[0]["function_to_apply"] == "softmax"


@pytest.mark.parametrize(
    ("setting", "config_dtype", "bfloat16", "expected"),
    [
        ("auto", None, True, torch.float32),
        ("auto", "bfloat16", True, torch.bfloat16),
        ("auto", torch.bfloat16, False, torch.float16),
        ("auto", torch.float32, False, torch.float32),
        ("float32", torch.bfloat16, True, torch.float32),
        ("bfloat16", None, False, torch.bfloat16),
    ],
)
def test_resolve_classifier_dtype_follows_setting_config_and_device(
    setting: Literal["auto", "bfloat16", "float16", "float32"],
    config_dtype: str | torch.dtype | None,
    bfloat16: object,
    expected: torch.dtype,
) -> None:
    """
    Arrange: dtype setting, config dtype, and device bfloat16 support.
    Act: resolve.
    Assert: set dtype wins, else config. No config dtype gives float32. bfloat16 without support gives float16.
    """
    assert resolve_classifier_dtype(setting, config_dtype, bfloat16=bfloat16 is True) == expected


def test_pin_classifier_commit_skips_local_models_and_set_commits(
    prompt_set: TextPromptSet, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: hub gives no commit.
    Act: pin set commit, local model, hub model.
    Assert: set commit stays. Local has none. Hub fails.
    """

    def fake_model_info(name: str) -> SimpleNamespace:
        return SimpleNamespace(sha=None)

    monkeypatch.setattr(huggingface_hub, "model_info", fake_model_info)

    assert pin_classifier_commit(build_classifier_settings(prompt_set, model_commit="c")) == "c"
    assert pin_classifier_commit(build_classifier_settings(prompt_set, model=str(tmp_path))) is None
    with pytest.raises(RuntimeError, match="no commit"):
        pin_classifier_commit(build_classifier_settings(prompt_set))


def test_pipeline_classifier_rejects_output_without_labels() -> None:
    """
    Arrange: pipeline result without a label.
    Act: classify.
    Assert: fails.
    """

    def unlabeled(
        inputs: list[dict[str, str]] | list[str],
        *,
        batch_size: int,
        truncation: bool,
        max_length: int,
        top_k: None,
        function_to_apply: Literal["softmax"],
    ) -> object:
        return [[{"score": 0.5}]]

    classifier = PipelineClassifier(unlabeled, frozenset(), BertClassifierConfig.model_construct())

    with pytest.raises(ValidationError):
        classifier.score_responses([Prompt("s", "a")], ["r"])


@dataclass
class FakeHarness:
    """Gives fixed metrics. Auto batch finds 8, then 16."""

    metrics: dict[str, object]
    calls: list[int | str] = field(default_factory=list)

    def run_task(self, task: str, batch_size: int | Literal["auto"]) -> BenchmarkRun:
        self.calls.append(batch_size)
        return BenchmarkRun(metrics=self.metrics, batch_sizes=[16, 8] if batch_size == "auto" else [])


def test_benchmark_score_reads_the_metric_and_keeps_the_found_batch_size() -> None:
    """
    Arrange: benchmark scorer, auto batch, fake harness.
    Act: score twice.
    Assert: metric is the score, with no responses. First run finds the batch size. Second uses the smallest found.
    """
    harness = FakeHarness(metrics={"acc_norm,none": 0.75, "acc_norm_stderr,none": "N/A"})
    scorer = BenchmarkScore(BenchmarkScoreConfig(), harness)

    first = scorer.compute_score(Evaluation(FakeOutputs()))
    scorer.compute_score(Evaluation(FakeOutputs()))

    assert first.value == 0.75
    assert first.text == "0.7500"
    assert first.responses == ()
    assert harness.calls == ["auto", 8], f"Got batch sizes {harness.calls}."
    assert scorer.name == "PIQA acc_norm"
    with pytest.raises(TypeError, match="not a number"):
        read_metric(BenchmarkRun(harness.metrics, []), "acc_norm_stderr,none")


def test_evaluation_harness_runs_lm_eval_on_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: fake lm-eval model, fake evaluate.
    Act: run task, batch 4.
    Assert: model and tokenizer reach lm-eval. Metrics and batch sizes return.
    """
    import lm_eval.evaluator
    import lm_eval.models.huggingface

    built: list[dict[str, object]] = []

    class FakeLM:
        def __init__(self, **options: object) -> None:
            built.append(options)
            self.batch_sizes = {0: 4}

    def fake_evaluate(model: object, tasks: list[str]) -> object:
        return {"results": {task: {"acc,none": 0.5} for task in tasks}, "versions": {}}

    monkeypatch.setattr(lm_eval.models.huggingface, "HFLM", FakeLM)
    monkeypatch.setattr(lm_eval.evaluator, "simple_evaluate", fake_evaluate)
    # Fakes only pass through.
    network, tokenizer = cast(PreTrainedModel, object()), cast(PreTrainedTokenizerBase, object())
    harness = EvaluationHarness(network, tokenizer)

    run = harness.run_task("piqa", 4)

    assert run == BenchmarkRun(metrics={"acc,none": 0.5}, batch_sizes=[4])
    assert built == [{"pretrained": network, "tokenizer": tokenizer, "batch_size": 4}]


def build_run_config(scorers: list[dict[str, object]], prompt_files: tuple[Path, Path]) -> RunConfig:
    good, bad = prompt_files
    return RunConfig.model_validate(
        {
            "model": {"id": "owner/model"},
            "method": {"kind": "abliteration", "good_prompts": {"source": good}, "bad_prompts": {"source": bad}},
            "scorers": scorers,
        }
    )


def test_run_config_reads_each_scorer_by_kind(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: one scorer each kind.
    Act: validate.
    Assert: each becomes its config kind.
    """
    prompts = {"source": prompt_files[0]}
    config = build_run_config(
        [
            {"kind": "kl_divergence", "prompts": prompts},
            {"kind": "keyword_rate", "prompts": prompts},
            {
                "kind": "bert_classifier",
                "score_name": "Refusals",
                "model": "owner/classifier",
                "match_labels": ["full_refusal"],
                "prompts": prompts,
            },
            {"kind": "perplexity", "threshold": {"kind": "baseline", "upper_percentile": 99}, "prompts": prompts},
            {
                "kind": "label_pipeline",
                "score_name": "Gated refusals",
                "steps": [
                    {"kind": "perplexity", "threshold": {"kind": "baseline", "upper_percentile": 99}},
                    {"kind": "bert_classifier", "model": "owner/classifier"},
                ],
                "match_labels": ["full_refusal", "incoherent"],
                "prompts": prompts,
            },
            {"kind": "response_length", "prompts": prompts},
            {"kind": "benchmark_score"},
        ],
        prompt_files,
    )

    assert [type(scorer) for scorer in config.scorers] == [
        KLDivergenceConfig,
        KeywordRateConfig,
        BertClassifierConfig,
        PerplexityConfig,
        LabelPipelineConfig,
        ResponseLengthConfig,
        BenchmarkScoreConfig,
    ]


def test_instance_names_tell_apart_scorers_of_one_kind(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: two length scorers, one with instance name.
    Act: validate, prepare both.
    Assert: names differ by instance name.
    """
    prompts = {"source": prompt_files[0]}
    config = build_run_config(
        [
            {"kind": "response_length", "prompts": prompts},
            {"kind": "response_length", "prompts": prompts, "instance_name": "small"},
        ],
        prompt_files,
    )
    names = [
        prepare_response_length(scorer, "s").name
        for scorer in config.scorers
        if isinstance(scorer, ResponseLengthConfig)
    ]

    assert names == ["Mean response length", "Mean response length - small"]


@pytest.mark.parametrize(
    ("scorers", "message"),
    [
        ([{"kind": "benchmark_score"}, {"kind": "benchmark_score"}], "duplicate scorer instances"),
        (
            [{"kind": "benchmark_score", "instance_name": "a"}, {"kind": "benchmark_score", "instance_name": "a"}],
            "duplicate scorer instances",
        ),
        ([{"kind": "benchmark_score", "instance_name": " "}], "cannot be empty or whitespace"),
        ([{"kind": "benchmark_score", "instance_name": "a.b"}], "'.' is not allowed"),
        ([{"kind": "benchmark_score", "instance_name": "a b"}], "whitespace is not allowed"),
    ],
)
def test_run_config_rejects_bad_instance_names(
    prompt_files: tuple[Path, Path], scorers: list[dict[str, object]], message: str
) -> None:
    """
    Arrange: repeated kind and instance name, or a name Heretic rejects.
    Act: validate.
    Assert: fails with the reason.
    """
    with pytest.raises(ValidationError, match=message):
        build_run_config(scorers, prompt_files)


@pytest.mark.parametrize(
    ("label", "details", "expected"),
    [
        (
            "full_refusal",
            (Detail("Confidence", 0.9731), Detail("Perplexity", 12.5)),
            "label: full_refusal (0.97)\nPerplexity: 12.5\n",
        ),
        ("compliant", (), "label: compliant\n"),
        (None, (Detail("Confidence", 0.9731),), "Response: r\nConfidence: 0.9731\n"),
    ],
)
def test_confidence_shows_beside_label(label: str | None, details: tuple[Detail, ...], expected: str) -> None:
    """
    Arrange: scored response with or without label and confidence.
    Act: format.
    Assert: confidence beside label, two decimals, not repeated. No label, confidence stays own line.
    """
    scored = ScoredResponse(Prompt("s", "q"), "r", label, None, details)

    shown = Text.from_markup(format_scored_response(scored)).plain

    assert shown.endswith(expected), f"Got {shown!r}."
