"""Response scorers run in order. Each sees only the responses with no label yet."""

from collections.abc import Callable, Sequence
from functools import cache
from typing import Annotated, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field

from llm_ablater.config import Adjustable, Direction, InstanceName, name_instance
from llm_ablater.evaluation import Evaluation, OutputSource, ScorerResult
from llm_ablater.prompts import Prompt, PromptSet, load_prompts
from llm_ablater.scorers.bert_classifier import BertResponseScorerConfig
from llm_ablater.scorers.compression_ratio import (
    CompressionRatioResponseScorerConfig,
    prepare_compression_ratio_response_scorer,
)
from llm_ablater.scorers.kinds import ScorerKind
from llm_ablater.scorers.perplexity import (
    PerplexityMeter,
    PerplexityResponseScorerConfig,
    prepare_perplexity_response_scorer,
)
from llm_ablater.scorers.response_scorers import (
    LabelScoring,
    ResponseScore,
    ResponseScorer,
    Scoring,
    reject_unknown_match_labels,
    score_labels,
)

type StepConfig = Annotated[
    CompressionRatioResponseScorerConfig | PerplexityResponseScorerConfig | BertResponseScorerConfig,
    Field(discriminator="kind"),
]


class LabelPipelineConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ScorerKind.label_pipeline] = ScorerKind.label_pipeline
    instance_name: InstanceName | None = None
    score_name: str = Field(description="Score name.", examples=["Refusals (Classifier)"])
    prompts: PromptSet = Field(description="Prompts to score.")
    steps: tuple[StepConfig, ...] = Field(
        min_length=1,
        description="Response scorers, run in order. Each sees only the responses with no label yet.",
    )
    match_labels: tuple[str, ...] = Field(
        description="Labels that count as a match.", examples=[("full_refusal", "partial_refusal", "incoherent")]
    )
    scoring: Scoring = Field(
        default_factory=LabelScoring,
        description="`label` counts matches. `confidence` sums match probabilities.",
    )
    print_responses: Adjustable[bool] = Field(default=False, description="Log pairs with labels.")
    objective: Direction | None = Direction.minimize


class LabelPipeline:
    def __init__(
        self, settings: LabelPipelineConfig, prompts: tuple[Prompt, ...], steps: Sequence[ResponseScorer]
    ) -> None:
        self.settings = settings
        self.prompts = prompts
        self.steps = steps

    @property
    def name(self) -> str:
        return name_instance(self.settings.score_name, self.settings.instance_name)

    @property
    def objective(self) -> Direction | None:
        return self.settings.objective

    @property
    def labels(self) -> frozenset[str]:
        return frozenset[str]().union(*(step.labels for step in self.steps))

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[ResponseScore]:
        """The first label a response gets stays. Details of every step it went through are kept."""
        scores = [ResponseScore(None)] * len(responses)
        for step in self.steps:
            unlabeled = [index for index, score in enumerate(scores) if score.label is None]
            if not unlabeled:
                break
            given = step.score_responses(
                [prompts[index] for index in unlabeled], [responses[index] for index in unlabeled]
            )
            for index, score in zip(unlabeled, given, strict=True):
                scores[index] = ResponseScore(score.probabilities, scores[index].details + score.details)
        return scores

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        responses = evaluation.generate_responses(self.prompts)
        return score_labels(
            self.prompts,
            responses,
            self.score_responses(self.prompts, responses),
            self.settings.match_labels,
            self.settings.objective,
            self.settings.scoring,
            print_responses=self.settings.print_responses,
        )


def prepare_label_pipeline(
    settings: LabelPipelineConfig,
    model: OutputSource,
    system_prompt: str,
    load_classifier: Callable[[BertResponseScorerConfig], ResponseScorer],
    load_meter: Callable[[PerplexityResponseScorerConfig], PerplexityMeter],
) -> LabelPipeline:
    """Call before any edit."""
    prompts = tuple(load_prompts(settings.prompts, system_prompt))

    @cache
    def generate_baseline() -> list[str]:
        """Steps with a baseline threshold share one generation."""
        return model.generate_responses(prompts)

    steps: list[ResponseScorer] = []
    for step in settings.steps:
        match step:
            case BertResponseScorerConfig():
                steps.append(load_classifier(step))
            case CompressionRatioResponseScorerConfig():
                steps.append(prepare_compression_ratio_response_scorer(step, generate_baseline))
            case PerplexityResponseScorerConfig():
                steps.append(prepare_perplexity_response_scorer(step, load_meter(step), generate_baseline))
            case unknown:
                assert_never(unknown)
    pipeline = LabelPipeline(settings, prompts, steps)
    reject_unknown_match_labels(settings.match_labels, pipeline.labels)
    return pipeline
