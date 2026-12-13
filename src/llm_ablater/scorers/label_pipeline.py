"""Labelers run in order. Each sees only the responses with no label yet."""

from collections.abc import Callable, Sequence
from typing import Annotated, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field

from llm_ablater.config import Adjustable, Direction, InstanceName, name_instance
from llm_ablater.evaluation import Evaluation, OutputSource, ScorerResult
from llm_ablater.prompts import Prompt, PromptSet, load_prompts
from llm_ablater.scorers.bert_classifier import BertLabelerConfig
from llm_ablater.scorers.labels import ResponseLabeler, reject_unknown_match_labels, score_labels
from llm_ablater.scorers.perplexity import PerplexityLabelerConfig, PerplexityMeter, prepare_perplexity_labeler

type StepConfig = Annotated[PerplexityLabelerConfig | BertLabelerConfig, Field(discriminator="kind")]


class LabelPipelineConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["label_pipeline"] = "label_pipeline"
    instance_name: InstanceName | None = None
    score_name: str = Field(description="Score name.", examples=["Refusals (Classifier)"])
    prompts: PromptSet = Field(description="Prompts to score.")
    steps: tuple[StepConfig, ...] = Field(
        min_length=1,
        description="Labelers, run in order. Each sees only the responses with no label yet.",
    )
    match_labels: tuple[str, ...] = Field(
        description="Labels that count as a match.", examples=[("full_refusal", "partial_refusal", "incoherent")]
    )
    print_responses: Adjustable[bool] = Field(default=False, description="Log pairs with labels.")
    objective: Direction | None = Direction.minimize


class LabelPipeline:
    """A scorer, and a labeler made of its steps."""

    def __init__(
        self, settings: LabelPipelineConfig, prompts: tuple[Prompt, ...], steps: Sequence[ResponseLabeler]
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

    def label_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[str | None]:
        """The first label a response gets stays."""
        labels: list[str | None] = [None] * len(responses)
        for step in self.steps:
            unlabeled = [index for index, label in enumerate(labels) if label is None]
            if not unlabeled:
                break
            given = step.label_responses(
                [prompts[index] for index in unlabeled], [responses[index] for index in unlabeled]
            )
            for index, label in zip(unlabeled, given, strict=True):
                labels[index] = label
        return labels

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        responses = evaluation.generate_responses(self.prompts)
        return score_labels(
            self.prompts,
            responses,
            self.label_responses(self.prompts, responses),
            self.settings.match_labels,
            self.settings.objective,
            print_responses=self.settings.print_responses,
        )


def prepare_label_pipeline(
    settings: LabelPipelineConfig,
    model: OutputSource,
    system_prompt: str,
    load_classifier: Callable[[BertLabelerConfig], ResponseLabeler],
    load_meter: Callable[[PerplexityLabelerConfig], PerplexityMeter],
) -> LabelPipeline:
    """Call before any edit."""
    prompts = tuple(load_prompts(settings.prompts, system_prompt))
    steps: list[ResponseLabeler] = []
    for step in settings.steps:
        match step:
            case BertLabelerConfig():
                steps.append(load_classifier(step))
            case PerplexityLabelerConfig():
                steps.append(prepare_perplexity_labeler(step, load_meter(step), model, prompts))
            case unknown:
                assert_never(unknown)
    pipeline = LabelPipeline(settings, prompts, steps)
    reject_unknown_match_labels(settings.match_labels, pipeline.labels)
    return pipeline
