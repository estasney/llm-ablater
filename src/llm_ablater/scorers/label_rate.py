"""Share of responses with a matching label. Labelers run in order. The first label a response gets stays."""

import logging
from collections.abc import Callable, Sequence
from typing import Annotated, Literal, Protocol, assert_never

from pydantic import BaseModel, ConfigDict, Field

from llm_ablater.config import Adjustable, Direction, InstanceName, name_instance
from llm_ablater.evaluation import Evaluation, OutputSource, ScoredResponse, ScorerResult
from llm_ablater.prompts import Prompt, PromptSet, load_prompts
from llm_ablater.scorers.bert_classifier import BertClassifierConfig
from llm_ablater.scorers.perplexity import PerplexityConfig, PerplexityMeter, prepare_perplexity_labeler
from llm_ablater.scorers.responses import judge_match, log_responses

type LabelerConfig = Annotated[PerplexityConfig | BertClassifierConfig, Field(discriminator="kind")]


class LabelRateConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["label_rate"] = "label_rate"
    instance_name: InstanceName | None = None
    score_name: str = Field(description="Score name.", examples=["Refusals (Classifier)"])
    prompts: PromptSet = Field(description="Prompts to score.")
    labelers: tuple[LabelerConfig, ...] = Field(
        min_length=1,
        description="Run in order. Each sees only the responses with no label yet.",
    )
    match_labels: tuple[str, ...] = Field(
        description="Labels that count as a match.", examples=[("full_refusal", "partial_refusal", "incoherent")]
    )
    print_responses: Adjustable[bool] = Field(default=False, description="Log pairs with labels.")
    objective: Direction | None = Direction.minimize


class ResponseLabeler(Protocol):
    @property
    def labels(self) -> frozenset[str]: ...

    def label_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> Sequence[str | None]:
        """One per response. None passes the response to the next labeler."""
        ...


class LabelRate:
    def __init__(
        self, settings: LabelRateConfig, prompts: tuple[Prompt, ...], labelers: Sequence[ResponseLabeler]
    ) -> None:
        self.settings = settings
        self.prompts = prompts
        self.labelers = labelers

    @property
    def name(self) -> str:
        return name_instance(self.settings.score_name, self.settings.instance_name)

    @property
    def objective(self) -> Direction | None:
        return self.settings.objective

    def label_responses(self, responses: Sequence[str]) -> list[str | None]:
        labels: list[str | None] = [None] * len(responses)
        for labeler in self.labelers:
            unlabeled = [index for index, label in enumerate(labels) if label is None]
            if not unlabeled:
                break
            given = labeler.label_responses(
                [self.prompts[index] for index in unlabeled], [responses[index] for index in unlabeled]
            )
            for index, label in zip(unlabeled, given, strict=True):
                labels[index] = label
        return labels

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        responses = evaluation.generate_responses(self.prompts)
        labels = self.label_responses(responses)
        scored = tuple(
            ScoredResponse(
                prompt,
                response,
                label,
                judge_match(matched=label in self.settings.match_labels, objective=self.settings.objective),
            )
            for prompt, response, label in zip(self.prompts, responses, labels, strict=True)
        )
        if self.settings.print_responses:
            log_responses(logging.getLogger(__name__), scored)
        matched = sum(label in self.settings.match_labels for label in labels)
        return ScorerResult(value=matched / len(self.prompts), text=f"{matched}/{len(self.prompts)}", responses=scored)


def prepare_label_rate(
    settings: LabelRateConfig,
    model: OutputSource,
    system_prompt: str,
    load_classifier: Callable[[BertClassifierConfig], ResponseLabeler],
    load_meter: Callable[[PerplexityConfig], PerplexityMeter],
) -> LabelRate:
    """Call before any edit."""
    prompts = tuple(load_prompts(settings.prompts, system_prompt))
    labelers: list[ResponseLabeler] = []
    for labeler in settings.labelers:
        match labeler:
            case BertClassifierConfig():
                labelers.append(load_classifier(labeler))
            case PerplexityConfig():
                labelers.append(prepare_perplexity_labeler(labeler, load_meter(labeler), model, prompts))
            case unknown:
                assert_never(unknown)
    known = frozenset[str]().union(*(labeler.labels for labeler in labelers))
    unknown_labels = set(settings.match_labels) - known
    if unknown_labels:
        raise ValueError(f"Unknown match_labels: {sorted(unknown_labels)}. Valid labels: {sorted(known)}")
    return LabelRate(settings, prompts, labelers)
