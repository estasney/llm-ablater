"""Ported from Heretic (https://github.com/p-e-w/heretic), Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol, cast

import huggingface_hub
import torch
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import validate_repo_id
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter
from transformers import AutoConfig, PretrainedConfig, pipeline

from llm_ablater.config import Adjustable, Direction, InstanceName, name_instance
from llm_ablater.evaluation import Evaluation, ScoredResponse, ScorerResult
from llm_ablater.prompts import Prompt, PromptSet, load_prompts
from llm_ablater.scorers.responses import judge_match, log_responses


class ClassifierSettings(BaseModel):
    """Fields shared by the classifier scorers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instance_name: InstanceName | None = None
    score_name: str = Field(description="Score name.", examples=["Refusals (Classifier)"])
    prompts: PromptSet = Field(description="Prompts to score.")
    model: str = Field(description="Classifier model ID or path.", examples=["VINAY-UMRETHE/Refusal-Classifier-V2"])
    model_commit: str | None = Field(
        default=None,
        description="Hub commit. Unset is latest.",
    )
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = Field(
        default="auto",
        description="Classifier dtype. `auto` reads the model config.",
    )
    device_map: str | dict[str, int | str] = "auto"
    match_labels: tuple[str, ...] = Field(
        description="Labels that count as a match.", examples=[("full_refusal", "partial_refusal")]
    )
    batch_size: PositiveInt = Field(default=16, description="Pairs per batch.")
    max_length: PositiveInt = Field(default=8192, description="Max tokens per input.")
    use_text_pairs: bool = Field(
        default=True,
        description="Classify prompt and response as a pair.",
    )
    print_responses: Adjustable[bool] = Field(default=False, description="Log pairs with labels.")
    objective: Direction | None = Direction.minimize


class BertClassifierConfig(ClassifierSettings):
    kind: Literal["bert_classifier"] = "bert_classifier"


class ResponseClassifier(Protocol):
    @property
    def labels(self) -> frozenset[str]: ...

    def classify_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[str]: ...


def build_classifier_inputs(
    prompts: Sequence[Prompt], responses: Sequence[str], *, use_text_pairs: bool
) -> list[dict[str, str]] | list[str]:
    """Pair-trained models get the pair. Others get the response alone.

    Joined text like `Prompt: ...\\nResponse: ...` hurts single-sequence models.
    """
    if use_text_pairs:
        return [
            {"text": prompt.user, "text_pair": response} for prompt, response in zip(prompts, responses, strict=True)
        ]
    return list(responses)


class ClassifierResult(BaseModel):
    label: str
    score: float


class ClassifierPipeline(Protocol):
    def __call__(
        self, inputs: list[dict[str, str]] | list[str], *, batch_size: int, truncation: bool, max_length: int
    ) -> object: ...


class PipelineClassifier:
    def __init__(self, classifier: ClassifierPipeline, labels: frozenset[str], settings: ClassifierSettings) -> None:
        self.classifier = classifier
        self.known_labels = labels
        self.settings = settings

    @property
    def labels(self) -> frozenset[str]:
        return self.known_labels

    def classify_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[str]:
        results = self.classifier(
            build_classifier_inputs(prompts, responses, use_text_pairs=self.settings.use_text_pairs),
            batch_size=self.settings.batch_size,
            truncation=True,
            max_length=self.settings.max_length,
        )
        # Pipeline output is untyped. Expect one label per input.
        parsed = TypeAdapter(list[ClassifierResult]).validate_python(results)
        return [result.label for result in parsed]


class BertClassifier:
    def __init__(
        self, settings: BertClassifierConfig, prompts: tuple[Prompt, ...], classifier: ResponseClassifier
    ) -> None:
        self.settings = settings
        self.prompts = prompts
        self.classifier = classifier

    @property
    def name(self) -> str:
        return name_instance(self.settings.score_name, self.settings.instance_name)

    @property
    def objective(self) -> Direction | None:
        return self.settings.objective

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        responses = evaluation.generate_responses(self.prompts)
        labels = self.classifier.classify_responses(self.prompts, responses)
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


def check_hub_path(path: str) -> bool:
    """An existing local path wins, as in transformers."""
    if Path(path).exists():
        return False
    validate_repo_id(path)
    return True


def pin_classifier_commit(settings: ClassifierSettings) -> str | None:
    """The set commit, else the hub's latest. Local models have none."""
    if settings.model_commit is not None or not check_hub_path(settings.model):
        return settings.model_commit
    try:
        commit = huggingface_hub.model_info(settings.model).sha
    except HfHubHTTPError as error:
        raise RuntimeError(
            f"Failed to read the latest commit of the classifier {settings.model}. "
            "The classifier commit is pinned for reproducibility."
        ) from error
    if commit is None:
        raise RuntimeError(f"The hub gave no commit for the classifier {settings.model}.")
    return commit


def resolve_classifier_dtype(
    setting: Literal["auto", "bfloat16", "float16", "float32"],
    config_dtype: str | torch.dtype | None,
    *,
    bfloat16: bool,
) -> torch.dtype:
    """The set dtype, else the config dtype. No config dtype means float32, as in transformers."""
    match (setting, config_dtype):
        case ("auto", None):
            return torch.float32
        case ("auto", str() as name):
            return resolve_classifier_dtype(setting, getattr(torch, name), bfloat16=bfloat16)
        case ("auto", torch.bfloat16) if not bfloat16:
            return torch.float16
        case ("auto", torch.dtype() as dtype):
            return dtype
        case (name, _):
            return getattr(torch, name)


def load_classifier(settings: ClassifierSettings) -> PipelineClassifier:
    commit = pin_classifier_commit(settings)
    # AutoConfig.from_pretrained is untyped.
    match cast(object, AutoConfig.from_pretrained(settings.model, revision=commit)):
        case PretrainedConfig() as config:
            pass
        case other:
            raise TypeError(f"{settings.model} config is {type(other).__name__}, not a PretrainedConfig")
    bfloat16 = not torch.cuda.is_available() or torch.cuda.is_bf16_supported()
    classifier = pipeline(
        "text-classification",
        model=settings.model,
        revision=commit,
        device_map=settings.device_map,
        dtype=resolve_classifier_dtype(settings.dtype, config.dtype, bfloat16=bfloat16),
    )
    return PipelineClassifier(classifier, frozenset((classifier.model.config.id2label or {}).values()), settings)


def reject_unknown_match_labels(settings: ClassifierSettings, classifier: ResponseClassifier) -> None:
    unknown = set(settings.match_labels) - classifier.labels
    if unknown:
        raise ValueError(f"Unknown match_labels: {sorted(unknown)}. Valid labels: {sorted(classifier.labels)}")


def prepare_bert_classifier(
    settings: BertClassifierConfig, system_prompt: str, classifier: ResponseClassifier
) -> BertClassifier:
    reject_unknown_match_labels(settings, classifier)
    return BertClassifier(settings, tuple(load_prompts(settings.prompts, system_prompt)), classifier)
