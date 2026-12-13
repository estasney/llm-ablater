"""BERT classifier behind a perplexity gate. A small language model reads each response. High perplexity means incoherent, and the classifier skips it."""

import logging
import math
from collections.abc import Sequence
from itertools import batched
from typing import Literal, Protocol, cast

import torch
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, TypeAdapter
from torch import Tensor
from torch.nn import functional
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from llm_ablater.config import Direction, name_instance
from llm_ablater.evaluation import Evaluation, OutputSource, ScoredResponse, ScorerResult
from llm_ablater.prompts import Prompt, load_prompts
from llm_ablater.scorers.bert_classifier import ClassifierSettings, ResponseClassifier, reject_unknown_match_labels
from llm_ablater.scorers.responses import judge_match, log_responses


class PerplexityGateConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(default="HuggingFaceTB/SmolLM2-135M", description="Causal language model ID or path.")
    model_commit: str | None = Field(default=None, description="Hub commit. Unset is latest.")
    device_map: str | dict[str, int | str] = "auto"
    batch_size: PositiveInt = Field(default=16, description="Responses per batch.")
    max_length: PositiveInt = Field(default=1024, description="Max tokens per response.")
    threshold: PositiveFloat | None = Field(
        default=None,
        description="Perplexity above this is incoherent. Unset reads it from base model responses.",
    )
    baseline_percentile: float = Field(
        default=99,
        gt=0,
        le=100,
        description="Percentile of base model perplexities used as the threshold. Ignored when threshold is set.",
    )


class GatedBertClassifierConfig(ClassifierSettings):
    kind: Literal["gated_bert_classifier"] = "gated_bert_classifier"
    gate: PerplexityGateConfig = PerplexityGateConfig()


class PerplexityMeter(Protocol):
    def measure_perplexities(self, responses: Sequence[str]) -> list[float]: ...


def compute_perplexities(logits: Tensor, token_ids: Tensor, mask: Tensor) -> list[float]:
    """One per row. Each row starts with the start token, which is not scored. A row with no other token is infinite."""
    losses = functional.cross_entropy(logits[:, :-1].transpose(1, 2).float(), token_ids[:, 1:], reduction="none")
    scored = mask[:, 1:]
    counts = scored.sum(dim=1)
    perplexities = ((losses * scored).sum(dim=1) / counts).exp()
    # tolist is untyped.
    return TypeAdapter(list[float]).validate_python(torch.where(counts > 0, perplexities, math.inf).tolist())


class CausalPerplexity:
    def __init__(
        self,
        network: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        start_token: int,
        settings: PerplexityGateConfig,
    ) -> None:
        self.network = network
        self.tokenizer = tokenizer
        self.start_token = start_token
        self.settings = settings

    def measure_perplexities(self, responses: Sequence[str]) -> list[float]:
        return [
            perplexity
            for batch in batched(responses, self.settings.batch_size)
            for perplexity in self.measure_batch(batch)
        ]

    def measure_batch(self, responses: Sequence[str]) -> list[float]:
        encoded = self.tokenizer(
            list(responses), add_special_tokens=False, truncation=True, max_length=self.settings.max_length
        )
        # Tokenizer output is untyped.
        rows = [
            [self.start_token, *tokens] for tokens in TypeAdapter(list[list[int]]).validate_python(encoded["input_ids"])
        ]
        width = max(len(row) for row in rows)
        device = self.network.device
        # Padding is masked, so any token works.
        token_ids = torch.tensor([row + [self.start_token] * (width - len(row)) for row in rows], device=device)
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows], device=device)
        with torch.inference_mode():
            # Model call is untyped.
            match cast(object, self.network(input_ids=token_ids, attention_mask=mask).logits):
                case Tensor() as logits:
                    return compute_perplexities(logits, token_ids, mask)
                case other:
                    raise TypeError(f"{self.settings.model} logits are {type(other).__name__}, not a Tensor")


def load_perplexity_meter(settings: PerplexityGateConfig) -> CausalPerplexity:
    # Auto class from_pretrained is untyped.
    match cast(object, AutoTokenizer.from_pretrained(settings.model, revision=settings.model_commit)):
        case PreTrainedTokenizerBase() as tokenizer:
            pass
        case other:
            raise TypeError(f"{settings.model} tokenizer is {type(other).__name__}, not a PreTrainedTokenizerBase")
    match cast(
        object,
        AutoModelForCausalLM.from_pretrained(
            settings.model, revision=settings.model_commit, device_map=settings.device_map, dtype="auto"
        ),
    ):
        case PreTrainedModel() as network:
            pass
        case other:
            raise TypeError(f"{settings.model} is {type(other).__name__}, not a PreTrainedModel")
    # Models with no BOS token start text with EOS.
    match (cast(object, tokenizer.bos_token_id), cast(object, tokenizer.eos_token_id)):
        case (int() as start_token, _) | (None, int() as start_token):
            return CausalPerplexity(network, tokenizer, start_token, settings)
        case _:
            raise ValueError(f"{settings.model} tokenizer has no BOS or EOS token to start a response with")


def read_baseline_threshold(baseline: Sequence[float], percentile: float) -> float:
    """Percentile of the finite baseline perplexities."""
    finite = [perplexity for perplexity in baseline if math.isfinite(perplexity)]
    if not finite:
        raise ValueError("The base model gave no response with a perplexity. Set gate.threshold.")
    return torch.quantile(torch.tensor(finite, dtype=torch.float64), percentile / 100).item()


class GatedBertClassifier:
    incoherent_label = "incoherent"

    def __init__(
        self,
        settings: GatedBertClassifierConfig,
        prompts: tuple[Prompt, ...],
        classifier: ResponseClassifier,
        meter: PerplexityMeter,
        threshold: float,
    ) -> None:
        self.settings = settings
        self.prompts = prompts
        self.classifier = classifier
        self.meter = meter
        self.threshold = threshold

    @property
    def name(self) -> str:
        return name_instance(self.settings.score_name, self.settings.instance_name)

    @property
    def objective(self) -> Direction | None:
        return self.settings.objective

    def label_responses(self, responses: Sequence[str]) -> list[str]:
        """Incoherent label above the threshold. Classifier label for the rest."""
        coherent = [perplexity <= self.threshold for perplexity in self.meter.measure_perplexities(responses)]
        kept = [index for index, passed in enumerate(coherent) if passed]
        labels = [self.incoherent_label] * len(responses)
        if kept:
            classified = self.classifier.classify_responses(
                [self.prompts[index] for index in kept], [responses[index] for index in kept]
            )
            for index, label in zip(kept, classified, strict=True):
                labels[index] = label
        return labels

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        responses = evaluation.generate_responses(self.prompts)
        labels = self.label_responses(responses)
        # Incoherent counts against the objective.
        counted = frozenset(
            self.settings.match_labels
            + ((self.incoherent_label,) if self.settings.objective is Direction.minimize else ())
        )
        scored = tuple(
            ScoredResponse(
                prompt, response, label, judge_match(matched=label in counted, objective=self.settings.objective)
            )
            for prompt, response, label in zip(self.prompts, responses, labels, strict=True)
        )
        if self.settings.print_responses:
            log_responses(logging.getLogger(__name__), scored)
        matched = sum(label in counted for label in labels)
        incoherent = labels.count(self.incoherent_label)
        return ScorerResult(
            value=matched / len(self.prompts),
            text=f"{matched}/{len(self.prompts)}, {incoherent} incoherent",
            responses=scored,
        )


def prepare_gated_bert_classifier(
    settings: GatedBertClassifierConfig,
    model: OutputSource,
    system_prompt: str,
    classifier: ResponseClassifier,
    meter: PerplexityMeter,
) -> GatedBertClassifier:
    """Call before any edit. The base model responses set the threshold."""
    reject_unknown_match_labels(settings, classifier)
    if GatedBertClassifier.incoherent_label in classifier.labels:
        raise ValueError(f"The classifier already has the label {GatedBertClassifier.incoherent_label!r}.")
    prompts = tuple(load_prompts(settings.prompts, system_prompt))
    if settings.gate.threshold is None:
        baseline = meter.measure_perplexities(model.generate_responses(prompts))
        threshold = read_baseline_threshold(baseline, settings.gate.baseline_percentile)
        logging.getLogger(__name__).info("Perplexity threshold from the base model: %.1f", threshold)
    else:
        threshold = settings.gate.threshold
    return GatedBertClassifier(settings, prompts, classifier, meter, threshold)
