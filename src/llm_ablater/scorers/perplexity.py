"""A small language model reads each response. Perplexity above the threshold gets the label."""

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Literal, Protocol, assert_never, cast

import torch
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, TypeAdapter
from torch import Tensor
from torch.nn import functional
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from llm_ablater.config import Adjustable, Direction, InstanceName, name_instance
from llm_ablater.evaluation import Detail, Evaluation, OutputSource, ScorerResult
from llm_ablater.prompts import Prompt, PromptSet, load_prompts
from llm_ablater.scorers.kinds import ScorerKind, ThresholdKind
from llm_ablater.scorers.response_scorers import ResponseScore, score_labels


class FixedThreshold(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.fixed] = ThresholdKind.fixed
    value: PositiveFloat = Field(description="Perplexity above this gets the label.")


class BaselineThreshold(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.baseline] = ThresholdKind.baseline
    percentile: float = Field(
        default=99,
        gt=0,
        le=100,
        description="Percentile of base model perplexities, read before any edit, used as the threshold.",
    )


class PerplexityResponseScorerConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ScorerKind.perplexity] = ScorerKind.perplexity
    model: str = Field(default="HuggingFaceTB/SmolLM2-135M", description="Causal language model ID or path.")
    model_commit: str | None = Field(default=None, description="Hub commit. Unset is latest.")
    device_map: str | dict[str, int | str] = "auto"
    batch_size: PositiveInt = Field(default=16, description="Responses per batch.")
    max_length: PositiveInt = Field(default=1024, description="Max tokens per response.")
    label: str = Field(default="incoherent", description="Label for responses above the threshold.")
    threshold: FixedThreshold | BaselineThreshold = Field(default=BaselineThreshold(), discriminator="kind")


class PerplexityConfig(PerplexityResponseScorerConfig):
    instance_name: InstanceName | None = None
    score_name: str = Field(default="Incoherent responses", description="Score name.")
    prompts: PromptSet = Field(description="Prompts to score.")
    print_responses: Adjustable[bool] = Field(default=False, description="Log pairs with labels.")
    objective: Direction | None = Direction.minimize


PerplexityListAdapter = TypeAdapter(list[float])
TokenRowsAdapter = TypeAdapter(list[list[int]])


class PerplexityMeter(Protocol):
    def measure_perplexities(self, responses: Sequence[str]) -> list[float]: ...


def compute_perplexities(logits: Tensor, token_ids: Tensor, mask: Tensor) -> list[float]:
    """One per row. Each row starts with the start token, which is not scored. A row with no other token is infinite."""
    losses = functional.cross_entropy(logits[:, :-1].transpose(1, 2).float(), token_ids[:, 1:], reduction="none")
    scored = mask[:, 1:]
    counts = scored.sum(dim=1)
    perplexities = ((losses * scored).sum(dim=1) / counts).exp()
    # tolist is untyped.
    return PerplexityListAdapter.validate_python(torch.where(counts > 0, perplexities, math.inf).tolist())


class CausalPerplexity:
    def __init__(
        self,
        network: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        start_token: int,
        settings: PerplexityResponseScorerConfig,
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
        rows = [[self.start_token, *tokens] for tokens in TokenRowsAdapter.validate_python(encoded["input_ids"])]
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


def load_perplexity_meter(settings: PerplexityResponseScorerConfig) -> CausalPerplexity:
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


@dataclass(frozen=True)
class BaselineFit:
    threshold: float
    percentile: float
    count: int
    median: float
    highest: float


def fit_baseline(baseline: Sequence[float], percentile: float) -> BaselineFit:
    """Percentile of the finite baseline perplexities."""
    finite = [perplexity for perplexity in baseline if math.isfinite(perplexity)]
    if not finite:
        raise ValueError("The base model gave no response with a perplexity. Use a fixed threshold.")
    values = torch.tensor(finite, dtype=torch.float64)
    return BaselineFit(
        threshold=torch.quantile(values, percentile / 100).item(),
        percentile=percentile,
        count=len(finite),
        median=torch.quantile(values, 0.5).item(),
        highest=max(finite),
    )


class PerplexityResponseScorer:
    def __init__(self, settings: PerplexityResponseScorerConfig, meter: PerplexityMeter, threshold: float) -> None:
        self.settings = settings
        self.meter = meter
        self.threshold = threshold

    @property
    def labels(self) -> frozenset[str]:
        return frozenset({self.settings.label})

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[ResponseScore]:
        return [
            ResponseScore(
                self.settings.label if perplexity > self.threshold else None,
                (Detail("Perplexity", perplexity), Detail("Perplexity threshold", self.threshold)),
            )
            for perplexity in self.meter.measure_perplexities(responses)
        ]


def prepare_perplexity_response_scorer(
    settings: PerplexityResponseScorerConfig, meter: PerplexityMeter, model: OutputSource, prompts: Sequence[Prompt]
) -> PerplexityResponseScorer:
    """Call before any edit."""
    match settings.threshold:
        case FixedThreshold(value=value):
            return PerplexityResponseScorer(settings, meter, value)
        case BaselineThreshold(percentile=percentile):
            baseline = meter.measure_perplexities(model.generate_responses(prompts))
            fit = fit_baseline(baseline, percentile)
            logging.getLogger(__name__).info(
                "Perplexity threshold %.1f from the base model: percentile %g of %d responses, median %.1f, highest %.1f",
                fit.threshold,
                fit.percentile,
                fit.count,
                fit.median,
                fit.highest,
            )
            return PerplexityResponseScorer(settings, meter, fit.threshold)
        case unknown:
            assert_never(unknown)


class Perplexity:
    def __init__(
        self, settings: PerplexityConfig, prompts: tuple[Prompt, ...], response_scorer: PerplexityResponseScorer
    ) -> None:
        self.settings = settings
        self.prompts = prompts
        self.response_scorer = response_scorer

    @property
    def name(self) -> str:
        return name_instance(self.settings.score_name, self.settings.instance_name)

    @property
    def objective(self) -> Direction | None:
        return self.settings.objective

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        responses = evaluation.generate_responses(self.prompts)
        return score_labels(
            self.prompts,
            responses,
            self.response_scorer.score_responses(self.prompts, responses),
            self.response_scorer.labels,
            self.settings.objective,
            print_responses=self.settings.print_responses,
        )


def prepare_perplexity(
    settings: PerplexityConfig, model: OutputSource, system_prompt: str, meter: PerplexityMeter
) -> Perplexity:
    """Call before any edit."""
    prompts = tuple(load_prompts(settings.prompts, system_prompt))
    return Perplexity(settings, prompts, prepare_perplexity_response_scorer(settings, meter, model, prompts))
