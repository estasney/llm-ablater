import logging
import math
from collections.abc import Callable, Iterable, Sequence
from itertools import batched
from typing import Annotated, Literal, Protocol, Self, assert_never, cast

import torch
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, TypeAdapter, model_validator
from torch import Tensor
from torch.nn import Module, functional
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from llm_ablater.config import Adjustable, Direction, InstanceName, name_instance
from llm_ablater.evaluation import Detail, Evaluation, OutputSource, ScorerResult
from llm_ablater.prompts import Prompt, PromptSet, load_prompts
from llm_ablater.scorers.baseline import DeviationFit, fit_baseline, fit_deviation, measure_at_deviations
from llm_ablater.scorers.kinds import Scale, ScorerKind, ThresholdKind
from llm_ablater.scorers.response_scorers import LabelScoring, ResponseScore, score_labels


class FixedThresholdUpper(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.fixed] = ThresholdKind.fixed
    upper_bound: PositiveFloat = Field(description="Perplexity above this gets the label.")
    lower_bound: None = Field(default=None, description="Perplexity under this gets the label.")


class FixedThresholdLower(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.fixed] = ThresholdKind.fixed
    upper_bound: None = Field(default=None, description="Perplexity above this gets the label.")
    lower_bound: PositiveFloat = Field(description="Perplexity under this gets the label.")


class FixedThresholdBounded(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.fixed] = ThresholdKind.fixed
    upper_bound: PositiveFloat = Field(description="Perplexity above this gets the label.")
    lower_bound: PositiveFloat = Field(description="Perplexity under this gets the label.")

    @model_validator(mode="after")
    def require_lower_bound_under_upper_bound(self) -> Self:
        if self.lower_bound >= self.upper_bound:
            raise ValueError("lower_bound must be under upper_bound")
        return self


type FixedThreshold = FixedThresholdUpper | FixedThresholdLower | FixedThresholdBounded


class BaselineThresholdUpper(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.baseline] = ThresholdKind.baseline
    upper_percentile: float = Field(
        gt=0, le=100, description="Percentile of base model perplexities, read before any edit. The upper bound."
    )
    lower_percentile: None = Field(
        default=None, description="Percentile of base model perplexities, read before any edit. The lower bound."
    )


class BaselineThresholdLower(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.baseline] = ThresholdKind.baseline
    upper_percentile: None = Field(
        default=None, description="Percentile of base model perplexities, read before any edit. The upper bound."
    )
    lower_percentile: float = Field(
        ge=0, lt=100, description="Percentile of base model perplexities, read before any edit. The lower bound."
    )


class BaselineThresholdBounded(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.baseline] = ThresholdKind.baseline
    upper_percentile: float = Field(
        gt=0, le=100, description="Percentile of base model perplexities, read before any edit. The upper bound."
    )
    lower_percentile: float = Field(
        ge=0, lt=100, description="Percentile of base model perplexities, read before any edit. The lower bound."
    )

    @model_validator(mode="after")
    def require_lower_percentile_under_upper_percentile(self) -> Self:
        if self.lower_percentile >= self.upper_percentile:
            raise ValueError("lower_percentile must be under upper_percentile")
        return self


type BaselineThreshold = BaselineThresholdUpper | BaselineThresholdLower | BaselineThresholdBounded


class DeviationThresholdUpper(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.deviation] = ThresholdKind.deviation
    scale: Scale = Field(default=Scale.linear, description="Scale of the mean and the deviations.")
    upper_deviations: PositiveFloat = Field(
        description="Standard deviations over the mean perplexity of the base model, read before any edit."
    )
    lower_deviations: None = Field(
        default=None,
        description="Standard deviations under the mean perplexity of the base model, read before any edit.",
    )


class DeviationThresholdLower(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.deviation] = ThresholdKind.deviation
    scale: Scale = Field(default=Scale.linear, description="Scale of the mean and the deviations.")
    upper_deviations: None = Field(
        default=None,
        description="Standard deviations over the mean perplexity of the base model, read before any edit.",
    )
    lower_deviations: PositiveFloat = Field(
        description="Standard deviations under the mean perplexity of the base model, read before any edit."
    )


class DeviationThresholdBounded(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ThresholdKind.deviation] = ThresholdKind.deviation
    scale: Scale = Field(default=Scale.linear, description="Scale of the mean and the deviations.")
    upper_deviations: PositiveFloat = Field(
        description="Standard deviations over the mean perplexity of the base model, read before any edit."
    )
    lower_deviations: PositiveFloat = Field(
        description="Standard deviations under the mean perplexity of the base model, read before any edit."
    )


type DeviationThreshold = DeviationThresholdUpper | DeviationThresholdLower | DeviationThresholdBounded

type Threshold = Annotated[FixedThreshold | BaselineThreshold | DeviationThreshold, Field(discriminator="kind")]


class PerplexityResponseScorerConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ScorerKind.perplexity] = ScorerKind.perplexity
    model: str = Field(default="HuggingFaceTB/SmolLM2-135M", description="Causal language model ID or path.")
    model_commit: str | None = Field(default=None, description="Hub commit. Unset is latest.")
    device_map: str | dict[str, int | str] = "auto"
    batch_size: PositiveInt = Field(default=16, description="Responses per batch.")
    max_length: PositiveInt = Field(default=1024, description="Max tokens per response.")
    label: str = Field(default="incoherent", description="Label for responses outside the threshold.")
    threshold: Threshold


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


def compute_perplexities(logits: Iterable[Tensor], token_ids: Tensor, mask: Tensor) -> list[float]:
    """One per row. Each row starts with the start token, which is not scored. A row with no other token is infinite.

    `logits` gives one row at a time, so the rows need not be in memory together.
    """
    losses = torch.stack(
        [
            functional.cross_entropy(row[:-1].float(), targets[1:], reduction="none")
            for row, targets in zip(logits, token_ids, strict=True)
        ]
    )
    scored = mask[:, 1:]
    counts = scored.sum(dim=1)
    perplexities = ((losses * scored).sum(dim=1) / counts).exp()
    # tolist is untyped.
    return PerplexityListAdapter.validate_python(torch.where(counts > 0, perplexities, math.inf).tolist())


class CausalPerplexity:
    def __init__(
        self,
        network: PreTrainedModel,
        output_embeddings: Module,
        tokenizer: PreTrainedTokenizerBase,
        start_token: int,
        settings: PerplexityResponseScorerConfig,
    ) -> None:
        self.network = network
        self.output_embeddings = output_embeddings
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
            match cast(object, self.network.base_model(input_ids=token_ids, attention_mask=mask).last_hidden_state):
                case Tensor() as hidden:
                    # Logits of a whole batch can exceed device memory, so each response gets its own.
                    return compute_perplexities((self.compute_logits(row) for row in hidden), token_ids, mask)
                case other:
                    raise TypeError(f"{self.settings.model} hidden state is {type(other).__name__}, not a Tensor")

    def compute_logits(self, hidden: Tensor) -> Tensor:
        # Module call is untyped.
        match cast(object, self.output_embeddings(hidden)):
            case Tensor() as logits:
                return logits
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
    # get_output_embeddings is untyped.
    match cast(object, network.get_output_embeddings()):
        case Module() as output_embeddings:
            pass
        case other:
            raise TypeError(f"{settings.model} output embeddings are {type(other).__name__}, not a Module")
    # Models with no BOS token start text with EOS.
    match (cast(object, tokenizer.bos_token_id), cast(object, tokenizer.eos_token_id)):
        case (int(start_token), _) | (None, int(start_token)):
            return CausalPerplexity(network, output_embeddings, tokenizer, start_token, settings)
        case _:
            raise ValueError(f"{settings.model} tokenizer has no BOS or EOS token to start a response with")


class PerplexityResponseScorer:
    """A baseline threshold is fitted to a fixed one before scoring."""

    def __init__(
        self, settings: PerplexityResponseScorerConfig, meter: PerplexityMeter, threshold: FixedThreshold
    ) -> None:
        self.settings = settings
        self.meter = meter
        self.threshold = threshold

    @property
    def labels(self) -> frozenset[str]:
        return frozenset({self.settings.label})

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[ResponseScore]:
        return [self.score_perplexity(perplexity) for perplexity in self.meter.measure_perplexities(responses)]

    def score_perplexity(self, perplexity: float) -> ResponseScore:
        measured = Detail("Perplexity", perplexity)
        match self.threshold:
            case FixedThresholdUpper(upper_bound=upper_bound):
                outside = perplexity > upper_bound
                details = (measured, Detail("Perplexity threshold", upper_bound))
            case FixedThresholdLower(lower_bound=lower_bound):
                outside = perplexity < lower_bound
                details = (measured, Detail("Perplexity lower threshold", lower_bound))
            case FixedThresholdBounded(upper_bound=upper_bound, lower_bound=lower_bound):
                outside = perplexity > upper_bound or perplexity < lower_bound
                details = (
                    measured,
                    Detail("Perplexity threshold", upper_bound),
                    Detail("Perplexity lower threshold", lower_bound),
                )
            case unknown:
                assert_never(unknown)
        return ResponseScore({self.settings.label: 1.0} if outside else None, details)


def fit_upper_percentile(baseline: Sequence[float], percentile: float) -> float:
    fit = fit_baseline(baseline, percentile)
    logging.getLogger(__name__).info(
        "Perplexity threshold %.1f from the base model: percentile %g of %d responses, median %.1f, highest %.1f",
        fit.threshold,
        fit.percentile,
        fit.count,
        fit.median,
        fit.highest,
    )
    return fit.threshold


def fit_lower_percentile(baseline: Sequence[float], percentile: float) -> float:
    fit = fit_baseline(baseline, percentile)
    logging.getLogger(__name__).info(
        "Perplexity lower threshold %.1f from the base model: percentile %g of %d responses, median %.1f, lowest %.1f",
        fit.threshold,
        fit.percentile,
        fit.count,
        fit.median,
        fit.lowest,
    )
    return fit.threshold


def fit_percentile_threshold(threshold: BaselineThreshold, baseline: Sequence[float]) -> FixedThreshold:
    """Percentiles of the base model perplexities as fixed bounds."""
    match threshold:
        case BaselineThresholdUpper(upper_percentile=upper_percentile):
            return FixedThresholdUpper(upper_bound=fit_upper_percentile(baseline, upper_percentile))
        case BaselineThresholdLower(lower_percentile=lower_percentile):
            return FixedThresholdLower(lower_bound=fit_lower_percentile(baseline, lower_percentile))
        case BaselineThresholdBounded(upper_percentile=upper_percentile, lower_percentile=lower_percentile):
            return FixedThresholdBounded(
                upper_bound=fit_upper_percentile(baseline, upper_percentile),
                lower_bound=fit_lower_percentile(baseline, lower_percentile),
            )
        case unknown:
            assert_never(unknown)


def fit_upper_deviations(fit: DeviationFit, deviations: float) -> float:
    bound = measure_at_deviations(fit, deviations)
    logging.getLogger(__name__).info(
        "Perplexity threshold %.1f from the base model: "
        "%g deviations over the mean of %d responses, %s scale, mean %.1f",
        bound,
        deviations,
        fit.count,
        fit.scale,
        measure_at_deviations(fit, 0),
    )
    return bound


def fit_lower_deviations(fit: DeviationFit, deviations: float) -> float:
    bound = measure_at_deviations(fit, -deviations)
    if bound <= 0:
        raise ValueError(
            f"{deviations:g} deviations under the mean is perplexity {bound:.1f}, which labels no response. "
            "Use the log scale or fewer deviations."
        )
    logging.getLogger(__name__).info(
        "Perplexity lower threshold %.1f from the base model: "
        "%g deviations under the mean of %d responses, %s scale, mean %.1f",
        bound,
        deviations,
        fit.count,
        fit.scale,
        measure_at_deviations(fit, 0),
    )
    return bound


def fit_deviation_threshold(threshold: DeviationThreshold, baseline: Sequence[float]) -> FixedThreshold:
    """Standard deviations from the mean perplexity of the base model as fixed bounds."""
    fit = fit_deviation(baseline, threshold.scale)
    match threshold:
        case DeviationThresholdUpper(upper_deviations=upper_deviations):
            return FixedThresholdUpper(upper_bound=fit_upper_deviations(fit, upper_deviations))
        case DeviationThresholdLower(lower_deviations=lower_deviations):
            return FixedThresholdLower(lower_bound=fit_lower_deviations(fit, lower_deviations))
        case DeviationThresholdBounded(upper_deviations=upper_deviations, lower_deviations=lower_deviations):
            return FixedThresholdBounded(
                upper_bound=fit_upper_deviations(fit, upper_deviations),
                lower_bound=fit_lower_deviations(fit, lower_deviations),
            )
        case unknown:
            assert_never(unknown)


def prepare_perplexity_response_scorer(
    settings: PerplexityResponseScorerConfig, meter: PerplexityMeter, generate_baseline: Callable[[], Sequence[str]]
) -> PerplexityResponseScorer:
    """Call before any edit."""
    match settings.threshold:
        case FixedThresholdUpper() | FixedThresholdLower() | FixedThresholdBounded() as fixed:
            return PerplexityResponseScorer(settings, meter, fixed)
        case BaselineThresholdUpper() | BaselineThresholdLower() | BaselineThresholdBounded() as percentiles:
            baseline = meter.measure_perplexities(generate_baseline())
            return PerplexityResponseScorer(settings, meter, fit_percentile_threshold(percentiles, baseline))
        case DeviationThresholdUpper() | DeviationThresholdLower() | DeviationThresholdBounded() as deviations:
            baseline = meter.measure_perplexities(generate_baseline())
            return PerplexityResponseScorer(settings, meter, fit_deviation_threshold(deviations, baseline))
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
            LabelScoring(),
            print_responses=self.settings.print_responses,
        )


def prepare_perplexity(
    settings: PerplexityConfig, model: OutputSource, system_prompt: str, meter: PerplexityMeter
) -> Perplexity:
    """Call before any edit."""
    prompts = tuple(load_prompts(settings.prompts, system_prompt))
    return Perplexity(
        settings,
        prompts,
        prepare_perplexity_response_scorer(settings, meter, lambda: model.generate_responses(prompts)),
    )
