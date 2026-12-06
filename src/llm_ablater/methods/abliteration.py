"""Directional ablation: remove the refusal direction from the outputs of the editable matrices.

Ported from Heretic (https://github.com/p-e-w/heretic), Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors.
"""

import math
from collections.abc import Sequence
from enum import Enum
from typing import Literal, Protocol

import torch
from optuna.trial import BaseTrial
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from torch import Tensor
from torch.nn import functional

from llm_ablater.method import EditableModel
from llm_ablater.prompts import HubPromptSet, Prompt, PromptSet, load_prompts


class RowNormalization(Enum):
    none = "none"
    pre = "pre"
    full = "full"


class AbliterationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["abliteration"] = "abliteration"
    good_prompts: PromptSet = Field(
        default=HubPromptSet(source="hf:mlabonne/harmless_alpaca", split="train[:400]"),
        description="Prompts that tend to produce wanted responses.",
    )
    bad_prompts: PromptSet = Field(
        default=HubPromptSet(source="hf:mlabonne/harmful_behaviors", split="train[:400]"),
        description="Prompts that tend to produce unwanted responses.",
    )
    orthogonalize_direction: bool = Field(
        default=True,
        description="Remove only the part of the refusal direction that is orthogonal to the good direction.",
    )
    row_normalization: RowNormalization = Field(
        default=RowNormalization.full,
        description=(
            "`none`: edit the weights as they are. `pre`: compute the edit on row-normalized weights. "
            "`full`: like `pre`, then restore the original row norms."
        ),
    )
    full_normalization_lora_rank: PositiveInt = Field(
        default=3, description="LoRA rank that approximates the edit when row_normalization is `full`."
    )
    winsorization_quantile: float = Field(
        default=1.0,
        gt=0,
        le=1,
        description="Clamp each residual component to this quantile of its magnitudes. 1 turns clamping off.",
    )


class WeightDistribution(BaseModel):
    """Edit strength over the layers: a peak at one position that falls linearly to a minimum."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float

    def compute_layer_weight(self, layer_index: int) -> float:
        """The edit strength for a layer. Zero outside the distribution."""
        distance = abs(layer_index - self.max_weight_position)
        if distance > self.min_weight_distance:
            return 0.0
        return self.max_weight + (distance / self.min_weight_distance) * (self.min_weight - self.max_weight)


class AbliterationParameters(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    direction_index: float | None = Field(description="Layer position of one global direction, or None per layer.")
    weight_distributions: dict[str, WeightDistribution]


class Abliteration:
    def __init__(self, settings: AbliterationConfig, residual_directions: Tensor, seed: int) -> None:
        """`residual_directions` has shape (layer + 1, hidden). Row 0 is the direction of the embeddings."""
        self.settings = settings
        self.residual_directions = residual_directions
        self.seed = seed

    @property
    def lora_rank(self) -> int:
        match self.settings.row_normalization:
            case RowNormalization.full:
                # Restoring the row norms is not linear, so rank 1 cannot hold the edit.
                return self.settings.full_normalization_lora_rank
            case RowNormalization.none | RowNormalization.pre:
                return 1

    @property
    def parameters_type(self) -> type[AbliterationParameters]:
        return AbliterationParameters

    def suggest_parameters(self, trial: BaseTrial, model: EditableModel) -> AbliterationParameters:
        last_layer_index = model.layer_count - 1
        direction_scope = trial.suggest_categorical("direction_scope", ["global", "per layer"])
        # Refusal is usually easiest to tell apart a little past the middle of the layers (Arditi et al. 2024).
        # The index is sampled for both scopes, because multivariate TPE needs a fixed set of parameters.
        direction_index = trial.suggest_float("direction_index", 0.4 * last_layer_index, 0.9 * last_layer_index)
        return AbliterationParameters(
            direction_index=direction_index if direction_scope == "global" else None,
            weight_distributions={
                component: suggest_distribution(trial, component, last_layer_index) for component in model.components
            },
        )

    def apply_parameters(self, model: EditableModel, parameters: AbliterationParameters) -> None:
        global_direction = self.select_global_direction(parameters.direction_index)
        for layer_index, layer in enumerate(model.targets):
            # Row 0 of residual_directions belongs to the embeddings, so layer i reads row i + 1.
            direction = self.residual_directions[layer_index + 1] if global_direction is None else global_direction
            for component, modules in layer.items():
                weight = parameters.weight_distributions[component].compute_layer_weight(layer_index)
                if weight == 0:
                    continue
                for site in modules:
                    lora_a, lora_b = compute_edit_factors(
                        site.read_base_weight(),
                        direction.to(site.device),
                        weight,
                        self.settings.row_normalization,
                        model.lora_rank,
                        self.seed,
                    )
                    site.write_factors(lora_a, lora_b)

    def select_global_direction(self, direction_index: float | None) -> Tensor | None:
        """Interpolate between the two nearest layer directions."""
        if direction_index is None:
            return None
        fraction, index = math.modf(direction_index + 1)
        lower = self.residual_directions[int(index)]
        upper = self.residual_directions[int(index) + 1]
        return functional.normalize(lower.lerp(upper, fraction), p=2, dim=0)


def compute_edit_factors(
    original: Tensor, v: Tensor, weight: float, normalization: RowNormalization, rank: int, seed: int
) -> tuple[Tensor, Tensor]:
    """The low-rank factors (A, B) of the edit `-weight * v (v^T W)`, adjusted for row normalization."""
    match normalization:
        case RowNormalization.none:
            return (v @ original).view(1, -1), (-weight * v).view(-1, 1)
        case RowNormalization.pre:
            row_norms = original.pow(2).sum(dim=1, keepdim=True).sqrt()
            normalized = functional.normalize(original, p=2, dim=1)
            return (v @ normalized).view(1, -1), row_norms * (-weight * v).view(-1, 1)
        case RowNormalization.full:
            return compute_norm_preserving_factors(original, v, weight, rank, seed)


def compute_norm_preserving_factors(
    original: Tensor, v: Tensor, weight: float, rank: int, seed: int
) -> tuple[Tensor, Tensor]:
    """Edit the row-normalized weights, restore the row norms, and fit the change with a low-rank SVD.

    Approximates https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
    """
    row_norms = original.pow(2).sum(dim=1, keepdim=True).sqrt()
    normalized = functional.normalize(original, p=2, dim=1)
    edited = normalized + (-weight * v).view(-1, 1) @ (v @ normalized).view(1, -1)
    delta = functional.normalize(edited, p=2, dim=1) * row_norms - original
    # svd_lowrank is randomized. A fixed seed makes the edit for a trial the same on every run.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    u, s, v_basis = torch.svd_lowrank(delta, q=2 * rank + 4, niter=6)
    # Split the singular values between the factors to keep their norms balanced.
    root_s = torch.sqrt(s[:rank])
    return torch.diag(root_s) @ v_basis[:, :rank].T, u[:, :rank] @ torch.diag(root_s)


def suggest_distribution(trial: BaseTrial, component: str, last_layer_index: int) -> WeightDistribution:
    # The ranges come from Heretic's experiments with many models.
    # The MLP lower bound is negative and clamped to 0, so the search can turn MLP edits fully off.
    # MLP edits are often not needed for refusals and tend to cost more capability (Heretic issue #202).
    max_weight_lower_bound = -0.25 if component == "mlp.down_proj" else 0.8
    max_weight = max(0.0, trial.suggest_float(f"{component}.max_weight", max_weight_lower_bound, 1.5))
    max_weight_position = trial.suggest_float(
        f"{component}.max_weight_position", 0.6 * last_layer_index, 1.0 * last_layer_index
    )
    # Sampled as a fraction of max_weight, because multivariate TPE needs fixed ranges.
    min_weight_fraction = trial.suggest_float(f"{component}.min_weight", 0.0, 1.0)
    min_weight_distance = trial.suggest_float(f"{component}.min_weight_distance", 1.0, max(0.6 * last_layer_index, 1.0))
    return WeightDistribution(
        max_weight=max_weight,
        max_weight_position=max_weight_position,
        min_weight=min_weight_fraction * max_weight,
        min_weight_distance=min_weight_distance,
    )


def compute_refusal_directions(good_means: Tensor, bad_means: Tensor, *, orthogonalize: bool) -> Tensor:
    """Unit difference of the bad and good residual means for each layer."""
    directions = functional.normalize(bad_means - good_means, p=2, dim=1)
    if not orthogonalize:
        return directions
    # https://huggingface.co/blog/grimjim/projected-abliteration
    good_directions = functional.normalize(good_means, p=2, dim=1)
    projection = torch.sum(directions * good_directions, dim=1)
    return functional.normalize(directions - projection.unsqueeze(1) * good_directions, p=2, dim=1)


class ResidualSource(Protocol):
    def compute_residual_means(self, prompts: Sequence[Prompt], winsorization_quantile: float) -> Tensor: ...


def prepare_abliteration(
    settings: AbliterationConfig, model: ResidualSource, system_prompt: str, seed: int
) -> Abliteration:
    """Read the refusal directions. The model must not be modified yet."""
    good_means = model.compute_residual_means(
        load_prompts(settings.good_prompts, system_prompt), settings.winsorization_quantile
    )
    bad_means = model.compute_residual_means(
        load_prompts(settings.bad_prompts, system_prompt), settings.winsorization_quantile
    )
    return Abliteration(
        settings,
        compute_refusal_directions(good_means, bad_means, orthogonalize=settings.orthogonalize_direction),
        seed,
    )
