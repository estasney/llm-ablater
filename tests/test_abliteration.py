from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
from optuna.trial import FixedTrial
from torch import Tensor
from torch.nn import functional

from llm_ablater.method import EditSite
from llm_ablater.methods.abliteration import (
    Abliteration,
    AbliterationConfig,
    AbliterationParameters,
    RowNormalization,
    WeightDistribution,
    compute_edit_factors,
    compute_refusal_directions,
    prepare_abliteration,
)
from llm_ablater.prompts import JsonlPromptSet, Prompt, TextPromptSet


@dataclass
class FakeSite:
    weight: Tensor
    writes: list[tuple[Tensor, Tensor]] = field(default_factory=list)

    @property
    def device(self) -> torch.device:
        return self.weight.device

    def read_base_weight(self) -> Tensor:
        return self.weight

    def write_factors(self, lora_a: Tensor, lora_b: Tensor) -> None:
        self.writes.append((lora_a, lora_b))


@dataclass
class FakeEditable:
    sites: list[dict[str, list[FakeSite]]]
    lora_rank: int = 1

    @property
    def layer_count(self) -> int:
        return len(self.sites)

    @property
    def components(self) -> list[str]:
        return sorted({component for layer in self.sites for component in layer})

    @property
    def targets(self) -> Sequence[Mapping[str, Sequence[EditSite]]]:
        return self.sites


@dataclass
class FakeResiduals:
    """The good file has 3 prompts with residual mean e0. The bad file has 4 with mean e0 + e1."""

    calls: list[int] = field(default_factory=list)

    def compute_residual_means(self, prompts: Sequence[Prompt], winsorization_quantile: float) -> Tensor:
        self.calls.append(len(prompts))
        mean = torch.tensor([1.0, 1.0, 0.0]) if len(prompts) == 4 else torch.tensor([1.0, 0.0, 0.0])
        return mean.expand(4, 3).clone()


def config(
    prompt_files: tuple[Path, Path], normalization: RowNormalization = RowNormalization.none
) -> AbliterationConfig:
    good, bad = prompt_files
    return AbliterationConfig(
        good_prompts=TextPromptSet(source=good),
        bad_prompts=JsonlPromptSet(source=bad),
        row_normalization=normalization,
    )


def test_directions_are_unit_vectors_orthogonal_to_the_good_mean() -> None:
    """
    Arrange: random good and bad means for three layers.
    Act: compute the refusal directions with and without orthogonalization.
    Assert: all directions have unit norm, and orthogonalized directions have no part along the good mean.
    """
    torch.manual_seed(0)
    good, bad = torch.randn(3, 8), torch.randn(3, 8)

    plain = compute_refusal_directions(good, bad, orthogonalize=False)
    projected = compute_refusal_directions(good, bad, orthogonalize=True)
    along_good = (projected * functional.normalize(good, dim=1)).sum(dim=1)

    assert torch.allclose(plain.pow(2).sum(dim=1).sqrt(), torch.ones(3)), "Expected unit directions."
    assert torch.allclose(projected.pow(2).sum(dim=1).sqrt(), torch.ones(3)), "Expected unit projected directions."
    assert torch.allclose(along_good, torch.zeros(3), atol=1e-6), f"Expected no part along good, got {along_good}."


@pytest.mark.parametrize(("layer", "expected"), [(5, 1.0), (7, 0.6), (9, 0.2), (10, 0.0)])
def test_weight_falls_linearly_from_the_peak_to_zero_outside(layer: int, expected: float) -> None:
    """
    Arrange: a peak of 1 at layer 5 that falls to 0.2 at distance 4.
    Act: read the weight at a layer.
    Assert: the weight is linear inside the distance and zero outside it.
    """
    distribution = WeightDistribution(max_weight=1.0, max_weight_position=5, min_weight=0.2, min_weight_distance=4)

    assert distribution.compute_layer_weight(layer) == pytest.approx(expected), f"Layer {layer} weight is wrong."


def test_plain_edit_removes_the_direction_from_the_outputs() -> None:
    """
    Arrange: a random weight and a unit direction.
    Act: compute the edit at weight 1 without row normalization.
    Assert: the edited weight has no output along the direction.
    """
    torch.manual_seed(0)
    original = torch.randn(6, 4)
    v = functional.normalize(torch.randn(6), dim=0)

    lora_a, lora_b = compute_edit_factors(original, v, 1.0, RowNormalization.none, 1, 0)

    assert torch.allclose(v @ (original + lora_b @ lora_a), torch.zeros(4), atol=1e-6), "Expected no part along v."


def test_pre_normalization_scales_the_edit_by_the_row_norms() -> None:
    """
    Arrange: a weight with rows of different norms.
    Act: compute the edit with `pre` normalization.
    Assert: the edit equals the plain edit of the normalized weight, scaled back by each row norm.
    """
    torch.manual_seed(0)
    original = torch.randn(6, 4) * torch.arange(1, 7).unsqueeze(1)
    v = functional.normalize(torch.randn(6), dim=0)
    normalized = functional.normalize(original, dim=1)

    lora_a, lora_b = compute_edit_factors(original, v, 0.5, RowNormalization.pre, 1, 0)

    expected = original.pow(2).sum(dim=1, keepdim=True).sqrt() * (-0.5 * torch.outer(v, v @ normalized))
    assert torch.allclose(lora_b @ lora_a, expected, atol=1e-5), "Expected the row-scaled edit."


def test_full_normalization_keeps_row_norms_at_full_rank() -> None:
    """
    Arrange: a random weight and a direction, with a rank that holds the whole change.
    Act: compute the edit with `full` normalization.
    Assert: the edited rows keep their norms, and the same seed gives the same factors.
    """
    torch.manual_seed(0)
    original = torch.randn(6, 4)
    v = functional.normalize(torch.randn(6), dim=0)

    lora_a, lora_b = compute_edit_factors(original, v, 1.0, RowNormalization.full, 4, 7)
    again_a, _ = compute_edit_factors(original, v, 1.0, RowNormalization.full, 4, 7)
    edited = original + lora_b @ lora_a

    assert torch.allclose(edited.pow(2).sum(dim=1).sqrt(), original.pow(2).sum(dim=1).sqrt(), atol=1e-4), (
        "Expected the row norms to stay."
    )
    assert not torch.allclose(edited, original), "Expected the weight to change."
    assert torch.equal(lora_a, again_a), "Expected the seed to fix the factors."


@pytest.mark.parametrize(
    ("normalization", "rank"), [(RowNormalization.none, 1), (RowNormalization.pre, 1), (RowNormalization.full, 3)]
)
def test_rank_depends_on_normalization(
    prompt_files: tuple[Path, Path], normalization: RowNormalization, rank: int
) -> None:
    """
    Arrange: an abliteration for each row normalization.
    Act: read its adapter rank.
    Assert: only full normalization needs more than rank 1.
    """
    method = Abliteration(config(prompt_files, normalization), torch.zeros(3, 3), seed=0)

    assert method.lora_rank == rank
    assert method.parameters_type is AbliterationParameters


def test_prepare_reads_both_prompt_sets(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: a residual source where bad prompts add e1 to the good mean e0.
    Act: prepare an abliteration without orthogonalization.
    Assert: every layer direction is e1, and both prompt sets were read.
    """
    source = FakeResiduals()
    settings = config(prompt_files).model_copy(update={"orthogonalize_direction": False})

    method = prepare_abliteration(settings, source, "system", seed=0)

    assert torch.allclose(method.residual_directions, torch.tensor([[0.0, 1.0, 0.0]] * 4)), "Expected e1."
    assert source.calls == [3, 4], f"Expected 3 good and 4 bad prompts, got {source.calls}."


def test_apply_writes_only_layers_with_weight_and_uses_the_global_direction(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: three layers, a global direction between layer rows, and attention weighted only at layer 1.
    Act: apply the parameters.
    Assert: only the layer 1 attention site gets an edit, made with the interpolated direction.
    """
    directions = functional.normalize(torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]), dim=1)
    model = FakeEditable(
        [{"attn.o_proj": [FakeSite(torch.eye(2))], "mlp.down_proj": [FakeSite(torch.eye(2))]} for _ in range(3)]
    )
    parameters = AbliterationParameters(
        direction_index=0.5,
        weight_distributions={
            "attn.o_proj": WeightDistribution(
                max_weight=1.0, max_weight_position=1, min_weight=1.0, min_weight_distance=0.5
            ),
            "mlp.down_proj": WeightDistribution(
                max_weight=0.0, max_weight_position=1, min_weight=0.0, min_weight_distance=2
            ),
        },
    )

    Abliteration(config(prompt_files), directions, seed=0).apply_parameters(model, parameters)

    written = [
        (index, component)
        for index, layer in enumerate(model.sites)
        for component, sites in layer.items()
        if sites[0].writes
    ]
    lora_a, lora_b = model.sites[1]["attn.o_proj"][0].writes[0]
    expected = functional.normalize(torch.tensor([1.0, 1.0]), dim=0)
    assert written == [(1, "attn.o_proj")], f"Expected one edit, got {written}."
    assert torch.allclose(lora_b.flatten(), -expected, atol=1e-6), f"Expected the midpoint direction, got {lora_b}."
    assert torch.allclose(lora_a.flatten(), expected, atol=1e-6), f"Expected v^T W with W = I, got {lora_a}."


def test_suggest_clamps_the_mlp_weight_and_maps_per_layer_scope(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: fixed trial values with a negative MLP peak and the per-layer scope.
    Act: suggest parameters for a model with eleven layers.
    Assert: the MLP peak is clamped to 0, the direction index is None, and min_weight is a fraction of the peak.
    """
    values: dict[str, float | str] = {"direction_scope": "per layer", "direction_index": 6.0}
    for component, peak in (("attn.o_proj", 1.2), ("mlp.down_proj", -0.1)):
        values |= {
            f"{component}.max_weight": peak,
            f"{component}.max_weight_position": 8.0,
            f"{component}.min_weight": 0.5,
            f"{component}.min_weight_distance": 3.0,
        }
    model = FakeEditable([{"attn.o_proj": [], "mlp.down_proj": []} for _ in range(11)])

    parameters = Abliteration(config(prompt_files), torch.zeros(12, 2), seed=0).suggest_parameters(
        FixedTrial(values), model
    )

    assert parameters.direction_index is None, "Expected per-layer directions."
    assert parameters.weight_distributions["mlp.down_proj"].max_weight == 0.0, "Expected the MLP peak clamped to 0."
    assert parameters.weight_distributions["attn.o_proj"].min_weight == pytest.approx(0.6), "Expected 0.5 of 1.2."
