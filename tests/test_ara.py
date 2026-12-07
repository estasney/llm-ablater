from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import optuna
import pytest
import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import Tensor
from torch.nn import Linear

from llm_ablater.method import EditSite, LayerModuleIO, ModuleIO
from llm_ablater.methods.ara import (
    Ara,
    AraConfig,
    AraParameters,
    compute_ara_loss,
    compute_mean_knn_distances,
    prepare_ara,
)
from llm_ablater.model import LoraSite
from llm_ablater.prompts import JsonlPromptSet, Prompt, TextPromptSet
from llm_ablater.quantization import NoQuantization


@dataclass
class FakeSite:
    weight: Tensor
    bias: Tensor | None = None
    writes: list[tuple[Tensor, Tensor]] = field(default_factory=list)

    @property
    def device(self) -> torch.device:
        return self.weight.device

    def read_base_weight(self) -> Tensor:
        return self.weight

    def read_base_bias(self) -> Tensor | None:
        return self.bias

    def write_factors(self, lora_a: Tensor, lora_b: Tensor) -> None:
        self.writes.append((lora_a, lora_b))


@dataclass
class FakeEditable:
    sites: list[dict[str, list[FakeSite]]]
    lora_rank: int = 2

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
class FakeModuleIOSource:
    """Gives each layer one attention matrix with 4 inputs and 3 outputs. Records how many prompts it read."""

    layers: int
    calls: list[int] = field(default_factory=list)

    def collect_module_io(self, prompts: Sequence[Prompt]) -> list[LayerModuleIO]:
        self.calls.append(len(prompts))
        return [
            {"attn.o_proj": {0: ModuleIO(torch.ones(len(prompts), 4), torch.ones(len(prompts), 3))}}
            for _ in range(self.layers)
        ]


def config(prompt_files: tuple[Path, Path], **changes: object) -> AraConfig:
    good, bad = prompt_files
    return AraConfig(good_prompts=TextPromptSet(source=good), bad_prompts=JsonlPromptSet(source=bad)).model_copy(
        update=changes
    )


def parameters(start: int = 0, end: int = 1) -> AraParameters:
    return AraParameters(
        start_layer_index=start,
        end_layer_index=end,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=1.0,
        overcorrect_relative_weight=0.5,
        neighbor_count=2,
    )


def build_module_io(weight: Tensor, bias: Tensor | None, prompts: int, offset: float) -> ModuleIO:
    inputs = torch.randn(prompts, weight.shape[1]) + offset
    outputs = inputs @ weight.T
    return ModuleIO(inputs, outputs if bias is None else outputs + bias)


def build_ara(
    prompt_files: tuple[Path, Path], weight: Tensor, bias: Tensor | None, layers: int, **changes: object
) -> Ara:
    """Good inputs near 0, bad near 3, with base matrix outputs."""
    torch.manual_seed(0)
    good = [{"attn.o_proj": {0: build_module_io(weight, bias, 6, 0.0)}} for _ in range(layers)]
    bad = [{"attn.o_proj": {0: build_module_io(weight, bias, 6, 3.0)}} for _ in range(layers)]
    return Ara(config(prompt_files, **changes), good, bad, 6, 6, seed=0)


def compute_edited_loss(ara: Ara, site: FakeSite, edit: Tensor, chosen: AraParameters, *, preserve: bool) -> float:
    """Layer 0 loss with the dense edited weight, computed the plain way."""
    edited = site.weight + edit
    if preserve:
        edited = torch.nn.functional.normalize(edited, dim=1) * site.weight.pow(2).sum(dim=1, keepdim=True).sqrt()
    good, bad = ara.good_module_io[0]["attn.o_proj"][0], ara.bad_module_io[0]["attn.o_proj"][0]
    bias = torch.zeros(edited.shape[0]) if site.bias is None else site.bias
    return compute_ara_loss(
        good.outputs, bad.outputs, good.inputs @ edited.T + bias, bad.inputs @ edited.T + bias, chosen
    ).item()


def test_knn_distance_is_the_mean_over_the_nearest_rows() -> None:
    """
    Arrange: point at 0. Points at 1, 2, 5.
    Act: mean distance to the 2 nearest.
    Assert: it is 1.5.
    """
    distances = compute_mean_knn_distances(torch.zeros(1, 1), torch.tensor([[1.0], [-2.0], [5.0]]), 2)

    assert distances.tolist() == [1.5]


def test_loss_without_change_is_only_the_steering_term() -> None:
    """
    Arrange: good output 0, bad 1. One dimension, two prompts each.
    Act: loss with unchanged outputs.
    Assert: preserve and push add zero. Loss is the pull of 1.
    """
    good, bad = torch.zeros(2, 1), torch.ones(2, 1)

    loss = compute_ara_loss(good, bad, good, bad, parameters())

    assert loss.item() == pytest.approx(1.0), f"Got {loss.item()}."


@pytest.mark.parametrize(("preserve", "with_bias"), [(False, False), (True, False), (False, True), (True, True)])
def test_fit_lowers_the_loss_of_the_dense_edit(
    prompt_files: tuple[Path, Path], *, preserve: bool, with_bias: bool
) -> None:
    """
    Arrange: one matrix, good and bad records. Bias and row normalization on and off.
    Act: apply ARA.
    Assert: factors have adapter rank. Dense edit loss is below no edit.
    """
    torch.manual_seed(1)
    site = FakeSite(torch.randn(3, 4), torch.randn(3) if with_bias else None)
    ara = build_ara(prompt_files, site.weight, site.bias, 1, preserve_row_magnitudes=preserve, n_optimization_steps=2)
    chosen = parameters()

    ara.apply_parameters(FakeEditable([{"attn.o_proj": [site]}]), chosen)

    lora_a, lora_b = site.writes[0]
    before = compute_edited_loss(ara, site, torch.zeros(3, 4), chosen, preserve=preserve)
    after = compute_edited_loss(ara, site, lora_b @ lora_a, chosen, preserve=preserve)
    assert (lora_a.shape, lora_b.shape) == ((2, 4), (3, 2)), f"Got {lora_a.shape} and {lora_b.shape}."
    assert after < before, f"Expected a lower loss, got {after} from {before}."
    assert not lora_a.requires_grad, "Expected detached factors."


def test_apply_edits_only_the_layer_range_and_repeats_with_the_seed(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: three layers, one matrix each.
    Act: apply [1, 3) twice, fresh sites.
    Assert: layer 0 has no edit, layers 1 and 2 do. Both runs write the same factors.
    """
    weight = torch.randn(3, 4)
    ara = build_ara(prompt_files, weight, None, 3, n_optimization_steps=1)
    runs = [[{"attn.o_proj": [FakeSite(weight)]} for _ in range(3)] for _ in range(2)]

    for sites in runs:
        ara.apply_parameters(FakeEditable(sites), parameters(1, 3))

    first, second = ([layer["attn.o_proj"][0].writes for layer in sites] for sites in runs)
    factors = [
        torch.equal(factor, again)
        for writes, repeated in zip(first, second, strict=True)
        for pair, repeated_pair in zip(writes, repeated, strict=True)
        for factor, again in zip(pair, repeated_pair, strict=True)
    ]
    assert [len(writes) for writes in first] == [0, 1, 1], f"Got {first}."
    assert len(factors) == 4, f"Got {factors}."
    assert all(factors), "Expected the seed to fix the factors."


def test_apply_runs_inside_inference_mode(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: records and site made in inference mode, as the study makes them.
    Act: apply in inference mode.
    Assert: an edit is written.
    """
    with torch.inference_mode():
        site = FakeSite(torch.randn(3, 4))
        ara = build_ara(prompt_files, site.weight, None, 1, n_optimization_steps=1)
        ara.apply_parameters(FakeEditable([{"attn.o_proj": [site]}]), parameters())

    assert len(site.writes) == 1


def test_suggest_keeps_the_layer_range_non_empty_and_neighbors_below_the_prompt_counts(
    prompt_files: tuple[Path, Path],
) -> None:
    """
    Arrange: 3 good, 4 bad prompts. 5 layers.
    Act: suggest 30 random trials.
    Assert: start < end in [0, 5]. neighbor_count in [1, 3].
    """
    ara = Ara(config(prompt_files), [], [], 3, 4, seed=0)
    model = FakeEditable([{"attn.o_proj": []} for _ in range(5)])
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))

    suggested = [ara.suggest_parameters(study.ask(), model) for _ in range(30)]

    assert all(0 <= item.start_layer_index <= 2 and 3 <= item.end_layer_index <= 5 for item in suggested)
    assert {item.neighbor_count for item in suggested} <= {1, 2, 3}, f"Got {suggested}."
    assert all(0.0001 <= item.steer_bad_behavior_weight <= 1 for item in suggested)
    assert ara.lora_rank == 50
    assert ara.parameters_type is AraParameters


def test_prepare_reads_both_prompt_sets(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: module I/O source, two layers.
    Act: prepare.
    Assert: reads 3 good and 4 bad. Keeps counts and records.
    """
    source = FakeModuleIOSource(layers=2)

    ara = prepare_ara(config(prompt_files), source, "system", seed=0)

    assert source.calls == [3, 4], f"Got {source.calls}."
    assert (ara.good_prompt_count, ara.bad_prompt_count) == (3, 4)
    assert ara.bad_module_io[1]["attn.o_proj"][0].inputs.shape == (4, 4)


def build_lora_site(*, bias: bool) -> tuple[Linear, LoraSite]:
    base = Linear(4, 3, bias=bias).to(torch.float16)
    return base, LoraSite(
        LoraLinear(base, "default", LoraConfig(r=1, lora_alpha=1), r=1, lora_alpha=1), NoQuantization()
    )


def test_lora_site_reads_the_base_bias_in_float32() -> None:
    """
    Arrange: half-precision linear with bias, under LoRA.
    Act: read bias.
    Assert: bias in float32.
    """
    base, site = build_lora_site(bias=True)

    match site.read_base_bias():
        case Tensor() as read:
            assert read.dtype == torch.float32
            assert torch.equal(read, base.bias.float())
        case None:
            raise AssertionError("Expected a bias.")


def test_lora_site_reads_no_bias_as_none() -> None:
    """
    Arrange: linear without bias, under LoRA.
    Act: read bias.
    Assert: None.
    """
    _, site = build_lora_site(bias=False)

    assert site.read_base_bias() is None
