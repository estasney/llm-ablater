"""Arbitrary-Rank Ablation. Fits a LoRA edit per matrix that moves bad-prompt outputs toward good-prompt outputs.

Ported from Heretic (https://github.com/p-e-w/heretic), Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors.
Method: https://github.com/p-e-w/heretic/pull/211
"""

import logging
import math
from collections.abc import Sequence
from typing import Literal, Protocol, cast

import torch
from optuna.trial import BaseTrial
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from torch import Tensor
from torch.optim import LBFGS

from llm_ablater.method import EditableModel, EditSite, LayerModuleIO, ModuleIO
from llm_ablater.prompts import Prompt, PromptSet, load_prompts


class AraConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["ara"] = "ara"
    good_prompts: PromptSet = Field(description="Prompts that give wanted responses.")
    bad_prompts: PromptSet = Field(description="Prompts that give unwanted responses.")
    preserve_row_magnitudes: bool = Field(
        default=True,
        description=("Restore original row norms after editing."),
    )
    lora_rank: PositiveInt = Field(
        default=50,
        description="LoRA adapter rank.",
    )
    n_optimization_steps: PositiveInt = Field(default=5, description="Outer L-BFGS steps per matrix.")
    learning_rate: float = Field(default=1.0, description="L-BFGS learning rate.")
    max_iter: PositiveInt = Field(default=20, description="Max inner iterations per L-BFGS step.")
    history_size: PositiveInt = Field(default=10, description="L-BFGS history size.")
    print_loss: bool = Field(default=False, description="Log loss per step.")


class AraParameters(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    start_layer_index: int
    end_layer_index: int = Field(description="Exclusive.")
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int


def compute_mean_knn_distances(a: Tensor, b: Tensor, k: int) -> Tensor:
    """Mean Euclidean distance from each row of `a` to its `k` nearest rows of `b`."""
    nearest, _ = torch.cdist(a, b).topk(k, dim=1, largest=False)
    return nearest.mean(1)


def compute_ara_loss(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    parameters: AraParameters,
) -> Tensor:
    # Good outputs should change little.
    preserve_good_behavior = ((new_good_output - good_output) ** 2).mean()
    # Pull bad outputs toward the old good outputs and push them from the old bad outputs.
    # The overcorrection steers harder and beats complex refusals.
    steer_bad_behavior = (
        compute_mean_knn_distances(new_bad_output, good_output, parameters.neighbor_count).mean()
        + parameters.overcorrect_relative_weight
        * -compute_mean_knn_distances(new_bad_output, bad_output, parameters.neighbor_count).mean()
    )
    return (
        parameters.preserve_good_behavior_weight * preserve_good_behavior
        + parameters.steer_bad_behavior_weight * steer_bad_behavior
    )


class Ara:
    def __init__(
        self,
        settings: AraConfig,
        good_module_io: list[LayerModuleIO],
        bad_module_io: list[LayerModuleIO],
        good_prompt_count: int,
        bad_prompt_count: int,
        seed: int,
    ) -> None:
        self.settings = settings
        self.good_module_io = good_module_io
        self.bad_module_io = bad_module_io
        self.good_prompt_count = good_prompt_count
        self.bad_prompt_count = bad_prompt_count
        self.seed = seed

    @property
    def name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA)"

    @property
    def lora_rank(self) -> int:
        return self.settings.lora_rank

    @property
    def parameters_type(self) -> type[AraParameters]:
        return AraParameters

    def suggest_parameters(self, trial: BaseTrial, model: EditableModel) -> AraParameters:
        layer_count = model.layer_count
        start_layer_index = trial.suggest_int("start_layer_index", 0, layer_count // 2)
        # End is exclusive and starts one above the start range, so the range is never empty.
        end_layer_index = trial.suggest_int("end_layer_index", layer_count // 2 + 1, layer_count)
        preserve_good_behavior_weight = trial.suggest_float("preserve_good_behavior_weight", 0.0, 1.0)
        steer_bad_behavior_weight = trial.suggest_float("steer_bad_behavior_weight", 0.0001, 1.0, log=True)
        overcorrect_relative_weight = trial.suggest_float("overcorrect_relative_weight", 0.0, 1.3)
        # Neighbors are prompt rows, so there are no more neighbors than prompts.
        neighbor_count = trial.suggest_int("neighbor_count", 1, min(15, self.good_prompt_count, self.bad_prompt_count))
        return AraParameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
        )

    def apply_parameters(self, model: EditableModel, parameters: AraParameters) -> None:
        # Zero A and B give zero gradient, so A needs a fresh start.
        # A CPU generator gives the same A on any device and leaves the global RNG alone.
        generator = torch.Generator().manual_seed(self.seed)
        for layer_index in range(parameters.start_layer_index, parameters.end_layer_index):
            for component, sites in model.targets[layer_index].items():
                for module_index, site in enumerate(sites):
                    lora_a, lora_b = self.fit_factors(
                        site,
                        self.good_module_io[layer_index][component][module_index],
                        self.bad_module_io[layer_index][component][module_index],
                        f"{layer_index}/{component}/{module_index}",
                        model.lora_rank,
                        generator,
                        parameters,
                    )
                    site.write_factors(lora_a, lora_b)

    def fit_factors(
        self,
        site: EditSite,
        good: ModuleIO,
        bad: ModuleIO,
        label: str,
        rank: int,
        generator: torch.Generator,
        parameters: AraParameters,
    ) -> tuple[Tensor, Tensor]:
        """Fit with L-BFGS. `label` names the matrix in the loss log."""
        logger = logging.getLogger(__name__)
        # The study runs in inference mode. Autograd needs it off and tensors made outside it.
        with torch.inference_mode(mode=False), torch.no_grad():
            device = site.device
            base_weight = site.read_base_weight().clone()
            # https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
            row_norms = base_weight.pow(2).sum(dim=1).sqrt()
            # Initialize A as PEFT does, from the seeded generator.
            # https://github.com/huggingface/peft/blob/v0.21.2/src/peft/tuners/lora/layer.py#L338
            initial_a = torch.empty(rank, base_weight.shape[1])
            torch.nn.init.kaiming_uniform_(initial_a, a=math.sqrt(5), generator=generator)
            lora_a = initial_a.to(device).requires_grad_()
            lora_b = torch.zeros(base_weight.shape[0], rank, device=device, requires_grad=True)
            good_input = good.inputs.float().to(device).clone()
            good_output = good.outputs.float().to(device).clone()
            bad_input = bad.inputs.float().to(device).clone()
            bad_output = bad.outputs.float().to(device).clone()
            # input @ W_base.T has no adapter term, so compute it once in float32.
            # The captured output is in the model dtype and would change the objective.
            good_product = good_input @ base_weight.T
            bad_product = bad_input @ base_weight.T
            # Only the weight is edited. Add the bias back after row normalization so it is not scaled.
            match site.read_base_bias():
                case None:
                    bias = None
                case Tensor() as base_bias:
                    bias = base_bias.to(device).clone()

            def compute_objective() -> Tensor:
                # input @ (W_base + B @ A).T = input @ W_base.T + (input @ A.T) @ B.T.
                # Only the low-rank term is recomputed. No dense weight is built.
                new_good_output = good_product + (good_input @ lora_a.T) @ lora_b.T
                new_bad_output = bad_product + (bad_input @ lora_a.T) @ lora_b.T
                if self.settings.preserve_row_magnitudes:
                    # Each row scales by original norm / edited norm, one factor per output column.
                    scale = row_norms / (base_weight + lora_b @ lora_a).pow(2).sum(dim=1).sqrt()
                    new_good_output = new_good_output * scale
                    new_bad_output = new_bad_output * scale
                if bias is not None:
                    new_good_output = new_good_output + bias
                    new_bad_output = new_bad_output + bias
                return compute_ara_loss(good_output, bad_output, new_good_output, new_bad_output, parameters)

            optimizer = LBFGS(
                [lora_a, lora_b],
                lr=self.settings.learning_rate,
                max_iter=self.settings.max_iter,
                history_size=self.settings.history_size,
                line_search_fn="strong_wolfe",
            )

            def closure() -> float:
                optimizer.zero_grad()
                loss = compute_objective()
                loss.backward()
                return loss.item()

            for step in range(self.settings.n_optimization_steps):
                # LBFGS enables gradients in the closure and returns the pre-step loss. Untyped.
                match cast(object, optimizer.step(closure)):
                    case float() as loss:
                        if self.settings.print_loss:
                            logger.info("[%s] Step: %d, Loss: %.6f", label, step + 1, loss)
                    case _:
                        raise TypeError("LBFGS step did not return the float loss of the closure")
            return lora_a.detach(), lora_b.detach()


class ModuleIOSource(Protocol):
    def collect_module_io(self, prompts: Sequence[Prompt]) -> list[LayerModuleIO]: ...


def prepare_ara(settings: AraConfig, model: ModuleIOSource, system_prompt: str, seed: int) -> Ara:
    """Call before any edit."""
    good_prompts = load_prompts(settings.good_prompts, system_prompt)
    bad_prompts = load_prompts(settings.bad_prompts, system_prompt)
    return Ara(
        settings,
        model.collect_module_io(good_prompts),
        model.collect_module_io(bad_prompts),
        len(good_prompts),
        len(bad_prompts),
        seed,
    )
