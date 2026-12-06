"""Ablation method interface. Baselines already read."""

from collections.abc import Mapping, Sequence
from typing import Protocol

import torch
from optuna.trial import BaseTrial
from pydantic import BaseModel
from torch import Tensor


class EditSite(Protocol):
    """Edit is low-rank factor product, added to weight."""

    @property
    def device(self) -> torch.device: ...

    def read_base_weight(self) -> Tensor:
        """Full precision. Shape (out, in)."""
        ...

    def write_factors(self, lora_a: Tensor, lora_b: Tensor) -> None:
        """Edit = `lora_b @ lora_a`."""
        ...


class EditableModel(Protocol):
    @property
    def lora_rank(self) -> int: ...

    @property
    def layer_count(self) -> int: ...

    @property
    def components(self) -> list[str]: ...

    @property
    def targets(self) -> Sequence[Mapping[str, Sequence[EditSite]]]:
        """Per layer, by component."""
        ...


class Method[P: BaseModel](Protocol):
    @property
    def lora_rank(self) -> int:
        """Factor rank."""
        ...

    @property
    def parameters_type(self) -> type[P]: ...

    def suggest_parameters(self, trial: BaseTrial, model: EditableModel) -> P: ...

    def apply_parameters(self, model: EditableModel, parameters: P) -> None:
        """Edits are zero on entry."""
        ...
