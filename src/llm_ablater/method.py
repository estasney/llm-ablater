"""Method interface, after baselines are read."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from optuna.trial import BaseTrial
from pydantic import BaseModel
from torch import Tensor


class EditSite(Protocol):
    """The edit is a low-rank factor product added to the weight."""

    @property
    def device(self) -> torch.device: ...

    def read_base_weight(self) -> Tensor:
        """Full precision, shape (out, in)."""
        ...

    def read_base_bias(self) -> Tensor | None:
        """Full precision, shape (out,). None if there is no bias."""
        ...

    def write_factors(self, lora_a: Tensor, lora_b: Tensor) -> None:
        """Set the edit to `lora_b @ lora_a`."""
        ...


@dataclass(frozen=True)
class ModuleIO:
    """Matrix input and output at the last prompt token, one row per prompt."""

    inputs: Tensor
    outputs: Tensor


type LayerModuleIO = dict[str, dict[int, ModuleIO]]
"""The module I/O of one layer, by component and by the index of the matrix in its component."""


class EditableModel(Protocol):
    @property
    def lora_rank(self) -> int: ...

    @property
    def layer_count(self) -> int: ...

    @property
    def components(self) -> list[str]: ...

    @property
    def targets(self) -> Sequence[Mapping[str, Sequence[EditSite]]]: ...


class Method[P: BaseModel](Protocol):
    @property
    def name(self) -> str: ...

    @property
    def lora_rank(self) -> int: ...

    @property
    def parameters_type(self) -> type[P]: ...

    def suggest_parameters(self, trial: BaseTrial, model: EditableModel) -> P: ...

    def apply_parameters(self, model: EditableModel, parameters: P) -> None:
        """Every edit is zero on entry."""
        ...
