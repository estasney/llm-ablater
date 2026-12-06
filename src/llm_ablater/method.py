"""The interface of an ablation method, after it has read what it needs from the unmodified model."""

from collections.abc import Mapping, Sequence
from typing import Protocol

import torch
from optuna.trial import BaseTrial
from pydantic import BaseModel
from torch import Tensor


class EditSite(Protocol):
    """One editable matrix. An edit is the product of two low-rank factors, added to the weight."""

    @property
    def device(self) -> torch.device: ...

    def read_base_weight(self) -> Tensor:
        """The full-precision weight, shape (out, in)."""
        ...

    def write_factors(self, lora_a: Tensor, lora_b: Tensor) -> None:
        """Set the edit to `lora_b @ lora_a`."""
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
        """The edit sites of each layer, by component."""
        ...


class Method[P: BaseModel](Protocol):
    @property
    def lora_rank(self) -> int:
        """Rank of the low-rank factors that hold this method's edits."""
        ...

    @property
    def parameters_type(self) -> type[P]: ...

    def suggest_parameters(self, trial: BaseTrial, model: EditableModel) -> P: ...

    def apply_parameters(self, model: EditableModel, parameters: P) -> None:
        """Write the edit for `parameters`. Every edit is zero when this is called."""
        ...
