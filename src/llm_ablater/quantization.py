"""Quantization backends. Each one gives the load arguments and reads full-precision weights back."""

from typing import Literal, Protocol

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor
from torch.nn import Linear


class QuantBackend(Protocol):
    def model_kwargs(self, dtype: torch.dtype) -> dict[str, object]: ...

    def dequantize(self, layer: Linear) -> Tensor: ...


class NoQuantization(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["none"] = "none"

    def model_kwargs(self, dtype: torch.dtype) -> dict[str, object]:
        return {}

    def dequantize(self, layer: Linear) -> Tensor:
        return layer.weight.to(torch.float32)


type QuantizationConfig = NoQuantization
