"""Quantization backends. Each one gives the load arguments and reads full-precision weights back.

The bitsandbytes 4-bit backend is ported from Heretic (https://github.com/p-e-w/heretic),
Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors.
"""

from typing import Literal, Protocol

import torch
from bitsandbytes.functional import QuantState, dequantize_4bit
from bitsandbytes.nn.modules import Linear4bit, Linear8bitLt, Params4bit
from hqq.core.quantize import HQQLinear
from peft.utils.integrations import dequantize_module_weight
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from torch import Tensor
from torch.nn import Linear, Module
from transformers import BitsAndBytesConfig, HqqConfig


class QuantBackend(Protocol):
    def build_model_kwargs(self, dtype: torch.dtype) -> dict[str, object]:
        """Keyword arguments for `from_pretrained`. `dtype` is the dtype that quantized layers compute in."""
        ...

    def dequantize_weight(self, layer: Module) -> Tensor:
        """The weight of the base layer under a LoRA adapter, in float32, with the layer's own shape."""
        ...


def read_plain_weight(layer: Module) -> Tensor:
    match layer:
        case Linear():
            return layer.weight.to(torch.float32)
        case _:
            raise TypeError(f"{type(layer).__name__} is not Linear")


class NoQuantization(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["none"] = "none"

    def build_model_kwargs(self, dtype: torch.dtype) -> dict[str, object]:
        return {}

    def dequantize_weight(self, layer: Module) -> Tensor:
        return read_plain_weight(layer)


class Bnb4bitQuantization(BaseModel):
    """bitsandbytes NF4 with double quantization, as in Heretic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["bnb_4bit"] = "bnb_4bit"

    def build_model_kwargs(self, dtype: torch.dtype) -> dict[str, object]:
        return {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        }

    def dequantize_weight(self, layer: Module) -> Tensor:
        # Like Heretic, a layer that holds no quantization state is read as it is.
        match layer:
            case Linear4bit(weight=Params4bit(quant_state=QuantState() as state) as weight):
                return dequantize_4bit(weight.data, state).to(torch.float32)
            case _:
                return read_plain_weight(layer)


class Bnb8bitQuantization(BaseModel):
    """bitsandbytes LLM.int8(), read back the way PEFT dequantizes it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["bnb_8bit"] = "bnb_8bit"

    def build_model_kwargs(self, dtype: torch.dtype) -> dict[str, object]:
        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}

    def dequantize_weight(self, layer: Module) -> Tensor:
        match layer:
            case Linear8bitLt():
                return dequantize_module_weight(layer).to(torch.float32)
            case _:
                return read_plain_weight(layer)


class HqqQuantization(BaseModel):
    """Half-Quadratic Quantization, read back the way PEFT dequantizes it. The defaults are those of transformers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["hqq"] = "hqq"
    nbits: Literal[1, 2, 3, 4, 8] = Field(default=4, description="Bits per weight.")
    group_size: PositiveInt = Field(default=64, description="Weights that share one scale and zero point.")

    def build_model_kwargs(self, dtype: torch.dtype) -> dict[str, object]:
        return {"quantization_config": HqqConfig(nbits=self.nbits, group_size=self.group_size)}

    def dequantize_weight(self, layer: Module) -> Tensor:
        match layer:
            case HQQLinear():
                return dequantize_module_weight(layer).to(torch.float32)
            case _:
                return read_plain_weight(layer)


type QuantizationConfig = NoQuantization | Bnb4bitQuantization | Bnb8bitQuantization | HqqQuantization
