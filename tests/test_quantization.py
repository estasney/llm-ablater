import pytest
import torch
from bitsandbytes.nn.modules import Linear4bit, Linear8bitLt
from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
from peft import LoraConfig
from peft.tuners.lora.bnb import Linear4bit as LoraLinear4bit
from peft.tuners.lora.hqq import HqqLoraLinear
from pydantic import TypeAdapter
from torch import Tensor
from torch.nn import Linear, ReLU
from transformers import BitsAndBytesConfig, HqqConfig

from llm_ablater.model import LoraSite, require_lora_layer
from llm_ablater.quantization import (
    Bnb4bitQuantization,
    Bnb8bitQuantization,
    HqqQuantization,
    NoQuantization,
    QuantizationConfig,
)


def original_weight() -> Tensor:
    torch.manual_seed(0)
    return torch.randn(8, 64)


def quantize_4bit(weight: Tensor) -> Linear4bit:
    """Moving a Linear4bit to a device quantizes its weight."""
    layer = Linear4bit(64, 8, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True)
    layer.weight.data = weight.to(torch.bfloat16)
    return layer.to("cpu")


def quantize_8bit(weight: Tensor) -> Linear8bitLt:
    """Moving a Linear8bitLt to a device quantizes its weight."""
    layer = Linear8bitLt(64, 8, bias=False, has_fp16_weights=False)
    layer.weight.data = weight.to(torch.float16)
    return layer.to("cpu")


def quantize_hqq(weight: Tensor) -> HQQLinear:
    linear = Linear(64, 8, bias=False)
    linear.weight.data = weight.clone()
    return HQQLinear(
        linear, BaseQuantizeConfig(nbits=4, group_size=64), compute_dtype=torch.float32, device="cpu", del_orig=False
    )


def test_bnb_4bit_loads_nf4_with_double_quantization_in_the_compute_dtype() -> None:
    """
    Arrange: the bitsandbytes 4-bit backend.
    Act: build its load arguments for float16.
    Assert: the quantization config is NF4 with double quantization, computing in float16.
    """
    kwargs = Bnb4bitQuantization().build_model_kwargs(torch.float16)

    match kwargs:
        case {"quantization_config": BitsAndBytesConfig() as config}:
            assert config.load_in_4bit, "Expected 4-bit loading."
            assert config.bnb_4bit_compute_dtype == torch.float16, f"Got {config.bnb_4bit_compute_dtype}."
            assert config.bnb_4bit_quant_type == "nf4", f"Got {config.bnb_4bit_quant_type}."
            assert config.bnb_4bit_use_double_quant, "Expected double quantization."
        case _:
            raise AssertionError(f"Expected one BitsAndBytesConfig, got {kwargs}.")


def test_bnb_8bit_loads_in_8bit() -> None:
    """
    Arrange: the bitsandbytes 8-bit backend.
    Act: build its load arguments.
    Assert: the quantization config loads in 8 bits.
    """
    kwargs = Bnb8bitQuantization().build_model_kwargs(torch.bfloat16)

    match kwargs:
        case {"quantization_config": BitsAndBytesConfig() as config}:
            assert config.load_in_8bit, "Expected 8-bit loading."
            assert not config.load_in_4bit, "Expected no 4-bit loading."
        case _:
            raise AssertionError(f"Expected one BitsAndBytesConfig, got {kwargs}.")


def test_hqq_loads_with_its_bits_and_group_size() -> None:
    """
    Arrange: the HQQ backend with 3 bits and groups of 32.
    Act: build its load arguments.
    Assert: the HQQ config carries the bits and group size.
    """
    kwargs = HqqQuantization(nbits=3, group_size=32).build_model_kwargs(torch.bfloat16)

    match kwargs:
        case {"quantization_config": HqqConfig(quant_config={"weight_quant_params": {"nbits": 3, "group_size": 32}})}:
            pass
        case _:
            raise AssertionError(f"Expected one HqqConfig, got {kwargs}.")


@pytest.mark.parametrize(
    ("backend", "layer", "tolerance"),
    [
        (Bnb4bitQuantization(), quantize_4bit(original_weight()), 0.5),
        (Bnb8bitQuantization(), quantize_8bit(original_weight()), 0.05),
        (HqqQuantization(), quantize_hqq(original_weight()), 0.5),
    ],
    ids=["bnb_4bit", "bnb_8bit", "hqq"],
)
def test_quantized_layer_reads_back_close_to_the_original_in_float32(
    backend: QuantizationConfig, layer: torch.nn.Module, tolerance: float
) -> None:
    """
    Arrange: a weight quantized by the backend's own layer type.
    Act: dequantize it.
    Assert: the weight is float32 with the original shape, and close to the original values.
    """
    weight = backend.dequantize_weight(layer)

    assert weight.dtype == torch.float32, f"Got {weight.dtype}."
    assert weight.shape == (8, 64), f"Got {weight.shape}."
    error = (weight - original_weight()).abs().max().item()
    assert error < tolerance, f"Expected an error below {tolerance}, got {error}."


@pytest.mark.parametrize(
    "backend",
    [NoQuantization(), Bnb4bitQuantization(), Bnb8bitQuantization(), HqqQuantization()],
    ids=["none", "bnb_4bit", "bnb_8bit", "hqq"],
)
def test_plain_linear_reads_as_it_is_and_other_layers_fail(backend: QuantizationConfig) -> None:
    """
    Arrange: a half-precision Linear that is not quantized, and a layer that is not Linear.
    Act: dequantize both through the backend.
    Assert: the Linear weight comes back unchanged in float32, and the other layer fails.
    """
    layer = Linear(2, 2).to(torch.float16)

    weight = backend.dequantize_weight(layer)

    assert weight.dtype == torch.float32, f"Got {weight.dtype}."
    assert torch.equal(weight, layer.weight.float()), "Expected the same values."
    with pytest.raises(TypeError, match="ReLU is not Linear"):
        backend.dequantize_weight(ReLU())


def test_lora_sites_read_quantized_base_weights() -> None:
    """
    Arrange: PEFT LoRA wrappers around a bnb 4-bit layer and an HQQ layer.
    Act: read them as LoRA layers, and read each base weight and device through its backend.
    Assert: each base weight is the dequantized weight, as (out, in), on the CPU.
    """
    config = LoraConfig(r=1, lora_alpha=1)
    bnb_layer = quantize_4bit(original_weight())
    hqq_layer = quantize_hqq(original_weight())
    sites = [
        (LoraSite(require_lora_layer(LoraLinear4bit(bnb_layer, "default", r=1, config=config)), Bnb4bitQuantization())),
        (LoraSite(require_lora_layer(HqqLoraLinear(hqq_layer, "default", r=1, config=config)), HqqQuantization())),
    ]
    expected = [Bnb4bitQuantization().dequantize_weight(bnb_layer), HqqQuantization().dequantize_weight(hqq_layer)]

    for site, weight in zip(sites, expected, strict=True):
        assert torch.equal(site.read_base_weight(), weight), "Expected the dequantized base weight."
        assert site.device == torch.device("cpu"), f"Got {site.device}."


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"kind": "none"}, NoQuantization()),
        ({"kind": "bnb_4bit"}, Bnb4bitQuantization()),
        ({"kind": "bnb_8bit"}, Bnb8bitQuantization()),
        ({"kind": "hqq", "nbits": 2}, HqqQuantization(nbits=2)),
    ],
)
def test_quantization_config_parses_by_kind(data: dict[str, object], expected: QuantizationConfig) -> None:
    """
    Arrange: a quantization section of a run config.
    Act: parse it.
    Assert: the kind picks the backend.
    """
    parsed = TypeAdapter(QuantizationConfig).validate_python(data)

    assert parsed == expected, f"Got {parsed!r}."
