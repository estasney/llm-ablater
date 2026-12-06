import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.nn import Linear

from llm_ablater.config import GenerationConfig
from llm_ablater.model import AdaptedModel, LoraSite, TextModel, require_lora_layer
from llm_ablater.quantization import NoQuantization
from tests.fakes import FakeGenerator, FakeTokenizer


def lora_linear() -> LoraLinear:
    torch.manual_seed(0)
    return LoraLinear(Linear(4, 3), "default", LoraConfig(r=1, lora_alpha=1), r=1, lora_alpha=1)


def site() -> LoraSite:
    return LoraSite(lora_linear(), NoQuantization())


def test_site_adds_the_written_product_and_reset_removes_it() -> None:
    """
    Arrange: one linear layer with a rank-1 adapter.
    Act: write factors, run the layer, then reset and run it again.
    Assert: the output gains `x A^T B^T`, and reset gives the base output.
    """
    module = lora_linear()
    lora = LoraSite(module, NoQuantization())
    x = torch.randn(2, 4)
    base = module.base_layer(x)
    lora_a, lora_b = torch.ones(1, 4), torch.arange(3.0).view(3, 1)

    lora.write_factors(lora_a, lora_b)
    edited = module(x)
    lora.reset_adapters()

    assert torch.allclose(edited, base + x @ (lora_b @ lora_a).T, atol=1e-6), "Expected the edit to add B A."
    assert torch.allclose(module(x), base), "Expected reset to restore the base output."
    assert lora.read_base_weight().shape == (3, 4), "Expected the base weight as (out, in)."
    assert lora.device == torch.device("cpu")


def test_adapted_model_lists_components_and_resets_every_site() -> None:
    """
    Arrange: two layers of sites with nonzero edits.
    Act: reset the adapted model.
    Assert: it reports its layers, components and rank, and every adapter is zero.
    """
    sites = [{"mlp.down_proj": [site()], "attn.o_proj": [site()]} for _ in range(2)]
    for layer in sites:
        for group in layer.values():
            group[0].write_factors(torch.ones(1, 4), torch.ones(3, 1))
    text = TextModel(FakeGenerator(), FakeTokenizer(), GenerationConfig(), torch.device("cpu"))
    model = AdaptedModel(text, targets=sites, lora_rank=1)

    model.reset_adapters()

    weights = [adapter.weight for layer in sites for group in layer.values() for adapter in group[0].read_adapters()]
    assert all(bool((weight == 0).all()) for weight in weights), "Expected every adapter to be zero."
    assert (model.layer_count, model.components, model.lora_rank) == (2, ["attn.o_proj", "mlp.down_proj"], 1)
    assert model.outputs is text
    assert model.targets is sites


def test_plain_linear_has_no_adapter() -> None:
    """
    Arrange: a linear layer without LoRA.
    Act: read it as a LoRA layer.
    Assert: the read fails.
    """
    try:
        require_lora_layer(Linear(2, 2))
    except TypeError as error:
        assert "has no LoRA adapter" in str(error)
    else:
        raise AssertionError("Expected a TypeError for a plain Linear.")


def test_no_quantization_adds_no_load_arguments_and_reads_float32() -> None:
    """
    Arrange: a half-precision linear layer.
    Act: read its load arguments and its weight through the no-quantization backend.
    Assert: there are no arguments, and the weight comes back unchanged in float32.
    """
    layer = Linear(2, 2).to(torch.float16)

    kwargs = NoQuantization().build_model_kwargs(torch.float16)
    weight = NoQuantization().dequantize_weight(layer)

    assert kwargs == {}, f"Got {kwargs}."
    assert weight.dtype == torch.float32, f"Got {weight.dtype}."
    assert torch.equal(weight, layer.weight.float()), "Expected the same values."
