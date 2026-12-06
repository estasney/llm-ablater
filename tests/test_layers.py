import pytest
from torch.nn import Module, ModuleList

from llm_ablater.layers import find_layer_paths


def decoder(layers: Module) -> Module:
    root = Module()
    root.model = Module()
    root.model.layers = layers
    return root


def test_llama_layout_gives_attention_and_mlp_paths() -> None:
    """
    Arrange: a module tree with two decoder layers at `model.layers`.
    Act: read the layer paths for a Llama.
    Assert: each layer has the attention output and MLP down projection paths.
    """
    paths = find_layer_paths(decoder(ModuleList([Module(), Module()])), "llama")

    assert paths[1] == {
        "attn.o_proj": ["model.layers.1.self_attn.o_proj"],
        "mlp.down_proj": ["model.layers.1.mlp.down_proj"],
    }
    assert len(paths) == 2, f"Expected 2 layers, got {paths}."


def test_unknown_model_type_and_wrong_layer_list_fail() -> None:
    """
    Arrange: a module tree whose layer list is a plain module.
    Act: read layer paths for an unknown model type, and for a Llama.
    Assert: the unknown type fails by name, and the plain module fails as not a ModuleList.
    """
    with pytest.raises(ValueError, match="'unknown'"):
        find_layer_paths(decoder(ModuleList()), "unknown")
    with pytest.raises(TypeError, match="ModuleList"):
        find_layer_paths(decoder(Module()), "llama")
