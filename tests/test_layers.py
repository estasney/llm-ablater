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
    Arrange: two decoder layers at `model.layers`.
    Act: Llama layer paths.
    Assert: attention output and MLP down projection per layer.
    """
    paths = find_layer_paths(decoder(ModuleList([Module(), Module()])), "llama")

    assert paths[1] == {
        "attn.o_proj": ["model.layers.1.self_attn.o_proj"],
        "mlp.down_proj": ["model.layers.1.mlp.down_proj"],
    }
    assert len(paths) == 2, f"Expected 2 layers, got {paths}."


def test_unknown_model_type_and_wrong_layer_list_fail() -> None:
    """
    Arrange: layer list is plain module.
    Act: paths for unknown type, then Llama.
    Assert: unknown fails by name. Plain module fails, not ModuleList.
    """
    with pytest.raises(ValueError, match="'unknown'"):
        find_layer_paths(decoder(ModuleList()), "unknown")
    with pytest.raises(TypeError, match="ModuleList"):
        find_layer_paths(decoder(Module()), "llama")
