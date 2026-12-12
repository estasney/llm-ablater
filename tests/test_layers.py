import pytest
import torch
from torch.nn import Module, ModuleList, Parameter

from llm_ablater.layers import find_layer_paths


def decoder(layers: Module) -> Module:
    root = Module()
    root.model = Module()
    root.model.layers = layers
    return root


def build_tree(paths: list[str]) -> Module:
    """One module per dotted name. Leaves are plain modules, like Linear. A parent of numbered names is a ModuleList."""
    root = Module()
    for path in paths:
        node = root
        names = path.split(".")
        for name, child in zip(names, [*names[1:], ""], strict=True):
            if not hasattr(node, name):
                node.add_module(name, ModuleList() if child.isdigit() else Module())
            node = node.get_submodule(name)
    return root


def build_layers(layers: list[list[str]]) -> ModuleList:
    return ModuleList([build_tree(names) for names in layers])


def test_llama_layout_gives_attention_and_mlp_paths() -> None:
    """
    Arrange: two decoder layers at `model.layers`.
    Act: layer paths.
    Assert: attention output and MLP down projection per layer.
    """
    layers = build_layers([["self_attn.o_proj", "mlp.down_proj"]] * 2)

    paths = find_layer_paths(decoder(layers))

    assert paths[1] == {
        "attn.o_proj": ["model.layers.1.self_attn.o_proj"],
        "mlp.down_proj": ["model.layers.1.mlp.down_proj"],
    }
    assert len(paths) == 2, f"Expected 2 layers, got {paths}."


def test_qwen4_moe_hybrid_layers_give_their_own_attention_and_the_shared_expert() -> None:
    """
    Arrange: vision-language tree with a linear and a full attention layer, fused experts and a shared expert.
    Act: layer paths.
    Assert: each layer's attention and shared expert. Fused experts left out.
    """
    root = build_tree(["model.language_model"])
    layers = build_layers(
        [
            ["linear_attn.out_proj", "mlp.experts", "mlp.shared_expert.down_proj"],
            ["self_attn.o_proj", "mlp.experts", "mlp.shared_expert.down_proj"],
        ]
    )
    root.get_submodule("model.language_model").add_module("layers", layers)
    for layer in layers:
        layer.get_submodule("mlp.experts").register_parameter("down_proj", Parameter(torch.zeros(4, 2, 2)))

    paths = find_layer_paths(root)

    prefix = "model.language_model.layers"
    assert paths == [
        {
            "attn.o_proj": [f"{prefix}.0.linear_attn.out_proj"],
            "mlp.down_proj": [f"{prefix}.0.mlp.shared_expert.down_proj"],
        },
        {
            "attn.o_proj": [f"{prefix}.1.self_attn.o_proj"],
            "mlp.down_proj": [f"{prefix}.1.mlp.shared_expert.down_proj"],
        },
    ], f"Got {paths}."


@pytest.mark.parametrize(
    ("layers", "expected"),
    [
        pytest.param(
            [["self_attn.o_proj", "mlp.down_proj"], ["self_attn.o_proj", "mlp.shared_experts.down_proj"]],
            [
                {"attn.o_proj": ["self_attn.o_proj"], "mlp.down_proj": ["mlp.down_proj"]},
                {"attn.o_proj": ["self_attn.o_proj"], "mlp.down_proj": ["mlp.shared_experts.down_proj"]},
            ],
            id="deepseek_v3",
        ),
        pytest.param(
            [["self_attn.o_b_proj", "mlp.shared_experts.down_proj"]],
            [{"attn.o_proj": ["self_attn.o_b_proj"], "mlp.down_proj": ["mlp.shared_experts.down_proj"]}],
            id="deepseek_v4",
        ),
        pytest.param(
            [["conv.out_proj", "feed_forward.w2"], ["self_attn.o_proj", "feed_forward.w2"]],
            [
                {"attn.o_proj": ["conv.out_proj"], "mlp.down_proj": ["feed_forward.w2"]},
                {"attn.o_proj": ["self_attn.o_proj"], "mlp.down_proj": ["feed_forward.w2"]},
            ],
            id="lfm3",
        ),
        pytest.param(
            [["mamba.out_proj", "shared_mlp.output_linear"], ["self_attn.o_proj", "shared_mlp.output_linear"]],
            [
                {"mlp.down_proj": ["shared_mlp.output_linear"]},
                {"attn.o_proj": ["self_attn.o_proj"], "mlp.down_proj": ["shared_mlp.output_linear"]},
            ],
            id="granitemoehybrid",
        ),
        pytest.param(
            [["self_attn.o_proj", "mlp.experts"]],
            [{"attn.o_proj": ["self_attn.o_proj"]}],
            id="gpt_oss",
        ),
        pytest.param(
            [["self_attn.o_proj", "block_sparse_moe.experts.0.w2", "block_sparse_moe.experts.1.w2"]],
            [
                {
                    "attn.o_proj": ["self_attn.o_proj"],
                    "mlp.down_proj": ["block_sparse_moe.experts.0.w2", "block_sparse_moe.experts.1.w2"],
                }
            ],
            id="expert_list",
        ),
    ],
)
def test_families_give_the_modules_each_layer_has(
    layers: list[list[str]], expected: list[dict[str, list[str]]]
) -> None:
    """
    Arrange: decoder holding one family's modules.
    Act: paths.
    Assert: only held candidates, by component.
    """
    paths = find_layer_paths(decoder(build_layers(layers)))

    full = [
        {component: [f"model.layers.{index}.{name}" for name in names] for component, names in layer.items()}
        for index, layer in enumerate(expected)
    ]
    assert paths == full, f"Got {paths}."


def test_layer_without_editable_module_fails() -> None:
    """
    Arrange: decoder whose second layer has no known module.
    Act: paths.
    Assert: fails by index.
    """
    layers = build_layers([["self_attn.o_proj", "mlp.down_proj"], ["mixer.out"]])

    with pytest.raises(ValueError, match="layer 1 has no editable module"):
        find_layer_paths(decoder(layers))


def test_missing_and_wrong_layer_list_fail() -> None:
    """
    Arrange: network with no layer list, then layer list is plain module.
    Act: paths.
    Assert: missing list fails by path. Plain module fails, not ModuleList.
    """
    with pytest.raises(ValueError, match=r"model\.layers"):
        find_layer_paths(Module())
    with pytest.raises(TypeError, match="ModuleList"):
        find_layer_paths(decoder(Module()))
