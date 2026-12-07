"""Editable matrix paths for each model family.

Module names follow Heretic (https://github.com/p-e-w/heretic),
Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors.
"""

from torch.nn import Module, ModuleList

type LayerPaths = dict[str, list[str]]


def select_layer_layout(model_type: str) -> tuple[str, dict[str, list[str]]]:
    """Hybrid and MoE layers hold only some names, so each name is a candidate.

    Fused routed experts are a tensor, not a module, so only the shared expert is edited.
    """
    text = "model.layers"
    vision_language = "model.language_model.layers"
    attention = ["self_attn.o_proj"]
    dense = ["mlp.down_proj"]
    match model_type:
        # Dense decoders.
        case (
            "llama"
            | "mistral"
            | "ministral"
            | "ministral3"
            | "gemma"
            | "gemma2"
            | "gemma3_text"
            | "gemma3n_text"
            | "gemma4_text"
            | "phi3"
            | "qwen2"
            | "qwen3"
            | "glm"
            | "glm4"
            | "granite"
            | "granite_swa"
        ):
            return text, {"attn.o_proj": attention, "mlp.down_proj": dense}
        case "mistral3" | "gemma3" | "gemma3n" | "gemma4" | "qwen2_vl" | "qwen2_5_vl" | "qwen3_vl" | "glm4v" | "glm46v":
            return vision_language, {"attn.o_proj": attention, "mlp.down_proj": dense}
        # MoE with fused routed experts and no shared expert.
        case "qwen3_moe" | "phimoe" | "gpt_oss" | "granitemoe":
            return text, {"attn.o_proj": attention}
        case "qwen3_vl_moe":
            return vision_language, {"attn.o_proj": attention}
        # MoE with shared experts. Some have dense first layers.
        case "qwen2_moe":
            return text, {"attn.o_proj": attention, "mlp.down_proj": ["mlp.shared_expert.down_proj"]}
        case "deepseek_v2" | "deepseek_v3" | "deepseek_v32" | "glm4_moe" | "glm4_moe_lite" | "glm_moe_dsa" | "mistral4":
            return text, {"attn.o_proj": attention, "mlp.down_proj": [*dense, "mlp.shared_experts.down_proj"]}
        case "glm4v_moe" | "glm5_next" | "mistral_large4":
            return vision_language, {
                "attn.o_proj": attention,
                "mlp.down_proj": [*dense, "mlp.shared_experts.down_proj"],
            }
        case "deepseek_v4":
            return text, {"attn.o_proj": ["self_attn.o_b_proj"], "mlp.down_proj": ["mlp.shared_experts.down_proj"]}
        case "granitemoeshared" | "granitemoe_swa" | "granitemoehybrid":
            return text, {"attn.o_proj": attention, "mlp.down_proj": ["shared_mlp.output_linear"]}
        # Linear attention (Gated DeltaNet) plus full attention.
        case "qwen3_next" | "qwen3_5_text" | "qwen3_5_moe_text" | "qwen4_text" | "qwen4_moe_text" | "qwen4_exp_text":
            return text, {
                "attn.o_proj": [*attention, "linear_attn.out_proj"],
                "mlp.down_proj": [*dense, "mlp.shared_expert.down_proj"],
            }
        case "qwen3_5" | "qwen3_5_moe" | "qwen4" | "qwen4_moe" | "qwen4_exp":
            return vision_language, {
                "attn.o_proj": [*attention, "linear_attn.out_proj"],
                "mlp.down_proj": [*dense, "mlp.shared_expert.down_proj"],
            }
        # Short convolution plus attention.
        case "lfm2" | "lfm2_moe" | "lfm3":
            return text, {
                "attn.o_proj": ["self_attn.out_proj", *attention, "conv.out_proj"],
                "mlp.down_proj": ["feed_forward.w2"],
            }
        case "lfm2_vl" | "lfm3_vl":
            return vision_language, {
                "attn.o_proj": ["self_attn.out_proj", *attention, "conv.out_proj"],
                "mlp.down_proj": ["feed_forward.w2"],
            }
        case _:
            raise ValueError(f"model_type {model_type!r} is not supported")


def holds_module(parent: Module, path: str) -> bool:
    """A fused expert weight is a tensor, not a module."""
    try:
        parent.get_submodule(path)
    except AttributeError:
        return False
    return True


def find_layer_paths(network: Module, model_type: str) -> list[LayerPaths]:
    """Each decoder layer, by component."""
    prefix, components = select_layer_layout(model_type)
    match network.get_submodule(prefix):
        case ModuleList() as layers:
            pass
        case other:
            raise TypeError(f"{prefix} of {model_type!r} is {type(other).__name__}, not ModuleList")
    paths = [
        {
            component: present
            for component, names in components.items()
            if (present := [f"{prefix}.{index}.{name}" for name in names if holds_module(layer, name)])
        }
        for index, layer in enumerate(layers)
    ]
    for index, layer in enumerate(paths):
        if not layer:
            raise ValueError(f"layer {index} of {model_type!r} has no editable module")
    return paths
