"""Editable matrix paths for each decoder layer.

Module names follow Heretic (https://github.com/p-e-w/heretic),
Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors.
"""

from torch.nn import Module, ModuleList

type LayerPaths = dict[str, list[str]]


def holds_module(parent: Module, path: str) -> bool:
    """A fused expert weight is a tensor, not a module."""
    try:
        parent.get_submodule(path)
    except AttributeError:
        return False
    return True


def find_candidate_paths(layer: Module, candidate: str) -> list[str]:
    match candidate.partition(".*."):
        case (name, "", ""):
            return [name] if holds_module(layer, name) else []
        case (head, _, tail) if holds_module(layer, head):
            match layer.get_submodule(head):
                case ModuleList() as experts:
                    return [
                        f"{head}.{index}.{tail}" for index, expert in enumerate(experts) if holds_module(expert, tail)
                    ]
                case _:
                    return []
        case _:
            return []


def find_layer_paths(network: Module) -> list[LayerPaths]:
    """Each decoder layer, by component."""
    match [prefix for prefix in ("model.language_model.layers", "model.layers") if holds_module(network, prefix)]:
        case [prefix, *_]:
            layers = network.get_submodule(prefix)
        case _:
            raise ValueError("network has no decoder layers at model.language_model.layers or model.layers")
    if not isinstance(layers, ModuleList):
        raise TypeError(f"{prefix} is {type(layers).__name__}, not ModuleList")
    components = {
        "attn.o_proj": [
            "self_attn.o_proj",
            "linear_attn.out_proj",
            "self_attn.o_b_proj",
            "conv.out_proj",
            "self_attn.out_proj",
        ],
        "mlp.down_proj": [
            "mlp.down_proj",
            "mlp.experts.*.down_proj",
            "mlp.shared_experts.down_proj",
            "mlp.shared_expert.down_proj",
            "block_sparse_moe.experts.*.w2",
            "feed_forward.w2",
            "feed_forward.experts.*.w2",
            "shared_mlp.output_linear",
            "moe.experts.*.output_linear",
        ],
    }
    paths = [
        {
            component: present
            for component, candidates in components.items()
            if (
                present := [
                    f"{prefix}.{index}.{path}"
                    for candidate in candidates
                    for path in find_candidate_paths(layer, candidate)
                ]
            )
        }
        for index, layer in enumerate(layers)
    ]
    for index, layer in enumerate(paths):
        if not layer:
            raise ValueError(f"layer {index} has no editable module")
    return paths
