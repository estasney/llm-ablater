"""Where the editable matrices are in each model family."""

from torch.nn import Module, ModuleList

type LayerPaths = dict[str, list[str]]


def find_layer_paths(network: Module, model_type: str) -> list[LayerPaths]:
    """The paths of the editable modules of each decoder layer, by component."""
    match model_type:
        case "llama" | "mistral" | "qwen2" | "qwen3" | "gemma" | "gemma2":
            prefix = "model.layers"
            components = {"attn.o_proj": ["self_attn.o_proj"], "mlp.down_proj": ["mlp.down_proj"]}
        case _:
            raise ValueError(f"model_type {model_type!r} is not supported")
    match network.get_submodule(prefix):
        case ModuleList() as layers:
            return [
                {component: [f"{prefix}.{index}.{name}" for name in names] for component, names in components.items()}
                for index in range(len(layers))
            ]
        case other:
            raise TypeError(f"{prefix} of {model_type!r} is {type(other).__name__}, not ModuleList")
