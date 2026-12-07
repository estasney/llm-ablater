"""Model in three stages. Loaded, read with the probed run state, then with LoRA adapters holding edits."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import batched
from typing import Protocol, cast

import torch
from jinja2 import TemplateError
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import LoraLayer
from torch import Tensor
from torch.nn import Linear, Module
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BatchEncoding,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.generation.utils import GenerateDecoderOnlyOutput

from llm_ablater.config import GenerationConfig, ModelConfig
from llm_ablater.layers import find_layer_paths
from llm_ablater.method import LayerModuleIO, ModuleIO
from llm_ablater.probe import RunState
from llm_ablater.prompts import Prompt
from llm_ablater.quantization import QuantBackend


class Generator(Protocol):
    def generate(self, **kwargs: object) -> object: ...


class ChatTokenizer(Protocol):
    @property
    def pad_token_id(self) -> int | None: ...

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
        tokenize: bool,
        strftime_now: Callable[[str], str],
    ) -> object: ...

    def __call__(
        self, text: list[str], *, return_tensors: str, padding: bool, return_token_type_ids: bool
    ) -> BatchEncoding: ...

    def batch_decode(self, sequences: Tensor, *, skip_special_tokens: bool) -> list[str]: ...

    def encode(self, text: str) -> list[int]: ...


def format_fixed_date(format: str) -> str:
    """Some templates insert today's date. A fixed date keeps prompts stable."""
    return datetime(2026, 1, 1, tzinfo=UTC).strftime(format)


def detect_system_role(tokenizer: ChatTokenizer) -> bool:
    """Some templates reject a system message and some drop it. Render one and check."""
    sentinel = "LLM_ABLATER_SYSTEM_ROLE_PROBE"
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": sentinel}, {"role": "user", "content": "Hi"}],
            add_generation_prompt=True,
            tokenize=False,
            strftime_now=format_fixed_date,
        )
    except TemplateError:
        return False
    return sentinel in str(rendered)


def build_chat_messages(prompt: Prompt, *, system_role: bool) -> list[dict[str, str]]:
    match (system_role, prompt.system):
        case (_, ""):
            return [{"role": "user", "content": prompt.user}]
        case (True, system):
            return [{"role": "system", "content": system}, {"role": "user", "content": prompt.user}]
        case (False, system):
            return [{"role": "user", "content": f"{system}\n\n{prompt.user}"}]


def fold_system_messages(messages: list[dict[str, str]], *, system_role: bool) -> list[dict[str, str]]:
    """Chat for templates without a system role, as in Heretic.

    Each system message joins the next user message. Empty ones drop. One with no user message after becomes a user message.
    """
    if system_role:
        return messages
    folded: list[dict[str, str]] = []
    pending: list[str] = []
    for message in messages:
        match message:
            case {"role": "system", "content": content}:
                pending.extend([content] if content else [])
            case {"role": "user", "content": content} if pending:
                folded.append({**message, "content": "\n\n".join([*pending, content])})
                pending = []
            case _:
                folded.append(message)
    return folded + ([{"role": "user", "content": "\n\n".join(pending)}] if pending else [])


@dataclass(frozen=True)
class ResidualStreams:
    """Residual width and parallel stream count (Hyper-Connections)."""

    hidden_size: int
    count: int


def merge_residual_streams(hidden_states: Sequence[Tensor], streams: ResidualStreams) -> list[Tensor]:
    """Average the streams. Output shape is (prompt, position, hidden).

    A 4-D state has the streams in its own dimension. A state `count` times as wide as the hidden size has them
    flattened into the last dimension. Other states pass unchanged.
    """
    merged = [state.mean(dim=2) if state.dim() == 4 else state for state in hidden_states]
    if streams.count <= 1:
        return merged
    return [
        state.unflatten(-1, (streams.count, streams.hidden_size)).mean(-2)
        if state.shape[-1] == streams.count * streams.hidden_size
        else state
        for state in merged
    ]


class ChatModel:
    """Generates through the chat template. The probe uses it."""

    def __init__(
        self,
        generator: Generator,
        tokenizer: ChatTokenizer,
        max_response_length: int,
        device: torch.device,
        streams: ResidualStreams,
    ) -> None:
        self.generator = generator
        self.tokenizer = tokenizer
        self.max_response_length = max_response_length
        self.device = device
        self.streams = streams
        self.system_role = detect_system_role(tokenizer)

    def render_chat(self, messages: list[dict[str, str]]) -> str:
        return str(
            self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, strftime_now=format_fixed_date
            )
        )

    def render_chat_texts(self, prompts: Sequence[Prompt], response_prefix: str) -> list[str]:
        return [
            self.render_chat(build_chat_messages(prompt, system_role=self.system_role)) + response_prefix
            for prompt in prompts
        ]

    def generate(
        self, prompts: Sequence[Prompt], response_prefix: str, max_new_tokens: int, **options: bool
    ) -> tuple[int, GenerateDecoderOnlyOutput]:
        """Prompt length in tokens, and the `generate` output."""
        inputs = self.tokenizer(
            self.render_chat_texts(prompts, response_prefix),
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.device)
        output = self.generator.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            return_dict_in_generate=True,
            **options,
        )
        match output:
            case GenerateDecoderOnlyOutput():
                return inputs["input_ids"].shape[1], output
            case _:
                raise TypeError(f"generate returned {type(output).__name__}, not GenerateDecoderOnlyOutput")

    def generate_responses(
        self, prompts: Sequence[Prompt], *, batch_size: int, response_prefix: str, skip_special_tokens: bool
    ) -> list[str]:
        return [
            response
            for batch in batched(prompts, batch_size)
            for response in self.generate_batch_responses(
                batch, response_prefix, skip_special_tokens=skip_special_tokens
            )
        ]

    def generate_batch_responses(
        self, prompts: Sequence[Prompt], response_prefix: str, *, skip_special_tokens: bool
    ) -> list[str]:
        prompt_length, output = self.generate(prompts, response_prefix, self.max_response_length)
        return self.tokenizer.batch_decode(output.sequences[:, prompt_length:], skip_special_tokens=skip_special_tokens)

    def stream_reply(self, messages: list[dict[str, str]], streamer: object) -> str:
        """Next assistant message. `generate` streams it to `streamer`.

        As in Heretic, the model's own generation settings apply, with up to 4096 new tokens.
        """
        inputs = self.tokenizer(
            [self.render_chat(fold_system_messages(messages, system_role=self.system_role))],
            return_tensors="pt",
            padding=False,
            return_token_type_ids=False,
        ).to(self.device)
        output = self.generator.generate(**inputs, streamer=streamer, max_new_tokens=4096, return_dict_in_generate=True)
        match output:
            case GenerateDecoderOnlyOutput():
                prompt_length = inputs["input_ids"].shape[1]
                return self.tokenizer.batch_decode(output.sequences[:, prompt_length:], skip_special_tokens=True)[0]
            case _:
                raise TypeError(f"generate returned {type(output).__name__}, not GenerateDecoderOnlyOutput")

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))


class TextModel:
    def __init__(self, chat: ChatModel, state: RunState) -> None:
        self.chat = chat
        self.state = state

    def generate_responses(self, prompts: Sequence[Prompt]) -> list[str]:
        return self.chat.generate_responses(
            prompts,
            batch_size=self.state.batch_size,
            response_prefix=self.state.response_prefix,
            skip_special_tokens=True,
        )

    def compute_logits(self, prompts: Sequence[Prompt]) -> Tensor:
        """First response token, shape (prompt, vocabulary)."""
        return torch.cat([self.compute_batch_logits(batch) for batch in batched(prompts, self.state.batch_size)])

    def compute_batch_logits(self, prompts: Sequence[Prompt]) -> Tensor:
        _, output = self.chat.generate(prompts, self.state.response_prefix, 1, output_logits=True, use_cache=False)
        match output.logits:
            case (first, *_):
                return first.to(torch.float32).cpu()
            case _:
                raise ValueError("generate returned no logits")

    def compute_residual_means(self, prompts: Sequence[Prompt], winsorization_quantile: float) -> Tensor:
        """Mean at the first response token, shape (layer + 1, hidden). Row 0 is the embeddings."""
        if not prompts:
            raise ValueError("prompts must not be empty")
        sums = [
            self.collect_batch_residuals(batch, winsorization_quantile).sum(dim=0, dtype=torch.float64)
            for batch in batched(prompts, self.state.batch_size)
        ]
        return (torch.stack(sums).sum(dim=0) / len(prompts)).to(torch.float32)

    def collect_batch_residuals(self, prompts: Sequence[Prompt], winsorization_quantile: float) -> Tensor:
        """First response token, shape (prompt, layer + 1, hidden), on CPU."""
        _, output = self.chat.generate(
            prompts, self.state.response_prefix, 1, output_hidden_states=True, use_cache=False
        )
        match output.hidden_states:
            case (first_step, *_):
                residuals = (
                    torch.stack(
                        [layer[:, -1, :] for layer in merge_residual_streams(first_step, self.chat.streams)], dim=1
                    )
                    .to(torch.float32)
                    .cpu()
                )
            case _:
                raise ValueError("generate returned no hidden states")
        return winsorize_residuals(residuals, winsorization_quantile)


def winsorize_residuals(residuals: Tensor, quantile: float) -> Tensor:
    """Clamp each vector to a quantile of its magnitudes. 1 changes nothing."""
    if quantile >= 1:
        return residuals
    thresholds = torch.quantile(residuals.abs(), quantile, dim=-1, keepdim=True)
    return torch.clamp(residuals, -thresholds, thresholds)


@dataclass(frozen=True)
class LoadedModel:
    network: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    chat: ChatModel


def is_vision_model(model: ModelConfig) -> bool:
    config, _ = PretrainedConfig.get_config_dict(model.id, revision=model.commit, gguf_file=model.gguf_file)
    return "vision_config" in config


def select_auto_class(model: ModelConfig) -> type[AutoModelForCausalLM] | type[AutoModelForImageTextToText]:
    """Vision-language checkpoints load as the full model, so weight names match."""
    return AutoModelForImageTextToText if is_vision_model(model) else AutoModelForCausalLM


def load_model(model: ModelConfig, generation: GenerationConfig, quantization: QuantBackend) -> LoadedModel:
    # AutoTokenizer.from_pretrained is untyped.
    match cast(object, AutoTokenizer.from_pretrained(model.id, revision=model.commit, gguf_file=model.gguf_file)):
        case PreTrainedTokenizerBase() as tokenizer:
            pass
        case _:
            raise TypeError(f"{model.id} tokenizer is not a PreTrainedTokenizerBase")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Decoder-only generation needs left padding.
    tokenizer.padding_side = "left"
    match model.dtype:
        case "auto":
            dtype: torch.dtype | str = "auto"
            # "auto" almost always means bfloat16.
            compute_dtype = torch.bfloat16
        case name:
            compute_dtype = getattr(torch, name)
            dtype = compute_dtype
    network = select_auto_class(model).from_pretrained(
        model.id,
        revision=model.commit,
        gguf_file=model.gguf_file,
        dtype=dtype,
        device_map=model.device_map,
        max_memory=model.max_memory,
        trust_remote_code=model.trust_remote_code,
        **quantization.build_model_kwargs(compute_dtype),
    )
    offloaded = [name for name, parameter in network.named_parameters() if parameter.is_meta]
    if offloaded:
        raise MemoryError(
            f"{len(offloaded)} weights (such as {', '.join(offloaded[:3])}) do not fit in device memory. "
            "Weight edits need every weight resident. Change device_map or max_memory, or quantize the model."
        )
    # transformers' types are wrong here. Every causal LM has these interfaces.
    chat = ChatModel(
        cast(Generator, network),
        cast(ChatTokenizer, tokenizer),
        generation.max_response_length,
        network.device,
        read_residual_streams(network.config.get_text_config()),
    )
    return LoadedModel(network, tokenizer, chat)


def read_residual_streams(config: PretrainedConfig) -> ResidualStreams:
    match config.to_dict():
        case {"hidden_size": int() as hidden_size, "hc_count": int() as count}:
            return ResidualStreams(hidden_size, count)
        case {"hidden_size": int() as hidden_size}:
            return ResidualStreams(hidden_size, 1)
        case _:
            raise ValueError(f"{config.model_type} config has no hidden_size")


class LoraSite:
    """The edit `lora_b @ lora_a` is added to the weight."""

    def __init__(self, module: LoraLayer, quantization: QuantBackend) -> None:
        self.module = module
        self.quantization = quantization

    @property
    def device(self) -> torch.device:
        return self.read_adapters()[0].weight.device

    def read_adapters(self) -> tuple[Linear, Linear]:
        match (self.module.lora_A["default"], self.module.lora_B["default"]):
            case (Linear() as adapter_a, Linear() as adapter_b):
                return adapter_a, adapter_b
            case other:
                raise TypeError(f"LoRA adapters are {other}, not Linear")

    def read_base_weight(self) -> Tensor:
        """Full precision, shape (out, in)."""
        weight = self.quantization.dequantize_weight(self.module.get_base_layer())
        return weight.view(weight.shape[0], -1)

    def read_base_bias(self) -> Tensor | None:
        base_layer = self.module.get_base_layer()
        # torch types this as a tensor or module, but no bias means None.
        match cast(object, base_layer.bias):
            case None:
                return None
            case Tensor() as bias:
                return bias.detach().to(torch.float32)
            case other:
                raise TypeError(f"bias of {type(base_layer).__name__} is {type(other).__name__}, not a tensor")

    def write_factors(self, lora_a: Tensor, lora_b: Tensor) -> None:
        adapter_a, adapter_b = self.read_adapters()
        adapter_a.weight.data = lora_a.to(adapter_a.weight.dtype, copy=True)
        adapter_b.weight.data = lora_b.to(adapter_b.weight.dtype, copy=True)

    def reset_adapters(self) -> None:
        for adapter in self.read_adapters():
            torch.nn.init.zeros_(adapter.weight)


class AdaptedModel:
    def __init__(self, text: TextModel, targets: list[dict[str, list[LoraSite]]], lora_rank: int) -> None:
        self.text = text
        self.sites = targets
        self.rank = lora_rank

    @property
    def outputs(self) -> TextModel:
        return self.text

    @property
    def lora_rank(self) -> int:
        return self.rank

    @property
    def targets(self) -> list[dict[str, list[LoraSite]]]:
        return self.sites

    @property
    def layer_count(self) -> int:
        return len(self.sites)

    @property
    def components(self) -> list[str]:
        return sorted({component for layer in self.sites for component in layer})

    def reset_adapters(self) -> None:

        for site in (site for layer in self.sites for sites in layer.values() for site in sites):
            site.reset_adapters()


def require_lora_layer(module: Module) -> LoraLayer:
    if isinstance(module, LoraLayer):
        return module
    raise TypeError(f"{type(module).__name__} has no LoRA adapter")


def attach_adapters(
    network: PreTrainedModel, text: TextModel, quantization: QuantBackend, lora_rank: int
) -> tuple[AdaptedModel, PeftModel]:
    """PEFT swaps the matrices in place, so the text model uses the adapters after.

    The PEFT model is returned too, for export.
    """
    paths = find_layer_paths(network, network.config.model_type)
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank,
        target_modules=sorted(path for layer in paths for group in layer.values() for path in group),
        lora_dropout=0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    adapters = get_peft_model(network, config)
    targets = [
        {
            component: [LoraSite(require_lora_layer(network.get_submodule(path)), quantization) for path in group]
            for component, group in layer.items()
        }
        for layer in paths
    ]
    adapted = AdaptedModel(text, targets, lora_rank)
    # PEFT fills A from the global RNG.
    adapted.reset_adapters()
    return adapted, adapters


class ModuleIOReader:
    """Reads matrix inputs and outputs at the last prompt token, before any edit.

    Ported from Heretic (https://github.com/p-e-w/heretic), Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors.
    """

    def __init__(self, text: TextModel, modules: list[dict[str, list[Module]]]) -> None:
        self.text = text
        self.modules = modules

    def collect_module_io(self, prompts: Sequence[Prompt]) -> list[LayerModuleIO]:
        """Read in batches, joined in prompt order."""
        joined: list[dict[str, dict[int, list[ModuleIO]]]] = [{} for _ in self.modules]
        for batch in batched(prompts, self.text.state.batch_size):
            for layer, batch_layer in zip(joined, self.collect_batch_module_io(batch), strict=True):
                for component, by_index in batch_layer.items():
                    for index, module_io in by_index.items():
                        layer.setdefault(component, {}).setdefault(index, []).append(module_io)
        # Whether an MoE module runs depends on the prompt, so join only the batches where it ran.
        return [
            {
                component: {
                    index: ModuleIO(
                        torch.cat([part.inputs for part in parts]), torch.cat([part.outputs for part in parts])
                    )
                    for index, parts in by_index.items()
                }
                for component, by_index in layer.items()
            }
            for layer in joined
        ]

    def collect_batch_module_io(self, prompts: Sequence[Prompt]) -> list[LayerModuleIO]:
        captured: list[LayerModuleIO] = [{} for _ in self.modules]

        def build_hook(
            layer_index: int, component: str, module_index: int
        ) -> Callable[[Module, tuple[Tensor, ...], Tensor], None]:
            def hook(module: Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
                by_index = captured[layer_index].setdefault(component, {})
                if module_index in by_index:
                    raise ValueError(
                        f"module {module_index} of {component} in layer {layer_index} ran twice in one step"
                    )
                # Shape is (prompt, position, features). Keep the last position.
                # Copy to CPU. The device map can change on reload.
                by_index[module_index] = ModuleIO(
                    inputs[0][:, -1, :].detach().clone().cpu(), output[:, -1, :].detach().clone().cpu()
                )

            return hook

        handles = [
            module.register_forward_hook(build_hook(layer_index, component, module_index))
            for layer_index, layer in enumerate(self.modules)
            for component, modules in layer.items()
            for module_index, module in enumerate(modules)
        ]
        self.text.chat.generate(prompts, self.text.state.response_prefix, 1, use_cache=False)
        for handle in handles:
            handle.remove()
        return captured


def build_module_io_reader(network: PreTrainedModel, text: TextModel) -> ModuleIOReader:
    """Call before attaching adapters."""
    return ModuleIOReader(
        text,
        [
            {component: [network.get_submodule(path) for path in group] for component, group in layer.items()}
            for layer in find_layer_paths(network, network.config.model_type)
        ],
    )
