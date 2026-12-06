"""The language model in two stages: loaded as is, then with LoRA adapters that hold the weight edits."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import batched
from typing import Protocol, cast

import torch
from jinja2 import TemplateError
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import LoraLayer
from torch import Tensor
from torch.nn import Linear, Module
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase
from transformers.generation.utils import GenerateDecoderOnlyOutput

from llm_ablater.config import GenerationConfig, ModelConfig
from llm_ablater.layers import find_layer_paths
from llm_ablater.prompts import Prompt
from llm_ablater.quantization import QuantBackend


class Generator(Protocol):
    """The `generate` method of a transformers model."""

    def generate(self, **kwargs: object) -> object: ...


class ChatTokenizer(Protocol):
    """The parts of a transformers tokenizer that turn prompts into model inputs and outputs into text."""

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


def format_fixed_date(format: str) -> str:
    """Some chat templates insert the current date. A fixed date keeps prompts the same on every day."""
    return datetime(2026, 1, 1, tzinfo=UTC).strftime(format)


def detect_system_role(tokenizer: ChatTokenizer) -> bool:
    """Some templates reject a system message and some drop it, so render one and look for it."""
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


class TextModel:
    """Reads responses, logits and residuals of a causal language model for prompts."""

    def __init__(
        self, generator: Generator, tokenizer: ChatTokenizer, generation: GenerationConfig, device: torch.device
    ) -> None:
        self.generator = generator
        self.tokenizer = tokenizer
        self.generation = generation
        self.device = device
        self.system_role = detect_system_role(tokenizer)

    def render_chat_texts(self, prompts: Sequence[Prompt]) -> list[str]:
        return [
            str(
                self.tokenizer.apply_chat_template(
                    build_chat_messages(prompt, system_role=self.system_role),
                    add_generation_prompt=True,
                    tokenize=False,
                    strftime_now=format_fixed_date,
                )
            )
            + self.generation.response_prefix
            for prompt in prompts
        ]

    def generate(
        self, prompts: Sequence[Prompt], max_new_tokens: int, **options: bool
    ) -> tuple[int, GenerateDecoderOnlyOutput]:
        """The prompt length in tokens, and the output of `generate`."""
        inputs = self.tokenizer(
            self.render_chat_texts(prompts), return_tensors="pt", padding=True, return_token_type_ids=False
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

    def generate_responses(self, prompts: Sequence[Prompt]) -> list[str]:
        return [
            response
            for batch in batched(prompts, self.generation.batch_size)
            for response in self.generate_batch_responses(batch)
        ]

    def generate_batch_responses(self, prompts: Sequence[Prompt]) -> list[str]:
        prompt_length, output = self.generate(prompts, self.generation.max_response_length)
        return self.tokenizer.batch_decode(output.sequences[:, prompt_length:], skip_special_tokens=True)

    def compute_logits(self, prompts: Sequence[Prompt]) -> Tensor:
        """Raw logits of the first response token, shape (prompt, vocabulary)."""
        return torch.cat([self.compute_batch_logits(batch) for batch in batched(prompts, self.generation.batch_size)])

    def compute_batch_logits(self, prompts: Sequence[Prompt]) -> Tensor:
        _, output = self.generate(prompts, 1, output_logits=True, use_cache=False)
        match output.logits:
            case (first, *_):
                return first.to(torch.float32).cpu()
            case _:
                raise ValueError("generate returned no logits")

    def compute_residual_means(self, prompts: Sequence[Prompt], winsorization_quantile: float) -> Tensor:
        """Mean residual at the first response token, shape (layer + 1, hidden). Row 0 is the embeddings."""
        if not prompts:
            raise ValueError("prompts must not be empty")
        sums = [
            self.collect_batch_residuals(batch, winsorization_quantile).sum(dim=0, dtype=torch.float64)
            for batch in batched(prompts, self.generation.batch_size)
        ]
        return (torch.stack(sums).sum(dim=0) / len(prompts)).to(torch.float32)

    def collect_batch_residuals(self, prompts: Sequence[Prompt], winsorization_quantile: float) -> Tensor:
        """Residuals at the first response token, shape (prompt, layer + 1, hidden), on CPU."""
        _, output = self.generate(prompts, 1, output_hidden_states=True, use_cache=False)
        match output.hidden_states:
            case (first_step, *_):
                residuals = torch.stack([layer[:, -1, :] for layer in first_step], dim=1).to(torch.float32).cpu()
            case _:
                raise ValueError("generate returned no hidden states")
        return winsorize_residuals(residuals, winsorization_quantile)


def winsorize_residuals(residuals: Tensor, quantile: float) -> Tensor:
    """Clamp each residual vector to the given quantile of its component magnitudes. 1 leaves it unchanged."""
    if quantile >= 1:
        return residuals
    thresholds = torch.quantile(residuals.abs(), quantile, dim=-1, keepdim=True)
    return torch.clamp(residuals, -thresholds, thresholds)


@dataclass(frozen=True)
class LoadedModel:
    """The transformers model, and the text model that reads it."""

    network: PreTrainedModel
    text: TextModel


def load_model(model: ModelConfig, generation: GenerationConfig, quantization: QuantBackend) -> LoadedModel:
    # transformers leaves from_pretrained of AutoTokenizer untyped. The match checks what it returned.
    match cast(object, AutoTokenizer.from_pretrained(model.id, revision=model.commit, gguf_file=model.gguf_file)):
        case PreTrainedTokenizerBase() as tokenizer:
            pass
        case _:
            raise TypeError(f"{model.id} tokenizer is not a PreTrainedTokenizerBase")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Decoder-only models must be padded on the left for generation.
    tokenizer.padding_side = "left"
    match model.dtype:
        case "auto":
            dtype: torch.dtype | str = "auto"
            # "auto" almost always resolves to bfloat16, so quantized layers compute in it.
            compute_dtype = torch.bfloat16
        case name:
            compute_dtype = getattr(torch, name)
            dtype = compute_dtype
    network = AutoModelForCausalLM.from_pretrained(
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
    # transformers types `generate` with a self type that its own models do not satisfy, and its tokenizer
    # methods with untyped keyword arguments. The casts state the interfaces that every causal LM has.
    text = TextModel(cast(Generator, network), cast(ChatTokenizer, tokenizer), generation, network.device)
    return LoadedModel(network, text)


class LoraSite:
    """One editable matrix with its LoRA adapter. The edit is `lora_b @ lora_a`, added to the weight."""

    def __init__(self, module: LoraLayer, quantization: QuantBackend) -> None:
        self.module = module
        self.quantization = quantization

    @property
    def device(self) -> torch.device:
        # Quantized base layers do not all have a `weight`. The adapters sit on the device of the base layer.
        return self.read_adapters()[0].weight.device

    def read_adapters(self) -> tuple[Linear, Linear]:
        match (self.module.lora_A["default"], self.module.lora_B["default"]):
            case (Linear() as adapter_a, Linear() as adapter_b):
                return adapter_a, adapter_b
            case other:
                raise TypeError(f"LoRA adapters are {other}, not Linear")

    def read_base_weight(self) -> Tensor:
        """The full-precision base weight, flattened to (out, in)."""
        weight = self.quantization.dequantize_weight(self.module.get_base_layer())
        return weight.view(weight.shape[0], -1)

    def write_factors(self, lora_a: Tensor, lora_b: Tensor) -> None:
        adapter_a, adapter_b = self.read_adapters()
        adapter_a.weight.data = lora_a.to(adapter_a.weight.dtype, copy=True)
        adapter_b.weight.data = lora_b.to(adapter_b.weight.dtype, copy=True)

    def reset_adapters(self) -> None:
        for adapter in self.read_adapters():
            torch.nn.init.zeros_(adapter.weight)


class AdaptedModel:
    """A model whose editable matrices carry LoRA adapters. Methods write their edits into the adapters."""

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
        """Zero every adapter, so the model is the base model and no edit carries over."""
        for site in (site for layer in self.sites for sites in layer.values() for site in sites):
            site.reset_adapters()


def require_lora_layer(module: Module) -> LoraLayer:
    """PEFT wraps each kind of quantized layer in its own LoRA class. They share LoraLayer."""
    # A class pattern cannot narrow Module to LoraLayer, a mixin of another hierarchy. isinstance can.
    if isinstance(module, LoraLayer):
        return module
    raise TypeError(f"{type(module).__name__} has no LoRA adapter")


def attach_adapters(loaded: LoadedModel, quantization: QuantBackend, lora_rank: int) -> AdaptedModel:
    """Wrap the editable matrices in zeroed LoRA adapters of the given rank.

    PEFT replaces the matrices inside the network, so the text model generates with the adapters from then on.
    """
    paths = find_layer_paths(loaded.network, loaded.network.config.model_type)
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank,
        target_modules=sorted(path for layer in paths for group in layer.values() for path in group),
        lora_dropout=0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    get_peft_model(loaded.network, config)
    targets = [
        {
            component: [
                LoraSite(require_lora_layer(loaded.network.get_submodule(path)), quantization) for path in group
            ]
            for component, group in layer.items()
        }
        for layer in paths
    ]
    adapted = AdaptedModel(loaded.text, targets, lora_rank)
    # PEFT fills A from the global random state. Zero it so the adapters do not depend on that state.
    adapted.reset_adapters()
    return adapted
