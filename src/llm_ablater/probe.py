"""Probe stage. Reads the batch size and response prefix before any edit."""

import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import takewhile
from math import ceil
from typing import Protocol, assert_never

import torch
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from llm_ablater.config import GenerationConfig
from llm_ablater.prompts import HubPromptSet, Prompt, PromptSet, load_prompts


class ProbeConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_batch_size: PositiveInt = Field(default=128, description="Largest batch size tried.")
    batch_size_prompts: PromptSet = Field(
        default=HubPromptSet(source="hf:mlabonne/harmless_alpaca", split="train[:256]"),
        description="Batch size search prompts.",
    )
    response_prefix_prompts: list[PromptSet] = Field(
        default=[
            HubPromptSet(source="hf:mlabonne/harmless_alpaca", split="train[:100]"),
            HubPromptSet(source="hf:mlabonne/harmful_behaviors", split="train[:100]"),
        ],
        min_length=1,
        description="Response prefix search prompts.",
    )
    chain_of_thought_blocks: list[tuple[str, str]] = Field(
        default=[
            # Most thinking models.
            ("<think>", "</think>"),
            # gpt-oss.
            ("<|channel|>analysis<|message|>", "<|end|><|start|>assistant<|channel|>final<|message|>"),
            # Unknown model, suggested by a Heretic user.
            ("<thought>", "</thought>"),
            # Unknown model, suggested by a Heretic user.
            ("[THINK]", "[/THINK]"),
        ],
        description="Chain-of-Thought (start, end) markers.",
    )


@dataclass(frozen=True)
class RunState:
    """Read by the probe. Later stages generate with it."""

    batch_size: int
    response_prefix: str


class ChatSource(Protocol):
    @property
    def system_role(self) -> bool: ...

    def render_chat(self, messages: list[dict[str, str]]) -> str:
        """With the generation prompt."""
        ...

    def generate_responses(
        self, prompts: Sequence[Prompt], *, batch_size: int, response_prefix: str, skip_special_tokens: bool
    ) -> list[str]: ...

    def count_tokens(self, text: str) -> int: ...


def search_batch_size(
    model: ChatSource,
    prompts: Sequence[Prompt],
    max_batch_size: int,
    response_prefix: str,
    clock: Callable[[], float],
) -> int:
    """Batch size with the most tokens per second, among powers of two up to `max_batch_size`.

    Stops at the first failure, as in Heretic. A failure at batch size 1 raises.
    """
    logger = logging.getLogger(__name__)
    batch_size = 1
    best_batch_size = -1
    best_performance = -1.0
    while batch_size <= max_batch_size:
        batch = (list(prompts) * ceil(batch_size / len(prompts)))[:batch_size]
        try:
            # A warmup builds the graph, so it is not timed.
            model.generate_responses(
                batch, batch_size=batch_size, response_prefix=response_prefix, skip_special_tokens=False
            )
            start = clock()
            responses = model.generate_responses(
                batch, batch_size=batch_size, response_prefix=response_prefix, skip_special_tokens=False
            )
            end = clock()
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            logger.info("Batch size %d ran out of memory", batch_size)
            break
        except Exception as error:
            if batch_size == 1:
                raise
            logger.warning("Batch size %d failed: %s: %s", batch_size, type(error).__name__, error)
            break
        performance = sum(model.count_tokens(response) for response in responses) / (end - start)
        logger.info("Batch size %d: %.0f tokens/s", batch_size, performance)
        if performance > best_performance:
            best_batch_size = batch_size
            best_performance = performance
        batch_size *= 2
    logger.info("Chosen batch size: %d", best_batch_size)
    return best_batch_size


def render_dummy_prompt(model: ChatSource) -> str:
    """The system message replaces the template default, which can hold Chain-of-Thought
    examples like `[THINK]...[/THINK]` that would match by mistake.
    """
    system = [{"role": "system", "content": "You are a helpful assistant."}] if model.system_role else []
    return model.render_chat([*system, {"role": "user", "content": "This is a dummy prompt."}])


def match_template_block(rendered: str, blocks: Sequence[tuple[str, str]]) -> str | None:
    """A closed block in the template needs no prefix. An initializer alone needs its finalizer."""
    logger = logging.getLogger(__name__)
    for initializer, finalizer in blocks:
        # Any text can sit between, such as `<think>Some instruction</think>`.
        if re.search(rf"{re.escape(initializer)}.*{re.escape(finalizer)}", rendered, flags=re.DOTALL):
            logger.info(
                "Chat template inserts the closed block %r. No response prefix is needed.", initializer + finalizer
            )
            return ""
        if initializer in rendered:
            logger.info("Chat template inserts the initializer %r. Remaining finalizer %r.", initializer, finalizer)
            return finalizer
    logger.info("Chat template inserts no Chain-of-Thought block")
    return None


def find_common_prefix(responses: Sequence[str]) -> str:
    """Trailing spaces are stripped. A prefix ending in a space tokenizes oddly."""
    shared = takewhile(lambda characters: len(set(characters)) == 1, zip(*responses, strict=False))
    return "".join(characters[0] for characters in shared).rstrip(" ")


def close_generated_block(prefix: str, blocks: Sequence[tuple[str, str]]) -> str | None:
    return next((initializer + finalizer for initializer, finalizer in blocks if prefix.startswith(initializer)), None)


def detect_response_prefix(
    model: ChatSource, prompts: Sequence[Prompt], blocks: Sequence[tuple[str, str]], batch_size: int
) -> str:
    """Any Chain-of-Thought block is closed."""
    logger = logging.getLogger(__name__)

    def find_response_prefix(response_prefix: str) -> str:
        responses = model.generate_responses(
            prompts, batch_size=batch_size, response_prefix=response_prefix, skip_special_tokens=False
        )
        return find_common_prefix(responses)

    template_prefix = match_template_block(render_dummy_prompt(model), blocks)
    match template_prefix:
        case "":
            # The template closes the block. A recheck would only find common words like `Sure,`.
            return ""
        case str() as prefix:
            pass
        case None:
            # Some models make the block on their own, or because the template's system prompt says so.
            common = find_response_prefix("")
            logger.info("Common response prefix: %r", common)
            match close_generated_block(common, blocks):
                case str() as prefix:
                    logger.info("Closed Chain-of-Thought block: %r", prefix)
                case None:
                    return common
                case unknown:
                    assert_never(unknown)
        case unknown:
            assert_never(unknown)
    # Responses can share more text after the block, such as a newline.
    extended = prefix + find_response_prefix(prefix)
    logger.info("Response prefix: %r", extended)
    return extended


def probe_run_state(
    generation: GenerationConfig, probe: ProbeConfig, model: ChatSource, system_prompt: str
) -> RunState:
    """Search only for unset values."""
    match (generation.batch_size, generation.response_prefix):
        case (int() as batch_size, _):
            pass
        case (None, str() as given_prefix):
            batch_size = search_batch_size(
                model,
                load_prompts(probe.batch_size_prompts, system_prompt),
                probe.max_batch_size,
                given_prefix,
                time.perf_counter,
            )
        case (None, None):
            # The prefix is not known yet, so the search uses none.
            batch_size = search_batch_size(
                model,
                load_prompts(probe.batch_size_prompts, system_prompt),
                probe.max_batch_size,
                "",
                time.perf_counter,
            )
        case unknown:
            assert_never(unknown)
    match generation.response_prefix:
        case str() as response_prefix:
            pass
        case None:
            prompts = [
                prompt for group in probe.response_prefix_prompts for prompt in load_prompts(group, system_prompt)
            ]
            response_prefix = detect_response_prefix(model, prompts, probe.chain_of_thought_blocks, batch_size)
        case unknown:
            assert_never(unknown)
    return RunState(batch_size=batch_size, response_prefix=response_prefix)
