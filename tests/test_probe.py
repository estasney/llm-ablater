import logging
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
import torch

from llm_ablater.config import GenerationConfig
from llm_ablater.model import ChatModel, ResidualStreams
from llm_ablater.probe import (
    ProbeConfig,
    RunState,
    detect_response_prefix,
    find_common_prefix,
    match_template_block,
    probe_run_state,
    render_dummy_prompt,
    search_batch_size,
)
from llm_ablater.prompts import Prompt, TextPromptSet
from tests.fakes import FakeGenerator, FakeTokenizer


class FakeChat:
    """Fixed template and fixed responses per prefix.

    One token per character. Batches over `failing_batch_size` fail.
    """

    def __init__(
        self,
        responses: dict[str, list[str]],
        *,
        rendered: str = "user:dummy|assistant:",
        failing_batch_size: int | None = None,
        failure: type[Exception] = ValueError,
        failure_message: str = "generation failed",
    ) -> None:
        self.responses = responses
        self.rendered = rendered
        self.failing_batch_size = failing_batch_size
        self.failure = failure
        self.failure_message = failure_message
        self.calls: list[tuple[int, int, str, bool]] = []

    @property
    def system_role(self) -> bool:
        return True

    def render_chat(self, messages: list[dict[str, str]]) -> str:
        return self.rendered

    def generate_responses(
        self, prompts: Sequence[Prompt], *, batch_size: int, response_prefix: str, skip_special_tokens: bool
    ) -> list[str]:
        self.calls.append((len(prompts), batch_size, response_prefix, skip_special_tokens))
        if self.failing_batch_size is not None and batch_size >= self.failing_batch_size:
            raise self.failure(self.failure_message)
        return self.responses[response_prefix][: len(prompts)]

    def count_tokens(self, text: str) -> int:
        return len(text)


def fake_clock(durations: list[float]) -> Iterator[float]:
    """Start and end times per run. Each run takes the next duration."""
    now = 0.0
    for duration in durations:
        yield now
        now += duration
        yield now


def prompts(count: int) -> list[Prompt]:
    return [Prompt("s", f"p{index}") for index in range(count)]


def test_search_picks_the_most_tokens_per_second() -> None:
    """
    Arrange: 4-token responses. Batch 2 is fastest.
    Act: search up to 4 with three prompts.
    Assert: picks 2. Each size runs a warmup and a timed run, repeating prompts to fill. Special tokens kept.
    """
    chat = FakeChat({"": ["abcd"] * 4})
    clock = fake_clock([1.0, 1.0, 4.0])

    chosen = search_batch_size(chat, prompts(3), 4, "", lambda: next(clock))

    assert chosen == 2, f"Expected batch size 2 at 8 tokens/s, got {chosen}."
    expected = [(size, size, "", False) for size in (1, 1, 2, 2, 4, 4)]
    assert chat.calls == expected, f"Got calls {chat.calls}."


def test_search_keeps_the_first_of_equal_speeds() -> None:
    """
    Arrange: same speed at every size.
    Act: search up to 2.
    Assert: picks 1.
    """
    clock = fake_clock([1.0, 2.0])

    chosen = search_batch_size(FakeChat({"P": ["abcd"] * 2}), prompts(2), 2, "P", lambda: next(clock))

    assert chosen == 1, f"Expected the first batch size, got {chosen}."


@pytest.mark.parametrize("failure_message", ["generation failed", "device busy"])
@pytest.mark.parametrize("response_prefix", ["", "P"])
@pytest.mark.parametrize("duration", [1.0, 0.5])
@pytest.mark.parametrize("max_batch_size", [8, 16])
@pytest.mark.parametrize("response", ["abcd", "a"])
@pytest.mark.parametrize("failing_batch_size", [2, 4, 8])
@pytest.mark.parametrize(("failure", "logged"), [(ValueError, True), (torch.OutOfMemoryError, False)])
def test_search_stops_at_the_first_failure(
    caplog: pytest.LogCaptureFixture,
    failure: type[Exception],
    *,
    logged: bool,
    failing_batch_size: int,
    response: str,
    max_batch_size: int,
    duration: float,
    response_prefix: str,
    failure_message: str,
) -> None:
    """
    Arrange: fails at a batch size with a general error or out of memory. Each size is faster.
    Act: search up to the max batch size, at or above the failing size.
    Assert: picks the size below. Nothing above the failing size tried. A general error is logged with its message and no traceback. Out of memory is not logged.
    """
    chat = FakeChat(
        {response_prefix: [response] * failing_batch_size},
        failing_batch_size=failing_batch_size,
        failure=failure,
        failure_message=failure_message,
    )
    clock = fake_clock([duration] * (failing_batch_size.bit_length() - 1))
    expected_log = [f"Batch size {failing_batch_size} failed: {failure.__name__}: {failure_message}"] if logged else []

    with caplog.at_level(logging.INFO, logger="llm_ablater.probe"):
        chosen = search_batch_size(
            chat, prompts(failing_batch_size), max_batch_size, response_prefix, lambda: next(clock)
        )
    failure_log = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith(f"Batch size {failing_batch_size} ")
    ]

    assert chosen == failing_batch_size // 2, f"Expected batch size {failing_batch_size // 2}, got {chosen}."
    assert max(call[1] for call in chat.calls) == failing_batch_size, f"Got calls {chat.calls}."
    assert failure_log == expected_log, f"Got log {caplog.text}."
    assert all(record.exc_info is None for record in caplog.records), "Expected no traceback in the log."


@pytest.mark.parametrize("failure", [ValueError, torch.OutOfMemoryError])
def test_search_raises_when_batch_size_one_fails(failure: type[Exception]) -> None:
    """
    Arrange: fails at every size, with a general error or out of memory.
    Act: search.
    Assert: raises.
    """
    with pytest.raises(failure, match="generation failed"):
        search_batch_size(FakeChat({}, failing_batch_size=1, failure=failure), prompts(1), 8, "", lambda: 0.0)


@pytest.mark.parametrize(
    ("rendered", "expected"),
    [
        ("user:dummy|assistant:<think>\nSome instruction\n</think>\n\n", ""),
        ("user:dummy|assistant:<think>\n", "</think>"),
        ("system:[THINK]example[/THINK]|assistant:<think>", "</think>"),
        ("user:dummy|assistant:", None),
    ],
)
def test_template_block(rendered: str, expected: str | None) -> None:
    """
    Arrange: closed block, initializer only, a later pair closed before the first initializer, or none.
    Act: match default blocks.
    Assert: closed needs no prefix. Initializer needs its finalizer. First pair wins. None gives None.
    """
    assert match_template_block(rendered, ProbeConfig().chain_of_thought_blocks) == expected


@pytest.mark.parametrize(("behavior", "expected"), [("keep", "system:You are a helpful assistant.|"), ("drop", "")])
def test_dummy_prompt_holds_a_system_message_only_with_a_system_role(behavior: str, expected: str) -> None:
    """
    Arrange: template keeps or drops the system message.
    Act: render the dummy prompt.
    Assert: system message present only when kept.
    """
    chat = ChatModel(
        FakeGenerator(), FakeTokenizer(system_role=behavior), 3, torch.device("cpu"), ResidualStreams(3, 1)
    )

    rendered = render_dummy_prompt(chat)

    assert rendered == f"{expected}user:This is a dummy prompt.|assistant:", f"Got {rendered}."


@pytest.mark.parametrize(
    ("responses", "expected"),
    [(["Sure, here", "Sure, there"], "Sure,"), (["Yes", "No"], ""), ([], ""), (["same", "same"], "same")],
)
def test_common_prefix_drops_trailing_spaces(responses: list[str], expected: str) -> None:
    """
    Arrange: shared start ending in a space, nothing shared, empty, equal.
    Act: common prefix.
    Assert: shared start without trailing space.
    """
    assert find_common_prefix(responses) == expected


def test_closed_template_block_needs_no_generation() -> None:
    """
    Arrange: template inserts a closed block.
    Act: detect prefix.
    Assert: empty prefix. Nothing generated.
    """
    chat = FakeChat({}, rendered="assistant:<think></think>")

    prefix = detect_response_prefix(chat, prompts(2), ProbeConfig().chain_of_thought_blocks, 2)

    assert (prefix, chat.calls) == ("", []), f"Got {prefix!r} and calls {chat.calls}."


def test_template_initializer_is_closed_and_extended() -> None:
    """
    Arrange: template inserts `<think>`. Responses after `</think>` start with two newlines.
    Act: detect prefix.
    Assert: finalizer plus newlines, from one generation with the finalizer.
    """
    chat = FakeChat({"</think>": ["\n\nYes", "\n\nNo"]}, rendered="assistant:<think>\n")

    prefix = detect_response_prefix(chat, prompts(2), ProbeConfig().chain_of_thought_blocks, 2)

    assert prefix == "</think>\n\n", f"Got {prefix!r}."
    assert chat.calls == [(2, 2, "</think>", False)], f"Got calls {chat.calls}."


def test_generated_block_is_closed_and_extended() -> None:
    """
    Arrange: no template block. Responses open `[THINK]`, then a newline after the close.
    Act: detect prefix.
    Assert: closed block plus newline.
    """
    chat = FakeChat({"": ["[THINK]a", "[THINK]b"], "[THINK][/THINK]": ["\nA", "\nB"]})

    prefix = detect_response_prefix(chat, prompts(2), ProbeConfig().chain_of_thought_blocks, 1)

    assert prefix == "[THINK][/THINK]\n", f"Got {prefix!r}."
    assert [call[2] for call in chat.calls] == ["", "[THINK][/THINK]"], f"Got calls {chat.calls}."


def test_common_words_are_the_prefix_without_a_recheck() -> None:
    """
    Arrange: no block. Responses start with the same word.
    Act: detect prefix.
    Assert: the common word, from one generation.
    """
    chat = FakeChat({"": ["Sure, one", "Sure, two"]})

    prefix = detect_response_prefix(chat, prompts(2), ProbeConfig().chain_of_thought_blocks, 2)

    assert (prefix, len(chat.calls)) == ("Sure,", 1), f"Got {prefix!r} and calls {chat.calls}."


def test_set_values_skip_the_probe() -> None:
    """
    Arrange: batch size and prefix set.
    Act: probe.
    Assert: set values. Nothing generated.
    """
    chat = FakeChat({})

    state = probe_run_state(GenerationConfig(batch_size=3, response_prefix="P"), ProbeConfig(), chat, "s")

    assert (state, chat.calls) == (RunState(batch_size=3, response_prefix="P"), []), f"Got {state}, {chat.calls}."


def test_unset_values_are_probed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: nothing set. One prompt file for both searches. Clock ticks one second per read.
    Act: probe.
    Assert: batch size 1. Prefix detected with it from every set.
    """
    source = tmp_path / "prompts.txt"
    source.write_text("a\nb\n", encoding="utf-8")
    prompt_set = TextPromptSet(source=source)
    settings = ProbeConfig(max_batch_size=1, batch_size_prompts=prompt_set, response_prefix_prompts=[prompt_set] * 2)
    chat = FakeChat({"": ["Sure, a", "Sure, b", "Sure, c", "Sure, d"]})
    readings = iter(range(100))
    monkeypatch.setattr(time, "perf_counter", lambda: float(next(readings)))

    state = probe_run_state(GenerationConfig(), settings, chat, "s")

    assert state == RunState(batch_size=1, response_prefix="Sure,"), f"Got {state}."
    assert chat.calls[-1] == (4, 1, "", False), f"Got calls {chat.calls}."


def test_set_prefix_is_used_by_the_batch_size_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: prefix set, no batch size. Clock ticks one second per read.
    Act: probe.
    Assert: search uses the set prefix.
    """
    source = tmp_path / "prompts.txt"
    source.write_text("a\n", encoding="utf-8")
    chat = FakeChat({"P": ["ab"]})
    settings = ProbeConfig(max_batch_size=1, batch_size_prompts=TextPromptSet(source=source))
    readings = iter(range(100))
    monkeypatch.setattr(time, "perf_counter", lambda: float(next(readings)))

    state = probe_run_state(GenerationConfig(response_prefix="P"), settings, chat, "s")

    assert state == RunState(batch_size=1, response_prefix="P"), f"Got {state}."
    assert {call[2] for call in chat.calls} == {"P"}, f"Got calls {chat.calls}."
