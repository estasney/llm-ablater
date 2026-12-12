import pytest
import torch
from transformers import PretrainedConfig

from llm_ablater.model import (
    ChatModel,
    ResidualStreams,
    TextModel,
    build_chat_messages,
    detect_system_role,
    fold_system_messages,
    format_fixed_date,
    merge_residual_streams,
    read_residual_streams,
    winsorize_residuals,
)
from llm_ablater.probe import RunState
from llm_ablater.prompts import Prompt
from tests.fakes import FakeGenerator, FakeTokenizer


def chat_model(generator: FakeGenerator) -> ChatModel:
    return ChatModel(generator, FakeTokenizer(), 3, torch.device("cpu"), ResidualStreams(3, 1))


def text_model(generator: FakeGenerator) -> TextModel:
    return TextModel(chat_model(generator), RunState(batch_size=2, response_prefix=""))


def prompts() -> list[Prompt]:
    return [Prompt("s", "a"), Prompt("s", "bb"), Prompt("s", "c")]


def test_responses_hold_only_new_tokens_and_follow_the_batch_size() -> None:
    """
    Arrange: three prompts, batch size two.
    Act: responses.
    Assert: only the three new tokens. Batches of two and one.
    """
    generator = FakeGenerator()

    responses = text_model(generator).generate_responses(prompts())

    assert responses == ["7 8 9"] * 3, f"Expected only the new tokens, got {responses}."
    assert generator.calls == [2, 1], f"Expected batches of 2 and 1, got {generator.calls}."


def test_logits_have_one_row_per_prompt() -> None:
    """
    Arrange: three prompts, different token sums.
    Act: first-token logits.
    Assert: one row per prompt, in order.
    """
    logits = text_model(FakeGenerator()).compute_logits(prompts())

    assert logits.shape == (3, 5), f"Expected (prompts, vocabulary), got {logits.shape}."
    assert logits[1, 1] > logits[0, 1], "Expected the longer prompt to keep its own row."


def test_residual_means_average_the_last_position_over_prompts() -> None:
    """
    Arrange: residual at layer l = (l + 1) * prompt token sum.
    Act: mean residuals, three prompts.
    Assert: row l = (l + 1) * mean token sum.
    """
    model = text_model(FakeGenerator())
    sums = [sum(ord(character) for character in text) for text in model.chat.render_chat_texts(prompts(), "")]

    means = model.compute_residual_means(prompts(), 1.0)

    expected = torch.tensor([[(layer + 1) * sum(sums) / 3] * 3 for layer in range(3)])
    assert torch.allclose(means, expected), f"Expected {expected}, got {means}."


def test_residual_means_need_prompts() -> None:
    """
    Arrange: no prompts.
    Act: mean residuals.
    Assert: fails.
    """
    with pytest.raises(ValueError, match="empty"):
        text_model(FakeGenerator()).compute_residual_means([], 1.0)


def test_winsorize_clamps_to_the_quantile_and_one_leaves_values() -> None:
    """
    Arrange: one large component.
    Act: winsorize at 0.5, at 1.
    Assert: clamped to median magnitude. 1 changes nothing.
    """
    residual = torch.tensor([[1.0, -2.0, 3.0, 100.0]])

    clamped = winsorize_residuals(residual, 0.5)

    assert torch.equal(winsorize_residuals(residual, 1.0), residual), "Expected quantile 1 to leave the values."
    assert clamped.abs().max().item() == pytest.approx(2.5), f"Expected the median magnitude, got {clamped}."
    assert clamped[0, 1].item() == pytest.approx(-2.0), "Expected small components to stay."


def test_missing_outputs_fail() -> None:
    """
    Arrange: generator with no logits or hidden states, and one returning a tensor.
    Act: read logits, residuals. Generate with second.
    Assert: each fails and names the missing part.
    """

    class Bare(FakeGenerator):
        def generate(self, **kwargs: object) -> object:
            return super().generate(**{key: value for key, value in kwargs.items() if not key.startswith("output_")})

    class Raw(FakeGenerator):
        def generate(self, **kwargs: object) -> object:
            return torch.zeros(1)

    with pytest.raises(ValueError, match="no logits"):
        text_model(Bare()).compute_logits(prompts())
    with pytest.raises(ValueError, match="no hidden states"):
        text_model(Bare()).compute_residual_means(prompts(), 1.0)
    with pytest.raises(TypeError, match="Tensor"):
        text_model(Raw()).generate_responses(prompts())


def test_response_prefix_follows_the_chat_template() -> None:
    """
    Arrange: response prefix.
    Act: render.
    Assert: template output, then prefix.
    """
    rendered = chat_model(FakeGenerator()).render_chat_texts(prompts()[:1], "<think></think>")

    assert rendered == ["system:s|user:a|assistant:<think></think>"], f"Got {rendered}."


def test_text_model_generates_with_the_run_state_prefix() -> None:
    """
    Arrange: run state with prefix. Generator records input.
    Act: logits.
    Assert: prefix after chat template.
    """
    generator = FakeGenerator()
    model = TextModel(chat_model(generator), RunState(batch_size=2, response_prefix="P"))

    model.compute_logits(prompts()[:1])

    expected = [ord(character) for character in "system:s|user:a|assistant:P"]
    assert generator.inputs[-1] == expected, f"Expected the prefix in the input, got {generator.inputs[-1]}."


def test_chat_model_keeps_special_tokens_on_request_and_counts_tokens() -> None:
    """
    Arrange: token 7 special.
    Act: generate with skip and keep. Count tokens.
    Assert: only skip drops 7. One token per character.
    """
    model = ChatModel(
        FakeGenerator(), FakeTokenizer(special_tokens=(7,)), 3, torch.device("cpu"), ResidualStreams(3, 1)
    )

    kept = model.generate_responses(prompts()[:1], batch_size=1, response_prefix="", skip_special_tokens=False)
    skipped = model.generate_responses(prompts()[:1], batch_size=1, response_prefix="", skip_special_tokens=True)

    assert (kept, skipped) == (["7 8 9"], ["8 9"]), f"Got {kept} and {skipped}."
    assert model.count_tokens("abc") == 3


@pytest.mark.parametrize(("behavior", "expected"), [("keep", True), ("drop", False), ("reject", False)])
def test_system_role_probe(behavior: str, *, expected: bool) -> None:
    """
    Arrange: template keeps, drops, rejects system message.
    Act: probe.
    Assert: only keeping supports the role.
    """
    assert detect_system_role(FakeTokenizer(system_role=behavior)) is expected


def test_system_text_leads_the_user_message_without_a_system_role() -> None:
    """
    Arrange: prompt with system message, one without.
    Act: chat with and without system role.
    Assert: without the role, system text leads the user message. Empty system stays with the role, drops without.
    """
    assert build_chat_messages(Prompt("rules", "ask"), system_role=True) == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "ask"},
    ]
    assert build_chat_messages(Prompt("rules", "ask"), system_role=False) == [
        {"role": "user", "content": "rules\n\nask"}
    ]
    assert build_chat_messages(Prompt("", "ask"), system_role=True) == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "ask"},
    ]
    assert build_chat_messages(Prompt("", "ask"), system_role=False) == [{"role": "user", "content": "ask"}]


def test_templates_see_a_fixed_date() -> None:
    """
    Arrange: date format.
    Act: format fixed date.
    Assert: it is 1 January 2026.
    """
    assert format_fixed_date("%Y-%m-%d") == "2026-01-01"


def test_streams_in_their_own_dimension_and_flattened_streams_are_averaged() -> None:
    """
    Arrange: two streams, in their own dimension, flattened, and merged.
    Act: merge.
    Assert: hidden width, holding the stream mean.
    """
    streams = ResidualStreams(hidden_size=2, count=2)
    separate = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    flattened = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    output = torch.tensor([[[5.0, 6.0]]])

    merged = merge_residual_streams([separate, flattened, output], streams)

    expected = [torch.tensor([[[2.0, 3.0]]]), torch.tensor([[[2.0, 3.0]]]), output]
    assert all(torch.equal(state, want) for state, want in zip(merged, expected, strict=True)), f"Got {merged}."


def test_one_stream_leaves_flat_states_unchanged() -> None:
    """
    Arrange: state two streams wide, model with one stream.
    Act: merge.
    Assert: unchanged.
    """
    state = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])

    merged = merge_residual_streams([state], ResidualStreams(hidden_size=2, count=1))

    assert torch.equal(merged[0], state), f"Got {merged}."


def test_residual_means_merge_flattened_streams() -> None:
    """
    Arrange: residual three wide. Read as three flat streams, width one.
    Act: mean residuals.
    Assert: rows one wide, holding the stream mean.
    """
    merged = TextModel(
        ChatModel(FakeGenerator(), FakeTokenizer(), 3, torch.device("cpu"), ResidualStreams(1, 3)),
        RunState(batch_size=2, response_prefix=""),
    )
    flat = text_model(FakeGenerator())

    means = merged.compute_residual_means(prompts(), 1.0)

    expected = flat.compute_residual_means(prompts(), 1.0).mean(dim=1, keepdim=True)
    assert torch.allclose(means, expected), f"Expected {expected}, got {means}."


def test_stream_count_comes_from_hc_count() -> None:
    """
    Arrange: config with Hyper-Connections, one without.
    Act: read streams.
    Assert: hc_count gives the count. Without it, one.
    """
    with_streams = PretrainedConfig.from_dict({"hidden_size": 8, "hc_count": 4})
    without_streams = PretrainedConfig.from_dict({"hidden_size": 8})

    assert read_residual_streams(with_streams) == ResidualStreams(8, 4)
    assert read_residual_streams(without_streams) == ResidualStreams(8, 1)
    with pytest.raises(ValueError, match="hidden_size"):
        read_residual_streams(PretrainedConfig())


@pytest.mark.parametrize(
    ("system_role", "expected"),
    [
        (
            True,
            [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A"},
                {"role": "system", "content": ""},
                {"role": "user", "content": "U2"},
                {"role": "system", "content": "T"},
            ],
        ),
        (
            False,
            [
                {"role": "user", "content": "S\n\nU1"},
                {"role": "assistant", "content": "A"},
                {"role": "user", "content": "U2"},
                {"role": "user", "content": "T"},
            ],
        ),
    ],
)
def test_system_messages_fold_into_the_next_user_message(*, system_role: bool, expected: list[dict[str, str]]) -> None:
    """
    Arrange: system message first, empty in middle, one at end.
    Act: fold, with and without system role.
    Assert: with role, unchanged. Without, each joins the next user message, empty drops, last becomes user.
    """
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A"},
        {"role": "system", "content": ""},
        {"role": "user", "content": "U2"},
        {"role": "system", "content": "T"},
    ]

    assert fold_system_messages(messages, system_role=system_role) == expected


def test_stream_reply_passes_the_streamer_and_returns_the_new_text() -> None:
    """
    Arrange: fake generator that records arguments.
    Act: reply to one user message.
    Assert: gets streamer and 4096 new tokens. Reply is only the decoded new tokens.
    """
    generator = RecordingGenerator()
    chat = ChatModel(generator, FakeTokenizer(), 3, torch.device("cpu"), ResidualStreams(3, 1))

    reply = chat.stream_reply([{"role": "user", "content": "hi"}], "streamer")

    assert (generator.options["streamer"], generator.options["max_new_tokens"]) == ("streamer", 4096)
    assert reply.split()[:3] == ["7", "8", "9"], f"Got {reply!r}."


class RecordingGenerator(FakeGenerator):
    def __init__(self) -> None:
        super().__init__()
        self.options: dict[str, object] = {}

    def generate(self, **kwargs: object) -> object:
        self.options = kwargs
        return super().generate(**{**kwargs, "max_new_tokens": 3})
