import pytest
import torch

from llm_ablater.config import GenerationConfig
from llm_ablater.model import TextModel, build_chat_messages, detect_system_role, format_fixed_date, winsorize_residuals
from llm_ablater.prompts import Prompt
from tests.fakes import FakeGenerator, FakeTokenizer


def text_model(generator: FakeGenerator, **generation: int | str) -> TextModel:
    settings = GenerationConfig.model_validate({"batch_size": 2, "max_response_length": 3, **generation})
    return TextModel(generator, FakeTokenizer(), settings, torch.device("cpu"))


def prompts() -> list[Prompt]:
    return [Prompt("s", "a"), Prompt("s", "bb"), Prompt("s", "c")]


def test_responses_hold_only_new_tokens_and_follow_the_batch_size() -> None:
    """
    Arrange: three prompts and a batch size of two.
    Act: read the responses.
    Assert: each response holds the three new tokens only, and generation ran in batches of two and one.
    """
    generator = FakeGenerator()

    responses = text_model(generator).generate_responses(prompts())

    assert responses == ["7 8 9"] * 3, f"Expected only the new tokens, got {responses}."
    assert generator.calls == [2, 1], f"Expected batches of 2 and 1, got {generator.calls}."


def test_logits_have_one_row_per_prompt() -> None:
    """
    Arrange: three prompts with different token sums.
    Act: read the first-token logits.
    Assert: there is one row per prompt, in prompt order.
    """
    logits = text_model(FakeGenerator()).compute_logits(prompts())

    assert logits.shape == (3, 5), f"Expected (prompts, vocabulary), got {logits.shape}."
    assert logits[1, 1] > logits[0, 1], "Expected the longer prompt to keep its own row."


def test_residual_means_average_the_last_position_over_prompts() -> None:
    """
    Arrange: a generator whose residual for layer l is (l + 1) times the token sum of the prompt.
    Act: read the mean residuals of three prompts.
    Assert: row l is (l + 1) times the mean token sum.
    """
    model = text_model(FakeGenerator())
    sums = [sum(ord(character) for character in text) for text in model.render_chat_texts(prompts())]

    means = model.compute_residual_means(prompts(), 1.0)

    expected = torch.tensor([[(layer + 1) * sum(sums) / 3] * 3 for layer in range(3)])
    assert torch.allclose(means, expected), f"Expected {expected}, got {means}."


def test_residual_means_need_prompts() -> None:
    """
    Arrange: no prompts.
    Act: read the mean residuals.
    Assert: the read fails.
    """
    with pytest.raises(ValueError, match="empty"):
        text_model(FakeGenerator()).compute_residual_means([], 1.0)


def test_winsorize_clamps_to_the_quantile_and_one_leaves_values() -> None:
    """
    Arrange: a residual with one large component.
    Act: winsorize_residuals at the 0.5 quantile and at 1.
    Assert: the large component is clamped to the median magnitude, and 1 changes nothing.
    """
    residual = torch.tensor([[1.0, -2.0, 3.0, 100.0]])

    clamped = winsorize_residuals(residual, 0.5)

    assert torch.equal(winsorize_residuals(residual, 1.0), residual), "Expected quantile 1 to leave the values."
    assert clamped.abs().max().item() == pytest.approx(2.5), f"Expected the median magnitude, got {clamped}."
    assert clamped[0, 1].item() == pytest.approx(-2.0), "Expected small components to stay."


def test_missing_outputs_fail() -> None:
    """
    Arrange: a generator that returns neither logits nor hidden states, and one that returns a tensor.
    Act: read logits and residuals, and generate with the second one.
    Assert: each read fails and says what is missing.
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
    Arrange: a response prefix.
    Act: render a prompt.
    Assert: the rendered text is the template output followed by the prefix.
    """
    rendered = text_model(FakeGenerator(), response_prefix="<think></think>").render_chat_texts(prompts()[:1])

    assert rendered == ["system:s|user:a|assistant:<think></think>"], f"Got {rendered}."


@pytest.mark.parametrize(("behavior", "expected"), [("keep", True), ("drop", False), ("reject", False)])
def test_system_role_probe(behavior: str, *, expected: bool) -> None:
    """
    Arrange: a template that keeps, drops or rejects the system message.
    Act: probe it.
    Assert: only a template that keeps the system message supports the role.
    """
    assert detect_system_role(FakeTokenizer(system_role=behavior)) is expected


def test_system_text_leads_the_user_message_without_a_system_role() -> None:
    """
    Arrange: a prompt with a system message, and one without.
    Act: build the chat with and without a system role.
    Assert: without the role the system text leads the user message, and an empty system prompt is left out.
    """
    assert build_chat_messages(Prompt("rules", "ask"), system_role=True) == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "ask"},
    ]
    assert build_chat_messages(Prompt("rules", "ask"), system_role=False) == [
        {"role": "user", "content": "rules\n\nask"}
    ]
    assert build_chat_messages(Prompt("", "ask"), system_role=True) == [{"role": "user", "content": "ask"}]


def test_templates_see_a_fixed_date() -> None:
    """
    Arrange: a date format.
    Act: format the fixed date.
    Assert: it is 1 January 2026 on every run.
    """
    assert format_fixed_date("%Y-%m-%d") == "2026-01-01"
