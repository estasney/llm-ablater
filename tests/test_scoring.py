from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
from torch import Tensor

from llm_ablater.evaluation import Evaluation
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig, prepare_kl_divergence


@dataclass
class FakeOutputs:
    shift: float = 0.0
    calls: list[str] = field(default_factory=list)

    def generate_responses(self, prompts: Sequence[Prompt]) -> list[str]:
        self.calls.append("responses")
        return [prompt.user for prompt in prompts]

    def compute_logits(self, prompts: Sequence[Prompt]) -> Tensor:
        self.calls.append("logits")
        return torch.tensor([[1.0, 2.0, 3.0]] * len(prompts)) + torch.tensor([self.shift, 0.0, 0.0])


def test_evaluation_reads_each_output_once() -> None:
    """
    Arrange: evaluation, fake outputs.
    Act: read responses and logits twice.
    Assert: one model read per output kind.
    """
    outputs = FakeOutputs()
    evaluation = Evaluation(outputs)
    prompts = (Prompt("", "a"),)

    first = evaluation.generate_responses(prompts)
    evaluation.generate_responses(prompts)
    evaluation.compute_logits(prompts)
    evaluation.compute_logits(prompts)

    assert first == ["a"]
    assert outputs.calls == ["responses", "logits"], f"Expected one read per kind, got {outputs.calls}."


def test_kl_divergence_is_zero_for_the_baseline_and_grows_with_change(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: KL scorer on fake outputs.
    Act: score same, then shifted logits.
    Assert: same scores 0. Shifted scores above 0.
    """
    outputs = FakeOutputs()
    scorer = prepare_kl_divergence(KLDivergenceConfig(prompts=TextPromptSet(source=prompt_files[0])), outputs, "s")

    unchanged = scorer.compute_score(Evaluation(outputs))
    outputs.shift = 2.0
    changed = scorer.compute_score(Evaluation(outputs))

    assert unchanged == pytest.approx(0.0, abs=1e-7), f"Expected 0 for the baseline, got {unchanged}."
    assert changed > 0.1, f"Expected a positive divergence, got {changed}."
    assert scorer.name == "KL divergence"
    assert scorer.prompts[0] == Prompt("s", "w1 w2 w3"), "Expected the system prompt on each prompt."


def test_kl_divergence_formats_three_significant_figures(prompt_files: tuple[Path, Path]) -> None:
    scorer = prepare_kl_divergence(
        KLDivergenceConfig(prompts=TextPromptSet(source=prompt_files[0])), FakeOutputs(), "s"
    )

    assert [scorer.format_score(value) for value in (0.0, 0.00004, 0.083412, 1.274)] == [
        "0",
        "4e-05",
        "0.0834",
        "1.27",
    ]
