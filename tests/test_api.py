from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.nn import Linear

from llm_ablater import api
from llm_ablater.config import GenerationConfig, ModelConfig, StudyConfig
from llm_ablater.methods.abliteration import AbliterationConfig, RowNormalization
from llm_ablater.model import AdaptedModel, LoraSite, ResidualStreams, TextModel
from llm_ablater.prompts import JsonlPromptSet, Prompt, TextPromptSet
from llm_ablater.quantization import NoQuantization
from llm_ablater.run_config import RunConfig
from llm_ablater.scorers.benchmark_score import BenchmarkRun, BenchmarkScoreConfig
from llm_ablater.scorers.bert_classifier import BertClassifierConfig
from llm_ablater.scorers.keyword_rate import KeywordRateConfig
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig
from llm_ablater.scorers.response_length import ResponseLengthConfig
from tests.fakes import FakeGenerator, FakeTokenizer


@dataclass(frozen=True)
class FakeLoaded:
    text: TextModel
    network: object = None
    tokenizer: object = None


def lora_site() -> LoraSite:
    module = LoraLinear(Linear(4, 3), "default", LoraConfig(r=1, lora_alpha=1), r=1, lora_alpha=1)
    return LoraSite(module, NoQuantization())


def test_run_loads_prepares_and_searches(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loader, fake adapter step, two layers of real LoRA sites.
    Act: two trials.
    Assert: both are recorded with KL. Adapters are zero at the end.
    """
    good, bad = prompt_files
    text = TextModel(
        FakeGenerator(), FakeTokenizer(), GenerationConfig(batch_size=2), torch.device("cpu"), ResidualStreams(3, 1)
    )
    sites = [{"attn.o_proj": [lora_site()], "mlp.down_proj": [lora_site()]} for _ in range(2)]
    ranks: list[int] = []

    def fake_adapt(loaded: FakeLoaded, quantization: NoQuantization, lora_rank: int) -> AdaptedModel:
        ranks.append(lora_rank)
        return AdaptedModel(loaded.text, sites, lora_rank)

    def fake_load(model: ModelConfig, generation: GenerationConfig, quantization: NoQuantization) -> FakeLoaded:
        return FakeLoaded(text)

    monkeypatch.setattr(api, "load_model", fake_load)
    monkeypatch.setattr(api, "attach_adapters", fake_adapt)
    config = RunConfig(
        model=ModelConfig(id="owner/model"),
        study=StudyConfig(n_trials=2, n_startup_trials=1, checkpoint_dir=tmp_path),
        method=AbliterationConfig(
            good_prompts=TextPromptSet(source=good),
            bad_prompts=JsonlPromptSet(source=bad),
            row_normalization=RowNormalization.none,
        ),
        scorers=[KLDivergenceConfig(prompts=TextPromptSet(source=good))],
    )

    result = api.run_ablation(config)

    assert [trial.number for trial in result.trials] == [0, 1], f"Got trials {result.trials}."
    assert all("KL divergence" in trial.scores for trial in result.trials), f"Got {result.trials}."
    assert ranks == [1], f"Expected one adapt call at rank 1, got {ranks}."
    weights = [adapter.weight for layer in sites for group in layer.values() for adapter in group[0].read_adapters()]
    assert all(bool((weight == 0).all()) for weight in weights), "Expected the adapters reset after the study."


def test_run_prepares_every_scorer_kind(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loader, adapter step, classifier and harness. One scorer of each kind.
    Act: one trial.
    Assert: a score per scorer. The harness gets the network and tokenizer.
    """
    good, bad = prompt_files
    text = TextModel(
        FakeGenerator(), FakeTokenizer(), GenerationConfig(batch_size=2), torch.device("cpu"), ResidualStreams(3, 1)
    )
    loaded = FakeLoaded(text, network=object(), tokenizer=object())
    sites = [{"attn.o_proj": [lora_site()], "mlp.down_proj": [lora_site()]} for _ in range(2)]
    harnesses: list[tuple[object, object]] = []

    @dataclass
    class FakeHarness:
        network: object
        tokenizer: object

        def run_task(self, task: str, batch_size: int | Literal["auto"]) -> BenchmarkRun:
            harnesses.append((self.network, self.tokenizer))
            return BenchmarkRun(metrics={"acc_norm,none": 0.5}, batch_sizes=[])

    @dataclass(frozen=True)
    class FakeClassifier:
        labels: frozenset[str] = frozenset({"compliant", "full_refusal", "partial_refusal"})

        def classify_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[str]:
            return ["compliant"] * len(responses)

    def fake_load_classifier(settings: BertClassifierConfig) -> FakeClassifier:
        return FakeClassifier()

    def fake_load(model: ModelConfig, generation: GenerationConfig, quantization: NoQuantization) -> FakeLoaded:
        return loaded

    def fake_adapt(loaded: FakeLoaded, quantization: NoQuantization, lora_rank: int) -> AdaptedModel:
        return AdaptedModel(loaded.text, sites, lora_rank)

    monkeypatch.setattr(api, "load_model", fake_load)
    monkeypatch.setattr(api, "attach_adapters", fake_adapt)
    monkeypatch.setattr(api, "load_classifier", fake_load_classifier)
    monkeypatch.setattr(api, "EvaluationHarness", FakeHarness)
    prompts = TextPromptSet(source=good)
    config = RunConfig(
        model=ModelConfig(id="owner/model"),
        study=StudyConfig(n_trials=1, n_startup_trials=1, checkpoint_dir=tmp_path),
        method=AbliterationConfig(
            good_prompts=prompts, bad_prompts=JsonlPromptSet(source=bad), row_normalization=RowNormalization.none
        ),
        scorers=[
            KLDivergenceConfig(prompts=prompts),
            KeywordRateConfig(prompts=prompts),
            BertClassifierConfig(
                score_name="Refusals (Classifier)",
                model="owner/classifier",
                match_labels=("full_refusal",),
                prompts=prompts,
            ),
            ResponseLengthConfig(prompts=prompts),
            BenchmarkScoreConfig(),
        ],
    )

    result = api.run_ablation(config)

    assert sorted(result.trials[0].scores) == [
        "KL divergence",
        "Mean response length",
        "PIQA acc_norm",
        "Refusals",
        "Refusals (Classifier)",
    ], f"Got {result.trials[0].scores}."
    assert harnesses[0] == (loaded.network, loaded.tokenizer)
