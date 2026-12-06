from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.nn import Linear

from llm_ablater import api
from llm_ablater.config import GenerationConfig, ModelConfig, StudyConfig
from llm_ablater.methods.abliteration import AbliterationConfig, RowNormalization
from llm_ablater.model import AdaptedModel, LoraSite, TextModel
from llm_ablater.prompts import JsonlPromptSet, TextPromptSet
from llm_ablater.quantization import NoQuantization
from llm_ablater.run_config import RunConfig
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig
from tests.fakes import FakeGenerator, FakeTokenizer


@dataclass(frozen=True)
class FakeLoaded:
    text: TextModel


def lora_site() -> LoraSite:
    module = LoraLinear(Linear(4, 3), "default", LoraConfig(r=1, lora_alpha=1), r=1, lora_alpha=1)
    return LoraSite(module, NoQuantization())


def test_run_loads_prepares_and_searches(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: a fake loader that gives a fake text model, and a fake adapter step with two layers of real LoRA sites.
    Act: run two trials.
    Assert: both trials are recorded with a KL score, and the adapters are zero at the end.
    """
    good, bad = prompt_files
    text = TextModel(FakeGenerator(), FakeTokenizer(), GenerationConfig(batch_size=2), torch.device("cpu"))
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
