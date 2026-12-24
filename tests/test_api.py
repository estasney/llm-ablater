from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pytest
import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.nn import Linear

from llm_ablater import api
from llm_ablater.config import GenerationConfig, ModelConfig, StudyConfig
from llm_ablater.evaluation import Score
from llm_ablater.export import ExportKind
from llm_ablater.method import LayerModuleIO, ModuleIO
from llm_ablater.methods.abliteration import AbliterationConfig, RowNormalization
from llm_ablater.methods.ara import AraConfig
from llm_ablater.model import AdaptedModel, ChatModel, LoraSite, ResidualStreams, TextModel
from llm_ablater.probe import ProbeConfig, RunState
from llm_ablater.prompts import JsonlPromptSet, Prompt, TextPromptSet
from llm_ablater.quantization import Bnb4bitQuantization, NoQuantization, QuantizationConfig
from llm_ablater.run_config import RunConfig
from llm_ablater.scorers.benchmark_score import BenchmarkRun, BenchmarkScore, BenchmarkScoreConfig
from llm_ablater.scorers.bert_classifier import BertClassifierConfig, BertResponseScorerConfig
from llm_ablater.scorers.keyword_rate import KeywordRateConfig
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig
from llm_ablater.scorers.label_pipeline import LabelPipelineConfig
from llm_ablater.scorers.perplexity import (
    BaselineThresholdUpper,
    PerplexityConfig,
    PerplexityResponseScorerConfig,
)
from llm_ablater.scorers.response_length import ResponseLengthConfig
from llm_ablater.scorers.response_scorers import ResponseScore
from llm_ablater.study import ExistingStudy
from tests.fakes import FakeGenerator, FakeTokenizer


@dataclass(frozen=True)
class FakeLoaded:
    chat: ChatModel
    network: object = None
    tokenizer: object = None


def lora_site() -> LoraSite:
    module = LoraLinear(Linear(4, 3), "default", LoraConfig(r=1, lora_alpha=1), r=1, lora_alpha=1)
    return LoraSite(module, NoQuantization())


def test_run_loads_prepares_and_searches(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loader and chat model, set batch size and prefix, adapter step with two layers of real LoRA.
    Act: two trials.
    Assert: both are recorded with KL. Adapters are zero at the end.
    """
    good, bad = prompt_files
    chat = ChatModel(FakeGenerator(), FakeTokenizer(), 3, torch.device("cpu"), ResidualStreams(3, 1))
    sites = [{"attn.o_proj": [lora_site()], "mlp.down_proj": [lora_site()]} for _ in range(2)]
    ranks: list[int] = []

    def fake_adapt(
        network: None, text: TextModel, quantization: NoQuantization, lora_rank: int
    ) -> tuple[AdaptedModel, object]:
        ranks.append(lora_rank)
        return AdaptedModel(text, sites, lora_rank), object()

    def fake_load(model: ModelConfig, generation: GenerationConfig, quantization: NoQuantization) -> FakeLoaded:
        return FakeLoaded(chat)

    monkeypatch.setattr(api, "load_model", fake_load)
    monkeypatch.setattr(api, "attach_adapters", fake_adapt)
    config = RunConfig(
        model=ModelConfig(id="owner/model"),
        generation=GenerationConfig(batch_size=2, response_prefix=""),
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
    Arrange: fake loader, adapter step, classifier, perplexity meter and harness. One scorer of each kind.
    Act: one trial.
    Assert: a score per scorer. The harness gets the network and tokenizer.
    """
    good, bad = prompt_files
    chat = ChatModel(FakeGenerator(), FakeTokenizer(), 3, torch.device("cpu"), ResidualStreams(3, 1))
    loaded = FakeLoaded(chat, network=object(), tokenizer=object())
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

        def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> list[ResponseScore]:
            return [ResponseScore("compliant")] * len(responses)

    def fake_load_classifier(settings: BertResponseScorerConfig) -> FakeClassifier:
        return FakeClassifier()

    @dataclass(frozen=True)
    class FakeMeter:
        def measure_perplexities(self, responses: Sequence[str]) -> list[float]:
            return [1.0] * len(responses)

    def fake_load_meter(settings: PerplexityResponseScorerConfig) -> FakeMeter:
        return FakeMeter()

    def fake_load(model: ModelConfig, generation: GenerationConfig, quantization: NoQuantization) -> FakeLoaded:
        return loaded

    def fake_adapt(
        network: object, text: TextModel, quantization: NoQuantization, lora_rank: int
    ) -> tuple[AdaptedModel, object]:
        return AdaptedModel(text, sites, lora_rank), object()

    monkeypatch.setattr(api, "load_model", fake_load)
    monkeypatch.setattr(api, "attach_adapters", fake_adapt)
    monkeypatch.setattr(api, "load_classifier", fake_load_classifier)
    monkeypatch.setattr(api, "load_perplexity_meter", fake_load_meter)
    monkeypatch.setattr(api, "EvaluationHarness", FakeHarness)
    prompts = TextPromptSet(source=good)
    config = RunConfig(
        model=ModelConfig(id="owner/model"),
        generation=GenerationConfig(batch_size=2, response_prefix=""),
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
            PerplexityConfig(prompts=prompts, threshold=BaselineThresholdUpper(upper_percentile=99)),
            LabelPipelineConfig(
                score_name="Gated refusals",
                steps=(
                    PerplexityResponseScorerConfig(threshold=BaselineThresholdUpper(upper_percentile=99)),
                    BertResponseScorerConfig(model="owner/classifier"),
                ),
                match_labels=("full_refusal", "incoherent"),
                prompts=prompts,
            ),
            ResponseLengthConfig(prompts=prompts),
            BenchmarkScoreConfig(),
        ],
    )

    result = api.run_ablation(config)

    assert sorted(result.trials[0].scores) == [
        "Gated refusals",
        "Incoherent responses",
        "KL divergence",
        "Mean response length",
        "PIQA acc_norm",
        "Refusals",
        "Refusals (Classifier)",
    ], f"Got {result.trials[0].scores}."
    assert harnesses[0] == (loaded.network, loaded.tokenizer)


def test_resume_reuses_the_stored_run_state(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loader, adapter step and counting probe. Nothing set.
    Act: one trial, then resume.
    Assert: the probe runs once. The resume uses the stored state.
    """
    good, bad = prompt_files
    chat = ChatModel(FakeGenerator(), FakeTokenizer(), 3, torch.device("cpu"), ResidualStreams(3, 1))
    sites = [{"attn.o_proj": [lora_site()]}]
    probes: list[str] = []
    states: list[RunState] = []

    def fake_probe(generation: GenerationConfig, probe: ProbeConfig, model: ChatModel, system_prompt: str) -> RunState:
        probes.append(system_prompt)
        return RunState(batch_size=2, response_prefix="P")

    def fake_adapt(
        network: None, text: TextModel, quantization: NoQuantization, lora_rank: int
    ) -> tuple[AdaptedModel, object]:
        states.append(text.state)
        return AdaptedModel(text, sites, lora_rank), object()

    def fake_load(model: ModelConfig, generation: GenerationConfig, quantization: NoQuantization) -> FakeLoaded:
        return FakeLoaded(chat)

    monkeypatch.setattr(api, "load_model", fake_load)
    monkeypatch.setattr(api, "attach_adapters", fake_adapt)
    monkeypatch.setattr(api, "probe_run_state", fake_probe)
    config = RunConfig(
        model=ModelConfig(id="owner/model"),
        study=StudyConfig(n_trials=1, n_startup_trials=1, checkpoint_dir=tmp_path),
        method=AbliterationConfig(
            good_prompts=TextPromptSet(source=good),
            bad_prompts=JsonlPromptSet(source=bad),
            row_normalization=RowNormalization.none,
        ),
        scorers=[KLDivergenceConfig(prompts=TextPromptSet(source=good))],
    )

    api.run_ablation(config)
    api.run_ablation(config)

    assert len(probes) == 1, f"Expected one probe, got {probes}."
    assert states == [RunState(batch_size=2, response_prefix="P")] * 2, f"Got {states}."


def test_resume_with_another_config_fails_before_the_model_loads(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: checkpoint of a one-trial study. Loader that records calls.
    Act: resume with another seed, then restart with it.
    Assert: resume fails on the config with no load. Restart deletes the checkpoint before the load, then runs.
    """
    good, bad = prompt_files
    chat = ChatModel(FakeGenerator(), FakeTokenizer(), 3, torch.device("cpu"), ResidualStreams(3, 1))
    loads: list[str] = []
    checkpoint_at_load: list[bool] = []

    def fake_probe(generation: GenerationConfig, probe: ProbeConfig, model: ChatModel, system_prompt: str) -> RunState:
        return RunState(batch_size=2, response_prefix="P")

    def fake_adapt(
        network: None, text: TextModel, quantization: NoQuantization, lora_rank: int
    ) -> tuple[AdaptedModel, object]:
        return AdaptedModel(text, [{"attn.o_proj": [lora_site()]}], lora_rank), object()

    def fake_load(model: ModelConfig, generation: GenerationConfig, quantization: NoQuantization) -> FakeLoaded:
        loads.append(model.id)
        checkpoint_at_load.append(config.checkpoint_path.exists())
        return FakeLoaded(chat)

    monkeypatch.setattr(api, "load_model", fake_load)
    monkeypatch.setattr(api, "attach_adapters", fake_adapt)
    monkeypatch.setattr(api, "probe_run_state", fake_probe)
    config = RunConfig(
        model=ModelConfig(id="owner/model"),
        study=StudyConfig(n_trials=1, n_startup_trials=1, checkpoint_dir=tmp_path),
        method=AbliterationConfig(
            good_prompts=TextPromptSet(source=good),
            bad_prompts=JsonlPromptSet(source=bad),
            row_normalization=RowNormalization.none,
        ),
        scorers=[KLDivergenceConfig(prompts=TextPromptSet(source=good))],
    )
    other = config.model_copy(update={"study": config.study.model_copy(update={"seed": config.study.seed + 1})})
    api.run_ablation(config)
    loads.clear()
    checkpoint_at_load.clear()

    with pytest.raises(ValueError, match="different config"):
        api.run_ablation(other)
    loads_on_resume = list(loads)
    restarted = api.run_ablation(other, ExistingStudy.restart)

    assert loads_on_resume == [], f"Expected no load before the config check, got {loads_on_resume}."
    assert checkpoint_at_load == [False], f"Expected the checkpoint deleted before the load, got {checkpoint_at_load}."
    assert len(restarted.trials) == config.study.n_trials, f"Got trials {restarted.trials}."


def test_run_prepares_ara_from_module_io_before_adapters(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loader, one-layer module I/O reader, adapter step with real LoRA.
    Act: one ARA trial, rank 2.
    Assert: reader is built before adapters. Adapters have rank 2. Trial is recorded.
    """
    good, bad = prompt_files
    chat = ChatModel(FakeGenerator(), FakeTokenizer(), 3, torch.device("cpu"), ResidualStreams(3, 1))
    sites = [{"attn.o_proj": [lora_site()]}]
    steps: list[str] = []

    @dataclass(frozen=True)
    class FakeReader:
        def collect_module_io(self, prompts: Sequence[Prompt]) -> list[LayerModuleIO]:
            return [{"attn.o_proj": {0: ModuleIO(torch.randn(len(prompts), 4), torch.randn(len(prompts), 3))}}]

    def fake_reader(network: None, text: TextModel) -> FakeReader:
        steps.append("reader")
        return FakeReader()

    def fake_adapt(
        network: None, text: TextModel, quantization: NoQuantization, lora_rank: int
    ) -> tuple[AdaptedModel, object]:
        steps.append(f"adapters at rank {lora_rank}")
        return AdaptedModel(text, sites, lora_rank), object()

    def fake_load(model: ModelConfig, generation: GenerationConfig, quantization: NoQuantization) -> FakeLoaded:
        return FakeLoaded(chat)

    monkeypatch.setattr(api, "load_model", fake_load)
    monkeypatch.setattr(api, "attach_adapters", fake_adapt)
    monkeypatch.setattr(api, "build_module_io_reader", fake_reader)
    config = RunConfig(
        model=ModelConfig(id="owner/model"),
        generation=GenerationConfig(batch_size=2, response_prefix=""),
        study=StudyConfig(n_trials=1, n_startup_trials=1, checkpoint_dir=tmp_path),
        method=AraConfig(
            good_prompts=TextPromptSet(source=good),
            bad_prompts=JsonlPromptSet(source=bad),
            lora_rank=2,
            n_optimization_steps=1,
        ),
        scorers=[KLDivergenceConfig(prompts=TextPromptSet(source=good))],
    )

    result = api.run_ablation(config)

    assert steps == ["reader", "adapters at rank 2"], f"Got {steps}."
    assert [trial.number for trial in result.trials] == [0], f"Got {result.trials}."


@dataclass
class FakeSetup:
    """Each load gives a new chat model. Each adapter step gives two layers of real sites."""

    loads: list[ModelConfig] = field(default_factory=list)
    sites: list[list[dict[str, list[LoraSite]]]] = field(default_factory=list)

    def load(self, model: ModelConfig, generation: GenerationConfig, quantization: object) -> FakeLoaded:
        self.loads.append(model)
        chat = ChatModel(FakeGenerator(), FakeTokenizer(), 3, torch.device("cpu"), ResidualStreams(3, 1))
        return FakeLoaded(chat, network=f"network {len(self.loads)}", tokenizer=f"tokenizer {len(self.loads)}")

    def adapt(
        self, network: object, text: TextModel, quantization: object, lora_rank: int
    ) -> tuple[AdaptedModel, object]:
        sites = [{"attn.o_proj": [lora_site()], "mlp.down_proj": [lora_site()]} for _ in range(2)]
        self.sites.append(sites)
        return AdaptedModel(text, sites, lora_rank), f"adapters {len(self.sites)}"


@dataclass
class RecordingHarness:
    """Records the network of each run."""

    network: object
    tokenizer: object
    runs: list[object] = field(default_factory=list)

    def run_task(self, task: str, batch_size: int | Literal["auto"]) -> BenchmarkRun:
        self.runs.append(self.network)
        return BenchmarkRun(metrics={"acc_norm,none": 0.5}, batch_sizes=[])


def install(setup: FakeSetup, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "load_model", setup.load)
    monkeypatch.setattr(api, "attach_adapters", setup.adapt)
    monkeypatch.setattr(api, "EvaluationHarness", RecordingHarness)


def build_config(tmp_path: Path, prompt_files: tuple[Path, Path], quantization: QuantizationConfig) -> RunConfig:
    good, bad = prompt_files
    return RunConfig(
        model=ModelConfig(id="owner/model", commit="abc"),
        generation=GenerationConfig(batch_size=2, response_prefix=""),
        study=StudyConfig(n_trials=3, n_startup_trials=1, checkpoint_dir=tmp_path),
        quantization=quantization,
        method=AbliterationConfig(
            good_prompts=TextPromptSet(source=good),
            bad_prompts=JsonlPromptSet(source=bad),
            row_normalization=RowNormalization.none,
        ),
        scorers=[KLDivergenceConfig(prompts=TextPromptSet(source=good)), BenchmarkScoreConfig(objective=None)],
    )


def read_edit_norm(sites: list[dict[str, list[LoraSite]]]) -> float:
    return sum(
        float(adapter.weight.detach().abs().sum())
        for layer in sites
        for group in layer.values()
        for adapter in group[0].read_adapters()
    )


def test_best_trials_sort_by_objective_and_apply_writes_the_edit(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loaders and a three-trial study.
    Act: sort the best trials and apply the first.
    Assert: smallest KL first. Adapters hold an edit.
    """
    setup = FakeSetup()
    install(setup, monkeypatch)
    config = build_config(tmp_path, prompt_files, NoQuantization())
    ablation = api.prepare_ablation(config)
    result = ablation.search(config, ExistingStudy.resume)

    ablation.apply_trial(result.best[0].number)

    kl = [record.scores["KL divergence"].value for record in result.best]
    assert kl == sorted(kl), f"Got {kl}."
    assert read_edit_norm(setup.sites[0]) > 0, "Expected the adapters to hold the trial edit."


def test_merge_of_a_model_that_is_not_quantized_loads_it_again_with_the_trial(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loaders, in-place merge, merged export. Trial applied.
    Act: export merged.
    Assert: merge uses the first adapters. Model reloads with the trial edit. KL scorer and baseline are kept. Benchmark reads the new model.
    """
    setup = FakeSetup()
    install(setup, monkeypatch)
    merged: list[object] = []
    exported: list[tuple[object, object, str]] = []

    def fake_merge(adapters: object) -> str:
        merged.append(adapters)
        return "merged"

    def fake_export(model: object, tokenizer: object, *arguments: object) -> None:
        exported.append((model, tokenizer, str(arguments[-1])))

    monkeypatch.setattr(api, "merge_in_place", fake_merge)
    monkeypatch.setattr(api, "export_merged", fake_export)
    config = build_config(tmp_path, prompt_files, NoQuantization())
    ablation = api.prepare_ablation(config)
    number = ablation.search(config, ExistingStudy.resume).best[0].number
    ablation.apply_trial(number)
    kl_scorer = ablation.scorers[0]

    ablation.export_trial(number, ExportKind.merge, tmp_path / "out", "2GB")

    assert merged == ["adapters 1"]
    assert exported == [("merged", "tokenizer 1", "2GB")]
    assert len(setup.loads) == 2, f"Expected one reload, got {setup.loads}."
    assert ablation.adapters == "adapters 2"
    assert read_edit_norm(setup.sites[1]) > 0, "Expected the reloaded adapters to hold the trial edit."
    assert ablation.scorers[0] is kl_scorer
    match ablation.scorers[1]:
        case BenchmarkScore(harness=RecordingHarness(network=network)):
            assert network == "network 2"
        case other:
            raise AssertionError(f"Expected a benchmark scorer, got {other}.")


def test_merge_of_a_quantized_model_merges_a_cpu_copy(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loaders, 4-bit, CPU merge, merged export.
    Act: export merged.
    Assert: CPU merge gets the adapters and model config. No reload.
    """
    setup = FakeSetup()
    install(setup, monkeypatch)
    merges: list[tuple[object, ModelConfig]] = []

    def fake_merge(adapters: object, model: ModelConfig) -> str:
        merges.append((adapters, model))
        return "merged"

    monkeypatch.setattr(api, "merge_on_cpu", fake_merge)

    def skip_export(*arguments: object) -> None:
        pass

    monkeypatch.setattr(api, "export_merged", skip_export)
    config = build_config(tmp_path, prompt_files, Bnb4bitQuantization())
    ablation = api.prepare_ablation(config)
    number = ablation.search(config, ExistingStudy.resume).best[0].number

    ablation.export_trial(number, ExportKind.merge, tmp_path / "out", "5GB")

    assert merges == [("adapters 1", config.model)]
    assert len(setup.loads) == 1


def test_adapter_export_gets_the_adapters(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loaders, adapter export.
    Act: export adapter.
    Assert: export gets the adapters and folder.
    """
    setup = FakeSetup()
    install(setup, monkeypatch)
    exports: list[tuple[object, Path]] = []

    def fake_export(adapters: object, *arguments: object) -> None:
        match arguments[-1]:
            case Path() as directory:
                exports.append((adapters, directory))
            case other:
                raise TypeError(other)

    monkeypatch.setattr(api, "export_adapter", fake_export)
    config = build_config(tmp_path, prompt_files, NoQuantization())
    ablation = api.prepare_ablation(config)
    number = ablation.search(config, ExistingStudy.resume).best[0].number

    ablation.export_trial(number, ExportKind.adapter, tmp_path / "out", "5GB")

    assert exports == [("adapters 1", tmp_path / "out")]


def test_evaluate_scores_another_model_against_the_configured_baselines(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loaders, benchmark harness.
    Act: evaluate other model.
    Assert: configured model loads, then the other without commit. Same fake outputs give zero KL. Benchmark reads the other.
    """
    setup = FakeSetup()
    install(setup, monkeypatch)

    def fake_probe(*arguments: object) -> RunState:
        return RunState(batch_size=2, response_prefix="")

    monkeypatch.setattr(api, "probe_run_state", fake_probe)

    scores = api.evaluate_model(build_config(tmp_path, prompt_files, NoQuantization()), "owner/other")

    assert [(model.id, model.commit) for model in setup.loads] == [("owner/model", "abc"), ("owner/other", None)]
    assert scores["KL divergence"].value == pytest.approx(0.0), f"Got {scores}."
    assert scores["PIQA acc_norm"] == Score(value=0.5, text="0.5000")


def test_chat_response_is_the_new_text(
    tmp_path: Path, prompt_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: fake loaders, fake streamer.
    Act: chat response.
    Assert: response is the decoded new tokens.
    """
    setup = FakeSetup()
    install(setup, monkeypatch)

    def fake_streamer(tokenizer: object, **options: bool) -> str:
        return "streamer"

    monkeypatch.setattr(api, "TextStreamer", fake_streamer)
    ablation = api.prepare_ablation(build_config(tmp_path, prompt_files, NoQuantization()))

    response = ablation.stream_chat_response([{"role": "user", "content": "hi"}])

    assert response.split()[:3] == ["7", "8", "9"], f"Got {response!r}."
