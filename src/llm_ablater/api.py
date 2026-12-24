"""Library entry points. The CLI uses them too."""

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

import torch
import transformers
from peft import PeftModel
from pydantic import BaseModel
from transformers import TextStreamer

from llm_ablater.evaluation import Score, Scorer
from llm_ablater.export import ExportKind, export_adapter, export_merged, merge_in_place, merge_on_cpu
from llm_ablater.method import Method
from llm_ablater.methods.abliteration import AbliterationConfig, AbliterationParameters, prepare_abliteration
from llm_ablater.methods.ara import AraConfig, AraParameters, prepare_ara
from llm_ablater.model import AdaptedModel, LoadedModel, TextModel, attach_adapters, build_module_io_reader, load_model
from llm_ablater.probe import RunState, probe_run_state
from llm_ablater.progress import read_memory_usage
from llm_ablater.quantization import NoQuantization
from llm_ablater.response_store import build_response_store
from llm_ablater.run_config import RunConfig, ScorerConfig
from llm_ablater.scorers.benchmark_score import BenchmarkScore, BenchmarkScoreConfig, EvaluationHarness
from llm_ablater.scorers.bert_classifier import BertClassifierConfig, load_classifier, prepare_bert_classifier
from llm_ablater.scorers.keyword_rate import KeywordRateConfig, prepare_keyword_rate
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig, prepare_kl_divergence
from llm_ablater.scorers.label_pipeline import LabelPipelineConfig, prepare_label_pipeline
from llm_ablater.scorers.perplexity import PerplexityConfig, load_perplexity_meter, prepare_perplexity
from llm_ablater.scorers.response_length import ResponseLengthConfig, prepare_response_length
from llm_ablater.study import ExistingStudy, StudyResult, TrialRecord, read_run_state, run_scorers, run_study


@dataclass
class Ablation[P: BaseModel]:
    """Loaded model with adapters, plus the method and scorers, read before any edit.

    Trials are named by number, so callers need no method parameter type. Model fields change on reload after an in-place merge.
    """

    config: RunConfig
    loaded: LoadedModel
    model: AdaptedModel
    adapters: PeftModel
    method: Method[P]
    scorers: list[Scorer]
    result: StudyResult[P] | None = None

    def search(self, config: RunConfig, existing: ExistingStudy) -> StudyResult[P]:
        """Run the trials `config` asks for that the study lacks. `config` may only raise the trial count.

        Best trials sort by each objective in turn, smallest first, as in Heretic.
        """
        with torch.inference_mode():
            result = run_study(
                config,
                self.model,
                self.method,
                self.scorers,
                self.model.text.state,
                existing,
                time.perf_counter,
                read_memory_usage,
                build_response_store(config),
            )
        names = [scorer.name for scorer in self.scorers if scorer.objective is not None]
        best = sorted(result.best, key=lambda record: tuple(record.scores[name].value for name in names))
        self.result = result.model_copy(update={"best": best})
        return self.result

    def read_result(self) -> StudyResult[P]:
        match self.result:
            case StudyResult() as result:
                return result
            case None:
                raise ValueError("no study has run yet")

    def find_trial(self, number: int) -> TrialRecord[P]:
        match [record for record in self.read_result().trials if record.number == number]:
            case [record]:
                return record
            case _:
                raise ValueError(f"the study holds no trial {number}")

    def apply_trial(self, number: int) -> None:
        """Replaces any earlier edit."""
        record = self.find_trial(number)
        with torch.inference_mode():
            self.model.reset_adapters()
            self.method.apply_parameters(self.model, record.parameters)

    def stream_chat_response(self, messages: list[dict[str, str]]) -> str:
        """Next assistant message from the current model, streamed to stdout."""
        streamer = TextStreamer(self.loaded.tokenizer, skip_prompt=True, skip_special_tokens=True)
        with torch.inference_mode():
            return self.loaded.chat.stream_reply(messages, streamer)

    def export_trial(self, number: int, kind: ExportKind, directory: Path, max_shard_size: str) -> None:
        """The adapters must hold the trial's edit.

        As in Heretic, an unquantized model merges in place, then reloads with the trial's edit. A quantized model merges on a full-precision CPU copy.
        """
        record = self.find_trial(number)
        baseline = self.read_result().baseline
        match kind:
            case ExportKind.adapter:
                with torch.inference_mode():
                    export_adapter(self.adapters, self.config, record, baseline, directory)
            case ExportKind.merge if isinstance(self.config.quantization, NoQuantization):
                with torch.inference_mode():
                    merged = merge_in_place(self.adapters)
                    export_merged(
                        merged, self.loaded.tokenizer, self.config, record, baseline, directory, max_shard_size
                    )
                del merged
                self.reload_model()
                self.apply_trial(number)
            case ExportKind.merge:
                with torch.inference_mode():
                    merged = merge_on_cpu(self.adapters, self.config.model)
                    export_merged(
                        merged, self.loaded.tokenizer, self.config, record, baseline, directory, max_shard_size
                    )
            case unknown:
                assert_never(unknown)

    def reload_model(self) -> None:
        """Reload with zero adapters. Keeps the run state, method and baselines.

        The old model is freed first, so the two never share device memory. Benchmark scorers read the model, so they are rebuilt.
        """
        config = self.config
        state = self.model.text.state
        kept = {index: scorer for index, scorer in enumerate(self.scorers) if not isinstance(scorer, BenchmarkScore)}
        del self.scorers, self.model, self.adapters, self.loaded
        gc.collect()
        torch.cuda.empty_cache()
        with torch.inference_mode():
            loaded = load_model(config.model, config.generation, config.quantization)
            text = TextModel(loaded.chat, state)
            self.loaded = loaded
            self.model, self.adapters = attach_adapters(
                loaded.network, text, config.quantization, self.method.lora_rank
            )
            self.scorers = [
                kept[index] if index in kept else prepare_scorer(scorer, loaded, text, config.generation.system_prompt)
                for index, scorer in enumerate(config.scorers)
            ]


def attach_method[P: BaseModel](
    config: RunConfig, loaded: LoadedModel, text: TextModel, scorers: list[Scorer], method: Method[P]
) -> Ablation[P]:
    model, adapters = attach_adapters(loaded.network, text, config.quantization, method.lora_rank)
    return Ablation(config, loaded, model, adapters, method, scorers)


def prepare_ablation(
    config: RunConfig, existing: ExistingStudy = ExistingStudy.resume
) -> Ablation[AbliterationParameters] | Ablation[AraParameters]:
    """Load, probe the run state or reuse a resumed one, and read baselines.

    Before the load, restart deletes the checkpoint and resume checks its config.
    """
    transformers.set_seed(config.study.seed)
    system_prompt = config.generation.system_prompt
    match existing:
        case ExistingStudy.restart:
            config.checkpoint_path.unlink(missing_ok=True)
            stored_state = None
        case ExistingStudy.resume:
            stored_state = read_run_state(config)
        case unknown:
            assert_never(unknown)
    with torch.inference_mode():
        loaded = load_model(config.model, config.generation, config.quantization)
        match stored_state:
            case RunState() as state:
                pass
            case None:
                state = probe_run_state(config.generation, config.probe, loaded.chat, system_prompt)
            case unknown:
                assert_never(unknown)
        text = TextModel(loaded.chat, state)
        scorers = [prepare_scorer(scorer, loaded, text, system_prompt) for scorer in config.scorers]
        match config.method:
            case AbliterationConfig() as settings:
                method = prepare_abliteration(settings, text, system_prompt, config.study.seed)
                return attach_method(config, loaded, text, scorers, method)
            case AraConfig() as settings:
                reader = build_module_io_reader(loaded.network, text)
                return attach_method(
                    config, loaded, text, scorers, prepare_ara(settings, reader, system_prompt, config.study.seed)
                )
            case unknown:
                assert_never(unknown)


def run_ablation(
    config: RunConfig, existing: ExistingStudy = ExistingStudy.resume
) -> StudyResult[AbliterationParameters] | StudyResult[AraParameters]:
    return prepare_ablation(config, existing).search(config, existing)


def evaluate_model(config: RunConfig, model_id: str) -> dict[str, Score]:
    """Score another model against the configured baselines, like Heretic's `--evaluate-model`.

    The configured model gives the run state and baselines, then is freed. `model_id` loads with the same settings, without commit or GGUF file.
    """
    transformers.set_seed(config.study.seed)
    system_prompt = config.generation.system_prompt
    with torch.inference_mode():
        base = load_model(config.model, config.generation, config.quantization)
        state = probe_run_state(config.generation, config.probe, base.chat, system_prompt)
        base_text = TextModel(base.chat, state)
        baselines = {
            index: prepare_scorer(scorer, base, base_text, system_prompt)
            for index, scorer in enumerate(config.scorers)
            if not isinstance(scorer, BenchmarkScoreConfig)
        }
        del base, base_text
        gc.collect()
        torch.cuda.empty_cache()
        model = config.model.model_copy(update={"id": model_id, "commit": None, "gguf_file": None})
        evaluated = load_model(model, config.generation, config.quantization)
        text = TextModel(evaluated.chat, state)
        scorers = [
            baselines[index] if index in baselines else prepare_scorer(scorer, evaluated, text, system_prompt)
            for index, scorer in enumerate(config.scorers)
        ]
        return {name: Score(result.value, result.text) for name, result in run_scorers(scorers, text).items()}


def prepare_scorer(config: ScorerConfig, loaded: LoadedModel, text: TextModel, system_prompt: str) -> Scorer:
    """Call before any edit."""
    match config:
        case KLDivergenceConfig():
            return prepare_kl_divergence(config, text, system_prompt)
        case KeywordRateConfig():
            return prepare_keyword_rate(config, system_prompt)
        case BertClassifierConfig():
            return prepare_bert_classifier(config, system_prompt, load_classifier(config))
        case PerplexityConfig():
            return prepare_perplexity(config, text, system_prompt, load_perplexity_meter(config))
        case LabelPipelineConfig():
            return prepare_label_pipeline(config, text, system_prompt, load_classifier, load_perplexity_meter)
        case ResponseLengthConfig():
            return prepare_response_length(config, system_prompt)
        case BenchmarkScoreConfig():
            return BenchmarkScore(config, EvaluationHarness(loaded.network, loaded.tokenizer))
        case unknown:
            assert_never(unknown)
