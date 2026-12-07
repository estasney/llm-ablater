"""Library entry points. The CLI uses them too."""

from typing import assert_never

import torch
import transformers

from llm_ablater.evaluation import Scorer
from llm_ablater.methods.abliteration import AbliterationConfig, AbliterationParameters, prepare_abliteration
from llm_ablater.methods.ara import AraConfig, AraParameters, prepare_ara
from llm_ablater.model import LoadedModel, TextModel, attach_adapters, build_module_io_reader, load_model
from llm_ablater.probe import RunState, probe_run_state
from llm_ablater.run_config import RunConfig, ScorerConfig
from llm_ablater.scorers.benchmark_score import BenchmarkScore, BenchmarkScoreConfig, EvaluationHarness
from llm_ablater.scorers.bert_classifier import BertClassifierConfig, load_classifier, prepare_bert_classifier
from llm_ablater.scorers.keyword_rate import KeywordRateConfig, prepare_keyword_rate
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig, prepare_kl_divergence
from llm_ablater.scorers.response_length import ResponseLengthConfig, prepare_response_length
from llm_ablater.study import ExistingStudy, StudyResult, read_run_state, run_study


def run_ablation(
    config: RunConfig, existing: ExistingStudy = ExistingStudy.resume
) -> StudyResult[AbliterationParameters] | StudyResult[AraParameters]:
    """Load, probe the run state or reuse a resumed one, and read baselines. Search."""
    transformers.set_seed(config.study.seed)
    system_prompt = config.generation.system_prompt
    with torch.inference_mode():
        loaded = load_model(config.model, config.generation, config.quantization)
        match read_run_state(config, existing):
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
                model = attach_adapters(loaded.network, text, config.quantization, method.lora_rank)
                return run_study(config, model, method, scorers, state, existing)
            case AraConfig() as settings:
                method = prepare_ara(
                    settings, build_module_io_reader(loaded.network, text), system_prompt, config.study.seed
                )
                model = attach_adapters(loaded.network, text, config.quantization, method.lora_rank)
                return run_study(config, model, method, scorers, state, existing)
            case unknown:
                assert_never(unknown)


def prepare_scorer(config: ScorerConfig, loaded: LoadedModel, text: TextModel, system_prompt: str) -> Scorer:
    """Call before any edit."""
    match config:
        case KLDivergenceConfig():
            return prepare_kl_divergence(config, text, system_prompt)
        case KeywordRateConfig():
            return prepare_keyword_rate(config, system_prompt)
        case BertClassifierConfig():
            return prepare_bert_classifier(config, system_prompt, load_classifier(config))
        case ResponseLengthConfig():
            return prepare_response_length(config, system_prompt)
        case BenchmarkScoreConfig():
            return BenchmarkScore(config, EvaluationHarness(loaded.network, loaded.tokenizer))
        case unknown:
            assert_never(unknown)
