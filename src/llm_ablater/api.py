"""Library entry points. The CLI uses them too."""

from typing import assert_never

import torch
import transformers

from llm_ablater.evaluation import Scorer
from llm_ablater.methods.abliteration import AbliterationConfig, AbliterationParameters, prepare_abliteration
from llm_ablater.model import LoadedModel, attach_adapters, load_model
from llm_ablater.run_config import RunConfig, ScorerConfig
from llm_ablater.scorers.benchmark_score import BenchmarkScore, BenchmarkScoreConfig, EvaluationHarness
from llm_ablater.scorers.bert_classifier import BertClassifierConfig, load_classifier, prepare_bert_classifier
from llm_ablater.scorers.keyword_rate import KeywordRateConfig, prepare_keyword_rate
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig, prepare_kl_divergence
from llm_ablater.scorers.response_length import ResponseLengthConfig, prepare_response_length
from llm_ablater.study import ExistingStudy, StudyResult, run_study


def run_ablation(
    config: RunConfig, existing: ExistingStudy = ExistingStudy.resume
) -> StudyResult[AbliterationParameters]:

    transformers.set_seed(config.study.seed)
    system_prompt = config.generation.system_prompt
    with torch.inference_mode():
        loaded = load_model(config.model, config.generation, config.quantization)
        scorers = [prepare_scorer(scorer, loaded, system_prompt) for scorer in config.scorers]
        match config.method:
            case AbliterationConfig() as settings:
                method = prepare_abliteration(settings, loaded.text, system_prompt, config.study.seed)
                model = attach_adapters(loaded, config.quantization, method.lora_rank)
                return run_study(config, model, method, scorers, existing)
            case unknown:
                assert_never(unknown)


def prepare_scorer(config: ScorerConfig, loaded: LoadedModel, system_prompt: str) -> Scorer:
    """Call before any edit."""
    match config:
        case KLDivergenceConfig():
            return prepare_kl_divergence(config, loaded.text, system_prompt)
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
