"""Run a study from a script. The command line and the prompts call these functions too."""

from typing import assert_never

import torch
import transformers

from llm_ablater.evaluation import OutputSource, Scorer
from llm_ablater.methods.abliteration import AbliterationConfig, AbliterationParameters, prepare_abliteration
from llm_ablater.model import attach_adapters, load_model
from llm_ablater.run_config import RunConfig, ScorerConfig
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig, prepare_kl_divergence
from llm_ablater.study import ExistingStudy, StudyResult, run_study


def run_ablation(
    config: RunConfig, existing: ExistingStudy = ExistingStudy.resume
) -> StudyResult[AbliterationParameters]:
    """Load the model, read what the method and scorers need, and search for the best edits."""
    transformers.set_seed(config.study.seed)
    system_prompt = config.generation.system_prompt
    with torch.inference_mode():
        loaded = load_model(config.model, config.generation, config.quantization)
        scorers = [prepare_scorer(scorer, loaded.text, system_prompt) for scorer in config.scorers]
        match config.method:
            case AbliterationConfig() as settings:
                method = prepare_abliteration(settings, loaded.text, system_prompt, config.study.seed)
                model = attach_adapters(loaded, config.quantization, method.lora_rank)
                return run_study(config, model, method, scorers, existing)
            case unknown:
                assert_never(unknown)


def prepare_scorer(config: ScorerConfig, model: OutputSource, system_prompt: str) -> Scorer:
    """Build a scorer and read its baseline. The model must not be modified yet."""
    match config:
        case KLDivergenceConfig():
            return prepare_kl_divergence(config, model, system_prompt)
        case unknown:
            assert_never(unknown)
