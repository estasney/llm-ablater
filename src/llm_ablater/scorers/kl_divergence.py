"""KL divergence of the first response token from the base model. Lower means less damage."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor
from torch.nn import functional

from llm_ablater.config import Direction, InstanceName, name_instance
from llm_ablater.evaluation import Evaluation, OutputSource, ScorerResult
from llm_ablater.prompts import Prompt, PromptSet, load_prompts
from llm_ablater.scorers.kinds import ScorerKind


class KLDivergenceConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ScorerKind.kl_divergence] = ScorerKind.kl_divergence
    instance_name: InstanceName | None = None
    prompts: PromptSet = Field(description="Prompts to compare.")
    objective: Direction | None = Direction.minimize


class KLDivergence:
    def __init__(self, settings: KLDivergenceConfig, prompts: tuple[Prompt, ...], baseline: Tensor) -> None:
        self.settings = settings
        self.prompts = prompts
        self.baseline = baseline

    @property
    def name(self) -> str:
        return name_instance("KL divergence", self.settings.instance_name)

    @property
    def objective(self) -> Direction | None:
        return self.settings.objective

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        logprobs = functional.log_softmax(evaluation.compute_logits(self.prompts), dim=-1)
        divergence = functional.kl_div(logprobs, self.baseline, reduction="batchmean", log_target=True).item()
        return ScorerResult(value=divergence, text=f"{divergence:.3g}")


def prepare_kl_divergence(settings: KLDivergenceConfig, model: OutputSource, system_prompt: str) -> KLDivergence:
    """Call before any edit."""
    prompts = tuple(load_prompts(settings.prompts, system_prompt))
    return KLDivergence(settings, prompts, functional.log_softmax(model.compute_logits(prompts), dim=-1))
