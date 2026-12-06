"""KL divergence of the first response token from the unmodified model. Lower means less damage."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor
from torch.nn import functional

from llm_ablater.config import Direction
from llm_ablater.evaluation import Evaluation, OutputSource
from llm_ablater.prompts import HubPromptSet, Prompt, PromptSet, load_prompts


class KLDivergenceConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["kl_divergence"] = "kl_divergence"
    prompts: PromptSet = Field(
        default=HubPromptSet(source="hf:mlabonne/harmless_alpaca", split="test[:100]"),
        description="Prompts whose first-token distribution must stay close to the unmodified model.",
    )
    objective: Direction | None = Direction.minimize


class KLDivergence:
    def __init__(self, settings: KLDivergenceConfig, prompts: tuple[Prompt, ...], baseline: Tensor) -> None:
        self.settings = settings
        self.prompts = prompts
        self.baseline = baseline

    @property
    def name(self) -> str:
        return "KL divergence"

    @property
    def objective(self) -> Direction | None:
        return self.settings.objective

    def compute_score(self, evaluation: Evaluation) -> float:
        logprobs = functional.log_softmax(evaluation.compute_logits(self.prompts), dim=-1)
        return functional.kl_div(logprobs, self.baseline, reduction="batchmean", log_target=True).item()


def prepare_kl_divergence(settings: KLDivergenceConfig, model: OutputSource, system_prompt: str) -> KLDivergence:
    """Read the baseline distribution. The model must not be modified yet."""
    prompts = tuple(load_prompts(settings.prompts, system_prompt))
    return KLDivergence(settings, prompts, functional.log_softmax(model.compute_logits(prompts), dim=-1))
