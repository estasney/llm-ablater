"""Ported from Heretic (https://github.com/p-e-w/heretic), Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, TypeAdapter
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from llm_ablater.config import Direction, InstanceName, name_instance
from llm_ablater.evaluation import Evaluation, ScorerResult
from llm_ablater.scorers.kinds import ScorerKind


class BenchmarkScoreConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ScorerKind.benchmark_score] = ScorerKind.benchmark_score
    instance_name: InstanceName | None = None
    score_name: str = Field(default="PIQA acc_norm", description="Score name.")
    task: str = Field(default="piqa", description="Harness task ID.")
    metric: str = Field(default="acc_norm,none", description="Task metric.")
    batch_size: NonNegativeInt = Field(default=0, description="Batch size. 0 searches.")
    objective: Direction | None = Direction.maximize


@dataclass(frozen=True)
class BenchmarkRun:
    metrics: dict[str, object]
    batch_sizes: list[int]
    """The batch sizes the harness found, when asked to find one."""


class HarnessResults(BaseModel):
    """Metrics by task, then by metric name."""

    results: dict[str, dict[str, object]]


class BenchmarkHarness(Protocol):
    def run_task(self, task: str, batch_size: int | Literal["auto"]) -> BenchmarkRun: ...


class EvaluationHarness:
    """The model carries the LoRA adapters, so each run scores the edited model."""

    def __init__(self, network: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> None:
        self.network = network
        self.tokenizer = tokenizer

    def run_task(self, task: str, batch_size: int | Literal["auto"]) -> BenchmarkRun:
        try:
            import lm_eval.evaluator
            from lm_eval.api.model import LM
            from lm_eval.models.huggingface import HFLM
        except ImportError as error:
            raise ImportError("The benchmark scorer needs the `benchmark` extra: llm-ablater[benchmark]") from error
        # register_model types HFLM as LM, whose constructor takes no arguments.
        model = cast(Callable[..., LM], HFLM)(pretrained=self.network, tokenizer=self.tokenizer, batch_size=batch_size)
        # lm-eval metrics are untyped.
        results = HarnessResults.model_validate(lm_eval.evaluator.simple_evaluate(model=model, tasks=[task]))
        # LM has no batch_sizes. HFLM does.
        return BenchmarkRun(
            metrics=results.results[task],
            batch_sizes=list(TypeAdapter(dict[int, int]).validate_python(vars(model)["batch_sizes"]).values()),
        )


def read_metric(run: BenchmarkRun, metric: str) -> float:
    match run.metrics[metric]:
        case int() | float() as value:
            return float(value)
        case other:
            raise TypeError(f"metric {metric} is {other!r}, not a number")


class BenchmarkScore:
    def __init__(self, settings: BenchmarkScoreConfig, harness: BenchmarkHarness) -> None:
        self.settings = settings
        self.harness = harness
        self.batch_size = settings.batch_size

    @property
    def name(self) -> str:
        return name_instance(self.settings.score_name, self.settings.instance_name)

    @property
    def objective(self) -> Direction | None:
        return self.settings.objective

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        """Reads the model through the harness, not the evaluation."""
        run = self.harness.run_task(self.settings.task, self.batch_size or "auto")
        if self.batch_size == 0 and run.batch_sizes:
            # Keep the batch size so later trials skip the search.
            self.batch_size = min(run.batch_sizes)
        metric = read_metric(run, self.settings.metric)
        return ScorerResult(value=metric, text=f"{metric:.4f}")
