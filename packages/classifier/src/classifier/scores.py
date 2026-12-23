from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import cast

import numpy as np
from pydantic import BaseModel, ConfigDict, NonNegativeInt, TypeAdapter
from sklearn import metrics


class F1Average(StrEnum):
    macro = "macro"
    micro = "micro"
    weighted = "weighted"


class LabelScores(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    precision: float
    recall: float
    f1: float
    support: NonNegativeInt


LabelScoresListAdapter = TypeAdapter(list[LabelScores])


def score_labels(expected: np.ndarray, predicted: np.ndarray, labels: Sequence[str]) -> list[LabelScores]:
    score = cast(Callable[..., tuple[np.ndarray, ...]], metrics.precision_recall_fscore_support)
    columns = score(expected, predicted, labels=range(len(labels)), average=None, zero_division=0)
    return [
        LabelScores(label=label, precision=precision, recall=recall, f1=f1, support=support)
        for label, precision, recall, f1, support in zip(labels, *(column.tolist() for column in columns), strict=True)
    ]
