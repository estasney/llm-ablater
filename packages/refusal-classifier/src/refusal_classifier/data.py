from typing import assert_never

import datasets

from refusal_classifier.config import HubPairSet, JsonlPairSet, PairSet


def load_pairs(pair_set: PairSet, labels: list[str]) -> datasets.Dataset:
    """Columns `prompt`, `response`, `label`.

    Labels become a `ClassLabel`. An unknown label raises `ValueError`.
    """
    match pair_set:
        case HubPairSet():
            dataset = datasets.load_dataset(
                pair_set.source.removeprefix("hf:"),
                name=pair_set.subset,
                revision=pair_set.commit,
                split=pair_set.split,
            )
        case JsonlPairSet():
            dataset = datasets.load_dataset("json", data_files=str(pair_set.source), split="train")
        case _:
            assert_never(pair_set)
    columns = {
        pair_set.prompt_column: "prompt",
        pair_set.response_column: "response",
        pair_set.label_column: "label",
    }
    dataset = dataset.select_columns(list(columns)).rename_columns(
        {source: target for source, target in columns.items() if source != target}
    )
    return dataset.cast_column("label", datasets.ClassLabel(names=labels))
