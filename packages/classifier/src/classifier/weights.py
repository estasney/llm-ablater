import math
from collections import Counter
from collections.abc import Sequence
from typing import assert_never

from classifier.config import ClassWeight


def compute_class_weights(
    class_weight: ClassWeight, label_ids: Sequence[int], labels: Sequence[str]
) -> list[float] | None:
    match class_weight:
        case "none":
            return None
        case "balanced" | "sqrt_balanced":
            counts = Counter(label_ids)
            missing = [label for index, label in enumerate(labels) if counts[index] == 0]
            if missing:
                raise ValueError(f"Cannot balance labels with no train rows: {', '.join(missing)}")
            balanced = [len(label_ids) / (len(labels) * counts[index]) for index in range(len(labels))]
            return balanced if class_weight == "balanced" else [math.sqrt(weight) for weight in balanced]
        case dict() as by_name:
            return [by_name.get(label, 1.0) for label in labels]
        case _:
            assert_never(class_weight)
