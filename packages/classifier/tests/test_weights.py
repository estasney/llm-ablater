import math
from typing import Literal

import pytest
from classifier.weights import compute_class_weights


def test_none_gives_no_weights() -> None:
    """
    Arrange: skewed label ids, setting `none`.
    Act: compute weights.
    Assert: `None`, so the loss stays plain.
    """
    weights = compute_class_weights("none", [0, 0, 0, 1], ["common", "rare"])

    assert weights is None, f"Got weights {weights}."


def test_balanced_weights_follow_sklearn() -> None:
    """
    Arrange: 6 rows of label 0, 2 rows of label 1.
    Act: compute `balanced` weights.
    Assert: rows / (labels * label rows), like scikit-learn `balanced`.
    """
    weights = compute_class_weights("balanced", [0] * 6 + [1] * 2, ["common", "rare"])

    assert weights == [8 / (2 * 6), 8 / (2 * 2)], f"Got weights {weights}."


def test_sqrt_balanced_is_the_square_root_of_balanced() -> None:
    """
    Arrange: 6 rows of label 0, 2 rows of label 1.
    Act: compute `sqrt_balanced` weights.
    Assert: square root of each balanced weight.
    """
    weights = compute_class_weights("sqrt_balanced", [0] * 6 + [1] * 2, ["common", "rare"])

    assert weights is not None, "Expected weights."
    assert weights == [math.sqrt(8 / 12), math.sqrt(2.0)], f"Got weights {weights}."


def test_map_sets_weights_by_label_name_and_defaults_to_one() -> None:
    """
    Arrange: map that names one of three labels, listed out of id order.
    Act: compute weights.
    Assert: listed label gets its weight. Others get 1. Result follows label id order.
    """
    weights = compute_class_weights({"rare": 6.0}, [0, 1, 2], ["common", "rare", "other"])

    assert weights == [1.0, 6.0, 1.0], f"Got weights {weights}."


@pytest.mark.parametrize("setting", ["balanced", "sqrt_balanced"])
def test_balancing_a_label_with_no_rows_fails_and_names_it(setting: Literal["balanced", "sqrt_balanced"]) -> None:
    """
    Arrange: label `rare` has no train rows.
    Act: compute weights.
    Assert: `ValueError` names `rare`.
    """
    with pytest.raises(ValueError, match="rare"):
        compute_class_weights(setting, [0, 0], ["common", "rare"])
