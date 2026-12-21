import pytest
from classifier.config import ClassWeight
from classifier.weights import compute_class_weights


@pytest.mark.parametrize(
    ("class_weight", "label_ids", "labels", "expected"),
    [
        ("balanced", [0, 0, 0, 0, 0, 0, 0, 0, 1, 1], ["common", "rare"], [0.625, 2.5]),
        ("sqrt_balanced", [0, 0, 0, 0, 0, 0, 0, 0, 1, 1], ["common", "rare"], [0.625**0.5, 2.5**0.5]),
        ({"rare": 6.0}, [0, 1, 2], ["common", "rare", "other"], [1.0, 6.0, 1.0]),
    ],
    ids=["balanced", "sqrt_balanced", "map, unlisted labels get 1"],
)
def test_weights_follow_label_id_order(
    class_weight: ClassWeight, label_ids: list[int], labels: list[str], expected: list[float]
) -> None:
    """
    Arrange: setting, label ids, label names.
    Act: compute weights.
    Assert: one expected weight per label.
    """
    weights = compute_class_weights(class_weight, label_ids, labels)

    assert weights == pytest.approx(expected), f"Expected {expected}, got {weights}."


@pytest.mark.parametrize(("label_ids", "labels"), [([0, 0, 0, 1], ["common", "rare"])])
def test_none_gives_no_weights(label_ids: list[int], labels: list[str]) -> None:
    """
    Arrange: skewed label ids.
    Act: compute weights with `none`.
    Assert: `None`.
    """
    weights = compute_class_weights("none", label_ids, labels)

    assert weights is None, f"Got weights {weights}."


@pytest.mark.parametrize("class_weight", ["balanced", "sqrt_balanced"])
@pytest.mark.parametrize(("label_ids", "labels", "missing"), [([0, 0], ["common", "rare"], "rare")])
def test_label_with_no_rows_fails(
    class_weight: ClassWeight, label_ids: list[int], labels: list[str], missing: str
) -> None:
    """
    Arrange: one label has no train rows.
    Act: compute weights.
    Assert: `ValueError` names the label.
    """
    with pytest.raises(ValueError, match=missing):
        compute_class_weights(class_weight, label_ids, labels)
