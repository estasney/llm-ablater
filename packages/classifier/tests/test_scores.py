import numpy as np
import pytest
from classifier.scores import LabelScores, score_labels


@pytest.mark.parametrize(
    ("expected", "predicted", "scores"),
    [
        (
            [0, 0, 0, 1],
            [0, 0, 1, 1],
            [
                LabelScores(label="common", precision=1.0, recall=2 / 3, f1=0.8, support=3),
                LabelScores(label="rare", precision=0.5, recall=1.0, f1=2 / 3, support=1),
            ],
        ),
        (
            [0, 0],
            [0, 0],
            [
                LabelScores(label="common", precision=1.0, recall=1.0, f1=1.0, support=2),
                LabelScores(label="rare", precision=0.0, recall=0.0, f1=0.0, support=0),
            ],
        ),
    ],
    ids=["both labels", "label with no rows"],
)
def test_each_label_gets_its_scores(expected: list[int], predicted: list[int], scores: list[LabelScores]) -> None:
    """
    Arrange: expected and predicted label ids.
    Act: score labels.
    Assert: precision, recall, F1 and row count per label.
    """
    result = score_labels(np.array(expected), np.array(predicted), [score.label for score in scores])

    assert [score.label for score in result] == [score.label for score in scores], f"Got {result}."
    for got, want in zip(result, scores, strict=True):
        assert got.model_dump(exclude={"label"}) == pytest.approx(want.model_dump(exclude={"label"})), f"Got {got}."
