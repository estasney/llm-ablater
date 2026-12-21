from pathlib import Path

import pytest
from classifier import cli
from classifier.config import TrainConfig
from classifier.scores import LabelScores
from classifier.train import TrainedClassifier
from rich.console import Console
from typer.testing import CliRunner


def test_committed_config_schema_matches_the_schema_command() -> None:
    """
    Arrange: committed schemas/train.schema.json.
    Act: schema command.
    Assert: unchanged.
    """
    committed = (Path(__file__).parents[1] / "schemas" / "train.schema.json").read_text(encoding="utf-8")

    output = CliRunner().invoke(cli.app, ["schema"], catch_exceptions=False).output

    assert output == committed, "Expected schemas/train.schema.json to match the output of classifier schema."


def test_train_command_trains_the_parsed_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: example config. Fake training records the config.
    Act: train command.
    Assert: exit 0. Trains once with the parsed config.
    """
    trained: list[TrainConfig] = []

    def train_classifier(config: TrainConfig) -> TrainedClassifier:
        trained.append(config)
        return TrainedClassifier(directory=config.output_dir, label_scores=[])

    monkeypatch.setattr(cli, "train_classifier", train_classifier)
    path = Path(__file__).parents[1] / "examples" / "refusal.yaml"

    result = CliRunner().invoke(cli.app, ["train", str(path)], catch_exceptions=False)

    assert result.exit_code == 0, f"Got exit code {result.exit_code}: {result.output}"
    assert [config.labels[1] for config in trained] == ["full_refusal"], f"Got configs {trained}."


@pytest.mark.parametrize(
    ("text", "message"),
    [("labels: [", "is not valid YAML"), ("labels: [refusal]\n", "labels: List should have at least 2 items")],
    ids=["bad YAML", "bad config"],
)
def test_train_command_reports_a_bad_file(tmp_path: Path, text: str, message: str) -> None:
    """
    Arrange: bad YAML or bad config.
    Act: train command.
    Assert: exit 1, names the problem.
    """
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")

    result = CliRunner().invoke(cli.app, ["train", str(path)], catch_exceptions=False)

    assert result.exit_code == 1, f"Got exit code {result.exit_code}."
    assert message in result.output, f"Expected {message!r} in {result.output!r}."


@pytest.mark.parametrize("width", [80])
@pytest.mark.parametrize(
    ("label_scores", "order"),
    [
        (
            [
                LabelScores(label="common", precision=0.9, recall=0.8, f1=0.85, support=300),
                LabelScores(label="[rare]", precision=0.5, recall=0.25, f1=0.33, support=8),
            ],
            ["[rare]", "common"],
        ),
        (
            [
                LabelScores(label=f"a_long_label_name_{index}", precision=0.5, recall=0.5, f1=0.5, support=index)
                for index in range(12)
            ],
            [f"a_long_label_name_{index}" for index in range(12)],
        ),
    ],
    ids=["two labels", "twelve labels"],
)
def test_label_table_shows_every_label_lowest_recall_first(
    label_scores: list[LabelScores], order: list[str], width: int
) -> None:
    """
    Arrange: scores per label, terminal width.
    Act: print the table.
    Assert: full label names, lowest recall first.
    """
    console = Console(width=width)

    with console.capture() as capture:
        console.print(cli.build_label_table(label_scores))

    positions = [capture.get().find(f" {label} ") for label in order]
    assert -1 not in positions, f"Label missing in {capture.get()}"
    assert positions == sorted(positions), f"Wrong order in {capture.get()}"
