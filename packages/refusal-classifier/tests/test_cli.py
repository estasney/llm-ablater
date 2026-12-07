from pathlib import Path

import pytest
from refusal_classifier import cli
from refusal_classifier.config import TrainConfig
from typer.testing import CliRunner


def test_committed_config_schema_matches_the_schema_command() -> None:
    """
    Arrange: committed schemas/train.schema.json.
    Act: schema command.
    Assert: unchanged.
    """
    committed = (Path(__file__).parents[1] / "schemas" / "train.schema.json").read_text(encoding="utf-8")

    output = CliRunner().invoke(cli.app, ["schema"], catch_exceptions=False).output

    assert output == committed, "Expected schemas/train.schema.json to match the output of refusal-classifier schema."


def test_train_command_trains_the_parsed_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: example config. Fake training records the config.
    Act: train command.
    Assert: exit 0. Trains once with the parsed config.
    """
    trained: list[TrainConfig] = []

    def train_classifier(config: TrainConfig) -> Path:
        trained.append(config)
        return config.output_dir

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
