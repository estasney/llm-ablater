from pathlib import Path

import pytest
import yaml

from llm_ablater.run_config import RunConfig


@pytest.mark.parametrize(
    "path", sorted((Path(__file__).parents[1] / "examples").glob("*.yaml")), ids=lambda path: path.name
)
def test_example_parses_as_a_run_config(path: Path) -> None:
    """
    Arrange: an example config file.
    Act: parse it as a run config.
    Assert: it parses, so the examples stay in step with the config.
    """
    config = RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    assert config.scorers, f"Expected scorers in {path}."
