from pathlib import Path

import pytest
import yaml

from llm_ablater.cli.yaml_files import reading_yaml_file
from llm_ablater.run_config import RunConfig


@pytest.mark.parametrize(
    "path", sorted((Path(__file__).parents[1] / "examples").glob("*.yaml")), ids=lambda path: path.name
)
def test_example_parses_as_a_run_config(path: Path) -> None:
    """
    Arrange: an example config file.
    Act: load it as a run config.
    Assert: it loads, so the examples stay in step with the config.
    """
    with reading_yaml_file(path, "run config"):
        config = RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    assert config.scorers, f"Expected scorers in {path}."
