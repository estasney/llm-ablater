from pathlib import Path

import pytest

from llm_ablater.cli.yaml_files import load_run_config


@pytest.mark.parametrize(
    "path", sorted((Path(__file__).parents[1] / "examples").glob("*.yaml")), ids=lambda path: path.name
)
def test_example_parses_as_a_run_config(path: Path) -> None:
    """
    Arrange: an example config file.
    Act: load it as a run config.
    Assert: it loads, so the examples stay in step with the config.
    """
    config = load_run_config(path)

    assert config.scorers, f"Expected scorers in {path}."
