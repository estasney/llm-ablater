from pathlib import Path

import pytest

from llm_ablater.cli.yaml_files import load_run_config, render_run_config_schema
from llm_ablater.errors import CommandError


def test_load_run_config_reports_invalid_yaml(tmp_path: Path) -> None:
    """
    Arrange: a config file that is not valid YAML.
    Act: load it as a run config.
    Assert: one CommandError names the file and says it is not valid YAML.
    """
    path = tmp_path / "run.yaml"
    path.write_text("model: [unclosed\n", encoding="utf-8")

    with pytest.raises(CommandError, match=r"run\.yaml is not valid YAML"):
        load_run_config(path)


def test_load_run_config_reports_the_path_of_each_problem(tmp_path: Path) -> None:
    """
    Arrange: a config file with an unknown model field and an unknown scorer field.
    Act: load it as a run config.
    Assert: one CommandError lists the dotted path of each problem.
    """
    path = tmp_path / "run.yaml"
    path.write_text(
        "model:\n"
        "  id: m\n"
        "  colour: red\n"
        "method:\n"
        "  kind: abliteration\n"
        "  good_prompts: {source: good.txt}\n"
        "  bad_prompts: {source: bad.txt}\n"
        "scorers:\n"
        "  - kind: kl_divergence\n"
        "    prompts: {source: good.txt}\n"
        "    n_tokens: 5\n",
        encoding="utf-8",
    )

    with pytest.raises(CommandError) as raised:
        load_run_config(path)

    lines = str(raised.value).splitlines()
    assert lines[0] == f"{path} is not a valid run config:"
    assert [line.split(":")[0] for line in lines[1:]] == ["  model.colour", "  scorers.0.n_tokens"]


def test_committed_run_config_schema_matches_the_rendered_schema() -> None:
    """
    Arrange: read the committed file schemas/run.schema.json.
    Act: render the run config schema.
    Assert: the rendered schema is the same as the committed file.
    """
    committed = (Path(__file__).parents[1] / "schemas" / "run.schema.json").read_text(encoding="utf-8")

    assert render_run_config_schema() == committed, (
        "Expected schemas/run.schema.json to match the rendered run config schema."
    )
