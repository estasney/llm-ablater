import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import yaml
from pydantic import ValidationError
from pydantic.json_schema import GenerateJsonSchema

from llm_ablater.errors import CommandError
from llm_ablater.run_config import RunConfig


@contextmanager
def reading_yaml_file(path: Path | str, kind: str) -> Generator[None]:
    try:
        yield
    except yaml.YAMLError as error:
        raise CommandError(f"{path} is not valid YAML: {error}") from error
    except ValidationError as error:
        problems = [f"  {'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()]
        raise CommandError("\n".join([f"{path} is not a valid {kind}:", *problems])) from error


def load_run_config(path: Path) -> RunConfig:
    with reading_yaml_file(path, "run config"):
        return RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def render_run_config_schema() -> str:
    """The JSON schema of run config files, as `schemas/run.schema.json` holds it."""
    schema = {"$schema": GenerateJsonSchema.schema_dialect, **RunConfig.model_json_schema()}
    return json.dumps(schema, indent=2) + "\n"
