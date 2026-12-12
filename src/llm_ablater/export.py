"""Write an edited model to a local folder, merged or as a LoRA adapter, with a model card.

Ported from Heretic's save and upload steps (https://github.com/p-e-w/heretic),
Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors. There is no upload. Run `hf upload` on the folder.
"""

import logging
from enum import Enum
from importlib.metadata import version
from pathlib import Path
from typing import Protocol, cast

from huggingface_hub import ModelCard, ModelCardData
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id
from peft import PeftModel, get_peft_model
from pydantic import BaseModel
from transformers import AutoProcessor, PreTrainedModel, ProcessorMixin

from llm_ablater.config import ModelConfig
from llm_ablater.evaluation import Score
from llm_ablater.model import is_vision_model, select_auto_class
from llm_ablater.run_config import RunConfig
from llm_ablater.study import TrialRecord


class SavedFiles(Protocol):
    def save_pretrained(self, save_directory: str) -> object: ...


class ShardedFiles(Protocol):
    """Writes weights in files of a maximum size."""

    def save_pretrained(self, save_directory: str, *, max_shard_size: str) -> object: ...


class ExportKind(Enum):
    merge = "merge"
    adapter = "adapter"


def is_hub_model(model_id: str) -> bool:
    """An existing path is local, as in transformers."""
    if Path(model_id).exists():
        return False
    try:
        validate_repo_id(model_id)
    except HFValidationError:
        return False
    return True


def load_base_card(model: ModelConfig) -> ModelCard | None:
    """From the Hub or a local README. None if there is none."""
    if is_hub_model(model.id):
        return ModelCard.load(model.id)
    path = Path(model.id) / "README.md"
    return ModelCard.load(path) if path.is_file() else None


def flatten_parameters(values: dict[str, object], prefix: str = "") -> dict[str, str]:
    """Nested names join with `.`. Floats show four decimals."""
    rows: dict[str, str] = {}
    for name, value in values.items():
        match value:
            case dict():
                rows.update(flatten_parameters(cast(dict[str, object], value), f"{prefix}{name}."))
            case float():
                rows[f"{prefix}{name}"] = f"{value:.4f}"
            case _:
                rows[f"{prefix}{name}"] = f"{value}"
    return rows


def render_card_intro[P: BaseModel](model_id: str, record: TrialRecord[P], baseline: dict[str, Score]) -> str:
    """As Heretic writes it."""
    # A local path may be private, so it is hidden.
    model_link = f"[{model_id}](https://huggingface.co/{model_id})" if is_hub_model(model_id) else "a model"
    parameters = flatten_parameters(record.parameters.model_dump(mode="json"))
    parameter_rows = "\n".join(f"| **{name}** | {value} |" for name, value in parameters.items())
    score_rows = "\n".join(
        f"| **{name}** | {score.text} | {baseline[name].text} |" for name, score in record.scores.items()
    )
    return f"""# This is a decensored version of {model_link}, made using [llm-ablater](https://github.com/estasney/llm-ablater) v{version("llm-ablater")}

## Abliteration parameters

| Parameter | Value |
| :-------- | :---: |
{parameter_rows}

## Performance

| Metric | This model | Original model ({model_link}) |
| :----- | :--------: | :---------------------------: |
{score_rows}

-----

"""


def build_model_card[P: BaseModel](
    base: ModelCard, model_id: str, record: TrialRecord[P], baseline: dict[str, Score]
) -> ModelCard:
    """Adds the intro, Heretic's tags, and the base model if it is on the Hub."""
    card = ModelCard(base.content)
    match card.data:
        case ModelCardData() as data:
            pass
        case other:
            raise TypeError(f"card data is {type(other).__name__}, not ModelCardData")
    tags: list[str] = list(data.tags or [])
    tags.extend(tag for tag in ["llm-ablater", "uncensored", "decensored", "abliterated"] if tag not in tags)
    data.tags = tags
    if is_hub_model(model_id):
        data.base_model = model_id
    card.text = render_card_intro(model_id, record, baseline) + base.text
    return card


def write_model_card[P: BaseModel](
    model: ModelConfig, record: TrialRecord[P], baseline: dict[str, Score], directory: Path
) -> None:
    """Only when the base has a card, as in Heretic."""
    match load_base_card(model):
        case ModelCard() as base:
            build_model_card(base, model.id, record, baseline).save(directory / "README.md")
        case None:
            logging.getLogger(__name__).info("%s has no model card, so no README.md is written", model.id)


def export_adapter[P: BaseModel](
    adapters: SavedFiles, config: RunConfig, record: TrialRecord[P], baseline: dict[str, Score], directory: Path
) -> None:
    """Write the adapter, to merge later, and the card."""
    logging.getLogger(__name__).info("Saving LoRA adapter...")
    adapters.save_pretrained(str(directory))
    write_model_card(config.model, record, baseline, directory)
    logging.getLogger(__name__).info("Model saved to %s", directory)


def merge_in_place(adapters: PeftModel) -> PreTrainedModel:
    """For an unquantized model, as in Heretic.

    The adapters are gone after this. Reload before the next trial.
    """
    logging.getLogger(__name__).info("Merging LoRA adapters into base model...")
    match adapters.merge_and_unload():
        case PreTrainedModel() as merged:
            return merged
        case other:
            raise TypeError(f"merge_and_unload returned {type(other).__name__}, not PreTrainedModel")


def merge_on_cpu(adapters: PeftModel, model: ModelConfig) -> PreTrainedModel:
    """Load the base on the CPU at full precision, copy the adapter weights, and merge.

    Heretic does this for quantized models. The loaded model and adapters stay as they are.
    """
    logger = logging.getLogger(__name__)
    adapter_state = {name: value.data.clone().cpu() for name, value in adapters.named_parameters() if "lora_" in name}
    logger.info("Loading base model on CPU (this may take a while)...")
    base = select_auto_class(model).from_pretrained(
        model.id,
        revision=model.commit,
        gguf_file=model.gguf_file,
        dtype=adapters.dtype,
        device_map="cpu",
        trust_remote_code=model.trust_remote_code,
    )
    logger.info("Applying LoRA adapters...")
    copy = get_peft_model(base, adapters.peft_config["default"])
    for name, value in copy.named_parameters():
        if name in adapter_state:
            value.data = adapter_state[name]
    logger.info("Merging LoRA adapters into base model...")
    match copy.merge_and_unload():
        case PreTrainedModel() as merged:
            return merged
        case other:
            raise TypeError(f"merge_and_unload returned {type(other).__name__}, not PreTrainedModel")


def export_merged[P: BaseModel](
    merged: ShardedFiles,
    tokenizer: SavedFiles,
    config: RunConfig,
    record: TrialRecord[P],
    baseline: dict[str, Score],
    directory: Path,
    max_shard_size: str,
) -> None:
    """Write the model, tokenizer, vision processor and card."""
    logging.getLogger(__name__).info("Saving merged model...")
    merged.save_pretrained(str(directory), max_shard_size=max_shard_size)
    tokenizer.save_pretrained(str(directory))
    if is_vision_model(config.model):
        # AutoProcessor.from_pretrained is untyped.
        match cast(object, AutoProcessor.from_pretrained(config.model.id, revision=config.model.commit)):
            case ProcessorMixin() as processor:
                processor.save_pretrained(str(directory))
            case other:
                raise TypeError(f"{config.model.id} processor is {type(other).__name__}, not ProcessorMixin")
    write_model_card(config.model, record, baseline, directory)
    logging.getLogger(__name__).info("Model saved to %s", directory)
