import json
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import ModelCard

from llm_ablater.config import ModelConfig
from llm_ablater.evaluation import Score
from llm_ablater.export import (
    build_model_card,
    export_adapter,
    export_merged,
    flatten_parameters,
    is_hub_model,
    load_base_card,
    render_card_intro,
)
from llm_ablater.methods.abliteration import AbliterationParameters, WeightDistribution
from llm_ablater.run_config import RunConfig
from llm_ablater.study import TrialRecord

BASE_CARD = "---\nlicense: apache-2.0\ntags:\n- chat\n---\n# Base model\n\nAbout the base model.\n"


def build_record() -> TrialRecord[AbliterationParameters]:
    distribution = WeightDistribution(max_weight=1.25, max_weight_position=3, min_weight=0.5, min_weight_distance=2)
    return TrialRecord[AbliterationParameters](
        number=4,
        parameters=AbliterationParameters(direction_index=None, weight_distributions={"attn.o_proj": distribution}),
        scores={"KL divergence": Score(value=0.25, text="0.25"), "Refusals": Score(value=0.03, text="3/100")},
        summary="KL divergence: 0.25 (baseline 0), Refusals: 3/100 (baseline 97/100)",
    )


def build_baseline() -> dict[str, Score]:
    return {"KL divergence": Score(value=0.0, text="0"), "Refusals": Score(value=0.97, text="97/100")}


def build_config(model_id: str) -> RunConfig:
    return RunConfig.model_validate(
        {
            "model": {"id": model_id},
            "method": {
                "kind": "abliteration",
                "good_prompts": {"source": "good.txt"},
                "bad_prompts": {"source": "b.txt"},
            },
            "scorers": [{"kind": "kl_divergence", "prompts": {"source": "good.txt"}}],
        }
    )


def write_local_model(tmp_path: Path, card: str | None) -> Path:
    """Text model config, with a README if `card` is given."""
    folder = tmp_path / "base"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    if card is not None:
        (folder / "README.md").write_text(card, encoding="utf-8")
    return folder


@dataclass
class FakeFiles:
    """Writes one marker file per save, named after the object."""

    name: str
    calls: list[tuple[str, str | None]] = field(default_factory=list)

    def save_pretrained(self, save_directory: str, *, max_shard_size: str | None = None) -> object:
        self.calls.append((save_directory, max_shard_size))
        (Path(save_directory) / f"{self.name}.bin").write_text(self.name, encoding="utf-8")
        return None


def test_flatten_parameters_joins_nested_names_and_rounds_floats() -> None:
    """
    Arrange: trial with one weight distribution.
    Act: flatten.
    Assert: names join with dots. Floats show four decimals. None shows as None.
    """
    actual = flatten_parameters(build_record().parameters.model_dump(mode="json"))

    assert actual == {
        "direction_index": "None",
        "weight_distributions.attn.o_proj.max_weight": "1.2500",
        "weight_distributions.attn.o_proj.max_weight_position": "3.0000",
        "weight_distributions.attn.o_proj.min_weight": "0.5000",
        "weight_distributions.attn.o_proj.min_weight_distance": "2.0000",
    }


def test_hub_model_ids_and_local_paths_are_told_apart(tmp_path: Path) -> None:
    """
    Arrange: repo ID, existing folder, not repo ID.
    Act: check each.
    Assert: only the repo ID is a Hub model.
    """
    actual = [is_hub_model(value) for value in ["owner/model", str(tmp_path), "not a/valid//id"]]

    assert actual == [True, False, False]


def test_card_intro_hides_a_local_path(tmp_path: Path) -> None:
    """
    Arrange: trial, baseline scores.
    Act: intro for Hub and local.
    Assert: Hub model is linked. Local path is hidden. Score rows have trial and baseline.
    """
    baseline = build_baseline()

    hub = render_card_intro("owner/model", build_record(), baseline)
    local = render_card_intro(str(tmp_path), build_record(), baseline)

    assert "[owner/model](https://huggingface.co/owner/model)" in hub
    assert str(tmp_path) not in local
    assert "decensored version of a model" in local
    assert "| **Refusals** | 3/100 | 97/100 |" in hub
    assert "| **weight_distributions.attn.o_proj.max_weight** | 1.2500 |" in hub


def test_model_card_puts_the_intro_first_and_adds_tags() -> None:
    """
    Arrange: base card, one tag.
    Act: card for Hub trial.
    Assert: base tag stays, llm-ablater tags follow. Base model is set. Base text follows intro.
    """
    card = build_model_card(ModelCard(BASE_CARD), "owner/model", build_record(), build_baseline())

    assert card.data.to_dict()["tags"] == ["chat", "llm-ablater", "uncensored", "decensored", "abliterated"]
    assert card.data.to_dict()["base_model"] == "owner/model"
    assert card.text.startswith("# This is a decensored version of [owner/model]")
    assert card.text.endswith("# Base model\n\nAbout the base model.\n")


def test_local_base_card_is_read_from_the_model_folder(tmp_path: Path) -> None:
    """
    Arrange: folder with README, one without.
    Act: load each base card.
    Assert: README is read. Without one, None.
    """
    with_card = write_local_model(tmp_path, BASE_CARD)
    without_card = tmp_path / "empty"
    without_card.mkdir()

    found = load_base_card(ModelConfig(id=str(with_card)))
    missing = load_base_card(ModelConfig(id=str(without_card)))

    assert found is not None
    assert found.text == "# Base model\n\nAbout the base model.\n"
    assert missing is None


def test_adapter_export_writes_the_adapter_and_the_card(tmp_path: Path) -> None:
    """
    Arrange: folder with README, fake adapters.
    Act: export adapter.
    Assert: adapter files written. README starts with the intro.
    """
    config = build_config(str(write_local_model(tmp_path, BASE_CARD)))
    output = tmp_path / "out"
    output.mkdir()
    adapters = FakeFiles("adapter")

    export_adapter(adapters, config, build_record(), build_baseline(), output)

    assert sorted(path.name for path in output.iterdir()) == ["README.md", "adapter.bin"]
    assert (output / "README.md").read_text(encoding="utf-8").count("# This is a decensored version") == 1


def test_merged_export_writes_weights_and_tokenizer_without_a_card_when_the_base_has_none(tmp_path: Path) -> None:
    """
    Arrange: text model folder, no README. Fake merged model, tokenizer.
    Act: export merged.
    Assert: shards of the given size. Tokenizer saved. No README.
    """
    config = build_config(str(write_local_model(tmp_path, None)))
    output = tmp_path / "out"
    output.mkdir()
    merged = FakeFiles("model")
    tokenizer = FakeFiles("tokenizer")

    export_merged(merged, tokenizer, config, build_record(), build_baseline(), output, "2GB")

    assert merged.calls == [(str(output), "2GB")]
    assert sorted(path.name for path in output.iterdir()) == ["model.bin", "tokenizer.bin"]
