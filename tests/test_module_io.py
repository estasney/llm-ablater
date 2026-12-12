from dataclasses import dataclass
from typing import cast

import pytest
import torch
from torch import Tensor
from torch.nn import Linear
from transformers.generation.utils import GenerateDecoderOnlyOutput

from llm_ablater.model import ChatModel, ModuleIOReader, ResidualStreams, TextModel
from llm_ablater.probe import RunState
from llm_ablater.prompts import Prompt
from tests.fakes import FakeTokenizer


@dataclass
class ModuleRunner:
    """Runs each module on the running sum of token ids. The expert runs only for batches over one prompt."""

    shared: Linear
    expert: Linear
    repeat: bool = False

    def generate(self, **kwargs: object) -> object:
        match kwargs:
            case {"input_ids": Tensor() as input_ids, "use_cache": False}:
                pass
            case _:
                raise TypeError(f"unexpected generate arguments {sorted(kwargs)}")
        features = input_ids.cumsum(dim=1).to(torch.float32).unsqueeze(-1)
        self.shared(features)
        if self.repeat:
            self.shared(features)
        if input_ids.shape[0] > 1:
            self.expert(features)
        return GenerateDecoderOnlyOutput(sequences=cast(torch.LongTensor, input_ids))


def build_reader(runner: ModuleRunner) -> ModuleIOReader:
    chat = ChatModel(runner, FakeTokenizer(), 1, torch.device("cpu"), ResidualStreams(2, 1))
    text = TextModel(chat, RunState(batch_size=2, response_prefix=""))
    return ModuleIOReader(text, [{"attn.o_proj": [runner.shared], "mlp.down_proj": [runner.expert]}])


def test_reader_joins_batches_in_prompt_order_and_skips_modules_that_did_not_run() -> None:
    """
    Arrange: three prompts, batch two. Shared module always runs. Expert runs only on the full batch.
    Act: collect.
    Assert: shared has three rows in prompt order with its outputs. Expert has two.
    """
    torch.manual_seed(0)
    runner = ModuleRunner(Linear(1, 2), Linear(1, 2))
    prompts = [Prompt(system="", user=user) for user in ("a", "bb", "c")]

    layers = build_reader(runner).collect_module_io(prompts)

    shared = layers[0]["attn.o_proj"][0]
    sums = torch.tensor([[float(sum(map(ord, f"system:|user:{user}|assistant:")))] for user in ("a", "bb", "c")])
    assert torch.equal(shared.inputs, sums), f"Expected the token sum of each prompt in order, got {shared.inputs}."
    assert torch.allclose(shared.outputs, runner.shared(sums)), "Expected the outputs of the module."
    assert layers[0]["mlp.down_proj"][0].inputs.shape == (2, 1)


def test_reader_rejects_a_module_that_runs_twice_in_one_step() -> None:
    """
    Arrange: shared module called twice.
    Act: collect.
    Assert: fails, names the module.
    """
    reader = build_reader(ModuleRunner(Linear(1, 2), Linear(1, 2), repeat=True))

    with pytest.raises(ValueError, match=r"attn\.o_proj in layer 0 ran twice"):
        reader.collect_module_io([Prompt(system="", user="a")])
