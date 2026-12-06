"""Stand-ins for the transformers model and tokenizer, built from plain tensors."""

from collections.abc import Callable
from typing import cast

import torch
from jinja2 import TemplateError
from torch import Tensor
from transformers import BatchEncoding
from transformers.generation.utils import GenerateDecoderOnlyOutput


class FakeTokenizer:
    """Renders a chat as `role:content|` parts, and encodes each character as one token."""

    def __init__(self, *, system_role: str = "keep") -> None:
        self.system_role = system_role

    @property
    def pad_token_id(self) -> int | None:
        return 0

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
        tokenize: bool,
        strftime_now: Callable[[str], str],
    ) -> object:
        roles = {message["role"] for message in conversation}
        match self.system_role:
            case "reject" if "system" in roles:
                raise TemplateError("System role not supported")
            case "drop":
                conversation = [message for message in conversation if message["role"] != "system"]
            case _:
                pass
        rendered = "".join(f"{message['role']}:{message['content']}|" for message in conversation)
        return rendered + ("assistant:" if add_generation_prompt else "")

    def __call__(
        self, text: list[str], *, return_tensors: str, padding: bool, return_token_type_ids: bool
    ) -> BatchEncoding:
        length = max(len(item) for item in text)
        rows = [[0] * (length - len(item)) + [ord(character) for character in item] for item in text]
        return BatchEncoding({"input_ids": torch.tensor(rows), "attention_mask": (torch.tensor(rows) > 0).long()})

    def batch_decode(self, sequences: Tensor, *, skip_special_tokens: bool) -> list[str]:
        return [" ".join(str(int(token)) for token in row) for row in sequences]


class FakeGenerator:
    """Answers each prompt with tokens 7, 8, 9... Logits and residuals depend on the sum of the prompt tokens."""

    def __init__(self, layers: int = 2, hidden: int = 3, vocabulary: int = 5) -> None:
        self.layers = layers
        self.hidden = hidden
        self.vocabulary = vocabulary
        self.calls: list[int] = []

    def generate(self, **kwargs: object) -> object:
        match kwargs:
            case {"input_ids": Tensor() as input_ids, "max_new_tokens": int() as new_tokens}:
                pass
            case _:
                raise TypeError(f"unexpected generate arguments {sorted(kwargs)}")
        self.calls.append(input_ids.shape[0])
        totals = input_ids.sum(dim=1, keepdim=True).to(torch.float32)
        answer = torch.arange(7, 7 + new_tokens).expand(input_ids.shape[0], new_tokens)
        positions = torch.ones(1, input_ids.shape[1], 1)
        hidden_states = (
            tuple(
                totals.unsqueeze(-1) * positions * (layer + 1) * torch.ones(self.hidden)
                for layer in range(self.layers + 1)
            ),
        )
        # transformers annotates sequences as LongTensor and each step of hidden_states as a 1-tuple.
        # Real outputs are a Tensor and a tuple of one tensor per layer, as here.
        return GenerateDecoderOnlyOutput(
            sequences=cast(torch.LongTensor, torch.cat([input_ids, answer], dim=1)),
            logits=(totals * torch.arange(self.vocabulary),) if kwargs.get("output_logits") else None,
            hidden_states=cast(tuple[tuple[Tensor]], hidden_states) if kwargs.get("output_hidden_states") else None,
        )
