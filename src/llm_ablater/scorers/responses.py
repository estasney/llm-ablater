"""Log prompt and response pairs."""

import logging
from collections.abc import Sequence

from llm_ablater.prompts import Prompt


def log_responses(
    logger: logging.Logger, prompts: Sequence[Prompt], responses: Sequence[str], notes: Sequence[str]
) -> None:
    """The note is the match or label. An empty response shows as `[empty]`."""
    for prompt, response, note in zip(prompts, responses, notes, strict=True):
        lines = [
            f"System prompt: {prompt.system}",
            f"Prompt: {prompt.user}",
            f"Response: {response if response.strip() else '[empty]'}",
        ]
        logger.info("\n".join([*lines, note] if note else lines))
