"""Loss helpers for causal-LM PGD recovery."""

from __future__ import annotations

from typing import Any


def causal_lm_loss(model: Any, batch: dict[str, Any]) -> Any:
    """Use the model's built-in causal LM loss.

    If labels are absent, this clones input_ids as labels for standard next-token
    prediction.
    """

    if "labels" not in batch and "input_ids" in batch:
        batch = dict(batch)
        batch["labels"] = batch["input_ids"].clone()
    return model(**batch).loss


def mask_prompt_tokens(labels: Any, prompt_lengths: list[int], ignore_index: int = -100) -> Any:
    """Set prompt-token labels to ignore_index for solution-only loss."""

    masked = labels.clone()
    for row, prompt_length in enumerate(prompt_lengths):
        masked[row, :prompt_length] = ignore_index
    return masked
