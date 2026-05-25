"""Shared CLI helpers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

from wanda_gemma.adapters.gemma import GemmaAdapter
from wanda_gemma.data.code_calibration import (
    format_code_example,
    iter_text_batches,
    load_apps_examples,
    load_jsonl_examples,
)


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model_id", "--model_path", dest="model_id", required=True)
    parser.add_argument("--adapter", default="gemma", choices=["gemma"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--device_map", default=None)
    parser.add_argument("--torch_dtype", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")


def get_adapter(name: str):
    if name == "gemma":
        return GemmaAdapter()
    raise ValueError(f"Unsupported adapter {name!r}.")


def load_code_examples(args: argparse.Namespace) -> list[dict[str, Any]]:
    limit = (
        getattr(args, "num_calibration_examples", None)
        or getattr(args, "num_train_examples", None)
        or getattr(args, "num_examples", None)
    )
    if getattr(args, "calibration_jsonl", None):
        return load_jsonl_examples(args.calibration_jsonl, limit=limit)
    if getattr(args, "train_jsonl", None):
        return load_jsonl_examples(args.train_jsonl, limit=limit)
    if getattr(args, "eval_jsonl", None):
        return load_jsonl_examples(args.eval_jsonl, limit=limit)
    dataset = getattr(args, "calibration_dataset", None) or getattr(args, "train_dataset", None)
    if dataset == "apps":
        return load_apps_examples(split=getattr(args, "split", "train"), limit=limit)
    raise ValueError("Provide a JSONL path or select a supported dataset such as `apps`.")


def prepared_batches(
    adapter: GemmaAdapter,
    tokenizer: Any,
    examples: Iterable[dict[str, Any]],
    *,
    device: str,
    batch_size: int,
    mode: str,
    max_length: int,
):
    for texts in iter_text_batches(examples, batch_size=batch_size, mode=mode):
        yield adapter.prepare_batch(tokenizer, texts, device, max_length=max_length)


def prepared_supervised_batches(
    adapter: GemmaAdapter,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    *,
    device: str,
    batch_size: int,
    mode: str,
    max_length: int,
    loss_on: str,
    ignore_index: int = -100,
):
    """Prepare causal-LM batches, optionally masking prompt tokens in labels."""

    for batch_examples in _chunks(examples, batch_size):
        texts = [format_code_example(example, mode=mode) for example in batch_examples]
        batch = adapter.prepare_batch(tokenizer, texts, device, max_length=max_length)
        labels = batch["input_ids"].clone()
        if loss_on == "solution_tokens":
            prompt_texts = [format_code_example(example, mode="prompt") for example in batch_examples]
            prompt_batch = tokenizer(
                prompt_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            prompt_lengths = prompt_batch["attention_mask"].sum(dim=1).tolist()
            for row, prompt_length in enumerate(prompt_lengths):
                labels[row, : int(prompt_length)] = ignore_index
        batch["labels"] = labels
        yield batch


def _chunks(items: list[Any], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def write_script_path_hint() -> None:
    Path("outputs").mkdir(exist_ok=True)
