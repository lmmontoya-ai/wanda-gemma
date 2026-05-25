"""Shared CLI helpers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from wanda_gemma.adapters.gemma import GemmaAdapter
from wanda_gemma.data.code_calibration import (
    format_supervised_example,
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
    parser.add_argument(
        "--model_auto_class",
        default="causal_lm",
        choices=["causal_lm", "image_text_to_text", "auto"],
        help="Hugging Face AutoModel class to use. Gemma 3 IT may need image_text_to_text.",
    )
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--bnb_4bit_compute_dtype", default=None)
    parser.add_argument("--attn_implementation", default=None)
    parser.add_argument("--low_cpu_mem_usage", action="store_true")
    parser.add_argument(
        "--max_memory",
        default=None,
        help="JSON dict or comma list like `0:22GiB,cpu:64GiB` for accelerate device maps.",
    )


def get_adapter(name: str):
    if name == "gemma":
        return GemmaAdapter()
    raise ValueError(f"Unsupported adapter {name!r}.")


def model_load_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "device_map": args.device_map,
        "torch_dtype": args.torch_dtype,
        "revision": args.revision,
        "trust_remote_code": args.trust_remote_code,
        "model_auto_class": args.model_auto_class,
        "load_in_4bit": args.load_in_4bit,
        "load_in_8bit": args.load_in_8bit,
        "bnb_4bit_compute_dtype": args.bnb_4bit_compute_dtype,
        "attn_implementation": args.attn_implementation,
        "low_cpu_mem_usage": True if args.low_cpu_mem_usage else None,
        "max_memory": parse_max_memory(args.max_memory),
    }


def should_move_model_to_device(args: argparse.Namespace) -> bool:
    return args.device_map is None and not args.load_in_4bit and not args.load_in_8bit


def parse_max_memory(value: str | None) -> dict[str, str] | None:
    if not value:
        return None
    stripped = value.strip()
    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        return {str(key): str(memory) for key, memory in parsed.items()}
    result: dict[str, str] = {}
    for item in stripped.split(","):
        key, memory = item.split(":", 1)
        result[key.strip()] = memory.strip()
    return result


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
    example_format: str = "code",
):
    for texts in iter_text_batches(
        examples,
        batch_size=batch_size,
        mode=mode,
        example_format=example_format,
    ):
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
    example_format: str = "code",
    ignore_index: int = -100,
):
    """Prepare causal-LM batches, optionally masking prompt tokens in labels."""

    for batch_examples in _chunks(examples, batch_size):
        texts = [
            format_supervised_example(example, mode=mode, example_format=example_format)
            for example in batch_examples
        ]
        batch = adapter.prepare_batch(tokenizer, texts, device, max_length=max_length)
        labels = batch["input_ids"].clone()
        if loss_on == "solution_tokens":
            prompt_texts = [
                format_supervised_example(example, mode="prompt", example_format=example_format)
                for example in batch_examples
            ]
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
