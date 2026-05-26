"""Code calibration and PGD data helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def load_jsonl_examples(path: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                examples.append(json.loads(line))
            if limit is not None and len(examples) >= limit:
                break
    return examples


def load_apps_examples(
    *,
    split: str = "train",
    limit: int | None = None,
    difficulty: str | None = None,
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError("APPS loading requires `datasets`; install with `pip install -e '.[ml]'`.") from exc

    dataset = load_dataset("codeparrot/apps", split=split)
    examples: list[dict[str, Any]] = []
    for row in dataset:
        if difficulty and row.get("difficulty") != difficulty:
            continue
        examples.append(dict(row))
        if limit is not None and len(examples) >= limit:
            break
    return examples


def format_code_example(example: dict[str, Any], mode: str = "prompt_plus_solution") -> str:
    prompt = str(example.get("question") or example.get("prompt") or example.get("problem") or "")
    solution = _first_solution(example)
    if mode == "prompt":
        return prompt
    if mode == "solution":
        return solution
    if mode == "prompt_plus_solution":
        return f"{prompt.rstrip()}\n\n```python\n{solution.strip()}\n```"
    raise ValueError(f"Unknown calibration mode {mode!r}.")


def format_plain_example(example: dict[str, Any], mode: str = "prompt_plus_solution") -> str:
    prompt = str(example.get("prompt") or example.get("question") or example.get("problem") or "")
    solution = _first_solution(example)
    if mode == "prompt":
        return prompt
    if mode == "solution":
        return solution
    if mode == "prompt_plus_solution":
        return f"{prompt.rstrip()}\n\n{solution.strip()}"
    raise ValueError(f"Unknown calibration mode {mode!r}.")


def format_supervised_example(
    example: dict[str, Any],
    *,
    mode: str = "prompt_plus_solution",
    example_format: str = "code",
) -> str:
    if example_format == "code":
        return format_code_example(example, mode=mode)
    if example_format == "plain":
        return format_plain_example(example, mode=mode)
    raise ValueError(f"Unknown example format {example_format!r}.")


def iter_text_batches(
    examples: Iterable[dict[str, Any]],
    *,
    batch_size: int,
    mode: str = "prompt_plus_solution",
    example_format: str = "code",
):
    batch: list[str] = []
    for example in examples:
        batch.append(format_supervised_example(example, mode=mode, example_format=example_format))
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _first_solution(example: dict[str, Any]) -> str:
    value = (
        example.get("solutions")
        or example.get("solution")
        or example.get("canonical_solution")
        or example.get("answer")
        or ""
    )
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                decoded = json.loads(stripped)
                if decoded:
                    return str(decoded[0])
            except json.JSONDecodeError:
                pass
        return value
    if isinstance(value, list) and value:
        return str(value[0])
    return ""
