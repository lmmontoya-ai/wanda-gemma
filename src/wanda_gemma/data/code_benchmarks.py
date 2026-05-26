"""Code benchmark conversion helpers.

The evaluator consumes JSONL rows with:

```
{"prompt": "...", "tests": "..."}
```

This module converts common unit-test code benchmarks into that minimal format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_benchmark_rows(
    benchmark: str,
    *,
    split: str,
    limit: int | None = None,
    prompt_style: str = "code_only",
    include_tests_in_prompt: bool = True,
) -> list[dict[str, str]]:
    benchmark = benchmark.lower()
    if benchmark in {"mbpp", "google-research-datasets/mbpp"}:
        return load_mbpp_rows(
            split=split,
            limit=limit,
            prompt_style=prompt_style,
            include_tests_in_prompt=include_tests_in_prompt,
        )
    if benchmark in {"humaneval", "openai_humaneval", "openai/openai_humaneval"}:
        return load_humaneval_rows(split=split, limit=limit, prompt_style=prompt_style)
    raise ValueError(f"Unsupported code benchmark {benchmark!r}.")


def load_mbpp_rows(
    *,
    split: str = "test",
    limit: int | None = None,
    prompt_style: str = "code_only",
    include_tests_in_prompt: bool = True,
) -> list[dict[str, str]]:
    dataset = _load_first_available_dataset(
        ["google-research-datasets/mbpp", "mbpp"],
        split=split,
    )
    rows: list[dict[str, str]] = []
    for item in dataset:
        task = str(item.get("text") or item.get("prompt") or item.get("question") or "").strip()
        tests = _coerce_tests(item.get("test_list") or item.get("tests") or item.get("test"))
        solution = str(item.get("code") or item.get("solution") or "").strip()
        if not task or not tests:
            continue
        prompt_task = task
        if include_tests_in_prompt:
            prompt_task = f"{task}\n\nYour code must satisfy these tests:\n{tests}"
        rows.append(
            {
                "task_id": str(item.get("task_id") or item.get("id") or len(rows)),
                "question": task,
                "solution": solution,
                "prompt": format_code_prompt(prompt_task, prompt_style=prompt_style),
                "tests": tests,
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    return rows


def load_humaneval_rows(
    *,
    split: str = "test",
    limit: int | None = None,
    prompt_style: str = "completion",
) -> list[dict[str, str]]:
    dataset = _load_first_available_dataset(
        ["openai/openai_humaneval", "openai_humaneval"],
        split=split,
    )
    rows: list[dict[str, str]] = []
    for item in dataset:
        prompt = str(item.get("prompt") or "").rstrip()
        solution = str(item.get("canonical_solution") or item.get("solution") or "").strip()
        tests = str(item.get("test") or "").strip()
        entry_point = str(item.get("entry_point") or "").strip()
        if entry_point:
            tests = f"{tests}\ncheck({entry_point})"
        if not prompt or not tests:
            continue
        rows.append(
            {
                "task_id": str(item.get("task_id") or item.get("id") or len(rows)),
                "question": prompt,
                "solution": solution,
                "prompt": prompt if prompt_style == "completion" else format_code_prompt(prompt, prompt_style=prompt_style),
                "tests": tests,
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    return rows


def write_benchmark_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def format_code_prompt(task: str, *, prompt_style: str = "code_only") -> str:
    if prompt_style == "raw":
        return task
    if prompt_style == "completion":
        return task.rstrip()
    if prompt_style == "code_only":
        return (
            "Write a correct Python solution for the following task. "
            "Return only Python code, with no markdown or explanation.\n\n"
            f"Task:\n{task.strip()}\n\nPython code:\n"
        )
    raise ValueError(f"Unknown prompt_style {prompt_style!r}.")


def _load_first_available_dataset(names: list[str], *, split: str):
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError("Benchmark loading requires `datasets`; install with `pip install -e '.[ml]'`.") from exc

    errors: list[str] = []
    for name in names:
        try:
            return load_dataset(name, split=split)
        except Exception as exc:  # pragma: no cover - depends on external dataset registry
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Could not load any candidate dataset:\n" + "\n".join(errors))


def _coerce_tests(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                decoded = json.loads(stripped)
                return _coerce_tests(decoded)
            except json.JSONDecodeError:
                pass
        return stripped
    if isinstance(value, list):
        return "\n".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()
