"""Small code generation and unit-test evaluation fallback."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class CodeEvalResult:
    passed: bool
    status: str
    stdout: str
    stderr: str
    returncode: int | None


def extract_code(text: str) -> str:
    matches = CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    lines = []
    for line in text.strip().splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def generate_completion(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    device: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    use_chat_template: bool = False,
) -> str:
    """Generate one completion from a Hugging Face causal LM."""

    if use_chat_template:
        if not getattr(tokenizer, "chat_template", None):
            raise ValueError("Tokenizer does not define a chat template.")
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {key: value.to(device) for key, value in encoded.items()}
    else:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
    inputs.pop("token_type_ids", None)
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        generate_kwargs["temperature"] = temperature
    output = model.generate(**inputs, **generate_kwargs)
    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True)


def run_python_unit_test(code: str, tests: str, *, timeout_s: float = 5.0) -> CodeEvalResult:
    """Run generated code plus tests in a temporary Python process.

    This is a local smoke-test runner. Paper-quality evaluation should use a
    stronger sandbox such as Docker with network and filesystem restrictions.
    """

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "candidate_test.py"
        path.write_text(code.rstrip() + "\n\n" + tests.rstrip() + "\n", encoding="utf-8")
        try:
            completed = subprocess.run(
                ["python", str(path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            return CodeEvalResult(
                passed=False,
                status="timeout",
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
                returncode=None,
            )
    status = "passed" if completed.returncode == 0 else "failed"
    return CodeEvalResult(
        passed=completed.returncode == 0,
        status=status,
        stdout=completed.stdout,
        stderr=completed.stderr,
        returncode=completed.returncode,
    )


def pass_at_1(results: list[CodeEvalResult]) -> float:
    if not results:
        return 0.0
    return sum(1 for result in results if result.passed) / len(results)


def write_eval_results(path: str | Path, results: list[CodeEvalResult]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(asdict(result), sort_keys=True) + "\n")
