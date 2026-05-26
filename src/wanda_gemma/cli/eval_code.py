"""Evaluate generated Python code with a local fallback unit-test runner."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from wanda_gemma.adapters.gemma import GemmaAdapter
from wanda_gemma.cli.common import model_load_kwargs, should_move_model_to_device
from wanda_gemma.evaluation.code_eval import (
    extract_code,
    generate_completion,
    pass_at_1,
    run_python_unit_test,
)
from wanda_gemma.pruning.masks import apply_masks, load_mask_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations_jsonl", default=None)
    parser.add_argument("--eval_jsonl", default=None)
    parser.add_argument("--mask_path", default=None)
    parser.add_argument("--model_id", "--model_path", dest="model_id", default=None)
    parser.add_argument("--adapter", default="gemma", choices=["gemma"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--device_map", default=None)
    parser.add_argument("--torch_dtype", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--model_auto_class", default="causal_lm", choices=["causal_lm", "image_text_to_text", "auto"])
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--bnb_4bit_compute_dtype", default=None)
    parser.add_argument("--attn_implementation", default=None)
    parser.add_argument("--low_cpu_mem_usage", action="store_true")
    parser.add_argument("--max_memory", default=None)
    parser.add_argument("--benchmark", default="jsonl")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--num_examples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--use_chat_template",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Wrap prompts with the tokenizer chat template before generation.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--timeout_s", type=float, default=5.0)
    parser.add_argument(
        "--progress_every",
        type=int,
        default=25,
        help="Print progress every N generated/evaluated examples. Use 0 to disable progress logs.",
    )
    return parser


def _write_jsonl_row(handle, row: dict) -> None:
    handle.write(json.dumps(row, sort_keys=True) + "\n")
    handle.flush()


def _log_progress(prefix: str, count: int, total: int, every: int) -> None:
    if every > 0 and (count == 1 or count == total or count % every == 0):
        print(f"{prefix} {count}/{total}", flush=True)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.generations_jsonl is None and args.eval_jsonl is None:
        raise SystemExit(
            "Provide --generations_jsonl rows with `generation` and `tests`, or --eval_jsonl rows "
            "with `prompt` and `tests` plus --model_id for generation."
        )
    model = tokenizer = device = None
    if args.eval_jsonl is not None:
        from wanda_gemma.utils.imports import require_torch

        torch = require_torch()
        if args.model_id is None:
            raise SystemExit("--eval_jsonl generation requires --model_id/--model_path.")
        adapter = GemmaAdapter()
        model, tokenizer = adapter.load_model_and_tokenizer(args.model_id, **model_load_kwargs(args))
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if should_move_model_to_device(args):
            model.to(device)
        if args.mask_path:
            apply_masks(model, load_mask_bundle(args.mask_path).masks)
    rows = []
    source_path = args.generations_jsonl or args.eval_jsonl
    with Path(source_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
            if args.num_examples is not None and len(rows) >= args.num_examples:
                break
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_jsonl is not None:
        generated_rows = []
        assert model is not None and tokenizer is not None and device is not None
        with (output_dir / "generations.jsonl").open("w", encoding="utf-8") as handle:
            for index, row in enumerate(rows, start=1):
                generation = generate_completion(
                    model,
                    tokenizer,
                    row["prompt"],
                    device=device,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    use_chat_template=args.use_chat_template,
                )
                generated_row = {**row, "generation": generation}
                generated_rows.append(generated_row)
                _write_jsonl_row(handle, generated_row)
                _log_progress("generated", index, len(rows), args.progress_every)
        rows = generated_rows
    results = []
    with (output_dir / "eval_results.jsonl").open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            result = run_python_unit_test(extract_code(row["generation"]), row["tests"], timeout_s=args.timeout_s)
            results.append(result)
            _write_jsonl_row(handle, dataclasses.asdict(result))
            _log_progress("evaluated", index, len(rows), args.progress_every)
    summary = {"num_examples": len(results), "pass_at_1": pass_at_1(results)}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
