"""Prepare a small unit-test code benchmark JSONL for `eval_code.py`."""

from __future__ import annotations

import argparse

from wanda_gemma.data.code_benchmarks import load_benchmark_rows, write_benchmark_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="mbpp", choices=["mbpp", "humaneval"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--num_examples", type=int, default=20)
    parser.add_argument("--prompt_style", default="code_only", choices=["code_only", "raw", "completion"])
    parser.add_argument("--include_tests_in_prompt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output_jsonl", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    rows = load_benchmark_rows(
        args.benchmark,
        split=args.split,
        limit=args.num_examples,
        prompt_style=args.prompt_style,
        include_tests_in_prompt=args.include_tests_in_prompt,
    )
    write_benchmark_jsonl(rows, args.output_jsonl)
    print(f"wrote {len(rows)} {args.benchmark} rows to {args.output_jsonl}")


if __name__ == "__main__":
    main()
