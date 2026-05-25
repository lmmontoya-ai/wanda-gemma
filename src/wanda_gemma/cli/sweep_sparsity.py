"""Plan or execute a dense/WANDA/PGD/code-eval sparsity sweep."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


MODEL_ARG_NAMES = [
    "adapter",
    "device",
    "device_map",
    "torch_dtype",
    "revision",
    "trust_remote_code",
    "model_auto_class",
    "load_in_4bit",
    "load_in_8bit",
    "bnb_4bit_compute_dtype",
    "attn_implementation",
    "low_cpu_mem_usage",
    "max_memory",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", required=True)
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
    parser.add_argument("--method", default="wanda", choices=["wanda", "magnitude", "random"])
    parser.add_argument("--sparsities", nargs="+", type=float, required=True)
    parser.add_argument("--lrs", nargs="+", type=float, default=[2e-5])
    parser.add_argument("--calibration_dataset", default=None)
    parser.add_argument("--calibration_jsonl", default=None)
    parser.add_argument("--calibration_mode", default="prompt_plus_solution")
    parser.add_argument("--num_calibration_examples", type=int, default=256)
    parser.add_argument("--train_dataset", default=None)
    parser.add_argument("--train_jsonl", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--num_train_examples", type=int, default=256)
    parser.add_argument("--train_mode", default="prompt_plus_solution")
    parser.add_argument("--loss_on", default="solution_tokens", choices=["all_tokens", "solution_tokens"])
    parser.add_argument("--eval_jsonl", required=True)
    parser.add_argument("--num_eval_examples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--pgd_steps", type=int, default=1000)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--use_chat_template", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--timeout_s", type=float, default=5.0)
    parser.add_argument("--target_retention", type=float, default=0.95)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--execute", action="store_true", help="Run the planned commands. Default only writes the plan.")
    parser.add_argument("--resume", action="store_true", help="Skip commands whose expected summary artifacts already exist.")
    return parser


def _module_cmd(module: str) -> list[str]:
    return [sys.executable, "-m", module]


def _append_optional(command: list[str], flag: str, value: Any) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def _append_bool(command: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        command.append(flag)


def _append_model_args(command: list[str], args: argparse.Namespace, *, model_id: str | None = None) -> None:
    command.extend(["--model_id", model_id or args.model_id])
    for name in MODEL_ARG_NAMES:
        value = getattr(args, name)
        flag = f"--{name}"
        if isinstance(value, bool):
            _append_bool(command, flag, value)
        else:
            _append_optional(command, flag, value)


def _sparsity_tag(sparsity: float) -> str:
    return f"s{int(round(sparsity * 10000)):05d}"


def _lr_tag(lr: float) -> str:
    return f"lr{lr:.0e}".replace("-", "m").replace("+", "")


def _command_string(command: list[str]) -> str:
    import shlex

    return " ".join(shlex.quote(part) for part in command)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    dense_eval_dir = output_dir / "dense_eval"
    dense_command = _module_cmd("wanda_gemma.cli.eval_code")
    _append_model_args(dense_command, args)
    dense_command.extend(
        [
            "--eval_jsonl",
            args.eval_jsonl,
            "--num_examples",
            str(args.num_eval_examples),
            "--max_new_tokens",
            str(args.max_new_tokens),
            "--temperature",
            str(args.temperature),
            "--output_dir",
            str(dense_eval_dir),
            "--timeout_s",
            str(args.timeout_s),
        ]
    )
    _append_bool(dense_command, "--use_chat_template", args.use_chat_template)

    runs = []
    for sparsity in args.sparsities:
        sparsity_tag = _sparsity_tag(sparsity)
        mask_path = output_dir / "masks" / f"{args.method}_{sparsity_tag}.pt"
        mask_command = _module_cmd("wanda_gemma.cli.make_mask")
        _append_model_args(mask_command, args)
        mask_command.extend(
            [
                "--method",
                args.method,
                "--sparsity",
                str(sparsity),
                "--calibration_mode",
                args.calibration_mode,
                "--num_calibration_examples",
                str(args.num_calibration_examples),
                "--batch_size",
                str(args.batch_size),
                "--max_length",
                str(args.max_length),
                "--output_path",
                str(mask_path),
            ]
        )
        _append_optional(mask_command, "--calibration_dataset", args.calibration_dataset)
        _append_optional(mask_command, "--calibration_jsonl", args.calibration_jsonl)

        pgd_runs = []
        for lr in args.lrs:
            run_tag = f"{args.method}_{sparsity_tag}_{_lr_tag(lr)}"
            checkpoint_dir = output_dir / "checkpoints" / run_tag
            eval_dir = output_dir / "evals" / run_tag

            train_command = _module_cmd("wanda_gemma.cli.train_pgd")
            train_args = argparse.Namespace(**vars(args))
            train_args.load_in_4bit = False
            train_args.load_in_8bit = False
            _append_model_args(train_command, train_args)
            train_command.extend(
                [
                    "--mask_path",
                    str(mask_path),
                    "--split",
                    args.split,
                    "--num_train_examples",
                    str(args.num_train_examples),
                    "--train_mode",
                    args.train_mode,
                    "--loss_on",
                    args.loss_on,
                    "--batch_size",
                    str(args.batch_size),
                    "--max_length",
                    str(args.max_length),
                    "--max_steps",
                    str(args.pgd_steps),
                    "--lr",
                    str(lr),
                    "--weight_decay",
                    str(args.weight_decay),
                    "--grad_clip_norm",
                    str(args.grad_clip_norm),
                    "--output_dir",
                    str(checkpoint_dir),
                ]
            )
            _append_optional(train_command, "--train_dataset", args.train_dataset)
            _append_optional(train_command, "--train_jsonl", args.train_jsonl)

            eval_command = _module_cmd("wanda_gemma.cli.eval_code")
            eval_args = argparse.Namespace(**vars(args))
            eval_args.load_in_4bit = False
            eval_args.load_in_8bit = False
            eval_args.device_map = None
            eval_args.model_auto_class = "causal_lm"
            _append_model_args(eval_command, eval_args, model_id=str(checkpoint_dir))
            eval_command.extend(
                [
                    "--eval_jsonl",
                    args.eval_jsonl,
                    "--num_examples",
                    str(args.num_eval_examples),
                    "--max_new_tokens",
                    str(args.max_new_tokens),
                    "--temperature",
                    str(args.temperature),
                    "--output_dir",
                    str(eval_dir),
                    "--timeout_s",
                    str(args.timeout_s),
                ]
            )
            _append_bool(eval_command, "--use_chat_template", args.use_chat_template)

            pgd_runs.append(
                {
                    "lr": lr,
                    "tag": run_tag,
                    "checkpoint_dir": str(checkpoint_dir),
                    "eval_dir": str(eval_dir),
                    "train_command": train_command,
                    "eval_command": eval_command,
                    "train_summary": str(checkpoint_dir / "summary.json"),
                    "eval_summary": str(eval_dir / "summary.json"),
                }
            )
        runs.append(
            {
                "sparsity": sparsity,
                "tag": sparsity_tag,
                "mask_path": str(mask_path),
                "mask_command": mask_command,
                "pgd_runs": pgd_runs,
            }
        )
    return {
        "model_id": args.model_id,
        "method": args.method,
        "target_retention": args.target_retention,
        "dense_eval_dir": str(dense_eval_dir),
        "dense_command": dense_command,
        "dense_summary": str(dense_eval_dir / "summary.json"),
        "runs": runs,
    }


def _run_step(command: list[str], *, expected: Path | None, resume: bool) -> bool:
    if resume and expected is not None and expected.exists():
        print(f"skipping existing {expected}")
        return False
    print(f"running: {_command_string(command)}", flush=True)
    subprocess.run(command, check=True)
    return True


def execute_plan(plan: dict[str, Any], *, resume: bool) -> None:
    _run_step(plan["dense_command"], expected=Path(plan["dense_summary"]), resume=resume)
    for run in plan["runs"]:
        _run_step(run["mask_command"], expected=Path(run["mask_path"]), resume=resume)
        for pgd_run in run["pgd_runs"]:
            _run_step(pgd_run["train_command"], expected=Path(pgd_run["train_summary"]), resume=resume)
            _run_step(pgd_run["eval_command"], expected=Path(pgd_run["eval_summary"]), resume=resume)


def summarize_results(plan: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    dense_summary = _read_json(Path(plan["dense_summary"]))
    dense_pass = None if dense_summary is None else dense_summary.get("pass_at_1")
    rows = []
    for run in plan["runs"]:
        for pgd_run in run["pgd_runs"]:
            eval_summary = _read_json(Path(pgd_run["eval_summary"]))
            train_summary = _read_json(Path(pgd_run["train_summary"]))
            sparse_pass = None if eval_summary is None else eval_summary.get("pass_at_1")
            retention = None
            meets_target = None
            if dense_pass not in (None, 0) and sparse_pass is not None:
                retention = sparse_pass / dense_pass
                meets_target = retention >= plan["target_retention"]
            rows.append(
                {
                    "sparsity": run["sparsity"],
                    "lr": pgd_run["lr"],
                    "dense_pass_at_1": dense_pass,
                    "sparse_pass_at_1": sparse_pass,
                    "retention": retention,
                    "target_retention": plan["target_retention"],
                    "meets_target": meets_target,
                    "mask_violations": None if train_summary is None else train_summary.get("mask_violations"),
                    "eval_dir": pgd_run["eval_dir"],
                    "checkpoint_dir": pgd_run["checkpoint_dir"],
                }
            )
    feasible = [row for row in rows if row["meets_target"] is True]
    best = max(feasible, key=lambda row: (row["sparsity"], row["retention"] or 0.0), default=None)
    summary = {
        "model_id": plan["model_id"],
        "method": plan["method"],
        "dense_summary": dense_summary,
        "target_retention": plan["target_retention"],
        "best_feasible": best,
        "rows": rows,
    }
    _write_json(output_dir / "sweep_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = build_plan(args)
    printable_plan = {
        **plan,
        "dense_command": _command_string(plan["dense_command"]),
        "runs": [
            {
                **run,
                "mask_command": _command_string(run["mask_command"]),
                "pgd_runs": [
                    {
                        **pgd_run,
                        "train_command": _command_string(pgd_run["train_command"]),
                        "eval_command": _command_string(pgd_run["eval_command"]),
                    }
                    for pgd_run in run["pgd_runs"]
                ],
            }
            for run in plan["runs"]
        ],
    }
    _write_json(output_dir / "sweep_plan.json", printable_plan)
    if args.execute:
        execute_plan(plan, resume=args.resume)
    summary = summarize_results(plan, output_dir)
    print(json.dumps(summary if args.execute else printable_plan, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
