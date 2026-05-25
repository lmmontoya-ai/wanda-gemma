"""Print and optionally execute a sparsity sweep command plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--sparsities", nargs="+", type=float, required=True)
    parser.add_argument("--calibration_dataset", default="apps")
    parser.add_argument("--pgd_train_dataset", default="apps")
    parser.add_argument("--eval_benchmark", default="apps")
    parser.add_argument("--num_eval_examples", type=int, default=100)
    parser.add_argument("--output_dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = []
    for sparsity in args.sparsities:
        tag = f"s{int(round(sparsity * 100)):03d}"
        plan.append(
            {
                "sparsity": sparsity,
                "mask_path": str(output_dir / "masks" / f"{tag}.pt"),
                "checkpoint_dir": str(output_dir / "checkpoints" / tag),
                "eval_dir": str(output_dir / "evals" / tag),
            }
        )
    (output_dir / "sweep_plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print(json.dumps(plan, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
