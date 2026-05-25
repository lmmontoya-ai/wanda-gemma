"""Create a WANDA, magnitude, or random mask."""

from __future__ import annotations

import argparse

from wanda_gemma.cli.common import add_model_args, get_adapter, load_code_examples, prepared_batches
from wanda_gemma.pruning.magnitude import build_magnitude_masks
from wanda_gemma.pruning.masks import save_mask_bundle
from wanda_gemma.pruning.random import build_random_masks
from wanda_gemma.pruning.wanda import WANDAPruner
from wanda_gemma.utils.imports import require_torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--method", default="wanda", choices=["wanda", "magnitude", "random"])
    parser.add_argument("--sparsity", type=float, required=True)
    parser.add_argument("--calibration_dataset", default=None)
    parser.add_argument("--calibration_jsonl", default=None)
    parser.add_argument("--calibration_mode", default="prompt_plus_solution")
    parser.add_argument("--num_calibration_examples", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_path", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch = require_torch()
    adapter = get_adapter(args.adapter)
    model, tokenizer = adapter.load_model_and_tokenizer(
        args.model_id,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.device_map is None:
        model.to(device)
    prunable = list(adapter.iter_prunable_linears(model))
    metadata = {
        "model_id": args.model_id,
        "adapter": adapter.name,
        "method": args.method,
        "sparsity": args.sparsity,
        "calibration_dataset": args.calibration_dataset,
        "calibration_mode": args.calibration_mode,
        "num_calibration_examples": args.num_calibration_examples,
        "target_modules": [item.name for item in prunable],
        "seed": args.seed,
    }
    if args.method == "wanda":
        examples = load_code_examples(args)
        batches = prepared_batches(
            adapter,
            tokenizer,
            examples,
            device=device,
            batch_size=args.batch_size,
            mode=args.calibration_mode,
            max_length=args.max_length,
        )
        pruner = WANDAPruner(prunable, args.sparsity)
        pruner.collect(model, batches)
        bundle = pruner.prune_model(model, metadata)
    elif args.method == "magnitude":
        bundle = build_magnitude_masks(prunable, args.sparsity, metadata=metadata)
    else:
        bundle = build_random_masks(prunable, args.sparsity, seed=args.seed, metadata=metadata)
    save_mask_bundle(bundle, args.output_path)
    summary = bundle.metadata.get("summary", {})
    print(f"saved {args.method} mask to {args.output_path}")
    print(f"global_sparsity={summary.get('global_sparsity', 'n/a')}")


if __name__ == "__main__":
    main()
