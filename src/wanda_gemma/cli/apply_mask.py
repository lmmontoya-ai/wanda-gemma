"""Apply a saved mask to a model and optionally save the pruned checkpoint."""

from __future__ import annotations

import argparse

from wanda_gemma.cli.common import add_model_args, get_adapter
from wanda_gemma.pruning.masks import apply_masks, load_mask_bundle, total_mask_violations
from wanda_gemma.utils.imports import require_torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--mask_path", required=True)
    parser.add_argument("--output_dir", default=None)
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
    bundle = load_mask_bundle(args.mask_path)
    apply_masks(model, bundle.masks)
    violations = total_mask_violations(model, bundle.masks)
    print(f"mask_violations={violations}")
    if args.output_dir:
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"saved pruned checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
