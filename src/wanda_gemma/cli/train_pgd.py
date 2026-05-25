"""Run fixed-mask PGD recovery."""

from __future__ import annotations

import argparse
from itertools import cycle

from wanda_gemma.cli.common import (
    add_model_args,
    get_adapter,
    load_code_examples,
    model_load_kwargs,
    prepared_supervised_batches,
    should_move_model_to_device,
)
from wanda_gemma.pruning.masks import apply_masks, load_mask_bundle, total_mask_violations
from wanda_gemma.training.losses import causal_lm_loss
from wanda_gemma.training.optim import build_adamw
from wanda_gemma.training.pgd import FixedMaskPGDTrainer, freeze_non_mask_parameters
from wanda_gemma.utils.imports import require_torch
from wanda_gemma.utils.logging import JsonlLogger, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--mask_path", required=True)
    parser.add_argument("--train_dataset", default=None)
    parser.add_argument("--train_jsonl", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--num_train_examples", type=int, default=256)
    parser.add_argument("--calibration_mode", "--train_mode", dest="train_mode", default="prompt_plus_solution")
    parser.add_argument(
        "--example_format",
        default="code",
        choices=["code", "plain"],
        help="Format JSONL prompt/solution rows as code examples or plain supervised text.",
    )
    parser.add_argument(
        "--loss_on",
        default="all_tokens",
        choices=["all_tokens", "solution_tokens"],
        help="Use all labels or mask prompt labels so loss is applied to solution tokens only.",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--output_dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch = require_torch()
    adapter = get_adapter(args.adapter)
    if args.load_in_4bit or args.load_in_8bit:
        raise SystemExit("Fixed-mask PGD requires trainable dense weights; do not use 4-bit/8-bit loading.")
    model, tokenizer = adapter.load_model_and_tokenizer(args.model_id, **model_load_kwargs(args))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if should_move_model_to_device(args):
        model.to(device)
    bundle = load_mask_bundle(args.mask_path)
    apply_masks(model, bundle.masks)
    freeze_non_mask_parameters(model, bundle.masks)
    examples = load_code_examples(args)
    batches = prepared_supervised_batches(
        adapter,
        tokenizer,
        examples,
        device=device,
        batch_size=args.batch_size,
        mode=args.train_mode,
        max_length=args.max_length,
        loss_on=args.loss_on,
        example_format=args.example_format,
    )
    optimizer = build_adamw(model, lr=args.lr, weight_decay=args.weight_decay)
    trainer = FixedMaskPGDTrainer(
        model=model,
        optimizer=optimizer,
        masks=bundle.masks,
        loss_fn=causal_lm_loss,
        grad_clip_norm=args.grad_clip_norm,
    )
    logger = JsonlLogger(f"{args.output_dir}/metrics.jsonl")

    def callback(step: int, metrics: dict) -> None:
        record = {"step": step, **metrics}
        logger.write(record)
        if step == 1 or step % 10 == 0:
            print(record)

    trainer.fit(cycle(batches), max_steps=args.max_steps, callback=callback)
    violations = total_mask_violations(model, bundle.masks)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    write_json(
        f"{args.output_dir}/summary.json",
        {
            "model_id": args.model_id,
            "mask_path": args.mask_path,
            "max_steps": args.max_steps,
            "lr": args.lr,
            "example_format": args.example_format,
            "mask_violations": violations,
        },
    )
    print(f"saved PGD checkpoint to {args.output_dir}; mask_violations={violations}")


if __name__ == "__main__":
    main()
