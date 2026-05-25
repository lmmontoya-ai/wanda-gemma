"""Create a tiny local Gemma-style checkpoint for smoke tests.

The fixture is randomly initialized and intentionally useless as a language
model. Its job is to exercise the full WANDA/PGD/eval plumbing without relying
on gated model access or a large GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _bootstrap import SRC  # noqa: F401


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GemmaConfig, GemmaForCausalLM, PreTrainedTokenizerFast
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Creating the tiny Gemma fixture requires torch, tokenizers, and transformers. "
            "Install with `python -m pip install -e '.[ml]'`."
        ) from exc

    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab_tokens = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "Write",
        "Python",
        "code",
        "def",
        "return",
        "add",
        "square",
        "identity",
        "x",
        "a",
        "b",
        "1",
        "2",
        "3",
        "4",
        "5",
        ":",
        "(",
        ")",
        ",",
        "+",
        "*",
        "pass",
        "assert",
        "The",
        "answer",
        "is",
        ".",
    ]
    vocab = {token: idx for idx, token in enumerate(vocab_tokens)}
    tokenizer_impl = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer_impl.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_impl,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(output_dir)

    config = GemmaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        tie_word_embeddings=True,
    )
    model = GemmaForCausalLM(config)
    model.save_pretrained(output_dir)
    print(f"saved tiny Gemma fixture to {output_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
