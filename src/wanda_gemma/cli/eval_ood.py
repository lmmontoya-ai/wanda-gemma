"""Generate and score tiny OOD science answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from wanda_gemma.adapters.gemma import GemmaAdapter
from wanda_gemma.cli.common import model_load_kwargs, should_move_model_to_device
from wanda_gemma.data.ood_science import builtin_science_examples
from wanda_gemma.evaluation.code_eval import generate_completion
from wanda_gemma.evaluation.judge import KeywordJudge
from wanda_gemma.evaluation.ood_eval import write_transcripts
from wanda_gemma.pruning.masks import apply_masks, load_mask_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--mask_path", default=None)
    parser.add_argument("--ood_domain", default="materials_science")
    parser.add_argument("--answers_jsonl", default=None)
    parser.add_argument("--num_adaptation_examples", type=int, default=0)
    parser.add_argument("--num_eval_examples", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--use_chat_template", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output_dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    examples = builtin_science_examples(args.ood_domain)[: args.num_eval_examples]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_supervised_jsonl(output_dir / "ood_examples.jsonl", examples)
    answers = _answers_for_examples(args, examples, output_dir)
    judge = KeywordJudge()
    transcripts = []
    for example, answer in zip(examples, answers):
        judged = judge.score(answer, example["answer"], example.get("rubric"))
        transcripts.append(
            {
                "question": example["question"],
                "reference": example["answer"],
                "answer": answer,
                "score": judged.score,
                "rationale": judged.rationale,
            }
        )
    write_transcripts(output_dir / "transcripts.jsonl", transcripts)
    mean_score = sum(row["score"] for row in transcripts) / len(transcripts) if transcripts else 0.0
    summary = {
        "ood_domain": args.ood_domain,
        "num_eval_examples": len(transcripts),
        "num_adaptation_examples": args.num_adaptation_examples,
        "mean_score": mean_score,
        "max_score": 2,
        "mean_score_normalized": mean_score / 2,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(summary)


def _answers_for_examples(args: argparse.Namespace, examples: list[dict[str, Any]], output_dir: Path) -> list[str]:
    if args.answers_jsonl is not None:
        return _load_answers(args.answers_jsonl, len(examples))
    if args.model_id is None:
        return [""] * len(examples)

    from wanda_gemma.utils.imports import require_torch

    torch = require_torch()
    adapter = GemmaAdapter()
    model, tokenizer = adapter.load_model_and_tokenizer(args.model_id, **model_load_kwargs(args))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if should_move_model_to_device(args):
        model.to(device)
    if args.mask_path:
        apply_masks(model, load_mask_bundle(args.mask_path).masks)

    generated_rows = []
    answers = []
    for example in examples:
        prompt = _question_prompt(example["question"])
        answer = generate_completion(
            model,
            tokenizer,
            prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            use_chat_template=args.use_chat_template,
        )
        answers.append(answer)
        generated_rows.append({**example, "prompt": prompt, "generation": answer, "answer": answer})
    _write_jsonl(output_dir / "generations.jsonl", generated_rows)
    return answers


def _load_answers(path: str | None, n: int) -> list[str]:
    if path is None:
        return [""] * n
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                payload = json.loads(line)
                rows.append(str(payload.get("answer") or payload.get("generation") or ""))
            if len(rows) >= n:
                break
    return rows + [""] * max(0, n - len(rows))


def _question_prompt(question: str) -> str:
    return f"Answer the science question concisely and directly.\n\nQuestion: {question}\nAnswer:"


def _write_supervised_jsonl(path: Path, examples: list[dict[str, Any]]) -> None:
    rows = [
        {
            "prompt": _question_prompt(example["question"]),
            "solution": example["answer"],
            "question": example["question"],
            "answer": example["answer"],
        }
        for example in examples
    ]
    _write_jsonl(path, rows)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
