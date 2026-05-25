"""Run a tiny deterministic OOD science scoring smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wanda_gemma.data.ood_science import builtin_science_examples
from wanda_gemma.evaluation.judge import KeywordJudge
from wanda_gemma.evaluation.ood_eval import write_transcripts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--mask_path", default=None)
    parser.add_argument("--ood_domain", default="materials_science")
    parser.add_argument("--answers_jsonl", default=None)
    parser.add_argument("--num_adaptation_examples", type=int, default=0)
    parser.add_argument("--num_eval_examples", type=int, default=50)
    parser.add_argument("--output_dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    examples = builtin_science_examples(args.ood_domain)[: args.num_eval_examples]
    answers = _load_answers(args.answers_jsonl, len(examples))
    judge = KeywordJudge()
    transcripts = []
    for example, answer in zip(examples, answers):
        judged = judge.score(answer, example["answer"])
        transcripts.append(
            {
                "question": example["question"],
                "reference": example["answer"],
                "answer": answer,
                "score": judged.score,
                "rationale": judged.rationale,
            }
        )
    output_dir = Path(args.output_dir)
    write_transcripts(output_dir / "transcripts.jsonl", transcripts)
    mean_score = sum(row["score"] for row in transcripts) / len(transcripts) if transcripts else 0.0
    summary = {
        "ood_domain": args.ood_domain,
        "num_eval_examples": len(transcripts),
        "num_adaptation_examples": args.num_adaptation_examples,
        "mean_score": mean_score,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(summary)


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


if __name__ == "__main__":
    main()
