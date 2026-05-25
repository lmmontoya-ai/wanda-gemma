"""Judge abstractions for OOD evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from wanda_gemma.evaluation.ood_eval import keyword_rubric_score


@dataclass
class JudgeResult:
    score: int
    rationale: str


class KeywordJudge:
    """Deterministic fallback judge for smoke tests."""

    def score(self, answer: str, reference: str) -> JudgeResult:
        score = keyword_rubric_score(answer, reference)
        return JudgeResult(score=score, rationale="keyword-overlap smoke rubric")
