"""Judge abstractions for OOD evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from wanda_gemma.evaluation.ood_eval import concept_rubric_score, keyword_rubric_score


@dataclass
class JudgeResult:
    score: int
    rationale: str


class KeywordJudge:
    """Deterministic fallback judge for smoke tests."""

    def score(self, answer: str, reference: str, rubric: list[dict[str, Any]] | None = None) -> JudgeResult:
        if rubric:
            score, matched = concept_rubric_score(answer, rubric)
            matched_text = ", ".join(matched) if matched else "none"
            return JudgeResult(score=score, rationale=f"concept-rubric smoke judge; matched={matched_text}")
        score = keyword_rubric_score(answer, reference)
        return JudgeResult(score=score, rationale="keyword-overlap smoke rubric")
