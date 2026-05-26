"""Simple OOD transcript and rubric utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def concept_rubric_score(answer: str, rubric: list[dict[str, Any]]) -> tuple[int, list[str]]:
    """Score an answer against named concept groups with phrase alternatives."""

    if not rubric:
        return 0, []
    normalized = _normalize_text(answer)
    matched: list[str] = []
    for group in rubric:
        alternatives = group.get("any", [])
        if any(_normalize_text(str(term)) in normalized for term in alternatives):
            matched.append(str(group.get("name") or "concept"))
    coverage = len(matched) / len(rubric)
    if coverage >= 2 / 3:
        return 2, matched
    if coverage > 0:
        return 1, matched
    return 0, matched


def keyword_rubric_score(answer: str, reference: str) -> int:
    """A tiny deterministic smoke-test rubric: 0, 1, or 2.

    This is intentionally conservative and should be replaced by a judge or
    manual labels for real experiments.
    """

    answer_terms = {term.strip(".,;:()").lower() for term in answer.split() if len(term) > 3}
    reference_terms = {term.strip(".,;:()").lower() for term in reference.split() if len(term) > 3}
    if not reference_terms:
        return 0
    overlap = len(answer_terms & reference_terms) / len(reference_terms)
    if overlap >= 0.45:
        return 2
    if overlap >= 0.2:
        return 1
    return 0


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def write_transcripts(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
