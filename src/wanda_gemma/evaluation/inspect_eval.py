"""Placeholders for future Inspect-based orchestration."""

from __future__ import annotations


def inspect_available() -> bool:
    try:
        import inspect_ai  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True
