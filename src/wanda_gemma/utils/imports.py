"""Runtime dependency helpers.

The repository is importable without the heavyweight ML stack so scripts and
tests can give useful errors on small machines. Call these helpers at the
boundary where a dependency is actually needed.
"""

from __future__ import annotations


def require_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "This operation requires PyTorch. Install with `pip install -e '.[ml]'`."
        ) from exc
    return torch


def require_transformers():
    try:
        import transformers
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "This operation requires transformers. Install with `pip install -e '.[ml]'`."
        ) from exc
    return transformers


def optional_yaml():
    try:
        import yaml
    except ModuleNotFoundError:
        return None
    return yaml
