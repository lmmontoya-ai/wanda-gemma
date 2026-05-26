"""Optimizer builders."""

from __future__ import annotations

from typing import Any

from wanda_gemma.utils.imports import require_torch


def build_adamw(model: Any, *, lr: float, weight_decay: float = 0.0) -> Any:
    torch = require_torch()
    return torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=lr,
        weight_decay=weight_decay,
    )
