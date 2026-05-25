"""Fixed-mask projected gradient descent utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from wanda_gemma.pruning.masks import apply_masks, named_masked_parameters, total_mask_violations
from wanda_gemma.utils.imports import require_torch


def apply_gradient_masks(model: Any, masks: Mapping[str, Any]) -> None:
    """Zero gradients on pruned coordinates before the optimizer step."""

    torch = require_torch()
    for _, parameter, mask in named_masked_parameters(model, masks):
        if parameter.grad is not None:
            keep = mask.to(device=parameter.device, dtype=torch.bool)
            parameter.grad.data.masked_fill_(~keep, 0)


def apply_optimizer_state_masks(optimizer: Any, model: Any, masks: Mapping[str, Any]) -> int:
    """Zero optimizer state tensors on pruned coordinates.

    Returns the number of nonzero pruned state coordinates observed before
    clamping. This is useful as a logged invariant.
    """

    torch = require_torch()
    violations = 0
    for _, parameter, mask in named_masked_parameters(model, masks):
        state = optimizer.state.get(parameter, {})
        keep = mask.to(device=parameter.device, dtype=torch.bool)
        for value in state.values():
            if getattr(value, "shape", None) != parameter.shape:
                continue
            violations += int(value.data.masked_select(~keep).ne(0).sum().item())
            value.data.masked_fill_(~keep, 0)
    return violations


def freeze_non_mask_parameters(model: Any, masks: Mapping[str, Any]) -> None:
    """Train only parameters that have fixed support masks."""

    trainable_names = {f"{module_name}.weight" for module_name in masks}
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name in trainable_names


def projected_optimizer_step(
    model: Any,
    optimizer: Any,
    masks: Mapping[str, Any],
    *,
    mask_optimizer_state: bool = True,
) -> dict[str, int]:
    """Run one optimizer step followed by exact projection onto the support."""

    apply_gradient_masks(model, masks)
    optimizer.step()
    apply_masks(model, masks)
    state_violations = 0
    if mask_optimizer_state:
        state_violations = apply_optimizer_state_masks(optimizer, model, masks)
    return {
        "mask_violations": total_mask_violations(model, masks),
        "optimizer_state_violations": state_violations,
    }


@dataclass
class FixedMaskPGDTrainer:
    """Minimal trainer that enforces a fixed sparse support every step."""

    model: Any
    optimizer: Any
    masks: Mapping[str, Any]
    loss_fn: Callable[[Any, dict[str, Any]], Any]
    grad_clip_norm: float | None = None
    mask_optimizer_state: bool = True

    def train_step(self, batch: dict[str, Any]) -> dict[str, float | int]:
        torch = require_torch()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss_fn(self.model, batch)
        if not bool(torch.isfinite(loss.detach()).all().item()):
            raise FloatingPointError(f"Non-finite PGD loss before optimizer step: {float(loss.detach().item())}")
        loss.backward()
        grad_norm = None
        if self.grad_clip_norm is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            if not bool(torch.isfinite(grad_norm.detach()).all().item()):
                raise FloatingPointError(f"Non-finite PGD gradient norm before optimizer step: {float(grad_norm)}")
        invariants = projected_optimizer_step(
            self.model,
            self.optimizer,
            self.masks,
            mask_optimizer_state=self.mask_optimizer_state,
        )
        metrics: dict[str, float | int] = {"loss": float(loss.detach().item())}
        if grad_norm is not None:
            metrics["grad_norm"] = float(grad_norm)
        metrics.update(invariants)
        return metrics

    def fit(
        self,
        batches: Iterable[dict[str, Any]],
        *,
        max_steps: int,
        callback: Callable[[int, dict[str, float | int]], None] | None = None,
    ) -> list[dict[str, float | int]]:
        history: list[dict[str, float | int]] = []
        for step, batch in enumerate(batches, start=1):
            if step > max_steps:
                break
            metrics = self.train_step(batch)
            history.append(metrics)
            if callback is not None:
                callback(step, metrics)
        return history
