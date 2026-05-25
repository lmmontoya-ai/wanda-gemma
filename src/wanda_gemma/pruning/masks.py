"""Mask artifact management and sparse-support invariants."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from wanda_gemma.utils.imports import require_torch


@dataclass
class MaskBundle:
    """A named collection of binary masks plus metadata."""

    masks: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {"masks": self.masks, "metadata": self.metadata}


def save_mask_bundle(bundle: MaskBundle, path: str | Path) -> None:
    torch = require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle.to_payload(), path)


def load_mask_bundle(path: str | Path, map_location: str | None = "cpu") -> MaskBundle:
    torch = require_torch()
    try:
        payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    except TypeError:
        payload = torch.load(Path(path), map_location=map_location)
    if isinstance(payload, MaskBundle):
        return payload
    if not isinstance(payload, Mapping) or "masks" not in payload:
        raise ValueError(f"Mask file {path} does not contain a mask bundle payload.")
    return MaskBundle(masks=dict(payload["masks"]), metadata=dict(payload.get("metadata", {})))


def named_masked_parameters(model: Any, masks: Mapping[str, Any]):
    params = dict(model.named_parameters())
    for module_name, mask in masks.items():
        parameter_name = f"{module_name}.weight"
        if parameter_name not in params:
            raise KeyError(f"Could not find parameter {parameter_name!r} for mask {module_name!r}.")
        yield module_name, params[parameter_name], mask


def apply_masks(model: Any, masks: Mapping[str, Any]) -> None:
    """Clamp masked weights to zero in-place."""

    torch = require_torch()
    for _, parameter, mask in named_masked_parameters(model, masks):
        keep = mask.to(device=parameter.device, dtype=torch.bool)
        parameter.data.masked_fill_(~keep, 0)


def validate_masks_are_zero(model: Any, masks: Mapping[str, Any]) -> dict[str, int]:
    """Return per-module counts of masked coordinates that are nonzero."""

    torch = require_torch()
    violations: dict[str, int] = {}
    for name, parameter, mask in named_masked_parameters(model, masks):
        keep = mask.to(device=parameter.device, dtype=torch.bool)
        count = int(parameter.data.masked_select(~keep).ne(0).sum().item())
        violations[name] = count
    return violations


def total_mask_violations(model: Any, masks: Mapping[str, Any]) -> int:
    return sum(validate_masks_are_zero(model, masks).values())


def mask_sparsity(mask: Any) -> float:
    total = mask.numel()
    if total == 0:
        return 0.0
    return float((mask == 0).sum().item() / total)


def summarize_masks(masks: Mapping[str, Any]) -> dict[str, Any]:
    per_module = {
        name: {
            "shape": list(mask.shape),
            "sparsity": mask_sparsity(mask),
            "zeros": int((mask == 0).sum().item()),
            "total": int(mask.numel()),
        }
        for name, mask in masks.items()
    }
    zeros = sum(item["zeros"] for item in per_module.values())
    total = sum(item["total"] for item in per_module.values())
    return {
        "global_sparsity": float(zeros / total) if total else 0.0,
        "zeros": zeros,
        "total": total,
        "per_module": per_module,
    }
