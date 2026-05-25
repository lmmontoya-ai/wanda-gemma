"""Random sparse-support baseline."""

from __future__ import annotations

from typing import Iterable

from wanda_gemma.adapters.base import PrunableModule
from wanda_gemma.pruning.masks import MaskBundle, summarize_masks
from wanda_gemma.pruning.wanda import make_per_row_mask
from wanda_gemma.utils.imports import require_torch


def build_random_masks(
    prunable_modules: Iterable[PrunableModule],
    sparsity: float,
    *,
    seed: int = 0,
    metadata: dict | None = None,
) -> MaskBundle:
    torch = require_torch()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    masks = {}
    for item in prunable_modules:
        score = torch.rand(item.module.weight.shape, generator=generator, device="cpu")
        masks[item.name] = make_per_row_mask(score.to(item.module.weight.device), sparsity)
    bundle_metadata = dict(metadata or {})
    bundle_metadata.setdefault("method", "random")
    bundle_metadata.setdefault("sparsity", sparsity)
    bundle_metadata.setdefault("seed", seed)
    bundle_metadata["summary"] = summarize_masks(masks)
    return MaskBundle(masks=masks, metadata=bundle_metadata)
