"""Magnitude pruning baseline."""

from __future__ import annotations

from typing import Iterable

from wanda_gemma.adapters.base import PrunableModule
from wanda_gemma.pruning.masks import MaskBundle, summarize_masks
from wanda_gemma.pruning.wanda import make_per_row_mask


def build_magnitude_masks(
    prunable_modules: Iterable[PrunableModule],
    sparsity: float,
    metadata: dict | None = None,
) -> MaskBundle:
    masks = {
        item.name: make_per_row_mask(item.module.weight.detach().abs().float(), sparsity)
        for item in prunable_modules
    }
    bundle_metadata = dict(metadata or {})
    bundle_metadata.setdefault("method", "magnitude")
    bundle_metadata.setdefault("sparsity", sparsity)
    bundle_metadata["summary"] = summarize_masks(masks)
    return MaskBundle(masks=masks, metadata=bundle_metadata)
