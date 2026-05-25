"""WANDA scoring, activation collection, and mask construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from wanda_gemma.adapters.base import PrunableModule
from wanda_gemma.pruning.masks import MaskBundle, apply_masks, summarize_masks
from wanda_gemma.utils.imports import require_torch


def _prune_count(n_cols: int, sparsity: float) -> int:
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError("sparsity must be in [0, 1].")
    return max(0, min(n_cols, int(round(sparsity * n_cols))))


def make_per_row_mask(score: Any, sparsity: float) -> Any:
    """Return a binary mask retaining the largest scores in each output row."""

    torch = require_torch()
    if score.ndim != 2:
        raise ValueError(f"Expected a 2D score matrix, got shape {tuple(score.shape)}.")
    n_cols = score.shape[1]
    prune_count = _prune_count(n_cols, sparsity)
    keep_count = n_cols - prune_count
    if keep_count == n_cols:
        return torch.ones_like(score, dtype=torch.bool)
    if keep_count == 0:
        return torch.zeros_like(score, dtype=torch.bool)
    _, indices = torch.topk(score, k=keep_count, dim=1, largest=True, sorted=False)
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask.scatter_(1, indices, True)
    return mask


def build_wanda_score(weight: Any, activation_norm: Any) -> Any:
    """Compute WANDA saliency: abs(weight_ij) * ||X_:j||_2."""

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}.")
    if activation_norm.ndim != 1:
        raise ValueError("activation_norm must be a 1D tensor.")
    if weight.shape[1] != activation_norm.shape[0]:
        raise ValueError(
            f"Activation norm length {activation_norm.shape[0]} does not match weight input dim {weight.shape[1]}."
        )
    return weight.detach().abs().float() * activation_norm.detach().float().unsqueeze(0)


def build_wanda_mask(weight: Any, activation_norm: Any, sparsity: float) -> Any:
    return make_per_row_mask(build_wanda_score(weight, activation_norm), sparsity)


@dataclass
class ActivationAccumulator:
    """Accumulates input-channel sum of squares for one linear module."""

    name: str
    width: int
    device: Any
    sumsq: Any | None = None
    count: int = 0

    def add(self, linear_input: Any) -> None:
        torch = require_torch()
        x = linear_input[0] if isinstance(linear_input, tuple) else linear_input
        x = x.detach().float()
        if x.shape[-1] != self.width:
            raise ValueError(
                f"{self.name}: input width {x.shape[-1]} does not match weight width {self.width}."
            )
        flattened = x.reshape(-1, x.shape[-1])
        channel_sumsq = torch.sum(flattened * flattened, dim=0).to(self.device)
        if self.sumsq is None:
            self.sumsq = channel_sumsq
        else:
            self.sumsq += channel_sumsq
        self.count += int(flattened.shape[0])

    def norm(self) -> Any:
        torch = require_torch()
        if self.sumsq is None:
            return torch.zeros(self.width, device=self.device)
        return torch.sqrt(self.sumsq)


class WANDAPruner:
    """Collect activations and construct WANDA masks for selected linears."""

    def __init__(self, prunable_modules: Iterable[PrunableModule], sparsity: float):
        self.prunable_modules = list(prunable_modules)
        self.sparsity = sparsity
        self.accumulators: dict[str, ActivationAccumulator] = {}
        self._handles: list[Any] = []

    def register_hooks(self) -> None:
        for item in self.prunable_modules:
            weight = item.module.weight
            accumulator = ActivationAccumulator(
                name=item.name,
                width=int(weight.shape[1]),
                device=weight.device,
            )
            self.accumulators[item.name] = accumulator
            self._handles.append(item.module.register_forward_pre_hook(_make_hook(accumulator)))

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def collect(self, model: Any, batches: Iterable[dict[str, Any]]) -> None:
        torch = require_torch()
        was_training = model.training
        model.eval()
        self.register_hooks()
        try:
            with torch.no_grad():
                for batch in batches:
                    model(**batch)
        finally:
            self.remove_hooks()
            model.train(was_training)

    def build_masks(self, metadata: dict[str, Any] | None = None) -> MaskBundle:
        masks: dict[str, Any] = {}
        modules = {item.name: item.module for item in self.prunable_modules}
        for name, accumulator in self.accumulators.items():
            activation_norm = accumulator.norm()
            masks[name] = build_wanda_mask(modules[name].weight, activation_norm, self.sparsity)
        bundle_metadata = dict(metadata or {})
        bundle_metadata.setdefault("method", "wanda")
        bundle_metadata.setdefault("sparsity", self.sparsity)
        bundle_metadata["summary"] = summarize_masks(masks)
        return MaskBundle(masks=masks, metadata=bundle_metadata)

    def prune_model(self, model: Any, metadata: dict[str, Any] | None = None) -> MaskBundle:
        bundle = self.build_masks(metadata)
        apply_masks(model, bundle.masks)
        return bundle


def _make_hook(accumulator: ActivationAccumulator):
    def hook(_module: Any, inputs: tuple[Any, ...]) -> None:
        accumulator.add(inputs)

    return hook
