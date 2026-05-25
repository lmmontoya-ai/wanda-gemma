"""Adapter abstraction for model-family-specific traversal."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class PrunableModule:
    """A linear module selected for pruning."""

    name: str
    module: Any


class ModelAdapter(ABC):
    """Adapter boundary consumed by pruning and training code."""

    name: str = "base"

    @abstractmethod
    def load_model_and_tokenizer(
        self,
        model_id: str,
        *,
        device_map: str | dict[str, Any] | None = None,
        torch_dtype: str | None = None,
        revision: str | None = None,
        trust_remote_code: bool = False,
        model_auto_class: str = "causal_lm",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        bnb_4bit_compute_dtype: str | None = None,
        attn_implementation: str | None = None,
        low_cpu_mem_usage: bool | None = None,
        max_memory: dict[str, str] | None = None,
    ) -> tuple[Any, Any]:
        """Load a causal LM and tokenizer."""

    @abstractmethod
    def get_layers(self, model: Any) -> list[Any]:
        """Return decoder layers in execution order."""

    @abstractmethod
    def iter_prunable_linears(self, model: Any) -> Iterable[PrunableModule]:
        """Yield prunable linear modules."""

    @abstractmethod
    def should_prune(self, module_name: str, module: Any) -> bool:
        """Return whether a module should be pruned."""

    @abstractmethod
    def prepare_batch(
        self,
        tokenizer: Any,
        examples: list[str] | list[dict[str, Any]],
        device: str,
        *,
        max_length: int = 2048,
    ) -> dict[str, Any]:
        """Tokenize examples for causal-LM forward passes."""
