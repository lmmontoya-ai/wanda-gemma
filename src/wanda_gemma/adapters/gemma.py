"""Gemma and CodeGemma adapter."""

from __future__ import annotations

from typing import Any, Iterable

from wanda_gemma.adapters.base import ModelAdapter, PrunableModule
from wanda_gemma.utils.imports import require_torch, require_transformers

DEFAULT_TARGET_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

DEFAULT_SKIP_PARTS = (
    "embed_tokens",
    "lm_head",
    "norm",
    "rotary",
    "dropout",
)


class GemmaAdapter(ModelAdapter):
    """Adapter for Hugging Face Gemma-family causal language models."""

    name = "gemma"

    def __init__(
        self,
        target_suffixes: tuple[str, ...] = DEFAULT_TARGET_SUFFIXES,
        skip_parts: tuple[str, ...] = DEFAULT_SKIP_PARTS,
    ) -> None:
        self.target_suffixes = target_suffixes
        self.skip_parts = skip_parts

    def load_model_and_tokenizer(
        self,
        model_id: str,
        *,
        device_map: str | dict[str, Any] | None = None,
        torch_dtype: str | None = None,
        revision: str | None = None,
        trust_remote_code: bool = False,
    ) -> tuple[Any, Any]:
        torch = require_torch()
        transformers = require_transformers()
        dtype = getattr(torch, torch_dtype) if torch_dtype else None
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=trust_remote_code,
            device_map=device_map,
            torch_dtype=dtype,
        )
        return model, tokenizer

    def get_layers(self, model: Any) -> list[Any]:
        candidates = [
            ("model", "layers"),
            ("language_model", "model", "layers"),
            ("transformer", "h"),
            ("gpt_neox", "layers"),
        ]
        for path in candidates:
            obj = model
            for part in path:
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None:
                return list(obj)
        raise ValueError("Could not locate decoder layers on model.")

    def iter_prunable_linears(self, model: Any) -> Iterable[PrunableModule]:
        for name, module in model.named_modules():
            if self.should_prune(name, module):
                yield PrunableModule(name=name, module=module)

    def should_prune(self, module_name: str, module: Any) -> bool:
        if any(part in module_name for part in self.skip_parts):
            return False
        if not any(module_name.endswith(suffix) for suffix in self.target_suffixes):
            return False
        return _is_linear_like(module)

    def prepare_batch(
        self,
        tokenizer: Any,
        examples: list[str] | list[dict[str, Any]],
        device: str,
        *,
        max_length: int = 2048,
    ) -> dict[str, Any]:
        texts = [_example_to_text(example) for example in examples]
        batch = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        return {key: value.to(device) for key, value in batch.items()}


def _example_to_text(example: str | dict[str, Any]) -> str:
    if isinstance(example, str):
        return example
    for key in ("text", "prompt_plus_solution", "prompt", "question"):
        value = example.get(key)
        if value:
            return str(value)
    if "solution" in example:
        return str(example["solution"])
    return "\n".join(str(value) for value in example.values() if value is not None)


def _is_linear_like(module: Any) -> bool:
    try:
        torch = require_torch()
    except RuntimeError:
        torch = None
    if torch is not None and isinstance(module, torch.nn.Linear):
        return True
    weight = getattr(module, "weight", None)
    return module.__class__.__name__ == "Linear" or (
        weight is not None and getattr(weight, "ndim", None) == 2
    )
