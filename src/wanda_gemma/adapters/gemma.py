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
    "vision_tower",
    "multi_modal_projector",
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
        model_auto_class: str = "causal_lm",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        bnb_4bit_compute_dtype: str | None = None,
        attn_implementation: str | None = None,
        low_cpu_mem_usage: bool | None = None,
        max_memory: dict[str, str] | None = None,
    ) -> tuple[Any, Any]:
        torch = require_torch()
        transformers = require_transformers()
        dtype = getattr(torch, torch_dtype) if torch_dtype else None
        compute_dtype = getattr(torch, bnb_4bit_compute_dtype) if bnb_4bit_compute_dtype else dtype
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_kwargs = {
            "revision": revision,
            "trust_remote_code": trust_remote_code,
            "device_map": device_map,
            "torch_dtype": dtype,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation
        if low_cpu_mem_usage is not None:
            model_kwargs["low_cpu_mem_usage"] = low_cpu_mem_usage
        if max_memory:
            model_kwargs["max_memory"] = max_memory
        if load_in_4bit or load_in_8bit:
            if load_in_4bit and load_in_8bit:
                raise ValueError("Choose at most one of load_in_4bit or load_in_8bit.")
            model_kwargs["device_map"] = device_map or "auto"
            model_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=load_in_4bit,
                load_in_8bit=load_in_8bit,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        model_cls = _resolve_model_class(transformers, model_auto_class)
        model = model_cls.from_pretrained(model_id, **model_kwargs)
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
        batch.pop("token_type_ids", None)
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


def _resolve_model_class(transformers: Any, model_auto_class: str) -> Any:
    if model_auto_class == "causal_lm":
        return transformers.AutoModelForCausalLM
    if model_auto_class == "image_text_to_text":
        return transformers.AutoModelForImageTextToText
    if model_auto_class == "auto":
        return transformers.AutoModel
    raise ValueError(f"Unsupported model_auto_class {model_auto_class!r}.")
