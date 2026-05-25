"""Checkpoint and metadata helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from wanda_gemma.utils.imports import optional_yaml, require_torch


def save_metadata(path: str | Path, metadata: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix in {".yaml", ".yml"}:
        yaml = optional_yaml()
        if yaml is None:
            path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        else:
            path.write_text(yaml.safe_dump(dict(metadata), sort_keys=True), encoding="utf-8")
    else:
        path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_metadata(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        yaml = optional_yaml()
        if yaml is not None:
            return dict(yaml.safe_load(text) or {})
    return json.loads(text)


def save_torch(path: str | Path, payload: Any) -> None:
    torch = require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_torch(path: str | Path, map_location: str | None = "cpu") -> Any:
    torch = require_torch()
    return torch.load(Path(path), map_location=map_location)
