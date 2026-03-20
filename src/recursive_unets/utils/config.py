from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle) or {}

    merged: dict[str, Any] = {}
    for parent in raw_config.pop("extends", []):
        parent_path = (config_path.parent / parent).resolve()
        if not parent_path.exists():
            parent_path = Path(parent).resolve()
        merged = _deep_merge(merged, load_config(parent_path))

    return _deep_merge(merged, raw_config)
