from __future__ import annotations

import os
from typing import Any

import torch


def resolve_device(device_config: dict[str, Any]) -> torch.device:
    preference = device_config.get("preference", "auto")
    allow_mps_fallback = device_config.get("allow_mps_fallback", True)

    if allow_mps_fallback:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    if preference == "cpu":
        return torch.device("cpu")

    if preference == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")

    if preference == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")

    if preference == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")

    return torch.device("cpu")
