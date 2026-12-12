"""Detects whether a converted model directory really ships vision-tower weights.

`config.json` may declare `vision_config` even when the converter dropped the vision tensors
(e.g. GGUF conversions without an mmproj). Running the tower on uninitialised weights silently
produces wrong answers, so vision is only offered when the tensors are actually present.
"""

from __future__ import annotations

import json
import struct
from functools import lru_cache
from pathlib import Path

VISION_PREFIXES = ("model.visual.", "visual.", "model.vision_tower.", "vision_tower.")


def _safetensors_keys(path: Path) -> list[str]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 512 * 1024 * 1024:
            return []
        return [k for k in json.loads(f.read(n)) if k != "__metadata__"]


@lru_cache(maxsize=64)
def _cached(model_dir: str, mtime: float) -> bool:
    d = Path(model_dir)
    try:
        cfg = json.loads((d / "config.json").read_text())
    except (OSError, ValueError):
        return False
    if not cfg.get("vision_config"):
        return False
    dense = d / "dense_weights.safetensors"
    try:
        if dense.exists():
            return any(k.startswith(VISION_PREFIXES) for k in _safetensors_keys(dense))
        index = d / "model.safetensors.index.json"
        if index.exists():
            return any(k.startswith(VISION_PREFIXES) for k in json.loads(index.read_text()).get("weight_map", {}))
    except (OSError, ValueError, struct.error):
        return False
    return False


def has_vision_weights(model_dir: str | Path) -> bool:
    d = Path(model_dir)
    try:
        mtime = max(p.stat().st_mtime for p in d.iterdir())
    except (OSError, ValueError):
        return False
    return _cached(str(d), mtime)
