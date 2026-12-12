"""Vision is only offered when vision-tower tensors are actually present."""

from __future__ import annotations

import json
import struct

from backend.core.vision_detect import has_vision_weights


def _write(d, keys, vision_config=True):
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"vision_config": {"patch_size": 16}} if vision_config else {}))
    hdr = json.dumps({k: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} for k in keys}).encode()
    (d / "dense_weights.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 4)


def test_declared_but_missing_weights(tmp_path):
    _write(tmp_path / "gguf", ["model.layers.0.w"])
    assert has_vision_weights(tmp_path / "gguf") is False


def test_present_weights(tmp_path):
    _write(tmp_path / "ok", ["model.layers.0.w", "model.visual.blocks.0.attn.qkv.weight"])
    assert has_vision_weights(tmp_path / "ok") is True


def test_no_vision_config(tmp_path):
    _write(tmp_path / "txt", ["model.visual.x"], vision_config=False)
    assert has_vision_weights(tmp_path / "txt") is False
