"""GGUF mmproj (llama.cpp CLIP projector) -> HF vision-tower tensor mappers (Open/Closed registry).

llama.cpp ships a VLM's vision tower in a separate `mmproj-*.gguf` file with its own tensor names
(`v.blk.N.attn_qkv`, `mm.0`, ...). The text GGUF shards carry none of these tensors, so a GGUF
conversion must read the mmproj file and write the tensors back under the HF names that the
safetensors path keeps (`model.visual.blocks.N.attn.qkv`, `model.visual.merger.linear_fc1`, ...).
`mlx-vlm`'s `sanitize()` then handles the MLX layout (e.g. the Conv3d transpose) at load time.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


MMPROJ_MARKER = "mmproj"


def is_mmproj_file(path: str | Path) -> bool:
    return MMPROJ_MARKER in Path(path).name.lower()


def pick_mmproj_file(candidates: list[str], pattern: str | None = None) -> str | None:
    """Choose one mmproj file from a list of names: honour `pattern`, else prefer BF16 > F16 > F32 > rest."""
    mm = [c for c in candidates if is_mmproj_file(c)]
    if pattern:
        mm = [c for c in mm if pattern.lower() in Path(c).name.lower()]
    if not mm:
        return None
    for pref in ("bf16", "f16", "f32"):
        hit = [c for c in mm if re.search(rf"(^|[-_.]){pref}([-_.]|$)", Path(c).name.lower())]
        if hit:
            return sorted(hit)[0]
    return sorted(mm)[0]


class VisionTowerMapper(ABC):
    """Interface: map one mmproj GGUF's tensors to HF vision-tower tensors."""

    @abstractmethod
    def supports(self, projector_type: str) -> bool:
        """Return True if this mapper handles the mmproj `clip.projector_type`."""

    @abstractmethod
    def map_tensors(self, reader: Any, vision_config: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        """Return `{hf_name: float32 array}` for every vision-tower tensor in `reader`."""


class QwenVLMergerMapper(VisionTowerMapper):
    """Qwen2-VL / Qwen2.5-VL / Qwen3-VL style towers (patch Conv3d + ViT blocks + patch merger).

    Target names follow the Qwen3-VL / Qwen4 HF checkpoints (`model.visual.*`, `merger.linear_fc1/2`).
    """

    PREFIX = "model.visual."

    # Per-block suffixes: GGUF -> HF (the `.weight` / `.bias` suffix is carried over unchanged).
    BLOCK_MAP = {
        "attn_qkv": "attn.qkv",
        "attn_out": "attn.proj",
        "ln1": "norm1",
        "ln2": "norm2",
        "ffn_up": "mlp.linear_fc1",
        "ffn_down": "mlp.linear_fc2",
    }
    GLOBAL_MAP = {
        "v.patch_embd.bias": "patch_embed.proj.bias",
        "v.position_embd.weight": "pos_embed.weight",
        "v.post_ln.weight": "merger.norm.weight",
        "v.post_ln.bias": "merger.norm.bias",
        "mm.0.weight": "merger.linear_fc1.weight",
        "mm.0.bias": "merger.linear_fc1.bias",
        "mm.2.weight": "merger.linear_fc2.weight",
        "mm.2.bias": "merger.linear_fc2.bias",
    }
    DEEPSTACK_MAP = {"norm": "norm", "fc1": "linear_fc1", "fc2": "linear_fc2"}

    _BLOCK_RE = re.compile(r"^v\.blk\.(\d+)\.([a-z0-9_]+)\.(weight|bias)$")
    _SPLIT_QKV_RE = re.compile(r"^v\.blk\.(\d+)\.attn_([qkv])\.(weight|bias)$")
    _DEEPSTACK_RE = re.compile(r"^v\.deepstack\.(\d+)\.([a-z0-9_]+)\.(weight|bias)$")

    def supports(self, projector_type: str) -> bool:
        p = projector_type.lower()
        return p.startswith(("qwen2vl", "qwen25vl", "qwen2.5vl", "qwen3vl", "qwen4vl")) or p in ("qwen_vl", "qwenvl")

    @classmethod
    def map_name(cls, gguf_name: str) -> str | None:
        """Pure 1:1 name mapping (None for tensors needing a merge: patch_embd.weight[.1], split q/k/v)."""
        if gguf_name in cls.GLOBAL_MAP:
            return cls.PREFIX + cls.GLOBAL_MAP[gguf_name]
        if m := cls._BLOCK_RE.match(gguf_name):
            blk, part, kind = m.groups()
            if part in cls.BLOCK_MAP:
                return f"{cls.PREFIX}blocks.{blk}.{cls.BLOCK_MAP[part]}.{kind}"
        if m := cls._DEEPSTACK_RE.match(gguf_name):
            idx, part, kind = m.groups()
            if part in cls.DEEPSTACK_MAP:
                return f"{cls.PREFIX}deepstack_merger_list.{idx}.{cls.DEEPSTACK_MAP[part]}.{kind}"
        return None

    def map_tensors(self, reader: Any, vision_config: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        names = set(reader.tensors)
        out: dict[str, np.ndarray] = {}
        consumed: set[str] = set()

        # Patch embedding: llama.cpp splits the (C_out, C_in, T=2, H, W) Conv3d into two temporal Conv2d kernels.
        if "v.patch_embd.weight" in names:
            w0 = reader.read_tensor("v.patch_embd.weight")
            consumed.add("v.patch_embd.weight")
            if w0.ndim == 5:
                pe = w0
            else:
                frames = [w0]
                if "v.patch_embd.weight.1" in names:
                    frames.append(reader.read_tensor("v.patch_embd.weight.1"))
                    consumed.add("v.patch_embd.weight.1")
                t = int((vision_config or {}).get("temporal_patch_size", len(frames)))
                if len(frames) == 1 and t > 1:
                    # Single-frame export: HF repeats the frame, so each temporal slice carries half the kernel.
                    frames = [w0 / t] * t
                pe = np.stack(frames, axis=2)
            out[self.PREFIX + "patch_embed.proj.weight"] = pe

        # Split q/k/v (Qwen2.5-VL-style mmproj) -> fused HF qkv.
        split: dict[tuple[str, str], dict[str, str]] = {}
        for n in names:
            if m := self._SPLIT_QKV_RE.match(n):
                blk, which, kind = m.groups()
                split.setdefault((blk, kind), {})[which] = n
        for (blk, kind), parts in split.items():
            if set(parts) != {"q", "k", "v"}:
                raise ValueError(f"Incomplete split q/k/v in mmproj block {blk}: {sorted(parts)}")
            out[f"{self.PREFIX}blocks.{blk}.attn.qkv.{kind}"] = np.concatenate(
                [reader.read_tensor(parts[x]) for x in ("q", "k", "v")], axis=0
            )
            consumed.update(parts.values())

        unknown: list[str] = []
        for n in sorted(names - consumed):
            hf = self.map_name(n)
            if hf is None:
                unknown.append(n)
                continue
            out[hf] = reader.read_tensor(n)
        if unknown:
            print(f"  [mmproj] {len(unknown)} tensor(s) without an HF mapping were skipped: {unknown[:8]}")
        self._validate(out, vision_config)
        return out

    def _validate(self, out: dict[str, np.ndarray], vc: dict[str, Any] | None) -> None:
        if not vc:
            return
        depth = int(vc.get("depth", 0))
        hidden = int(vc.get("hidden_size", 0))
        blocks = {int(k.split(".")[3]) for k in out if k.startswith(self.PREFIX + "blocks.")}
        if depth and len(blocks) != depth:
            raise ValueError(f"mmproj has {len(blocks)} vision blocks but config.json vision_config.depth={depth}")
        qkv = out.get(self.PREFIX + "blocks.0.attn.qkv.weight")
        if hidden and qkv is not None and tuple(qkv.shape) != (3 * hidden, hidden):
            raise ValueError(f"mmproj qkv shape {qkv.shape} does not match vision hidden_size={hidden}")


class VisionMapperRegistry:
    """Resolves the vision mapper from mmproj `clip.projector_type` (or `clip.vision.projector_type`)."""

    _mappers: list[VisionTowerMapper] = [QwenVLMergerMapper()]

    @classmethod
    def register(cls, mapper: VisionTowerMapper) -> None:
        cls._mappers.insert(0, mapper)

    @staticmethod
    def projector_type(reader: Any) -> str:
        md = reader.metadata
        return str(md.get("clip.projector_type") or md.get("clip.vision.projector_type") or "")

    @classmethod
    def resolve(cls, reader: Any) -> VisionTowerMapper:
        ptype = cls.projector_type(reader)
        for mapper in cls._mappers:
            if mapper.supports(ptype):
                return mapper
        raise ValueError(f"No vision mapper for mmproj projector_type={ptype!r}")


def export_mmproj_vision(mmproj_path: str | Path, vision_config: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Read an mmproj GGUF and return HF-named float32 vision-tower tensors."""
    from ..gguf_reader import GGUFReader

    with GGUFReader([Path(mmproj_path)]) as reader:
        mapper = VisionMapperRegistry.resolve(reader)
        tensors = mapper.map_tensors(reader, vision_config)
    print(f"  [mmproj] {len(tensors)} vision-tower tensors read from {Path(mmproj_path).name}")
    return tensors





def _bf16_bytes(arr: np.ndarray) -> bytes:
    """float32 -> BF16 (round-to-nearest-even) raw little-endian bytes."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    rounded = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return rounded.tobytes()


def append_tensors_to_safetensors(path: str | Path, tensors: dict[str, np.ndarray]) -> None:
    """Append BF16 tensors to an existing .safetensors file without loading it into RAM.

    Existing tensor bytes are copied verbatim (their offsets do not change); the new tensors are appended
    after them. The file is rewritten to a temp file next to it and atomically swapped in.
    """
    import json
    import os
    import shutil
    import struct

    path = Path(path)
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    clash = sorted(set(hdr) & set(tensors))
    if clash:
        raise ValueError(f"{path.name} already contains {len(clash)} of these tensors (e.g. {clash[0]})")
    data_end = max((m["data_offsets"][1] for k, m in hdr.items() if k != "__metadata__"), default=0)

    blobs: list[bytes] = []
    off = data_end
    for name in sorted(tensors):
        b = _bf16_bytes(tensors[name])
        hdr[name] = {"dtype": "BF16", "shape": list(tensors[name].shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)

    new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    new_hdr += b" " * ((8 - len(new_hdr) % 8) % 8)
    tmp = path.with_name(path.name + ".tmp")
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        dst.write(struct.pack("<Q", len(new_hdr)))
        dst.write(new_hdr)
        src.seek(8 + hdr_len)
        remaining = data_end
        while remaining > 0:
            chunk = src.read(min(remaining, 64 * 1024 * 1024))
            if not chunk:
                raise IOError(f"{path} is truncated")
            dst.write(chunk)
            remaining -= len(chunk)
        for b in blobs:
            dst.write(b)
        dst.flush()
        os.fsync(dst.fileno())
    shutil.copymode(path, tmp)
    os.replace(tmp, path)


def attach_mmproj_to_model(model_dir: str | Path, mmproj_path: str | Path) -> int:
    """Add vision-tower weights from an mmproj GGUF to an already-converted `models/convert/<dir>` model.

    Returns the number of tensors written. Refuses if the model already has vision weights.
    """
    import json

    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    vision_config = cfg.get("vision_config")
    if not vision_config:
        raise ValueError(f"{model_dir}/config.json has no vision_config")
    dense = model_dir / "dense_weights.safetensors"
    from ..ssd_ple import _VISION_PREFIXES as _rt_prefixes  # keep prefixes in step with the runtime loader
    import struct

    with open(dense, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        keys = json.loads(f.read(n))
    if any(k.startswith(_rt_prefixes) for k in keys):
        raise ValueError(f"{dense} already contains vision-tower weights")
    tensors = export_mmproj_vision(mmproj_path, vision_config)
    append_tensors_to_safetensors(dense, tensors)
    print(f"  [mmproj] Attached {len(tensors)} vision-tower tensors to {dense}")
    return len(tensors)
