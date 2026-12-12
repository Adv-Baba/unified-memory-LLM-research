"""SOLID abstractions, configuration, and shared helpers for nplus1-moe model converters."""

from __future__ import annotations

import json
import struct
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_CONVERT_ROOT = Path("models/convert")


def resolve_convert_out_dir(out_dir: str | Path | None, repo_or_path: str, bits: str) -> Path:
    """Resolve output directory, defaulting cleanly under `models/convert/<slug>-<bits>`."""
    if out_dir is not None:
        p = Path(out_dir)
    else:
        raw_name = Path(repo_or_path).stem if repo_or_path.endswith(".gguf") else repo_or_path.split("/")[-1]
        slug = raw_name.lower().replace("_", "-")
        p = DEFAULT_CONVERT_ROOT / f"{slug}-{bits}"
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass(frozen=True)
class ConvertConfig:
    """Immutable conversion configuration passed into converters (Dependency Inversion)."""

    bits: str = "4p1"
    k_active: int = 16
    lsb_rank: int = 16
    max_layers: int = 0
    workers: int = 8
    delete_shards: bool = False
    skip_dense: bool = False
    repo: str | None = None
    gguf: str | None = None
    gguf_pattern: str | None = None
    hf_config_repo: str | None = None
    # Vision tower: local mmproj .gguf path, or a substring selecting the mmproj file in `repo`.
    # None = auto-detect an mmproj next to the local GGUF / in the HF repo when config.json declares vision_config.
    mmproj: str | None = None
    no_mmproj: bool = False


class PacketEncoder(ABC):
    """Single-responsibility interface for encoding one MoE expert into a 4 KB-aligned SSD packet."""

    bits: str

    @abstractmethod
    def build_layout_and_header(
        self,
        total_slots: int,
        d_model: int,
        d_ff: int,
        out_dir: Path,
        *,
        k_active: int = 16,
        lsb_rank: int = 16,
    ) -> tuple[Any, Path, bytearray]:
        """Return `(layout, pack_path, header_bytes)` for this quantization format."""

    @abstractmethod
    def encode_packet(
        self,
        layout: Any,
        wg: np.ndarray,
        wu: np.ndarray,
        wd: np.ndarray,
        *,
        k_active: int = 16,
        lsb_rank: int = 16,
    ) -> bytes:
        """Quantize `(gate, up, down)` FP32 weight matrices and pack into one aligned packet."""


class DenseMapper(ABC):
    """Interface for exporting non-expert dense weights & config from a GGUF reader."""

    @abstractmethod
    def supports(self, arch: str) -> bool:
        """Return True if this mapper handles the given GGUF `general.architecture`."""

    @abstractmethod
    def export_dense(
        self,
        reader: Any,
        out_dir: Path,
        cfg: ConvertConfig,
        gguf_paths: list[Path],
        extra_tensors: dict[str, Any] | None = None,
    ) -> Path | None:
        """Export dense weights, config, tokenizer, and any zero-RAM PLE artifacts into `out_dir`.

        `extra_tensors` (e.g. HF-named vision-tower weights from an mmproj GGUF) are written into the same file.
        """


class ModelConverter(ABC):
    """Interface for source-format converters (GGUF, Safetensors, etc.)."""

    def __init__(self, encoder: PacketEncoder):
        self.encoder = encoder

    @abstractmethod
    def convert(self, cfg: ConvertConfig, out_dir: Path) -> Path:
        """Run conversion and return the created expert packfile path."""


# ---------------------------------------------------------------------------
# Shared HuggingFace HTTP helpers (zero redundant downloads)
# ---------------------------------------------------------------------------

def fetch_hf_file(repo: str, filename: str, dest: Path) -> bool:
    if dest.exists():
        return True
    try:
        url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(req) as resp:
            dest.write_bytes(resp.read())
        return True
    except Exception:
        return False


def list_hf_files(repo: str, suffix: str) -> list[str]:
    url = f"https://huggingface.co/api/models/{repo}"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    return sorted(s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(suffix))


def list_hf_gguf_files(repo: str, pattern: str | None) -> list[str]:
    ggufs = [f for f in list_hf_files(repo, ".gguf") if "mmproj" not in f.lower()]
    if pattern:
        matched = [f for f in ggufs if pattern.lower() in f.lower()]
        if not matched:
            raise FileNotFoundError(
                f"No GGUF files matching '{pattern}' in {repo}. Available: {ggufs[:10]}"
            )
        return matched
    if not ggufs:
        raise FileNotFoundError(f"No .gguf files found in {repo}")
    q4km = [f for f in ggufs if "q4_k_m" in f.lower()]
    return q4km if q4km else [ggufs[0]]


def read_remote_safetensors_keys(repo: str, filename: str) -> list[str]:
    """Read only the JSON header of a remote .safetensors shard via HTTP Range."""
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    req1 = urllib.request.Request(url, headers={"User-Agent": "curl/8.0", "Range": "bytes=0-7"})
    with urllib.request.urlopen(req1) as r1:
        hdr_len = struct.unpack("<Q", r1.read(8))[0]
    req2 = urllib.request.Request(url, headers={"User-Agent": "curl/8.0", "Range": f"bytes=8-{8 + hdr_len - 1}"})
    with urllib.request.urlopen(req2) as r2:
        hdr = json.loads(r2.read(hdr_len).decode("utf-8"))
    return [k for k in hdr if k != "__metadata__"]
