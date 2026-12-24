"""Zero-Copy Pre-Allocated GPU Slab + Entropy/Warmth-Sorted SSD Runtime + Speculative Zero-Sync Decode.

Key speed optimizations for Apple Silicon Metal decode:
  1. Pre-allocated / power-of-2 in-place GPU slab — zero repeated mx.concatenate reallocations,
     zero dual slab/pending launches, single batched GPU upload per miss batch.
  2. Shannon Entropy (K_eff = exp(H(p))) + Context-Warmth Sorting — tracks which experts get warm
     for the active context prompt, sorts candidate experts by warmth-weighted information, loads
     only truly informative/warm experts from SSD, and evicts coldest experts instead of hot ones.
  3. Speculative Zero-Sync GPU Forward with Exact Rollback — eliminates 40 per-layer mx.eval()
     stalls on warm decode by indexing experts via a per-layer GPU LUT (_gpu_lut) and doing
     1 miss check per token (with O(1) immutable MLX cache snapshot & exact rollback on miss).
  4. Dynamic on-demand vision_tower loading (0 GB RAM during text-only chat; loads selectively on visual input) + optional fast dense core quantization (dense_bits=8 or 4).
"""

from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass
import itertools
import json
import math
import os
import platform
import time
import weakref
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import _get_classes

from .q2p1 import Q2P1SSDStore, q2p1_batched_matvec, q2p1_fused_moe_forward
from .q4p1 import Q4P1SSDStore, q4p1_batched_matvec, q4p1_fused_moe_forward, q4p1_prefill_mlp
from .q16p1 import (
    Q16P1SSDStore,
    q16p1_backend,
    q16p1_batched_matvec,
    q16p1_fused_moe_forward,
    q16p1_prefill_experts_mx,
    q16p1_prefill_mlp,
)
from .ssd_ple import attach_ssd_ple, load_dense_with_ssd_ple, load_gguf_ple_store, load_vision_weights_from_safetensors


# ---------------------------------------------------------------------------
# O(1) Zero-Copy Cache Snapshot & Restore (for Exact Speculative Rollback)
# ---------------------------------------------------------------------------

def _snapshot_cache_item(c: Any) -> Any:
    if c is None:
        return None
    # CacheList (e.g. Qwen4 full_attention / linear_attention hybrid caches)
    if hasattr(c, "caches"):
        return ("CacheList", tuple(_snapshot_cache_item(sub) for sub in c.caches))
    # KVCache / QuantizedKVCache / RotatingKVCache
    if hasattr(c, "keys") and hasattr(c, "values") and hasattr(c, "offset"):
        extra = {}
        for attr in ("_idx", "step"):
            if hasattr(c, attr):
                extra[attr] = getattr(c, attr)
        return ("KV", c.keys, c.values, c.offset, extra)
    # ArraysCache (DeltaNet / Mamba / PLE history)
    if hasattr(c, "cache") and isinstance(c.cache, list):
        return (
            "Arrays",
            list(c.cache),
            getattr(c, "left_padding", None),
            getattr(c, "lengths", None),
            getattr(c, "_ple_cpu_hist", None),
        )
    if hasattr(c, "state"):
        return ("State", copy.copy(c.state))
    return None


def _restore_cache_item(c: Any, snap: Any) -> None:
    if c is None or snap is None:
        return
    kind = snap[0]
    if kind == "CacheList":
        for sub, sub_snap in zip(c.caches, snap[1]):
            _restore_cache_item(sub, sub_snap)
    elif kind == "KV":
        _, keys, values, offset, extra = snap
        c.keys = keys
        c.values = values
        c.offset = offset
        for k, v in extra.items():
            setattr(c, k, v)
    elif kind == "Arrays":
        _, arr_list, lp, lengths, ple_hist = snap
        c.cache = list(arr_list)
        if hasattr(c, "left_padding"):
            c.left_padding = lp
        if hasattr(c, "lengths"):
            c.lengths = lengths
        if ple_hist is not None or hasattr(c, "_ple_cpu_hist"):
            c._ple_cpu_hist = ple_hist
    elif kind == "State":
        c.state = snap[1]


def snapshot_model_cache(cache: list[Any] | None) -> list[Any] | None:
    if cache is None:
        return None
    return [_snapshot_cache_item(c) for c in cache]


def restore_model_cache(cache: list[Any] | None, snap: list[Any] | None) -> None:
    if cache is None or snap is None:
        return
    for c, s in zip(cache, snap):
        _restore_cache_item(c, s)


# ---------------------------------------------------------------------------
# Compiled Pure-GPU Entropy + Context-Warmth Router Selector (1 fused graph!)
# ---------------------------------------------------------------------------

_COMPILED_SEL_CACHE: dict[tuple, Any] = {}

# Decoder layers per zero-sync speculation chunk (one GPU sync per chunk; a miss replays the chunk).
# With cold-expert skipping (DEFAULT_MIN_LOAD_K=1) misses are rare, so fewer syncs win. Measured on
# qwen4-35b-a3b 4p1, M3 Max, 3x256-token decode: C=10 29.5 tok/s, C=5 26.9, C=2 27.8.
DEFAULT_ZERO_SYNC_CHUNK = 10

# Default expert-slab cap (GB of unified memory). Experts live on SSD and only a hot working set is
# kept resident; 12 GB held ~98% of qwen4-35b-a3b 4p1's experts, i.e. the whole model. 6 GB keeps ~53%
# resident (peak Metal 10.8 vs 15.3 GB) for ~22-25 vs ~27-33 tok/s decode on an M3 Max.
DEFAULT_MAX_UM_GB = 6.0

# Default prompt (prefill) chunk. Each chunk touches nearly every expert, so with a slab smaller than
# the model every chunk re-streams the non-resident experts from SSD. Measured at the 6 GB cap
# (qwen4-35b-a3b 4p1, M3 Max), 8.6K-token prompt: 512 -> 85 tok/s prefill, 58 GB read, 13.0 tok/s
# reply; 1024 -> 137 tok/s, 41 GB, 18.3 tok/s. 26K-token prompt: 373 s -> 251 s, peak 11.1 -> 12.4 GB.
DEFAULT_PREFILL_STEP_SIZE = 1024

# Top-ranked experts that must be resident before a decode step runs. Lower-ranked cold experts with
# router weight < 0.15 are skipped for that step (when resident experts hold >= 55% of the mass) and
# prefetched in the background instead of stalling on SSD or replaying a zero-sync chunk.
# None = same as min_k (the original behaviour: never skip any of the top min_k experts).
# 1 keeps decode fidelity (teacher-forced NLL 0.106 vs 0.108, top-1 agreement 99.3% vs 98.6%) and
# lifts decode from 26.5 to 29.5 tok/s on qwen4-35b-a3b 4p1 (M3 Max).
DEFAULT_MIN_LOAD_K: int | None = 1


def _get_compiled_gpu_selector(
    top_k: int,
    min_k: int,
    top_p: float,
    entropy_pruning: bool,
    entropy_scale: float,
    warmth_boost: float,
    min_load_k: int | None = None,
):
    min_load_k = min_k if min_load_k is None else max(1, min(int(min_load_k), min_k))
    key = (top_k, min_k, round(top_p, 6), entropy_pruning, round(entropy_scale, 6), round(warmth_boost, 6), min_load_k)
    fn = _COMPILED_SEL_CACHE.get(key)
    if fn is not None:
        return fn

    @mx.compile
    def _sel(logits_1d: mx.array, gpu_warmth: mx.array, gpu_lut: mx.array, pos_arange: mx.array):
        idx = mx.argpartition(-logits_1d, top_k - 1)[:top_k]
        p = mx.softmax(logits_1d[idx], axis=-1)

        if warmth_boost > 0.0:
            w_ctx = gpu_warmth[idx]
            sort_key = p * (1.0 + warmth_boost * (w_ctx / (mx.max(w_ctx) + 1e-6)))
        else:
            sort_key = p
        order = mx.argsort(-sort_key)
        idx_s = idx[order]
        p_s = p[order]

        if top_p < 1.0 or entropy_pruning:
            cum_prev = mx.cumsum(p_s) - p_s
            keep_p = cum_prev < top_p if top_p < 1.0 else mx.ones((top_k,), dtype=mx.bool_)
            if entropy_pruning:
                H = -mx.sum(p_s * mx.log(mx.maximum(p_s, 1e-9)))
                k_eff = mx.ceil(mx.exp(H) * entropy_scale)
                keep = (pos_arange < min_k) | (keep_p & (pos_arange < k_eff))
            else:
                keep = (pos_arange < min_k) | keep_p
        else:
            keep = mx.ones((top_k,), dtype=mx.bool_)

        raw_slots = gpu_lut[idx_s]
        in_slab = raw_slots >= 0
        cached_mass = mx.sum(mx.where(keep & in_slab, p_s, 0.0))
        must_load = (pos_arange < min_load_k) | (p_s >= 0.15) | (cached_mass < 0.55)
        keep_final = keep & (in_slab | must_load)
        missed = keep_final & (~in_slab)
        dropped = keep & (~keep_final)  # cold low-weight experts skipped this step -> background prefetch

        w_masked = mx.where(keep_final, p_s, 0.0)
        w_norm = w_masked / (mx.sum(w_masked) + 1e-9)
        safe_slots = mx.where(in_slab, raw_slots, 0)
        return idx_s, safe_slots, w_norm, keep_final, missed, dropped

    _COMPILED_SEL_CACHE[key] = _sel
    return _sel


# ---------------------------------------------------------------------------
# Cross-Platform Hardware Auto-Profile (Apple Silicon M1-M4 UM + Intel x86_64)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareProfile:
    """Auto-detected memory/compute profile for Apple Silicon (M1-M4) and Intel (x86_64 / Core Ultra)."""

    backend: str  # "apple_metal" | "intel_x86_cpu" | "cpu"
    arch: str
    device_name: str
    total_memory_gb: float
    working_set_gb: float
    recommended_dense_bits: int | None
    recommended_kv_bits: int | None
    recommended_max_um_gb: float
    recommended_cache_flush_interval: int
    recommended_loop_threshold: float
    recommended_coord_top_p: float
    recommended_zero_sync: bool
    recommended_zero_sync_chunk: int


def detect_hardware_profile() -> HardwareProfile:
    """Inspect unified memory & accelerator backend and return optimal runtime defaults."""
    arch = platform.machine().lower()
    metal_ok = False
    try:
        metal_ok = bool(hasattr(mx, "metal") and mx.metal.is_available())
    except Exception:
        metal_ok = False

    if metal_ok:
        info = {}
        try:
            info = mx.device_info()
        except Exception:
            info = {}
        mem_gb = float(info.get("memory_size", 0)) / (1024**3)
        ws_gb = float(info.get("max_recommended_working_set_size", 0)) / (1024**3)
        dev_name = str(info.get("architecture", info.get("device_name", "apple_silicon")))
        if mem_gb <= 0.0:
            mem_gb = ws_gb / 0.75 if ws_gb > 0.0 else 16.0
        if ws_gb <= 0.0:
            ws_gb = mem_gb * 0.75

        # Parse Apple GPU generation dynamically (g13=M1, g14=M2, g15=M3, g16=M4, g17=M5, g18+=M6+)
        import re as _re
        _m_gen = _re.search(r"g(\d+)", dev_name.lower())
        gpu_gen = int(_m_gen.group(1)) if _m_gen else 15
        # M5 / M6+ (g17+) have higher unified-memory bandwidth & GPU Neural Accelerators -> larger zero-sync chunks
        hi_gen = gpu_gen >= 17

        if mem_gb <= 18.0:
            # 8-16 GB Apple Silicon Base (M1-M6+): 4-bit dense + 8-bit KV keeps long contexts fast with zero swap
            return HardwareProfile(
                backend="apple_metal",
                arch=arch,
                device_name=dev_name,
                total_memory_gb=round(mem_gb, 1),
                working_set_gb=round(ws_gb, 1),
                recommended_dense_bits=4,
                recommended_kv_bits=8,
                recommended_max_um_gb=round(max(2.0, min(6.0, 0.75 * ws_gb - 2.0)), 1),
                recommended_cache_flush_interval=128,
                recommended_loop_threshold=0.50,
                recommended_coord_top_p=0.80,
                recommended_zero_sync=True,
                recommended_zero_sync_chunk=10 if hi_gen else 8,
            )
        if mem_gb <= 40.0:
            # 24-36 GB Apple Silicon Base/Pro (M1-M6+): 8-bit dense + 8-bit KV + fast early-exit 1+4 loop
            return HardwareProfile(
                backend="apple_metal",
                arch=arch,
                device_name=dev_name,
                total_memory_gb=round(mem_gb, 1),
                working_set_gb=round(ws_gb, 1),
                recommended_dense_bits=8,
                recommended_kv_bits=8,
                recommended_max_um_gb=round(max(6.0, min(14.0 if hi_gen else 12.0, 0.80 * ws_gb - 4.0)), 1),
                recommended_cache_flush_interval=256,
                recommended_loop_threshold=0.50,
                recommended_coord_top_p=0.80,
                recommended_zero_sync=True,
                recommended_zero_sync_chunk=12 if hi_gen else 10,
            )
        # 48-512 GB Apple Silicon Max & Ultra (M1-M6+): generous resident slab + high throughput (<=85% working set)
        return HardwareProfile(
            backend="apple_metal",
            arch=arch,
            device_name=dev_name,
            total_memory_gb=round(mem_gb, 1),
            working_set_gb=round(ws_gb, 1),
            recommended_dense_bits=8,
            recommended_kv_bits=8,
            recommended_max_um_gb=round(max(12.0, min(48.0 if hi_gen else 32.0, 0.83 * ws_gb - 5.0)), 1),
            recommended_cache_flush_interval=256,
            recommended_loop_threshold=0.50,
            recommended_coord_top_p=0.80,
            recommended_zero_sync=True,
            recommended_zero_sync_chunk=12 if hi_gen else 10,
        )

    # Non-Metal unified memory & CPU systems: Qualcomm Snapdragon (X Elite/Plus/X2 ARM64),
    # Intel Core Ultra / x86_64 (Intel Mac / Windows / Linux), or generic ARM64/CPU.
    is_x86 = arch in ("x86_64", "amd64", "i386")
    is_arm64 = arch in ("arm64", "aarch64")
    total_gb = 16.0
    if platform.system() == "Windows":
        try:
            import ctypes

            class _MemStatEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatEx()
            stat.dwLength = ctypes.sizeof(_MemStatEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_gb = float(stat.ullTotalPhys) / (1024**3)
        except Exception:
            pass
    else:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            pg_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and pg_sz > 0:
                total_gb = (pages * pg_sz) / (1024**3)
        except Exception:
            pass

    proc_parts = [platform.processor() or "", os.environ.get("PROCESSOR_IDENTIFIER", "")]
    for probe_path in ("/sys/firmware/devicetree/base/model", "/proc/cpuinfo"):
        try:
            p_obj = Path(probe_path)
            if p_obj.exists():
                proc_parts.append(p_obj.read_text(errors="ignore")[:2048])
        except Exception:
            pass
    proc_blob = " ".join(proc_parts).lower()
    is_snapdragon = is_arm64 and any(
        tok in proc_blob for tok in ("snapdragon", "qualcomm", "oryon", "kryo", "x1e", "x1p", "x2e", "qcom")
    )

    if is_snapdragon:
        # Qualcomm Snapdragon X Elite / X Plus / X2 (16-64 GB LPDDR5X unified memory, ~135 GB/s, 10-12 Oryon cores)
        dev_label = platform.processor() or "Qualcomm Snapdragon ARM64"
        max_um = round(max(2.0, min(24.0, total_gb * (0.50 if total_gb <= 18.0 else 0.60))), 1)
        return HardwareProfile(
            backend="snapdragon_arm64_cpu",
            arch=arch,
            device_name=dev_label,
            total_memory_gb=round(total_gb, 1),
            working_set_gb=round(total_gb * 0.75, 1),
            recommended_dense_bits=4,
            recommended_kv_bits=8,
            recommended_max_um_gb=max_um,
            recommended_cache_flush_interval=128 if total_gb <= 18.0 else 256,
            recommended_loop_threshold=0.50,
            recommended_coord_top_p=0.80,
            recommended_zero_sync=False,  # Oryon CPU exact early-exit skips loops 1..2 completely!
            recommended_zero_sync_chunk=1,
        )

    return HardwareProfile(
        backend="intel_x86_cpu" if is_x86 else "arm64_cpu" if is_arm64 else "cpu",
        arch=arch,
        device_name=platform.processor() or arch,
        total_memory_gb=round(total_gb, 1),
        working_set_gb=round(total_gb * 0.75, 1),
        recommended_dense_bits=4,
        recommended_kv_bits=8,
        recommended_max_um_gb=round(max(2.0, min(16.0, total_gb * 0.45)), 1),
        recommended_cache_flush_interval=128 if total_gb <= 18.0 else 256,
        recommended_loop_threshold=0.50,
        recommended_coord_top_p=0.80,
        recommended_zero_sync=False,  # CPU benefits from exact Python early-exit (skips loops 1..2 completely!)
        recommended_zero_sync_chunk=1,
    )


_COMPILED_COORD_CACHE: dict[tuple, Any] = {}


def _get_compiled_coord_router(
    num_experts: int,
    adaptive_k: bool,
    top_k: int,
    coord_top_p: float,
    coord_min_k: int,
    coord_max_k: int,
    interlinked: bool,
):
    """Fused @mx.compile 1+4 coordinated router + interlink weight transform (1 Metal graph!)."""
    key = (num_experts, adaptive_k, top_k, round(coord_top_p, 6), coord_min_k, coord_max_k, interlinked)
    fn = _COMPILED_COORD_CACHE.get(key)
    if fn is not None:
        return fn

    P = int(num_experts)
    min_k = max(1, min(int(coord_min_k), P))
    max_k = max(min_k, min(int(coord_max_k), P))
    tp = float(coord_top_p)
    tk = int(top_k)

    @mx.compile
    def _coord(logits_1d: mx.array, link_mat: mx.array):
        p_full = mx.softmax(logits_1d.astype(mx.float32), axis=-1)
        conf = mx.max(p_full)
        if adaptive_k:
            if min_k == P and max_k == P:
                probs = p_full
            else:
                order = mx.argsort(-p_full)
                p_sorted = p_full[order]
                cum_prev = mx.cumsum(p_sorted) - p_sorted
                ranks = mx.arange(P, dtype=mx.int32)
                keep_sorted = (ranks < min_k) | ((cum_prev < tp) & (ranks < max_k))
                inv_oh = mx.arange(P, dtype=order.dtype) == order[:, None]
                keep_orig = mx.any(keep_sorted[:, None] & inv_oh, axis=0)
                p_masked = mx.where(keep_orig, p_full, 0.0)
                probs = p_masked / (mx.sum(p_masked) + 1e-9)
        elif tk < P:
            top_idx = mx.argpartition(-logits_1d, tk - 1)[:tk]
            top_p = mx.softmax(logits_1d[top_idx].astype(mx.float32), axis=-1)
            oh = mx.arange(P, dtype=top_idx.dtype) == top_idx[:, None]
            probs = mx.sum(top_p[:, None] * oh.astype(mx.float32), axis=0)
        else:
            probs = p_full

        w_linked = (probs @ link_mat) if interlinked else probs
        return w_linked, conf

    _COMPILED_COORD_CACHE[key] = _coord
    return _coord


# ---------------------------------------------------------------------------
# Coordinated 1+4 Adaptive Selection & Inter-Pillar Coupling Helpers
# ---------------------------------------------------------------------------

def _adaptive_coord_probs(
    logits: mx.array,
    *,
    coord_top_p: float = 0.85,
    coord_min_k: int = 1,
    coord_max_k: int | None = None,
) -> tuple[mx.array, mx.array]:
    """Coordinated 1..P adaptive pillar selection driven by +1 Knowledge (matches distillation exactly)."""
    P = logits.shape[-1]
    min_k = max(1, min(int(coord_min_k), P))
    max_k = P if coord_max_k is None else max(min_k, min(int(coord_max_k), P))
    p_full = mx.softmax(logits.astype(mx.float32), axis=-1)
    conf = mx.max(p_full, axis=-1)
    if min_k == P and max_k == P:
        return p_full, conf

    order = mx.argsort(-p_full, axis=-1)
    p_sorted = mx.take_along_axis(p_full, order, axis=-1)
    cum_prev = mx.cumsum(p_sorted, axis=-1) - p_sorted
    ranks = mx.arange(P, dtype=mx.int32)
    keep_sorted = (ranks < min_k) | ((cum_prev < float(coord_top_p)) & (ranks < max_k))

    inv_one_hot = mx.arange(P, dtype=order.dtype) == order[..., None]
    keep_orig = mx.any(keep_sorted[..., None] & inv_one_hot, axis=-2)
    p_masked = mx.where(keep_orig, p_full, mx.array(0.0, dtype=mx.float32))
    p_norm = p_masked / (mx.sum(p_masked, axis=-1, keepdims=True) + 1e-9)
    return p_norm, conf


_FACTORIAL_BASIS_CACHE: dict[int, tuple[mx.array, mx.array]] = {}


def build_factorial_basis(num_pillars: int) -> tuple[mx.array, mx.array]:
    """Exact S_P symmetric group basis (for P=4: all 4! = 24 Knowledge-to-Pillar permutations).

    Returns:
        perm_pos_oh : (P!, P, P) float32 — `perm_pos_oh[m, pillar, rank] = 1` if `pillar` is at `rank` in perm `m`
        perm_adj    : (P!, P, P) float32 — directed chain `a_0 -> a_1 -> ... -> a_{P-1}` (zero diagonal, scaled by 1/(P-1))
    """
    P = int(num_pillars)
    cached = _FACTORIAL_BASIS_CACHE.get(P)
    if cached is not None:
        return cached
    if P < 2 or P > 5:
        eye = mx.eye(max(P, 1), dtype=mx.float32)[None]
        z = mx.zeros((1, max(P, 1), max(P, 1)), dtype=mx.float32)
        mx.eval(eye, z)
        _FACTORIAL_BASIS_CACHE[P] = (eye, z)
        return eye, z

    perms = list(itertools.permutations(range(P)))
    n_perm = len(perms)  # P! = 24 for P = 4
    pos_np = np.zeros((n_perm, P, P), dtype=np.float32)
    adj_np = np.zeros((n_perm, P, P), dtype=np.float32)
    edge_w = 1.0 / float(P - 1)
    for m, perm in enumerate(perms):
        for r, p_idx in enumerate(perm):
            pos_np[m, p_idx, r] = 1.0
        for r in range(P - 1):
            adj_np[m, perm[r], perm[r + 1]] = edge_w

    pos_mx = mx.array(pos_np, dtype=mx.float32)
    adj_mx = mx.array(adj_np, dtype=mx.float32)
    mx.eval(pos_mx, adj_mx)
    _FACTORIAL_BASIS_CACHE[P] = (pos_mx, adj_mx)
    return pos_mx, adj_mx


_COMPILED_FACTORIAL_COORD_CACHE: dict[tuple, Any] = {}


def _get_compiled_factorial_coord_router(
    num_experts: int,
    adaptive_k: bool,
    top_k: int,
    coord_top_p: float,
    coord_min_k: int,
    coord_max_k: int,
    loop_threshold: float,
):
    """Fused @mx.compile threshold-gated 4! (24-way) Knowledge-to-Pillar router + Independent/Interconnected dual path.

    Fast path: if direct +1 Knowledge -> 4 Pillars already achieves `conf_direct >= loop_threshold`,
    the 4! (24-way) factorial expansion is bypassed completely.
    """
    key = (
        num_experts,
        adaptive_k,
        top_k,
        round(coord_top_p, 6),
        coord_min_k,
        coord_max_k,
        round(loop_threshold, 6),
    )
    fn = _COMPILED_FACTORIAL_COORD_CACHE.get(key)
    if fn is not None:
        return fn

    P = int(num_experts)
    min_k = max(1, min(int(coord_min_k), P))
    max_k = max(min_k, min(int(coord_max_k), P))
    tp = float(coord_top_p)
    tk = int(top_k)
    thresh = float(loop_threshold)

    def _select_1d(logits_1d: mx.array) -> tuple[mx.array, mx.array]:
        p_full = mx.softmax(logits_1d, axis=-1)
        conf = mx.max(p_full)
        if adaptive_k:
            if min_k == P and max_k == P:
                return p_full, conf
            order = mx.argsort(-p_full)
            p_sorted = p_full[order]
            cum_prev = mx.cumsum(p_sorted) - p_sorted
            ranks = mx.arange(P, dtype=mx.int32)
            keep_sorted = (ranks < min_k) | ((cum_prev < tp) & (ranks < max_k))
            inv_oh = mx.arange(P, dtype=order.dtype) == order[:, None]
            keep_orig = mx.any(keep_sorted[:, None] & inv_oh, axis=0)
            p_masked = mx.where(keep_orig, p_full, 0.0)
            return p_masked / (mx.sum(p_masked) + 1e-9), conf
        if tk < P:
            top_idx = mx.argpartition(-logits_1d, tk - 1)[:tk]
            top_p = mx.softmax(logits_1d[top_idx], axis=-1)
            oh = mx.arange(P, dtype=top_idx.dtype) == top_idx[:, None]
            return mx.sum(top_p[:, None] * oh.astype(mx.float32), axis=0), conf
        return p_full, conf

    @mx.compile
    def _fact_coord(
        base_logits_1d: mx.array,
        perm_logits_1d: mx.array,
        link_mix_scalar: mx.array,
        perm_prios: mx.array,       # (P!, P)
        perm_adj_flat: mx.array,    # (P!, P*P)
        static_link_off: mx.array,  # (P, P) zero-diag
        indep_gain: mx.array,       # (P,)
        fact_beta: mx.array,        # scalar in (0, 0.5)
    ):
        base_f32 = base_logits_1d.astype(mx.float32)
        mix_s = mx.sigmoid(link_mix_scalar.astype(mx.float32))

        # Stage 1: Fast direct +1 Knowledge -> 4 Pillars check (no 4! needed if threshold already met)
        probs_d, conf_d = _select_1d(base_f32)
        w_direct = probs_d * indep_gain + mix_s * (probs_d @ static_link_off)
        need_fact = conf_d < thresh

        # Stage 2: Full 4! (24-way) factorial coordination (selected ONLY when conf_d < loop_threshold)
        q_perm = mx.softmax(perm_logits_1d.astype(mx.float32), axis=-1)
        logits_f = base_f32 + 0.5 * (q_perm @ perm_prios)
        probs_f, conf_f = _select_1d(logits_f)
        dyn_adj = (q_perm @ perm_adj_flat).reshape(P, P)
        link_off_f = static_link_off + fact_beta * dyn_adj
        w_fact = probs_f * indep_gain + mix_s * (probs_f @ link_off_f)

        w_out = mx.where(need_fact, w_fact, w_direct)
        conf_out = mx.where(need_fact, conf_f, conf_d)
        return w_out, conf_out

    _COMPILED_FACTORIAL_COORD_CACHE[key] = _fact_coord
    return _fact_coord


def _build_pillar_link_matrix(pillar_link: mx.array) -> mx.array:
    """Bounded `(P, P)` inter-pillar coupling matrix `I + 0.5 * tanh(off_diag(pillar_link))`."""
    P = pillar_link.shape[0]
    eye = mx.eye(P, dtype=mx.float32)
    return eye + mx.tanh(pillar_link.astype(mx.float32)) * 0.5 * (1.0 - eye)


def _build_pillar_link_offdiag(pillar_link: mx.array) -> mx.array:
    """Zero-diagonal bounded `(P, P)` static inter-pillar coupling `0.5 * tanh(off_diag(pillar_link))`."""
    P = pillar_link.shape[0]
    eye = mx.eye(P, dtype=mx.float32)
    return mx.tanh(pillar_link.astype(mx.float32)) * 0.5 * (1.0 - eye)


def _extract_layer_loop_params(
    dense_weights: dict[str, mx.array], layer_idx: int
) -> dict[str, mx.array | None]:
    """Extract optional per-layer 1+4 interlink, 4! factorial routing, and independent pillar tensors."""
    suffixes = {
        "pillar_link": f"layers.{layer_idx}.mlp.pillar_link",
        "loop_scales": f"layers.{layer_idx}.mlp.loop_scales",
        "loop_feedback": f"layers.{layer_idx}.mlp.loop_feedback",
        "perm_gate_weight": f"layers.{layer_idx}.mlp.perm_gate.weight",
        "perm_rank_logits": f"layers.{layer_idx}.mlp.perm_rank_logits",
        "indep_gate_logits": f"layers.{layer_idx}.mlp.indep_gate_logits",
        "link_mix_gate_weight": f"layers.{layer_idx}.mlp.link_mix_gate.weight",
        "factorial_strength": f"layers.{layer_idx}.mlp.factorial_strength",
    }
    out: dict[str, mx.array | None] = {name: None for name in suffixes}
    for k, v in dense_weights.items():
        for name, suf in suffixes.items():
            if k.endswith(suf):
                out[name] = v
                break
    return out


# ---------------------------------------------------------------------------
# Base Fast-Slab MoE Layer (In-Place Slab + Entropy/Warmth + Zero-Sync LUT)
# ---------------------------------------------------------------------------

class _BrahmaRuntimeState:
    """Shared inference-time state for Brahma-21L:
    21 per-layer local CognitiveChunkBanks + 1 common Master CognitiveChunkBank (= 22 total)
    + SubtleSystemController (7 Energy Blocks E1-E7, 3 Nadis, E2->E1 SubNet, L6 Internet Bridge).
    """

    def __init__(
        self,
        *,
        chunk_bank: Any | None = None,
        layer_chunk_banks: list[Any] | None = None,
        layer_chunk_mix_logits: mx.array | None = None,
        subtle_controller: Any | None = None,
        energy_stride: int = 3,
    ):
        self.chunk_bank = subtle_controller.chunk_bank if subtle_controller is not None else chunk_bank
        self.layer_chunk_banks = list(layer_chunk_banks) if layer_chunk_banks else []
        self.num_chunk_banks = (1 if self.chunk_bank is not None else 0) + len(self.layer_chunk_banks)
        # RDBMS-style Primary Key (Master 0..M-1) / Foreign Key (Local layer i -> Master chunk_id) index
        n_slots = int(self.chunk_bank.num_chunks) if self.chunk_bank is not None else 64
        self.master_pk_ids = mx.arange(n_slots, dtype=mx.int32)
        self.local_fk_maps = [mx.arange(n_slots, dtype=mx.int32) for _ in range(len(self.layer_chunk_banks))]
        if layer_chunk_mix_logits is not None and len(self.layer_chunk_banks) > 0:
            self.layer_chunk_mix_logits = layer_chunk_mix_logits.astype(mx.float32)
        else:
            self.layer_chunk_mix_logits = mx.zeros((max(1, len(self.layer_chunk_banks)),), dtype=mx.float32)
        self.subtle_controller = subtle_controller
        self.energy_stride = max(1, int(energy_stride))
        self.z_chunk: mx.array | None = None
        self.ctrl_state: dict[str, Any] | None = None
        self.external_context: mx.array | None = None

    def reset(self) -> None:
        self.z_chunk = None
        self.ctrl_state = None

    def set_external_context(self, external_context: mx.array | None) -> None:
        """Provide optional internet context tensor to the L6 (E2 <-> E3) Internet Bridge Sub-Network."""
        self.external_context = external_context

    def sync_layer_to_master(self, comp_pos: int, *, min_cosine: float = 0.85, ema: float = 0.1) -> dict[str, Any]:
        """Validated FK -> PK merge from local bank `comp_pos` into common Master bank.

        Only slots whose cosine coherence with their Master PK parent meets `min_cosine`
        are allowed to update the Master bank, preventing noisy layers from corrupting it.
        """
        if self.chunk_bank is None or not (0 <= comp_pos < len(self.layer_chunk_banks)):
            return {"synced": 0, "rejected": 0}
        local_mem = self.layer_chunk_banks[comp_pos].chunk_memory.astype(mx.float32)
        master_mem = self.chunk_bank.chunk_memory.astype(mx.float32)
        fk = self.local_fk_maps[comp_pos]
        parent_mem = master_mem[fk]
        l_norm = local_mem / (mx.sqrt(mx.sum(local_mem * local_mem, axis=-1, keepdims=True)) + 1e-6)
        p_norm = parent_mem / (mx.sqrt(mx.sum(parent_mem * parent_mem, axis=-1, keepdims=True)) + 1e-6)
        cos = mx.sum(l_norm * p_norm, axis=-1)
        valid_mask = cos >= float(min_cosine)
        # Update only validated PK slots via gated EMA
        gate = (float(ema) * valid_mask.astype(mx.float32))[:, None]
        self.chunk_bank.chunk_memory = (1.0 - gate) * master_mem + gate * local_mem
        mx.eval(self.chunk_bank.chunk_memory, valid_mask)
        n_ok = int(mx.sum(valid_mask.astype(mx.int32)).item())
        return {"layer": comp_pos, "synced": n_ok, "rejected": int(valid_mask.size - n_ok)}

    def apply_pre_knowledge(self, comp_pos: int, x: mx.array, k_out: mx.array) -> mx.array:
        if self.chunk_bank is None and not self.layer_chunk_banks:
            return k_out
        if comp_pos == 0:
            self.z_chunk = None
        q_in = (x + k_out).astype(mx.float32)
        prev_z = self.z_chunk if (self.z_chunk is not None and self.z_chunk.shape == x.shape) else None

        z_master = None
        if self.chunk_bank is not None:
            z_master, _, _ = self.chunk_bank(q_in, prev_state=prev_z)

        z_local = None
        if 0 <= comp_pos < len(self.layer_chunk_banks):
            z_local, _, _ = self.layer_chunk_banks[comp_pos](q_in, prev_state=prev_z)

        if z_local is not None and z_master is not None:
            g_loc = mx.sigmoid(self.layer_chunk_mix_logits[comp_pos])
            z_chunk = g_loc * z_local + (1.0 - g_loc) * z_master
        else:
            z_chunk = z_local if z_local is not None else z_master

        self.z_chunk = z_chunk
        return (k_out.astype(mx.float32) + 0.1 * z_chunk).astype(k_out.dtype)

    def apply_post_layer(self, comp_pos: int, y: mx.array) -> mx.array:
        if self.subtle_controller is None:
            return y
        out = y
        # L6 (0-indexed comp_pos == 5, between E2 at L4 and E3 at L7): Internet Bridge Sub-Network
        if comp_pos == 5 and self.external_context is not None:
            out = self.subtle_controller.bridge_internet(out, external_context=self.external_context)
        # 7 Energy Blocks at comp_pos 0, 3, 6, 9, 12, 15, 18 (L1, L4, L7, L10, L13, L16, L19)
        if comp_pos >= 0 and (comp_pos % self.energy_stride == 0):
            block_idx = comp_pos // self.energy_stride
            if 0 <= block_idx < self.subtle_controller.num_blocks:
                # Reset shape-mismatched state on prefill -> decode transition
                if self.ctrl_state is not None:
                    sush = self.ctrl_state.get("sushumna")
                    if sush is not None and sush.shape != out.shape:
                        self.ctrl_state = None
                out, self.ctrl_state = self.subtle_controller.step(block_idx, out, state=self.ctrl_state)
        return out


class _BaseFastSlabMoE(nn.Module):
    """Shared zero-copy pre-allocated GPU slab + entropy/warmth sorting + GPU LUT fast-path."""

    def __init__(
        self,
        orig_mlp: nn.Module,
        layer_idx: int,
        num_experts: int,
        store: Q2P1SSDStore | Q4P1SSDStore | Q16P1SSDStore,
        top_p: float = 0.85,
        min_k: int = 4,
        entropy_pruning: bool = True,
        entropy_scale: float = 1.0,
        warmth_boost: float = 0.08,
        warmth_decay: float = 0.985,
        slot_base: int | None = None,
        knowledge_first: bool = False,
        knowledge_first_token: bool = False,
        min_load_k: int | None = None,
        adaptive_k: bool = False,
        coord_top_p: float = 0.85,
        coord_min_k: int = 1,
        coord_max_k: int | None = None,
        interlinked: bool = False,
        max_loops: int = 1,
        loop_threshold: float = 0.75,
        loop_tol: float = 0.05,
        pillar_link: mx.array | None = None,
        loop_scales: mx.array | None = None,
        loop_feedback: mx.array | None = None,
        factorial_routing: bool = False,
        perm_gate_weight: mx.array | None = None,
        perm_rank_logits: mx.array | None = None,
        indep_gate_logits: mx.array | None = None,
        link_mix_gate_weight: mx.array | None = None,
        factorial_strength: mx.array | None = None,
        brahma_state: _BrahmaRuntimeState | None = None,
        brahma_comp_pos: int = -1,
    ):
        super().__init__()
        self._brahma_state = brahma_state
        self._brahma_comp_pos = int(brahma_comp_pos)
        self.gate = orig_mlp.gate
        self.top_k = int(orig_mlp.top_k)
        self.shared_expert = getattr(orig_mlp, "shared_expert", None)
        self.shared_expert_gate = getattr(orig_mlp, "shared_expert_gate", None)
        self.layer_idx = int(layer_idx)
        self.num_experts = int(num_experts)
        self.slot_base = int(slot_base) if slot_base is not None else self.layer_idx * self.num_experts
        self.knowledge_first = bool(knowledge_first or knowledge_first_token)
        self.knowledge_first_token = bool(knowledge_first_token)
        self.adaptive_k = bool(adaptive_k)
        self.coord_top_p = float(coord_top_p)
        self.coord_min_k = max(1, min(int(coord_min_k), self.num_experts))
        self.coord_max_k = (
            self.num_experts
            if coord_max_k is None
            else max(self.coord_min_k, min(int(coord_max_k), self.num_experts))
        )
        self.interlinked = bool(interlinked)
        self.max_loops = max(1, int(max_loops)) if self.interlinked else 1
        self.loop_threshold = float(loop_threshold)
        self.loop_tol = float(loop_tol)
        self._coord_loop_active = bool(self.knowledge_first and (self.adaptive_k or self.interlinked))

        if pillar_link is not None and pillar_link.shape == (self.num_experts, self.num_experts):
            self.pillar_link = pillar_link.astype(mx.float32)
        else:
            self.pillar_link = mx.zeros((self.num_experts, self.num_experts), dtype=mx.float32)
        self._link_mat = _build_pillar_link_matrix(self.pillar_link) if self.interlinked else None
        self._static_link_off = _build_pillar_link_offdiag(self.pillar_link) if self.interlinked else None

        # 4! (24-way) Knowledge-to-Pillar Factorial Coordination + Independent Pillar Dual-Path
        self.num_factorial_paths = math.factorial(self.num_experts) if 2 <= self.num_experts <= 5 else 0
        self.factorial_routing = bool(
            (factorial_routing or perm_gate_weight is not None)
            and self.interlinked
            and self.num_factorial_paths > 0
        )
        self.perm_gate: nn.Linear | None = None
        self.link_mix_gate: nn.Linear | None = None
        self._perm_prios: mx.array | None = None
        self._perm_adj_flat: mx.array | None = None
        self._indep_gain: mx.array | None = None
        self._fact_beta: mx.array | None = None
        if self.factorial_routing:
            d_in = int(self.gate.weight.shape[-1])
            n_perm = self.num_factorial_paths
            self.perm_gate = nn.Linear(d_in, n_perm, bias=False)
            if perm_gate_weight is not None and perm_gate_weight.shape == (n_perm, d_in):
                self.perm_gate.weight = perm_gate_weight.astype(mx.float32)
            else:
                self.perm_gate.weight = mx.zeros((n_perm, d_in), dtype=mx.float32)

            self.link_mix_gate = nn.Linear(d_in, 1, bias=False)
            if link_mix_gate_weight is not None and link_mix_gate_weight.shape == (1, d_in):
                self.link_mix_gate.weight = link_mix_gate_weight.astype(mx.float32)
            else:
                self.link_mix_gate.weight = mx.zeros((1, d_in), dtype=mx.float32)

            if perm_rank_logits is not None and perm_rank_logits.shape == (self.num_experts,):
                self.perm_rank_logits = perm_rank_logits.astype(mx.float32)
            else:
                self.perm_rank_logits = mx.linspace(1.0, -1.0, self.num_experts, dtype=mx.float32)

            if indep_gate_logits is not None and indep_gate_logits.shape == (self.num_experts,):
                self.indep_gate_logits = indep_gate_logits.astype(mx.float32)
            else:
                self.indep_gate_logits = mx.zeros((self.num_experts,), dtype=mx.float32)

            if factorial_strength is not None and factorial_strength.size == 1:
                self.factorial_strength = factorial_strength.reshape(1).astype(mx.float32)
            else:
                self.factorial_strength = mx.array([0.0], dtype=mx.float32)

            perm_pos_oh, perm_adj = build_factorial_basis(self.num_experts)
            rank_w = mx.softmax(self.perm_rank_logits, axis=-1)
            self._perm_prios = perm_pos_oh @ rank_w
            self._perm_adj_flat = perm_adj.reshape(n_perm, self.num_experts * self.num_experts)
            self._indep_gain = 2.0 * mx.sigmoid(self.indep_gate_logits)
            self._fact_beta = 0.5 * mx.sigmoid(self.factorial_strength[0])
            mx.eval(
                self.perm_gate.weight, self.link_mix_gate.weight,
                self.perm_rank_logits, self.indep_gate_logits, self.factorial_strength,
                self._perm_prios, self._perm_adj_flat, self._indep_gain, self._fact_beta,
            )

        if loop_scales is not None and loop_scales.shape == (self.max_loops,):
            self.loop_scales = loop_scales.astype(mx.float32)
        else:
            self.loop_scales = mx.array(
                [1.0] + [0.25 / (2 ** (r - 1)) for r in range(1, self.max_loops)], dtype=mx.float32
            )
        if loop_feedback is not None and loop_feedback.size == 1:
            self.loop_feedback = loop_feedback.reshape(1).astype(mx.float32)
        else:
            self.loop_feedback = mx.array([0.25], dtype=mx.float32)
        mx.eval(self.pillar_link, self.loop_scales, self.loop_feedback)
        if self._link_mat is not None:
            mx.eval(self._link_mat)
        if self._static_link_off is not None:
            mx.eval(self._static_link_off)
        self._loop_scales_py = [float(v) for v in self.loop_scales.tolist()]
        self._loop_feedback_val = float(np.clip(float(self.loop_feedback.item()), 0.0, 0.5))
        self._all_pillar_idx = mx.arange(self.num_experts, dtype=mx.int32)
        self._eye_link = mx.eye(self.num_experts, dtype=mx.float32)
        mx.eval(self._all_pillar_idx, self._eye_link)
        self._compiled_coord_tp = float(self.coord_top_p)
        self._compiled_coord_thresh = float(self.loop_threshold)
        self._compiled_coord = (
            _get_compiled_coord_router(
                self.num_experts,
                self.adaptive_k,
                self.top_k,
                self.coord_top_p,
                self.coord_min_k,
                self.coord_max_k,
                self.interlinked,
            )
            if self._coord_loop_active
            else None
        )
        self._compiled_fact_coord = (
            _get_compiled_factorial_coord_router(
                self.num_experts,
                self.adaptive_k,
                self.top_k,
                self.coord_top_p,
                self.coord_min_k,
                self.coord_max_k,
                self.loop_threshold,
            )
            if self.factorial_routing
            else None
        )

        self._decode_step = 0
        self.store = store
        self.top_p = float(top_p)
        self.min_k = max(1, min(int(min_k), self.top_k))
        if min_load_k is None:
            min_load_k = DEFAULT_MIN_LOAD_K
        self.min_load_k = self.min_k if min_load_k is None else max(1, min(int(min_load_k), self.min_k))
        self.entropy_pruning = bool(entropy_pruning)
        self.entropy_scale = float(entropy_scale)
        self.warmth_boost = float(warmth_boost)
        self.warmth_decay = float(warmth_decay)

        self.eid_to_slot: OrderedDict[int, int] = OrderedDict()
        self._slabs: list[mx.array] | None = None
        self._pending: dict[int, tuple[mx.array, ...]] = {}
        self._inflight: dict[int, object] = {}
        self._n_tensors = 9
        self._next_ref = None
        self._prev_ref = None
        self._coact: dict[int, int] = {}
        self._last_top_eid: int | None = None
        self._count = 0
        self._capacity = 0
        self.max_slab_experts = 0
        self.flush_pending_threshold = 0

        # GPU-resident lookup table (eid -> slab slot, or -1 if not resident)
        self._gpu_lut_np = np.full((self.num_experts,), -1, dtype=np.int32)
        self._gpu_lut = mx.array(self._gpu_lut_np, dtype=mx.int32)
        # Per-expert context warmth tracker (seeded on prefill, decayed & updated on decode)
        self._warmth_np = np.zeros((self.num_experts,), dtype=np.float32)
        self._gpu_warmth = mx.zeros((self.num_experts,), dtype=mx.float32)
        self._pos_arange = mx.arange(self.top_k, dtype=mx.float32)
        self._zero_spec_record = (
            mx.zeros((self.top_k,), dtype=mx.int32),
            mx.zeros((self.top_k,), dtype=mx.bool_),
            mx.zeros((self.top_k,), dtype=mx.bool_),
            mx.zeros((self.top_k,), dtype=mx.bool_),
        )
        mx.eval(self._gpu_lut, self._gpu_warmth, self._pos_arange, *self._zero_spec_record)

        # Speculative zero-sync state (managed by top-level decode wrapper)
        self._spec_active = False
        # (idx_s, keep, missed, dropped)
        self._spec_record: tuple[mx.array, mx.array, mx.array, mx.array] | None = None
        self._compiled_sel = _get_compiled_gpu_selector(
            self.top_k, self.min_k, self.top_p, self.entropy_pruning, self.entropy_scale, self.warmth_boost,
            self.min_load_k,
        )
        self._compiled_add_shared_1tok = None
        self._compiled_shared_1tok = None

        self.decode_hits = 0
        self.decode_misses = 0
        self.prefetch_hits = 0
        self.prefetch_drained = 0
        self.skipped_cold_experts = 0
        self.entropy_pruned_experts = 0
        self.coord_tokens = 0
        self.coord_loops_total = 0
        self.coord_active_pillars_total = 0
        self.factorial_skipped = 0
        self.factorial_triggered = 0

    def set_min_load_k(self, min_load_k: int | None) -> None:
        """Change how many top-ranked experts must be resident (None = min_k, the strict default)."""
        self.min_load_k = self.min_k if min_load_k is None else max(1, min(int(min_load_k), self.min_k))

    def set_coord_params(
        self,
        *,
        loop_threshold: float | None = None,
        coord_top_p: float | None = None,
        max_loops: int | None = None,
    ) -> None:
        """Update 1+4 coordination parameters at runtime and refresh compiled router."""
        if loop_threshold is not None:
            self.loop_threshold = float(loop_threshold)
        if coord_top_p is not None:
            self.coord_top_p = float(coord_top_p)
        if max_loops is not None:
            self.max_loops = max(1, int(max_loops))
            if len(self._loop_scales_py) < self.max_loops:
                self._loop_scales_py.extend(
                    0.25 / (2 ** (r - 1)) for r in range(len(self._loop_scales_py), self.max_loops)
                )
        if self._coord_loop_active:
            self._compiled_coord_tp = float(self.coord_top_p)
            self._compiled_coord_thresh = float(self.loop_threshold)
            self._compiled_coord = _get_compiled_coord_router(
                self.num_experts,
                self.adaptive_k,
                self.top_k,
                self.coord_top_p,
                self.coord_min_k,
                self.coord_max_k,
                self.interlinked,
            )
            if self.factorial_routing:
                self._compiled_fact_coord = _get_compiled_factorial_coord_router(
                    self.num_experts,
                    self.adaptive_k,
                    self.top_k,
                    self.coord_top_p,
                    self.coord_min_k,
                    self.coord_max_k,
                    self.loop_threshold,
                )
        self._compiled_sel = _get_compiled_gpu_selector(
            self.top_k, self.min_k, self.top_p, self.entropy_pruning, self.entropy_scale, self.warmth_boost,
            self.min_load_k,
        )

    def reset_stats(self):
        self.decode_hits = 0
        self.decode_misses = 0
        self.prefetch_hits = 0
        self.prefetch_drained = 0
        self.skipped_cold_experts = 0
        self.entropy_pruned_experts = 0
        self.coord_tokens = 0
        self.coord_loops_total = 0
        self.coord_active_pillars_total = 0
        self.factorial_skipped = 0
        self.factorial_triggered = 0

    def reset_context_warmth(self):
        """Reset prompt context warmth (e.g., on /clear for a brand-new conversation)."""
        self._warmth_np.fill(0.0)
        self._gpu_warmth = mx.zeros((self.num_experts,), dtype=mx.float32)
        self._decode_step = 0

    def _sync_gpu_warmth(self):
        self._gpu_warmth = mx.array(self._warmth_np, dtype=mx.float32)

    @property
    def num_loaded(self) -> int:
        return self._count + len(self._pending)

    @property
    def slab_nbytes(self) -> int:
        """Exact allocated Metal GPU slab bytes for this layer."""
        if self._slabs is None:
            return 0
        return sum(t.nbytes for t in self._slabs)

    def _pick_cold_victim(self) -> tuple[int, int]:
        """Evict the coldest (lowest context-warmth) expert among the 16 oldest LRU entries."""
        n_scan = min(16, len(self.eid_to_slot))
        if n_scan <= 1 or self.warmth_boost <= 0.0:
            return self.eid_to_slot.popitem(last=False)
        best_eid = -1
        best_warmth = float("inf")
        it = iter(self.eid_to_slot.items())
        for _ in range(n_scan):
            eid, _sl = next(it)
            w = float(self._warmth_np[eid])
            if w < best_warmth:
                best_warmth = w
                best_eid = eid
                if w == 0.0:
                    break
        slot = self.eid_to_slot.pop(best_eid)
        return best_eid, slot

    def _insert_np_batch_into_slab(
        self,
        eids: list[int],
        fetched: list[tuple[np.ndarray, ...]],
    ) -> None:
        """Directly insert a batch of SSD-read NumPy expert tuples into the in-place GPU slab."""
        if not eids:
            return
        max_cap = self.max_slab_experts if self.max_slab_experts > 0 else self.num_experts
        if len(eids) > max_cap:
            eids = eids[-max_cap:]
            fetched = fetched[-max_cap:]

        n_t = self._n_tensors
        # Stack in NumPy once per tensor (avoids per-expert mx.array + mx.eval overhead!)
        stacked_mx: list[mx.array] = []
        for i in range(n_t):
            arr = np.stack([res[i] for res in fetched], axis=0)
            if arr.dtype == np.uint16:
                arr = arr.astype(np.uint32)
            stacked_mx.append(mx.array(arr))

        n_new = len(eids)
        if self._slabs is None:
            init_cap = min(max_cap, max(32, ((n_new + 31) // 32) * 32))
            self._slabs = [
                mx.zeros((init_cap,) + stacked_mx[i].shape[1:], dtype=stacked_mx[i].dtype)
                for i in range(n_t)
            ]
            self._capacity = init_cap
            self._count = 0

        free_room = max(0, max_cap - self._count)
        n_grow = min(n_new, free_room)
        grew_slab = False
        if self._count + n_grow > self._capacity and self._capacity < max_cap:
            # Step capacity up in 32-slot chunks (bounded growth, zero over-allocation!)
            needed = self._count + n_grow
            new_cap = min(max_cap, max(self._capacity + 32, ((needed + 31) // 32) * 32))
            pad_n = new_cap - self._capacity
            self._slabs = [
                mx.concatenate([s, mx.zeros((pad_n,) + s.shape[1:], dtype=s.dtype)], axis=0)
                for s in self._slabs
            ]
            self._capacity = new_cap
            grew_slab = True

        target_slots: list[int] = []
        for idx, eid in enumerate(eids):
            if idx < n_grow:
                slot = self._count
                self._count += 1
            else:
                old_eid, slot = self._pick_cold_victim()
                self._gpu_lut_np[old_eid] = -1
            self.eid_to_slot[eid] = slot
            self._gpu_lut_np[eid] = slot
            target_slots.append(slot)

        slot_arr = mx.array(target_slots, dtype=mx.int32)
        for i in range(n_t):
            if self._slabs[i].dtype == mx.uint64:
                s32 = self._slabs[i].view(mx.uint32)
                s32[slot_arr] = stacked_mx[i].view(mx.uint32)
                self._slabs[i] = s32.view(mx.uint64)
            else:
                self._slabs[i][slot_arr] = stacked_mx[i]

        self._gpu_lut = mx.array(self._gpu_lut_np, dtype=mx.int32)
        mx.eval(*self._slabs, self._gpu_lut)
        if grew_slab:
            # Immediately free superseded slab buffer so Metal stays well below working-set ceiling
            mx.clear_cache()

    def flush_pending_to_slab(self, max_slab_experts: int = 0):
        """Flush any staged `_pending` experts into the GPU slab (backwards-compatible no-op if empty)."""
        if not self._pending:
            return
        if max_slab_experts > 0:
            self.max_slab_experts = max_slab_experts
        eids = list(self._pending.keys())
        fetched = [tuple(np.asarray(t) for t in self._pending[e]) for e in eids]
        self._pending.clear()
        self._insert_np_batch_into_slab(eids, fetched)

    def prefetch_async(self, eids: list[int]) -> None:
        """Non-blocking background SSD prefetch for predicted upcoming experts."""
        pool = self.store._pool
        if pool is None:
            return
        if len(self._inflight) > 64:
            # Safety valve only: finished reads are normally moved into the slab by drain_prefetched().
            for k in list(self._inflight.keys()):
                if getattr(self._inflight[k], "done", lambda: False)():
                    self._inflight.pop(k, None)
        for e in eids:
            if e not in self.eid_to_slot and e not in self._inflight:
                slot = self.slot_base + e
                self._inflight[e] = pool.submit(self.store._read_slot, slot)

    def drain_prefetched(self) -> int:
        """Move finished background SSD reads into the GPU slab. Call only at a sync point."""
        if not self._inflight:
            return 0
        done = [e for e, f in self._inflight.items() if getattr(f, "done", lambda: True)()]
        if not done:
            return 0
        fetched_e, fetched = [], []
        for e in done:
            fut = self._inflight.pop(e)
            if e in self.eid_to_slot:
                continue
            try:
                fetched.append(fut.result() if hasattr(fut, "result") else fut)
            except Exception:
                continue
            fetched_e.append(e)
        if fetched_e:
            self._insert_np_batch_into_slab(fetched_e, fetched)
            self.prefetch_drained += len(fetched_e)
            self.store.stats.ssd_reads += len(fetched_e)
            self.store.stats.ssd_bytes_read += len(fetched_e) * self.store.layout.aligned_bytes
        return len(fetched_e)

    def _trigger_next_prefetch(self, top_eid: int) -> None:
        self._last_top_eid = top_eid

    def _record_coact_from_prev(self, top_eid: int) -> None:
        prev_moe = self._prev_ref() if self._prev_ref is not None else None
        if prev_moe is not None and prev_moe._last_top_eid is not None:
            prev_moe._coact[prev_moe._last_top_eid] = top_eid

    def _ensure_loaded(self, eids: list[int], into_slab: bool = True):
        """Load any missing experts from SSD directly into the in-place GPU slab."""
        missing = [e for e in eids if e not in self.eid_to_slot]
        if not missing:
            return

        prefetched = [e for e in missing if e in self._inflight]
        fresh = [e for e in missing if e not in self._inflight]
        self.prefetch_hits += len(prefetched)

        t0 = time.perf_counter()
        futs_map: dict[int, object] = {}
        for e in prefetched:
            futs_map[e] = self._inflight.pop(e)
        if fresh:
            if self.store._pool is not None and len(fresh) > 1:
                for e in fresh:
                    futs_map[e] = self.store._pool.submit(
                        self.store._read_slot, self.slot_base + e
                    )
            else:
                for e in fresh:
                    futs_map[e] = self.store._read_slot(self.slot_base + e)

        fetched = [
            futs_map[e].result() if hasattr(futs_map[e], "result") else futs_map[e]
            for e in missing
        ]
        self.store.stats.ssd_read_time_s += time.perf_counter() - t0
        self.store.stats.ssd_reads += len(missing)
        self.store.stats.ssd_bytes_read += len(missing) * self.store.layout.aligned_bytes

        self._insert_np_batch_into_slab(missing, fetched)

    def _maybe_flush_after_step(self):
        if self._pending:
            self.flush_pending_to_slab(max_slab_experts=self.max_slab_experts)

    def _select_decode_experts(self, logits_1d: mx.array) -> tuple[list[int], list[float]]:
        """Entropy-guided + Context-Warmth-sorted expert selection (CPU sync path)."""
        idx = mx.argpartition(-logits_1d, self.top_k - 1)[: self.top_k]
        w = mx.softmax(logits_1d[idx], axis=-1)
        mx.eval(idx, w)
        eids = [int(i) for i in idx.tolist()]
        p_list = [float(v) for v in w.tolist()]

        # Context-warmth-boosted sorting: among near-tied experts, warm prompt experts sort first
        if self.warmth_boost > 0.0:
            w_vals = [float(self._warmth_np[e]) for e in eids]
            w_max = max(w_vals)
            inv_max = (self.warmth_boost / (w_max + 1e-6)) if w_max > 0.0 else 0.0
            order = sorted(
                range(len(p_list)),
                key=lambda i: p_list[i] * (1.0 + inv_max * w_vals[i]),
                reverse=True,
            )
        else:
            order = sorted(range(len(p_list)), key=lambda i: p_list[i], reverse=True)

        # Shannon entropy -> effective expert count K_eff = exp(H(p))
        if self.entropy_pruning:
            entropy = -sum(p * math.log(p if p > 1e-9 else 1e-9) for p in p_list)
            k_eff = max(self.min_k, min(self.top_k, math.ceil(math.exp(entropy) * self.entropy_scale)))
        else:
            k_eff = self.top_k

        if self.top_p < 1.0 or k_eff < self.top_k:
            kept_eids, kept_ps = [], []
            cum = 0.0
            for pos in order:
                kept_eids.append(eids[pos])
                kept_ps.append(p_list[pos])
                cum += p_list[pos]
                if len(kept_eids) >= self.min_k and (cum >= self.top_p or len(kept_eids) >= k_eff):
                    break
            self.entropy_pruned_experts += self.top_k - len(kept_eids)
        else:
            kept_eids = [eids[pos] for pos in order]
            kept_ps = [p_list[pos] for pos in order]

        # Context-warmth tail-miss gate (matches GPU zero-sync path identically!):
        # Don't stall SSD for low-weight cold experts (pos >= min_load_k, p < 0.15) when
        # warm resident experts already cover >= 55% of router probability mass; prefetch them instead.
        if self._slabs is not None and len(kept_eids) > self.min_load_k:
            in_slab = [e in self.eid_to_slot for e in kept_eids]
            cached_mass = sum(p for p, ok in zip(kept_ps, in_slab) if ok)
            if cached_mass >= 0.55:
                filt_e, filt_p, skipped = [], [], []
                for idx_pos, (e, p, ok) in enumerate(zip(kept_eids, kept_ps, in_slab)):
                    if ok or idx_pos < self.min_load_k or p >= 0.15:
                        filt_e.append(e)
                        filt_p.append(p)
                    else:
                        skipped.append(e)
                kept_eids, kept_ps = filt_e, filt_p
                if skipped:
                    self.skipped_cold_experts += len(skipped)
                    self.prefetch_async(skipped)

        w_sum = sum(kept_ps) + 1e-9
        eids = kept_eids
        w_list = [v / w_sum for v in kept_ps]
        return eids, w_list

    def _select_decode_experts_gpu(
        self, logits_1d: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Compiled pure-GPU Entropy + Context-Warmth sorted selection (ZERO mx.eval!)."""
        return self._compiled_sel(logits_1d, self._gpu_warmth, self._gpu_lut, self._pos_arange)

    def _compute_shared(self, x: mx.array) -> mx.array:
        """Compute the always-active +1 Knowledge Pillar output (compiled for 1-token decode)."""
        if x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1:
            fn = self._compiled_shared_1tok
            if fn is None:
                se = self.shared_expert
                seg = self.shared_expert_gate
                if seg is not None:
                    @mx.compile
                    def _fn(inp):
                        return mx.sigmoid(seg(inp)) * se(inp)
                else:
                    @mx.compile
                    def _fn(inp):
                        return se(inp)
                self._compiled_shared_1tok = _fn
                fn = _fn
            return fn(x)
        sh = self.shared_expert(x)
        if self.shared_expert_gate is not None:
            sh = mx.sigmoid(self.shared_expert_gate(x)) * sh
        return sh

    def _add_shared(self, y_routed: mx.array, x: mx.array) -> mx.array:
        if self.shared_expert is None:
            return y_routed
        if x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1:
            fn = self._compiled_add_shared_1tok
            if fn is None:
                se = self.shared_expert
                seg = self.shared_expert_gate
                if seg is not None:
                    @mx.compile
                    def _fn(yr, inp):
                        return yr + mx.sigmoid(seg(inp)) * se(inp)
                else:
                    @mx.compile
                    def _fn(yr, inp):
                        return yr + se(inp)
                self._compiled_add_shared_1tok = _fn
                fn = _fn
            return fn(y_routed, x)
        sh = self.shared_expert(x)
        if self.shared_expert_gate is not None:
            sh = mx.sigmoid(self.shared_expert_gate(x)) * sh
        return y_routed + sh


class FastSlab2P1MoE(_BaseFastSlabMoE):
    """2-launch fused Metal MoE for Custom 2+1-bit (16:32 / 8:32)."""

    def _fused_call(self, x_1d, slot_ids, weights, tensors):
        gm, gv, gs, um, uv, us, dm, dv, ds = tensors
        return q2p1_fused_moe_forward(
            x_1d, slot_ids, weights, gm, gv, gs, um, uv, us, dm, dv, ds, self.store.lut  # type: ignore[union-attr]
        )

    def _bmv_call(self, x_sel, m, v, s):
        return q2p1_batched_matvec(x_sel, m, v, s, self.store.lut)  # type: ignore[union-attr]

    def _prefill_expert(self, x_sel, n_sel: int, tup_b):
        gm, gv, gs, um, uv, us, dm, dv, ds = tup_b
        g = self._bmv_call(x_sel, mx.broadcast_to(gm, (n_sel,) + gm.shape[1:]), mx.broadcast_to(gv, (n_sel,) + gv.shape[1:]), mx.broadcast_to(gs, (n_sel,) + gs.shape[1:]))
        u = self._bmv_call(x_sel, mx.broadcast_to(um, (n_sel,) + um.shape[1:]), mx.broadcast_to(uv, (n_sel,) + uv.shape[1:]), mx.broadcast_to(us, (n_sel,) + us.shape[1:]))
        return self._bmv_call(nn.silu(g) * u, mx.broadcast_to(dm, (n_sel,) + dm.shape[1:]), mx.broadcast_to(dv, (n_sel,) + dv.shape[1:]), mx.broadcast_to(ds, (n_sel,) + ds.shape[1:]))

    def _run_1tok_sync(self, x_1d: mx.array, eids: list[int], w_list: list[float]) -> mx.array:
        """Single-launch decode path: load misses directly into slab, then run 1 fused Metal call."""
        self.drain_prefetched()
        if eids:
            self._record_coact_from_prev(eids[0])
            self._trigger_next_prefetch(eids[0])
        for e in eids:
            if e in self.eid_to_slot:
                self.eid_to_slot.move_to_end(e)
                self.decode_hits += 1
            else:
                self.decode_misses += 1
        self._ensure_loaded(eids, into_slab=True)

        slot_ids = mx.array([self.eid_to_slot[e] for e in eids], dtype=mx.int32)
        w_slab = mx.array(w_list, dtype=mx.float32)
        return self._fused_call(x_1d, slot_ids, w_slab, self._slabs)

    def _prefill_cached_batched(self, x_f16, eids, tok_by_eid, wt_by_eid) -> mx.array | None:
        """Run all slab-resident experts together, or None to run them one by one."""
        return None

    def forward_routed(self, x_flat: mx.array, inds: mx.array, weights: mx.array) -> mx.array:
        """Execute pre-routed experts (used by custom architectures like DeepSeek-V4 and prefill)."""
        orig_dtype = x_flat.dtype
        T, D = x_flat.shape
        K = inds.shape[-1]

        if T == 1:
            mx.eval(inds, weights)
            eids = [int(i) for i in inds[0].tolist()]
            w_list = [float(v) for v in weights[0].tolist()]
            x_1d = x_flat.reshape(D).astype(mx.float16)
            y = self._run_1tok_sync(x_1d, eids, w_list)
            return y.reshape(1, D).astype(orig_dtype)

        # Prefill path: seed context warmth & sort experts by prompt warmth so hottest stay in slab!
        mx.eval(inds, weights)
        idx_np = np.asarray(inds).reshape(T, K)
        w_np = np.asarray(weights.astype(mx.float32)).reshape(T, K)

        # Accumulate prompt context warmth per expert (gentle per-chunk decay preserves 32K+ prompts!)
        self._warmth_np *= 0.95
        np.add.at(self._warmth_np, idx_np.ravel(), w_np.ravel())
        self._sync_gpu_warmth()

        # Sort unique experts by descending prompt warmth so the hottest context experts enter the slab!
        # Group (tok_pos, weight) per expert with one stable sort (token order is kept within an expert)
        e_flat, w_flat_np = idx_np.ravel(), w_np.ravel()
        used = np.flatnonzero(np.abs(w_flat_np) >= 1e-7)
        used = used[np.argsort(e_flat[used], kind="stable")]
        eids_u, starts = np.unique(e_flat[used], return_index=True)
        tok_by_eid: dict[int, np.ndarray] = {}
        wt_by_eid: dict[int, np.ndarray] = {}
        for e, rows in zip(eids_u.tolist(), np.split(used, starts[1:])):
            tok_by_eid[e] = (rows // K).astype(np.int32)
            wt_by_eid[e] = w_flat_np[rows]

        unique_eids = sorted(
            tok_by_eid.keys(),
            key=lambda e: float(self._warmth_np[e]),
            reverse=True,
        )
        x_f16 = x_flat.astype(mx.float16)
        y_acc = mx.zeros((T, D), dtype=mx.float32)

        max_cap = self.max_slab_experts if self.max_slab_experts > 0 else self.num_experts
        to_cache_eids: list[int] = []
        to_cache_res: list[tuple[np.ndarray, ...]] = []

        cached_eids = [e for e in unique_eids if e in self.eid_to_slot and self._slabs is not None]
        cold_eids = [e for e in unique_eids if not (e in self.eid_to_slot and self._slabs is not None)]

        pool = self.store._pool
        io_batch = 16  # bounded temp RAM (~56 MB max) while saturating NVMe + cutting GPU syncs 16x

        def _submit_batch(batch_eids: list[int]):
            if not batch_eids:
                return None
            t0 = time.perf_counter()
            if pool is not None and len(batch_eids) > 1:
                futs = [pool.submit(self.store._read_slot, self.slot_base + e) for e in batch_eids]
                return (t0, batch_eids, futs)
            return (t0, batch_eids, None)

        # Double-buffer: kick off first cold SSD batch BEFORE running cached GPU experts!
        next_job = _submit_batch(cold_eids[:io_batch]) if cold_eids else None

        # 1. Run ALL slab-cached experts on GPU with ZERO per-expert syncs!
        batched = self._prefill_cached_batched(x_f16, cached_eids, tok_by_eid, wt_by_eid) if cached_eids else None
        if batched is not None:
            y_acc = batched
        for eid in cached_eids:
            s = self.eid_to_slot[eid]
            self.eid_to_slot.move_to_end(eid)
            if batched is not None:
                continue
            tok_mx = mx.array(tok_by_eid[eid], dtype=mx.int32)
            wt_mx = mx.array(wt_by_eid[eid], dtype=mx.float32)
            x_sel = x_f16[tok_mx]
            tup_b = tuple(t[s : s + 1] for t in self._slabs)
            y = self._prefill_expert(x_sel, tok_mx.shape[0], tup_b)
            y_acc = y_acc.at[tok_mx].add(y.astype(mx.float32) * wt_mx[:, None])
        if cached_eids:
            mx.eval(y_acc)

        # 2. Stream cold experts in double-buffered parallel SSD batches of 16
        for b_start in range(0, len(cold_eids), io_batch):
            t0, batch_eids, futs = next_job  # type: ignore[misc]
            if futs is not None:
                fetched = [f.result() for f in futs]
            else:
                fetched = [self.store._read_slot(self.slot_base + e) for e in batch_eids]
            self.store.stats.ssd_read_time_s += time.perf_counter() - t0
            self.store.stats.ssd_reads += len(batch_eids)
            self.store.stats.ssd_bytes_read += len(batch_eids) * self.store.layout.aligned_bytes

            # Overlap next batch's NVMe reads with this batch's GPU compute!
            next_start = b_start + io_batch
            next_job = _submit_batch(cold_eids[next_start : next_start + io_batch]) if next_start < len(cold_eids) else None

            for eid, res in zip(batch_eids, fetched):
                tok_mx = mx.array(tok_by_eid[eid], dtype=mx.int32)
                wt_mx = mx.array(wt_by_eid[eid], dtype=mx.float32)
                x_sel = x_f16[tok_mx]
                tup = tuple(mx.array(a.astype(np.uint32) if a.dtype == np.uint16 else a) for a in res)
                tup_b = tuple(t[None] for t in tup)
                if self._count + len(to_cache_eids) < max_cap:
                    to_cache_eids.append(eid)
                    to_cache_res.append(res)
                y = self._prefill_expert(x_sel, tok_mx.shape[0], tup_b)
                y_acc = y_acc.at[tok_mx].add(y.astype(mx.float32) * wt_mx[:, None])

            mx.eval(y_acc)

        if to_cache_eids:
            self._insert_np_batch_into_slab(to_cache_eids, to_cache_res)
        if cold_eids:
            mx.clear_cache()

        return y_acc.astype(orig_dtype)

    def _route_coord_probs(self, logits: mx.array) -> tuple[mx.array, mx.array]:
        if self.adaptive_k:
            return _adaptive_coord_probs(
                logits,
                coord_top_p=self.coord_top_p,
                coord_min_k=self.coord_min_k,
                coord_max_k=self.coord_max_k,
            )
        p_full = mx.softmax(logits.astype(mx.float32), axis=-1)
        conf = mx.max(p_full, axis=-1)
        if self.top_k < self.num_experts:
            top_idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
            top_logits = mx.take_along_axis(logits, top_idx, axis=-1)
            top_probs = mx.softmax(top_logits, axis=-1)
            one_hot = mx.arange(self.num_experts, dtype=top_idx.dtype) == top_idx[..., None]
            probs = mx.sum(top_probs[..., None] * one_hot.astype(mx.float32), axis=-2)
        else:
            probs = p_full
        return probs, conf

    def _coord_weights_batched(
        self, route_in: mx.array, *, skip_factorial_when_confident: bool = True
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Compute `(probs, w_linked, conf)` for 1+4 with threshold-gated 4! early-exit.

        When `conf_direct >= loop_threshold`, the direct +1 Knowledge -> 4 Pillars connection
        already satisfies the threshold, so `perm_gate` (4! = 24 pathways) is skipped completely!
        """
        if self.factorial_routing and self.perm_gate is not None and self.link_mix_gate is not None:
            P = self.num_experts
            base_logits = self.gate(route_in).astype(mx.float32)
            probs_d, conf_d = self._route_coord_probs(base_logits)
            link_mix = mx.sigmoid(self.link_mix_gate(route_in).astype(mx.float32))
            w_direct = probs_d * self._indep_gain + link_mix * (probs_d @ self._static_link_off)  # type: ignore[operator]

            if skip_factorial_when_confident:
                need_fact = conf_d < self.loop_threshold
                lead_shape = route_in.shape[:-1]
                T_tot = int(np.prod(lead_shape)) if lead_shape else 1
                mx.eval(need_fact)
                need_idx_np = np.flatnonzero(np.asarray(need_fact.reshape(T_tot)))
                n_need = int(need_idx_np.size)
                self.factorial_skipped += T_tot - n_need
                self.factorial_triggered += n_need
                if n_need == 0:
                    # 100% of tokens met threshold via direct +1 -> 4 connection; skip 4! completely!
                    return probs_d, w_direct, conf_d
                if n_need < T_tot:
                    # Execute 4! ONLY on the subset of tokens below loop_threshold
                    idx_mx = mx.array(need_idx_np.astype(np.int32), dtype=mx.int32)
                    r_sub = route_in.reshape(T_tot, route_in.shape[-1])[idx_mx]
                    b_sub = base_logits.reshape(T_tot, P)[idx_mx]
                    lm_sub = link_mix.reshape(T_tot, 1)[idx_mx]
                    q_sub = mx.softmax(self.perm_gate(r_sub).astype(mx.float32), axis=-1)
                    logits_f = b_sub + 0.5 * (q_sub @ self._perm_prios)  # type: ignore[operator]
                    probs_f, conf_f = self._route_coord_probs(logits_f)
                    dyn_adj = (q_sub @ self._perm_adj_flat).reshape(n_need, P, P)  # type: ignore[operator]
                    link_off_f = self._static_link_off + self._fact_beta * dyn_adj  # type: ignore[operator]
                    w_fact = probs_f * self._indep_gain + lm_sub * mx.sum(  # type: ignore[operator]
                        probs_f[..., :, None] * link_off_f, axis=-2
                    )
                    probs_out = probs_d.reshape(T_tot, P)
                    w_out = w_direct.reshape(T_tot, P)
                    conf_out = conf_d.reshape(T_tot)
                    probs_out[idx_mx] = probs_f
                    w_out[idx_mx] = w_fact
                    conf_out[idx_mx] = conf_f
                    return (
                        probs_out.reshape(*lead_shape, P),
                        w_out.reshape(*lead_shape, P),
                        conf_out.reshape(*lead_shape),
                    )

            q_perm = mx.softmax(self.perm_gate(route_in).astype(mx.float32), axis=-1)
            logits_f = base_logits + 0.5 * (q_perm @ self._perm_prios)  # type: ignore[operator]
            probs_f, conf_f = self._route_coord_probs(logits_f)
            dyn_adj = (q_perm @ self._perm_adj_flat).reshape(*q_perm.shape[:-1], P, P)  # type: ignore[operator]
            link_off_f = self._static_link_off + self._fact_beta * dyn_adj  # type: ignore[operator]
            w_fact = probs_f * self._indep_gain + link_mix * mx.sum(  # type: ignore[operator]
                probs_f[..., :, None] * link_off_f, axis=-2
            )
            return probs_f, w_fact, conf_f

        logits = self.gate(route_in)
        probs, conf = self._route_coord_probs(logits)
        w_linked = (probs @ self._link_mat) if self._link_mat is not None else probs
        return probs, w_linked, conf

    def run_independent_pillar(
        self,
        pillar_idx: int,
        x: mx.array,
        *,
        include_knowledge: bool = True,
    ) -> mx.array:
        """Execute a single specialist pillar independently (zero inter-pillar coupling).

        Supports both 1-token `(1, 1, D)` and batched `(B, L, D)` inputs so every pillar
        can operate standalone alongside its 4!-way interconnected mode.
        """
        p = int(pillar_idx)
        if not (0 <= p < self.num_experts):
            raise ValueError(f"pillar_idx={p} out of range [0, {self.num_experts - 1}]")
        orig_dtype = x.dtype
        B, L, D = x.shape
        self._ensure_loaded([p], into_slab=True)
        slot = self.eid_to_slot[p]
        gain = float(self._indep_gain[p].item()) if self._indep_gain is not None else 1.0
        if B == 1 and L == 1:
            y_p = self._fused_call(
                x.reshape(D).astype(mx.float16),
                mx.array([slot], dtype=mx.int32),
                mx.array([gain], dtype=mx.float32),
                self._slabs,
            ).reshape(1, 1, D).astype(mx.float32)
        else:
            tup_b = tuple(t[slot : slot + 1] for t in self._slabs)  # type: ignore[index]
            y_p = (
                self._prefill_expert(x.reshape(B * L, D).astype(mx.float16), B * L, tup_b)
                .reshape(B, L, D)
                .astype(mx.float32)
                * gain
            )
        if include_knowledge and self.shared_expert is not None:
            y_p = y_p + self._compute_shared(x).astype(mx.float32)
        return y_p.astype(orig_dtype)

    def _run_1plus4_coord_1tok_gpu(self, x: mx.array, k_out: mx.array) -> mx.array:
        """Zero-sync GPU 1+4 coordinated adaptive (1..4) 4!-factorial interlinked iterative loop."""
        D = x.shape[-1]
        x_f32 = x.astype(mx.float32)
        k_f32 = k_out.astype(mx.float32)
        all_raw_slots = self._gpu_lut
        in_slab = all_raw_slots >= 0
        safe_slots = mx.where(in_slab, all_raw_slots, 0)

        x_cur = x_f32
        y_routed = mx.zeros((D,), dtype=mx.float32)
        needed = mx.zeros((self.num_experts,), dtype=mx.bool_)
        still_looping = mx.array(True, dtype=mx.bool_)
        link_arg = self._link_mat if self._link_mat is not None else self._eye_link
        if self._compiled_coord is not None and (
            float(self.coord_top_p) != self._compiled_coord_tp
            or float(self.loop_threshold) != self._compiled_coord_thresh
        ):
            self._compiled_coord_tp = float(self.coord_top_p)
            self._compiled_coord_thresh = float(self.loop_threshold)
            self._compiled_coord = _get_compiled_coord_router(
                self.num_experts,
                self.adaptive_k,
                self.top_k,
                self.coord_top_p,
                self.coord_min_k,
                self.coord_max_k,
                self.interlinked,
            )
            if self.factorial_routing:
                self._compiled_fact_coord = _get_compiled_factorial_coord_router(
                    self.num_experts,
                    self.adaptive_k,
                    self.top_k,
                    self.coord_top_p,
                    self.coord_min_k,
                    self.coord_max_k,
                    self.loop_threshold,
                )
        coord_fn = self._compiled_coord
        fact_fn = self._compiled_fact_coord if self.factorial_routing else None

        for r in range(self.max_loops):
            route_in = x_cur + k_f32
            if fact_fn is not None and self.perm_gate is not None and self.link_mix_gate is not None:
                base_l = self.gate(route_in)[0, 0]
                perm_l = self.perm_gate(route_in)[0, 0]
                lm_s = self.link_mix_gate(route_in)[0, 0, 0]
                w_linked, conf = fact_fn(
                    base_l, perm_l, lm_s,
                    self._perm_prios, self._perm_adj_flat, self._static_link_off,
                    self._indep_gain, self._fact_beta,
                )
            elif coord_fn is not None:
                logits = self.gate(route_in)[0, 0]
                w_linked, conf = coord_fn(logits, link_arg)
            else:
                _, w_linked, conf = self._coord_weights_batched(route_in)
                w_linked = w_linked[0, 0]
                conf = conf[0, 0]
            step_gain = self._loop_scales_py[r]
            if r == 0:
                w_run = w_linked
                needed = mx.abs(w_run) > 1e-7
                y_step = self._fused_call(
                    x_cur.reshape(D).astype(mx.float16), safe_slots, w_run, self._slabs
                ).astype(mx.float32)
                y_routed = step_gain * y_step
                still_looping = conf < self.loop_threshold
            else:
                # Hardware zero-weight skip in Metal kernels exits immediately when still_looping is False!
                w_run = mx.where(still_looping, w_linked, mx.array(0.0, dtype=mx.float32))
                needed = needed | (mx.abs(w_run) > 1e-7)
                y_step = self._fused_call(
                    x_cur.reshape(D).astype(mx.float16), safe_slots, w_run, self._slabs
                ).astype(mx.float32)
                y_delta = mx.where(still_looping, step_gain * y_step, mx.array(0.0, dtype=mx.float32))
                y_routed = y_routed + y_delta
                step_norm = mx.sqrt(mx.sum(y_delta * y_delta) + 1e-12)
                tot_norm = mx.sqrt(mx.sum(y_routed * y_routed) + 1e-12)
                converged = (step_norm / tot_norm) < self.loop_tol
                still_looping = still_looping & (conf < self.loop_threshold) & (~converged)

            if r + 1 < self.max_loops:
                x_cur = x_f32 + self._loop_feedback_val * y_routed.reshape(1, 1, D)

        self._spec_record = (
            self._all_pillar_idx,
            needed,
            needed & (~in_slab),
            mx.zeros((self.num_experts,), dtype=mx.bool_),
        )
        return (y_routed.reshape(1, 1, D) + k_f32).astype(x.dtype)

    def _run_1plus4_coord_1tok_sync(self, x: mx.array, k_out: mx.array) -> mx.array:
        """Exact early-exit 1+4 coordinated adaptive (1..4) interlinked iterative loop."""
        D = x.shape[-1]
        x_f32 = x.astype(mx.float32)
        k_f32 = k_out.astype(mx.float32)
        x_cur = x_f32
        y_routed = mx.zeros((D,), dtype=mx.float32)
        self.coord_tokens += 1

        for r in range(self.max_loops):
            probs_b, w_linked_b, conf_b = self._coord_weights_batched(x_cur + k_f32)
            probs = probs_b[0, 0]
            w_linked = w_linked_b[0, 0]
            conf = conf_b[0, 0]
            mx.eval(probs, conf, w_linked)
            conf_val = float(conf.item())
            p_list = [float(v) for v in probs.tolist()]
            wl_list = [float(v) for v in w_linked.tolist()]
            self.coord_loops_total += 1
            self.coord_active_pillars_total += sum(1 for v in p_list if v > 1e-7)

            eids = [p for p, wv in enumerate(wl_list) if abs(wv) > 1e-7]
            w_sel = [wl_list[p] for p in eids]
            if not eids:
                break
            y_step = self._run_1tok_sync(x_cur.reshape(D).astype(mx.float16), eids, w_sel).astype(mx.float32)
            step_gain = self._loop_scales_py[r]
            y_delta = step_gain * y_step
            if r == 0:
                y_routed = y_delta
            else:
                y_routed = y_routed + y_delta
                step_norm = mx.sqrt(mx.sum(y_delta * y_delta) + 1e-12)
                tot_norm = mx.sqrt(mx.sum(y_routed * y_routed) + 1e-12)
                mx.eval(step_norm, tot_norm)
                if float(step_norm.item()) / float(tot_norm.item()) < self.loop_tol:
                    break

            if conf_val >= self.loop_threshold or r + 1 >= self.max_loops:
                break
            x_cur = x_f32 + self._loop_feedback_val * y_routed.reshape(1, 1, D)

        return (y_routed.reshape(1, 1, D) + k_f32).astype(x.dtype)

    def _run_1plus4_coord_prefill(self, routed_x: mx.array, k_routed: mx.array) -> mx.array:
        """Batched prefill 1+4 coordinated adaptive (1..4) interlinked iterative loop (zero-copy tiled)."""
        B, L_r, D = routed_x.shape
        T = B * L_r
        P = self.num_experts
        x_f32 = routed_x.astype(mx.float32)
        k_f32 = k_routed.astype(mx.float32)
        x_cur = x_f32
        y_routed = mx.zeros((B, L_r, D), dtype=mx.float32)
        active_mask: mx.array | None = None
        all_idx = mx.broadcast_to(self._all_pillar_idx[None, :], (T, P))

        # Ensure all compact 1+4 pillars are resident once -> zero Python token-grouping overhead in loops!
        if P <= 8 and (self._slabs is None or len(self.eid_to_slot) < P):
            self._ensure_loaded(list(range(P)), into_slab=True)
        all_resident = self._slabs is not None and len(self.eid_to_slot) >= P

        for r in range(self.max_loops):
            probs, w_linked, conf = self._coord_weights_batched(x_cur + k_f32)
            if r > 0:
                assert active_mask is not None
                w_linked = mx.where(active_mask[..., None], w_linked, mx.array(0.0, dtype=mx.float32))

            if all_resident:
                x_flat_f16 = x_cur.reshape(T, D).astype(mx.float16)
                w_flat = w_linked.reshape(T, P)
                if r > 0:
                    assert active_mask is not None
                    act_flat = active_mask.reshape(T)
                    mx.eval(act_flat)
                    act_idx_np = np.flatnonzero(np.asarray(act_flat))
                    if act_idx_np.size == 0:
                        break
                    if act_idx_np.size < T:
                        act_idx_mx = mx.array(act_idx_np.astype(np.int32), dtype=mx.int32)
                        x_sub = x_flat_f16[act_idx_mx]
                        w_sub = w_flat[act_idx_mx]
                        y_sub = mx.zeros((act_idx_np.size, D), dtype=mx.float32)
                        for p in range(P):
                            s = self.eid_to_slot[p]
                            tup_b = tuple(t[s : s + 1] for t in self._slabs)
                            yp = self._prefill_expert(x_sub, int(act_idx_np.size), tup_b)
                            y_sub = y_sub + yp.astype(mx.float32) * w_sub[:, p : p + 1]
                        y_step_flat = mx.zeros((T, D), dtype=mx.float32)
                        y_step_flat = y_step_flat.at[act_idx_mx].add(y_sub)
                        y_step = y_step_flat.reshape(B, L_r, D)
                    else:
                        y_step_flat = mx.zeros((T, D), dtype=mx.float32)
                        for p in range(P):
                            s = self.eid_to_slot[p]
                            tup_b = tuple(t[s : s + 1] for t in self._slabs)
                            yp = self._prefill_expert(x_flat_f16, T, tup_b)
                            y_step_flat = y_step_flat + yp.astype(mx.float32) * w_flat[:, p : p + 1]
                        y_step = y_step_flat.reshape(B, L_r, D)
                else:
                    y_step_flat = mx.zeros((T, D), dtype=mx.float32)
                    for p in range(P):
                        s = self.eid_to_slot[p]
                        tup_b = tuple(t[s : s + 1] for t in self._slabs)
                        yp = self._prefill_expert(x_flat_f16, T, tup_b)
                        y_step_flat = y_step_flat + yp.astype(mx.float32) * w_flat[:, p : p + 1]
                    y_step = y_step_flat.reshape(B, L_r, D)
            else:
                y_step = self.forward_routed(
                    x_cur.reshape(T, D), all_idx, w_linked.reshape(T, P)
                ).reshape(B, L_r, D).astype(mx.float32)

            step_gain = self._loop_scales_py[r]
            y_delta = step_gain * y_step
            if r == 0:
                y_routed = y_delta
                active_mask = conf < self.loop_threshold
            else:
                assert active_mask is not None
                y_delta = mx.where(active_mask[..., None], y_delta, mx.array(0.0, dtype=mx.float32))
                y_routed = y_routed + y_delta
                step_norm = mx.sqrt(mx.sum(y_delta * y_delta, axis=-1) + 1e-12)
                tot_norm = mx.sqrt(mx.sum(y_routed * y_routed, axis=-1) + 1e-12)
                converged = (step_norm / tot_norm) < self.loop_tol
                active_mask = active_mask & (conf < self.loop_threshold) & (~converged)

            if r + 1 >= self.max_loops:
                break
            any_act = mx.any(active_mask)
            mx.eval(any_act)
            if not bool(any_act.item()):
                break
            x_cur = x_f32 + self._loop_feedback_val * y_routed

        return y_routed

    def __call__(self, x: mx.array) -> mx.array:
        orig_dtype = x.dtype
        B, L, D = x.shape

        # Knowledge-First Hierarchical Routing (+1 Knowledge coordinates 1..4 interlinked pillars)
        if self.knowledge_first and self.shared_expert is not None:
            k_out = self._compute_shared(x)
            if self._brahma_state is not None:
                k_out = self._brahma_state.apply_pre_knowledge(self._brahma_comp_pos, x, k_out)
            if B == 1 and L == 1:
                if self.knowledge_first_token and self._decode_step == 0:
                    self._decode_step = 1
                    if self._spec_active:
                        self._spec_record = self._zero_spec_record
                    out_1 = k_out.astype(orig_dtype)
                    if self._brahma_state is not None:
                        out_1 = self._brahma_state.apply_post_layer(self._brahma_comp_pos, out_1).astype(orig_dtype)
                    return out_1
                self._decode_step += 1
                if getattr(self, "_coord_loop_active", False):
                    if self._spec_active and self._slabs is not None:
                        out_1 = self._run_1plus4_coord_1tok_gpu(x, k_out)
                    else:
                        out_1 = self._run_1plus4_coord_1tok_sync(x, k_out)
                    if self._brahma_state is not None:
                        out_1 = self._brahma_state.apply_post_layer(self._brahma_comp_pos, out_1).astype(orig_dtype)
                    return out_1

                logits = self.gate((x + k_out).astype(mx.float32))
                if self._spec_active and self._slabs is not None:
                    idx_s, safe_slots, w_norm, keep, missed, dropped = self._select_decode_experts_gpu(logits[0, 0])
                    self._spec_record = (idx_s, keep, missed, dropped)
                    x_1d = x.reshape(D).astype(mx.float16)
                    y = self._fused_call(x_1d, safe_slots, w_norm, self._slabs)
                    out_1 = (y.reshape(1, 1, D).astype(orig_dtype) + k_out).astype(orig_dtype)
                    if self._brahma_state is not None:
                        out_1 = self._brahma_state.apply_post_layer(self._brahma_comp_pos, out_1).astype(orig_dtype)
                    return out_1

                eids, w_list = self._select_decode_experts(logits[0, 0])
                x_1d = x.reshape(D).astype(mx.float16)
                y = self._run_1tok_sync(x_1d, eids, w_list)
                out_1 = (y.reshape(1, 1, D).astype(orig_dtype) + k_out).astype(orig_dtype)
                if self._brahma_state is not None:
                    out_1 = self._brahma_state.apply_post_layer(self._brahma_comp_pos, out_1).astype(orig_dtype)
                return out_1

            first_chunk = self._decode_step == 0
            self._decode_step += L
            start = int(self.knowledge_first_token and first_chunk)
            if start == L:
                out_p = k_out.astype(orig_dtype)
                if self._brahma_state is not None:
                    out_p = self._brahma_state.apply_post_layer(self._brahma_comp_pos, out_p).astype(orig_dtype)
                return out_p
            routed_x = x[:, start:, :]
            k_routed = k_out[:, start:, :]
            if getattr(self, "_coord_loop_active", False):
                y_routed = self._run_1plus4_coord_prefill(routed_x, k_routed)
            else:
                logits = self.gate((routed_x + k_routed).astype(mx.float32))
                idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
                w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
                T = B * (L - start)
                y_routed = self.forward_routed(
                    routed_x.reshape(T, D), idx.reshape(T, self.top_k), w.reshape(T, self.top_k)
                ).reshape(B, L - start, D)
            if start:
                y_routed = mx.concatenate([mx.zeros_like(k_out[:, :1, :]), y_routed], axis=1)
            out_p = (y_routed + k_out).astype(orig_dtype)
            if self._brahma_state is not None:
                out_p = self._brahma_state.apply_post_layer(self._brahma_comp_pos, out_p).astype(orig_dtype)
            return out_p

        logits = self.gate(x.astype(mx.float32))

        if B == 1 and L == 1:
            # FAST ZERO-SYNC SPECULATIVE GPU PATH (0 per-layer mx.eval!)
            if self._spec_active and self._slabs is not None:
                idx_s, safe_slots, w_norm, keep, missed, dropped = self._select_decode_experts_gpu(logits[0, 0])
                self._spec_record = (idx_s, keep, missed, dropped)
                x_1d = x.reshape(D).astype(mx.float16)
                y = self._fused_call(x_1d, safe_slots, w_norm, self._slabs)
                return self._add_shared(y.reshape(1, 1, D).astype(orig_dtype), x)

            # SYNCHRONOUS EXACT PATH (used during cold warmup or after speculative rollback)
            eids, w_list = self._select_decode_experts(logits[0, 0])
            x_1d = x.reshape(D).astype(mx.float16)
            y = self._run_1tok_sync(x_1d, eids, w_list)
            return self._add_shared(y.reshape(1, 1, D).astype(orig_dtype), x)

        # Prefill path: delegate to OOM-safe warmth-seeding forward_routed()
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        T = B * L
        y_routed = self.forward_routed(
            x.reshape(T, D), idx.reshape(T, self.top_k), w.reshape(T, self.top_k)
        ).reshape(B, L, D)
        return self._add_shared(y_routed, x)


class FastSlab4P1MoE(FastSlab2P1MoE):
    """2-launch fused Metal MoE for Custom 4+1-bit (16:32, 3.0 bpw)."""

    def _fused_call(self, x_1d, slot_ids, weights, tensors):
        gm, gv, gs, um, uv, us, dm, dv, ds = tensors
        return q4p1_fused_moe_forward(x_1d, slot_ids, weights, gm, gv, gs, um, uv, us, dm, dv, ds)

    def _bmv_call(self, x_sel, m, v, s):
        return q4p1_batched_matvec(x_sel, m, v, s)

    def _prefill_expert(self, x_sel, n_sel: int, tup_b):
        gm, gv, gs, um, uv, us, dm, dv, ds = tup_b
        return q4p1_prefill_mlp(x_sel, gm, gv, gs, um, uv, us, dm, dv, ds)


class _SynthesizedSharedExpert(nn.Module):
    """SwiGLU +1 Knowledge Pillar attached when a base MoE architecture has no native `shared_expert`."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def _attach_synthesized_shared_experts(model: nn.Module, dense_weights: dict[str, mx.array]) -> int:
    """Instantiate `mlp.shared_expert` (and optional `shared_expert_gate`) on layers that carry synthesized +1 weights."""
    layers = model.layers if hasattr(model, "layers") else model.model.layers
    # Discover per-layer key prefix for shared_expert.gate_proj.weight
    by_layer: dict[int, tuple[str, mx.array]] = {}
    for k, v in dense_weights.items():
        if k.endswith(".mlp.shared_expert.gate_proj.weight"):
            marker = "layers."
            idx = k.find(marker)
            if idx < 0:
                continue
            rest = k[idx + len(marker) :]
            lid_str = rest.split(".", 1)[0]
            if lid_str.isdigit():
                by_layer[int(lid_str)] = (k[: idx + len(marker)], v)
    attached = 0
    for lid, (prefix, g_w) in by_layer.items():
        if not (0 <= lid < len(layers)):
            continue
        mlp = getattr(layers[lid], "mlp", None)
        if mlp is None:
            continue
        if getattr(mlp, "shared_expert", None) is None:
            down_key = f"{prefix}{lid}.mlp.shared_expert.down_proj.weight"
            d_ff = int(g_w.shape[0])
            d_model = int(dense_weights[down_key].shape[0]) if down_key in dense_weights else int(g_w.shape[1])
            mlp.shared_expert = _SynthesizedSharedExpert(d_model, d_ff)
            attached += 1
        gate_key = f"{prefix}{lid}.mlp.shared_expert_gate.weight"
        if gate_key in dense_weights and getattr(mlp, "shared_expert_gate", None) is None:
            down_key = f"{prefix}{lid}.mlp.shared_expert.down_proj.weight"
            sg_w = dense_weights[gate_key]
            in_dim = int(dense_weights[down_key].shape[0]) if down_key in dense_weights else int(sg_w.shape[1])
            mlp.shared_expert_gate = nn.Linear(in_dim, int(sg_w.shape[0]), bias=False)
    return attached


class FastSlab16P1MoE(FastSlab2P1MoE):
    """2-launch fused Metal MoE for Custom 16+1-bit (16:32, 9.0 bpw, exact FP16 on kept weights)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._n_tensors = 6

    def _fused_call(self, x_1d, slot_ids, weights, tensors):
        gm, gv, um, uv, dm, dv = tensors
        return q16p1_fused_moe_forward(x_1d, slot_ids, weights, gm, gv, um, uv, dm, dv)

    def _prefill_expert(self, x_sel, n_sel: int, tup_b):
        gm, gv, um, uv, dm, dv = tup_b
        return q16p1_prefill_mlp(x_sel, gm, gv, um, uv, dm, dv)

    def _prefill_cached_batched(self, x_f16, eids, tok_by_eid, wt_by_eid) -> mx.array | None:
        # NVIDIA only: Metal keeps its fused per-expert kernels. NPLUS1_BATCH_PREFILL=0 turns it off.
        if q16p1_backend() != "mlx_gpu" or os.environ.get("NPLUS1_BATCH_PREFILL", "1") == "0":
            return None
        return q16p1_prefill_experts_mx(
            x_f16,
            [self.eid_to_slot[e] for e in eids],
            [tok_by_eid[e] for e in eids],
            [wt_by_eid[e] for e in eids],
            self._slabs,
        )


# ---------------------------------------------------------------------------
# Chunked Zero-Sync Speculative Decode (C-layer chunks, O(1) rollback!)
# ---------------------------------------------------------------------------

def _extract_cache_arg(args: tuple, kwargs: dict) -> Any:
    if "cache" in kwargs:
        return kwargs["cache"]
    if len(args) >= 2:
        return args[1]
    return None


class _ChunkController:
    """Coordinates C-layer zero-sync GPU speculation across consecutive decoder layers.

    Instead of 40 per-layer mx.eval() stalls (or a costly 40-layer full rollback on any miss),
    groups layers into small chunks (DEFAULT_ZERO_SYNC_CHUNK layers per sync).
    - On chunk hit (~88-98% of chunks): 5 layers execute in ONE pipelined Metal graph!
    - On chunk miss: restores ONLY those C layers' O(1) immutable cache pointers, batch-loads
      missing experts from SSD, and replays ONLY those C layers!
    """

    def __init__(self, moes: list[_BaseFastSlabMoE], chunk_size: int = DEFAULT_ZERO_SYNC_CHUNK):
        self.moes = moes
        self.chunk_size = max(1, int(chunk_size))
        self.enabled = True
        self.chunk_hits = 0
        self.chunk_rollbacks = 0
        self.chunk_attempts = 0
        # Per-chunk adaptive cooldown (avoids wasted rollbacks during cold start!)
        self._chunk_cooldown: dict[int, int] = {}
        # Per-chunk runtime state (transient during a single forward pass)
        self._in_chunk = False
        self._active_chunk_id = -1
        self._chunk_start_h: mx.array | None = None
        self._chunk_steps: list[tuple[Any, _BaseFastSlabMoE | None, tuple, dict, Any, Any]] = []
        self._chunk_moes: list[_BaseFastSlabMoE] = []
        self._replaying = False

    def reset_transient(self) -> None:
        """Release all per-chunk transient references (KV caches, activations, spec records)."""
        self._in_chunk = False
        self._active_chunk_id = -1
        self._chunk_start_h = None
        self._chunk_steps = []
        self._chunk_moes = []
        self._replaying = False
        for m in self.moes:
            m._spec_active = False
            m._spec_record = None


class _ChunkedDecoderLayer(nn.Module):
    """Transparent wrapper around a single DecoderLayer participating in chunked zero-sync decode."""

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        num_layers: int,
        moe: _BaseFastSlabMoE | None,
        ctrl: _ChunkController,
    ):
        super().__init__()
        # Store `inner` without leading underscore so model.parameters() visits all dense layer weights!
        self.inner = inner
        # Store metadata & back-references via object.__setattr__ so they NEVER enter the nn.Module dict
        # (prevents mlx_lm.generate.wired_limit's tree_reduce from double-counting MoE slabs!).
        object.__setattr__(self, "_layer_idx", int(layer_idx))
        object.__setattr__(self, "_num_layers", int(num_layers))
        object.__setattr__(self, "_moe", moe)
        object.__setattr__(self, "_ctrl", ctrl)
        object.__setattr__(self, "_is_chunk_start", (layer_idx % ctrl.chunk_size) == 0)
        object.__setattr__(
            self,
            "_is_chunk_end",
            (layer_idx % ctrl.chunk_size) == (ctrl.chunk_size - 1) or (layer_idx == num_layers - 1),
        )

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "inner" or "inner" not in self:
                raise
            return getattr(self["inner"], name)

    def parameters(self):
        return self.inner.parameters()

    def trainable_parameters(self):
        return self.inner.trainable_parameters()

    def eval(self):
        self.inner.eval()
        return self

    def __call__(self, h: mx.array, *args, **kwargs) -> mx.array:
        ctrl = self._ctrl
        moe = self._moe
        if moe is not None and moe.knowledge_first_token:
            # Read the cache before attention advances it. A fresh prompt, cached
            # continuation, and a replay must agree regardless of chunk length.
            cache = _extract_cache_arg(args, kwargs)
            if cache is None or cache.empty():
                moe._decode_step = 0
            elif moe._decode_step == 0:
                moe._decode_step = 1

        # Fast bypass during prefill (L > 1), replay, or when disabled
        if (
            not ctrl.enabled
            or ctrl._replaying
            or h.ndim != 3
            or h.shape[0] != 1
            or h.shape[1] != 1
        ):
            return self.inner(h, *args, **kwargs)

        # Start of chunk: engage zero-sync if all MoE slabs in this chunk are initialized and not cooling down
        if self._is_chunk_start:
            chunk_id = self._layer_idx // ctrl.chunk_size
            cd = ctrl._chunk_cooldown.get(chunk_id, 0)
            if cd > 0:
                ctrl._chunk_cooldown[chunk_id] = cd - 1
                ctrl._in_chunk = False
                ctrl._chunk_steps = []
                ctrl._chunk_start_h = None
                ctrl._chunk_moes = []
            else:
                chunk_end = min(self._layer_idx + ctrl.chunk_size, self._num_layers)
                chunk_moes = [m for m in ctrl.moes if self._layer_idx <= m.layer_idx < chunk_end]
                if chunk_moes and all(m._slabs is not None for m in chunk_moes):
                    ctrl._in_chunk = True
                    ctrl._active_chunk_id = chunk_id
                    ctrl._chunk_start_h = h
                    ctrl._chunk_steps = []
                    ctrl._chunk_moes = chunk_moes
                    for m in chunk_moes:
                        m._spec_active = True
                        m._spec_record = None
                else:
                    ctrl._in_chunk = False
                    ctrl._chunk_steps = []
                    ctrl._chunk_start_h = None
                    ctrl._chunk_moes = []

        if not ctrl._in_chunk:
            return self.inner(h, *args, **kwargs)

        # Inside an active speculative zero-sync chunk: snapshot only this layer's cache (O(1))
        c_arg = _extract_cache_arg(args, kwargs)
        c_snap = _snapshot_cache_item(c_arg)
        step_snap = moe._decode_step if moe is not None else 0
        ctrl._chunk_steps.append((self.inner, moe, args, kwargs, c_arg, c_snap, step_snap))
        h_out = self.inner(h, *args, **kwargs)

        if not self._is_chunk_end:
            return h_out

        # End of chunk: ONE mx.eval(h_out, any_miss) for all C layers!
        chunk_moes = ctrl._chunk_moes
        chunk_steps = ctrl._chunk_steps
        chunk_start_h = ctrl._chunk_start_h
        chunk_id = ctrl._active_chunk_id
        try:
            ctrl._in_chunk = False
            for m in chunk_moes:
                m._spec_active = False

            records = [m._spec_record for m in chunk_moes]
            if any(r is None for r in records):
                return h_out

            ctrl.chunk_attempts += 1
            layer_missed = mx.stack([mx.any(r[2]) for r in records], axis=0)  # (C,) bool — works with heterogeneous top_k
            any_miss = mx.any(layer_missed)
            any_drop = mx.any(mx.stack([mx.any(r[3]) for r in records], axis=0))
            mx.eval(h_out, any_miss, any_drop)

            if not bool(any_miss.item()):
                ctrl.chunk_hits += 1
                for m in chunk_moes:
                    m.decode_hits += m.min_k
                if bool(any_drop.item()):
                    _prefetch_dropped(chunk_moes, records)
                return h_out

            # Miss in this C-layer chunk: batch-load missing experts & replay ONLY these C layers!
            ctrl.chunk_rollbacks += 1
            mx.eval(layer_missed)
            layer_missed_np = np.asarray(layer_missed)
            missed_positions = [pos for pos in range(len(chunk_moes)) if bool(layer_missed_np[pos])]
            if missed_positions:
                eval_arrs = []
                for pos in missed_positions:
                    eval_arrs.append(records[pos][2])
                    eval_arrs.append(records[pos][0])
                mx.eval(*eval_arrs)
                for pos in missed_positions:
                    row_m = np.asarray(records[pos][2])
                    row_i = np.asarray(records[pos][0])
                    miss_eids = [int(row_i[j]) for j in range(row_m.shape[0]) if row_m[j]]
                    if miss_eids:
                        chunk_moes[pos]._ensure_loaded(miss_eids, into_slab=True)

            # Restore ONLY this chunk's cache snapshots & decode step counters (O(1) restore!)
            for _lyr, _m, _a, _kw, c_obj, c_sn, st_sn in chunk_steps:
                _restore_cache_item(c_obj, c_sn)
                if _m is not None:
                    _m._decode_step = st_sn

            # Replay ONLY these C layers (zero-sync if 1 layer missed, else exact sync!)
            n_miss_layers = len(missed_positions)
            if n_miss_layers >= 3:
                # Chunk is still cold (3+ layers missed in one step) -> brief 2-token sync warmup
                ctrl._chunk_cooldown[chunk_id] = 2
            h_rep = chunk_start_h
            if n_miss_layers == 1:
                # Fast zero-sync retry for single-layer miss (almost always 100% hit!)
                retry_snaps = [(_snapshot_cache_item(c_obj), (_m._decode_step if _m is not None else 0)) for _, _m, _, _, c_obj, _, _ in chunk_steps]
                for m in chunk_moes:
                    m._spec_active = True
                    m._spec_record = None
                try:
                    for lyr, _m, a, kw, _c, _sn, _st in chunk_steps:
                        h_rep = lyr(h_rep, *a, **kw)
                finally:
                    for m in chunk_moes:
                        m._spec_active = False
                recs2 = [m._spec_record for m in chunk_moes]
                if all(r is not None for r in recs2):
                    lm2 = mx.stack([mx.any(r[2]) for r in recs2], axis=0)
                    any_m2 = mx.any(lm2)
                    any_d2 = mx.any(mx.stack([mx.any(r[3]) for r in recs2], axis=0))
                    mx.eval(h_rep, any_m2, any_d2)
                    if not bool(any_m2.item()):
                        for m in chunk_moes:
                            m.decode_hits += m.min_k
                        if bool(any_d2.item()):
                            _prefetch_dropped(chunk_moes, recs2)
                        return h_rep
                # Rare cascading miss: restore and run exact sync replay for this chunk
                for (_lyr, _m, _a, _kw, c_obj, _sn, _st), (r_sn, r_st) in zip(chunk_steps, retry_snaps):
                    _restore_cache_item(c_obj, r_sn)
                    if _m is not None:
                        _m._decode_step = r_st

            ctrl._replaying = True
            try:
                h_rep = chunk_start_h
                for lyr, _m, a, kw, _c, _sn, _st in chunk_steps:
                    h_rep = lyr(h_rep, *a, **kw)
            finally:
                ctrl._replaying = False
            return h_rep
        finally:
            # Always drop transient references so KV caches & activations are never pinned across chunks/turns
            ctrl._in_chunk = False
            ctrl._chunk_steps = []
            ctrl._chunk_start_h = None
            ctrl._chunk_moes = []
            for m in chunk_moes:
                m._spec_active = False
                m._spec_record = None
            # h_out / h_rep has been evaluated: safe point to move finished prefetches into the slabs.
            for m in chunk_moes:
                m.drain_prefetched()


def _prefetch_dropped(chunk_moes: list[_BaseFastSlabMoE], records: list[tuple]) -> None:
    """Start background SSD reads for cold experts the GPU selector skipped this step."""
    arrs = [a for r in records for a in (r[0], r[3])]
    mx.eval(*arrs)
    for m, r in zip(chunk_moes, records):
        drop = np.asarray(r[3])
        if not drop.any():
            continue
        idx = np.asarray(r[0])
        eids = [int(idx[j]) for j in range(drop.shape[0]) if drop[j]]
        m.skipped_cold_experts += len(eids)
        m.prefetch_async(eids)


def install_chunked_zero_sync(
    model: nn.Module, moes: list[_BaseFastSlabMoE], chunk_size: int = DEFAULT_ZERO_SYNC_CHUNK
) -> _ChunkController:
    """Wrap model's decoder layers in C-layer zero-sync chunks (works across all mlx-lm MoEs)."""
    container = model.model if (hasattr(model, "model") and hasattr(model.model, "layers")) else model
    layers = container.layers
    moe_by_idx = {m.layer_idx: m for m in moes}
    ctrl = _ChunkController(moes, chunk_size=chunk_size)
    n_layers = len(layers)
    container.layers = [
        _ChunkedDecoderLayer(lyr, i, n_layers, moe_by_idx.get(i), ctrl)
        for i, lyr in enumerate(layers)
    ]
    object.__setattr__(model, "_zero_sync_ctrl", ctrl)
    return ctrl


# ---------------------------------------------------------------------------
# Universal Memory Guard & Model Loader
# ---------------------------------------------------------------------------

def _gpu_expert_bytes(store) -> int:
    """Exact Metal GPU slab bytes per expert (accounts for uint16->uint32 upcast in 8:32 mode)."""
    layout = getattr(store, "layout", None)
    slices = getattr(layout, "slices", None)
    if slices:
        total = 0
        for item in slices:
            shape, dt = item[3], item[4]
            itemsize = 4 if dt == np.dtype(np.uint16) else dt.itemsize
            total += int(np.prod(shape)) * itemsize
        if total > 0:
            return total
    return max(int(getattr(layout, "raw_bytes", 1)), 1)


def configure_dynamic_slab(moes, store, max_um_gb: float, model=None) -> tuple[int, int]:
    """Compute per-layer slab capacity from model size & RAM cap with Apple Metal Memory Guard.

    Automatically clamps max_um_gb so dense_bytes + allocated_slab_bytes stays safely <= 0.85 *
    Metal's max_recommended_working_set_size (leaving >=15% headroom for KV cache & activations and
    guaranteeing mlx_lm's wired_limit 0.90 warning never triggers).
    """
    effective_gb = float(max_um_gb)
    rec_bytes = 0
    dense_bytes = 0
    try:
        info = mx.device_info()
        rec_bytes = int(info.get("max_recommended_working_set_size", 0))
        if rec_bytes > 0:
            if model is not None:
                from mlx.utils import tree_reduce
                target = getattr(model, "inner", getattr(model, "_inner", model))
                dense_bytes = tree_reduce(
                    lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
                    target.parameters(),
                    0,
                )
            safe_budget_bytes = int(0.85 * rec_bytes) - dense_bytes
            safe_gb = max(2.0, safe_budget_bytes / (1024**3))
            if dense_bytes + int(safe_gb * (1024**3)) > int(0.88 * rec_bytes):
                safe_gb = max(0.25, (0.88 * rec_bytes - dense_bytes) / (1024**3))
            if effective_gb > safe_gb:
                print(
                    f"[Memory Guard] Clamping slab cap from {effective_gb:.1f} GB -> {safe_gb:.1f} GB "
                    f"(0.85 x Metal limit {rec_bytes / (1024**3):.1f} GB - dense {dense_bytes / (1024**3):.1f} GB)"
                )
                effective_gb = safe_gb
    except Exception:
        pass

    num_layers = max(len(moes), 1)
    expert_bytes = _gpu_expert_bytes(store)
    total_budget = int(effective_gb * (1024**3))
    if rec_bytes > 0:
        hard_slab_budget = max(0, int(0.88 * rec_bytes) - dense_bytes)
        if hard_slab_budget > 0:
            total_budget = min(total_budget, hard_slab_budget)

    # Water-filling per-layer budget using each layer's own store (so 4-pillar layers take 100%
    # residency first and leave remaining budget for any 256-expert escaped layers!).
    per_layer_eb = [_gpu_expert_bytes(getattr(m, "store", store)) for m in moes]
    remaining_budget = total_budget
    unassigned = list(range(len(moes)))
    layer_caps: dict[int, int] = {}
    while unassigned:
        fair_bytes = remaining_budget // len(unassigned)
        filled_any = False
        still_open = []
        for idx in unassigned:
            m_ne = int(getattr(moes[idx], "num_experts", 0) or 0)
            eb = max(per_layer_eb[idx], 1)
            full_bytes = m_ne * eb if m_ne > 0 else 0
            if m_ne > 0 and full_bytes <= fair_bytes:
                layer_caps[idx] = m_ne
                remaining_budget = max(0, remaining_budget - full_bytes)
                filled_any = True
            else:
                still_open.append(idx)
        if not filled_any:
            for idx in still_open:
                m_ne = int(getattr(moes[idx], "num_experts", 0) or 0)
                eb = max(per_layer_eb[idx], 1)
                cap = max(1, fair_bytes // eb)
                layer_caps[idx] = min(cap, m_ne) if m_ne > 0 else cap
            break
        unassigned = still_open

    staging_budget = min(int(0.10 * total_budget), 1024 * 1024 * 1024)
    flush_every_n = max(4, min(32, staging_budget // max(num_layers * expert_bytes, 1)))
    max_per_layer = 0
    for idx, m in enumerate(moes):
        m_cap = layer_caps.get(idx, max(1, total_budget // max(num_layers * expert_bytes, 1)))
        m.max_slab_experts = m_cap
        m.flush_pending_threshold = flush_every_n
        if m_cap > max_per_layer:
            max_per_layer = m_cap
        slab_m = getattr(m, "slab", m)
        slab_next = getattr(moes[idx + 1], "slab", moes[idx + 1]) if idx + 1 < len(moes) else None
        slab_prev = getattr(moes[idx - 1], "slab", moes[idx - 1]) if idx > 0 else None
        slab_m._next_ref = weakref.ref(slab_next) if slab_next is not None else None
        slab_m._prev_ref = weakref.ref(slab_prev) if slab_prev is not None else None
    if max_per_layer == 0:
        max_per_layer = max(1, total_budget // max(num_layers * expert_bytes, 1))
    return max_per_layer, flush_every_n


def _attach_lazy_vision_loader(
    model: nn.Module,
    dense_path: Path,
    vision_cls: type,
    vision_args: Any,
    q_cfg: dict[str, Any],
    keep_loaded: bool = False,
) -> None:
    """Attach dynamic on-demand `vision_tower` loader + `embed_inputs` hook (0 GB RAM when text-only)."""
    inner_model = model.model

    def load_vision_tower() -> nn.Module:
        if "vision_tower" in inner_model:
            return inner_model["vision_tower"]
        t0 = time.perf_counter()
        vt = vision_cls(vision_args)
        inner_model["vision_tower"] = vt
        vis_weights = load_vision_weights_from_safetensors(dense_path)
        if hasattr(model, "sanitize"):
            vis_weights = model.sanitize(vis_weights)
        vis_quant_prefixes = {k.rsplit(".scales", 1)[0] for k in vis_weights if k.endswith(".scales")}
        if vis_quant_prefixes:
            def _vis_q_pred(p, m):
                full_p = f"model.vision_tower.{p}" if p else "model.vision_tower"
                if full_p not in vis_quant_prefixes or not hasattr(m, "to_quantized"):
                    return False
                if isinstance(q_cfg.get(full_p), dict):
                    return q_cfg[full_p]
                return True
            nn.quantize(vt, group_size=q_cfg.get("group_size", 64), bits=q_cfg.get("bits", 4), class_predicate=_vis_q_pred)
        model.load_weights(list(vis_weights.items()), strict=False)
        mx.eval(vt.parameters())
        vt.eval()
        from mlx.utils import tree_reduce
        vt_bytes = tree_reduce(
            lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
            vt.parameters(),
            0,
        )
        print(f"[Lazy Vision] Dynamically loaded vision_tower ({vt_bytes / 1e9:.2f} GB) in {time.perf_counter() - t0:.2f}s")
        return vt

    def unload_vision_tower() -> None:
        if "vision_tower" in inner_model:
            del inner_model["vision_tower"]
            mx.clear_cache()

    object.__setattr__(model, "load_vision_tower", load_vision_tower)
    object.__setattr__(model, "unload_vision_tower", unload_vision_tower)

    # Ensure MRoPE position_state & make_cache keep working even after vision_tower is unloaded post-embed
    if hasattr(inner_model, "position_state") and hasattr(inner_model, "first_attention"):
        def _lazy_position_state(cache):
            if cache is None or cache[inner_model.first_attention] is None:
                return None
            fa_cache = cache[inner_model.first_attention]
            if hasattr(fa_cache, "caches"):
                return fa_cache[2] if len(fa_cache.caches) > 2 else None
            if "vision_tower" not in inner_model:
                return None
            return fa_cache[2]
        object.__setattr__(inner_model, "position_state", _lazy_position_state)

    if hasattr(model, "make_cache") and hasattr(inner_model, "first_attention"):
        orig_make_cache = model.make_cache

        def _lazy_make_cache():
            caches = orig_make_cache()
            if getattr(model, "_image_prompt", None) is not None and "vision_tower" not in inner_model:
                fa = inner_model.first_attention
                fa_c = caches[fa]
                if hasattr(fa_c, "caches") and len(fa_c.caches) == 2:
                    from mlx_lm.models.cache import ArraysCache, CacheList
                    caches[fa] = CacheList(*fa_c.caches, ArraysCache(1))
            return caches

        object.__setattr__(model, "make_cache", _lazy_make_cache)

    if hasattr(model, "embed_inputs"):
        orig_embed_inputs = model.embed_inputs

        def _lazy_embed_inputs(inputs: mx.array, *, pixel_values=None, **kwargs):
            if pixel_values is None:
                return orig_embed_inputs(inputs, pixel_values=None, **kwargs)
            was_loaded = "vision_tower" in inner_model
            if not was_loaded:
                load_vision_tower()
            try:
                h = orig_embed_inputs(inputs, pixel_values=pixel_values, **kwargs)
                mx.eval(h)
                return h
            finally:
                if not was_loaded and not keep_loaded:
                    unload_vision_tower()

        object.__setattr__(model, "embed_inputs", _lazy_embed_inputs)


def load_nplus1_model(
    model_dir: str | Path,
    mode: str = "2p1",
    top_p: float = 0.85,
    min_k: int = 4,
    io_threads: int = 8,
    *,
    entropy_pruning: bool = True,
    entropy_scale: float = 1.0,
    warmth_boost: float = 0.08,
    zero_sync: bool = True,
    dense_bits: int | None = None,
    load_vision: bool = False,
    min_load_k: int | None = None,
    loop_threshold: float | None = None,
    coord_top_p: float | None = None,
):
    """Load any converted nplus1-moe directory (dense_weights.safetensors + experts_*.bin)."""
    from .cuda_gated_delta import install as _install_cuda_gated_delta

    if _install_cuda_gated_delta():
        print("[CUDA] gated delta: custom kernel (replaces mlx-lm's per-token loop)", flush=True)
    model_dir = Path(model_dir)
    if mode == "16p1":
        matches = sorted(p for p in model_dir.glob("*16p1bit*.bin") if "escaped" not in p.name)
    elif mode == "4p1":
        matches = sorted(p for p in model_dir.glob("*4p1bit*.bin") if "escaped" not in p.name)
    else:
        matches = sorted(p for p in model_dir.glob("*2p1bit*.bin") if "escaped" not in p.name)
    if not matches:
        raise FileNotFoundError(
            f"No {mode} packfile found in {model_dir}. Run `python3 scripts/convert.py --bits {mode}` first (one-time conversion)."
        )
    pack_path = matches[0]

    cfg = json.loads((model_dir / "config.json").read_text())
    if cfg.get("model_type") == "deepseek_v4":
        from .deepseek4 import load_deepseek4_nplus1

        return load_deepseek4_nplus1(
            model_dir, mode=mode, top_p=top_p, min_k=min_k, io_threads=io_threads
        )
    tc = cfg.get("text_config", cfg)
    model_cls, args_cls = _get_classes(cfg)
    model = model_cls(args_cls.from_dict(cfg))

    # Optional escaped (uncompressed) MoE layers — e.g. final layer 39 kept at full 256 experts
    esc_cfg = cfg.get("nplus1_escape_layers") or {}
    esc_layers = [int(x) for x in esc_cfg.get("layers", [])]
    esc_set = set(esc_layers)
    esc_num_experts = int(esc_cfg.get("num_experts", tc["num_experts"]))
    esc_top_k = int(esc_cfg.get("top_k", tc.get("num_experts_per_tok", 8)))
    if esc_set:
        _layers_init = model.layers if hasattr(model, "layers") else model.model.layers
        _hidden = int(tc["hidden_size"])
        for i in esc_layers:
            if 0 <= i < len(_layers_init) and hasattr(_layers_init[i], "mlp") and hasattr(_layers_init[i].mlp, "gate"):
                _layers_init[i].mlp.gate = nn.Linear(_hidden, esc_num_experts, bias=False)
                _layers_init[i].mlp.top_k = esc_top_k

    # Defer vision_tower in text-only startup (0.00 GB RAM; dynamically loaded on demand if pixel_values arrive!)
    vision_cls = None
    vision_args = None
    if hasattr(model, "model") and "vision_tower" in model.model:
        vision_cls = type(model.model["vision_tower"])
        vision_args = getattr(getattr(model, "args", None), "vision", None)
        if not load_vision:
            del model.model["vision_tower"]

    q_cfg = cfg.get("quantization", tc.get("quantization", {"bits": 4, "group_size": 64}))
    dense_path = model_dir / "dense_weights.safetensors"
    dense_weights, ple_store = load_dense_with_ssd_ple(dense_path, skip_vision=not load_vision)
    if dense_weights is None:
        dense_weights = mx.load(str(dense_path))
        if not load_vision:
            dense_weights = {
                k: v
                for k, v in dense_weights.items()
                if not k.startswith(("model.visual.", "visual.", "model.vision_tower.", "vision_tower."))
            }
    if ple_store is None:
        ple_store = load_gguf_ple_store(model_dir, tc.get("ple_layer_ids"))
    if hasattr(model, "sanitize"):
        dense_weights = model.sanitize(dense_weights)

    # Attach synthesized +1 Knowledge Pillar submodules before quantize/load_weights for non-shared-expert architectures
    _attach_synthesized_shared_experts(model, dense_weights)

    quant_prefixes = {k.rsplit(".scales", 1)[0] for k in dense_weights if k.endswith(".scales")}

    def _quant_pred(p, m):
        if p not in quant_prefixes or not hasattr(m, "to_quantized"):
            return False
        if isinstance(q_cfg.get(p), dict):
            return q_cfg[p]
        if p.endswith("mlp.gate") or p.endswith("shared_expert_gate"):
            return {"group_size": 64, "bits": 8}
        return True

    if quant_prefixes:
        nn.quantize(model, group_size=q_cfg["group_size"], bits=q_cfg["bits"], class_predicate=_quant_pred)
    def _resolve_store_and_cls(fmt: str):
        if fmt == "16p1":
            return Q16P1SSDStore, FastSlab16P1MoE
        if fmt == "4p1":
            return Q4P1SSDStore, FastSlab4P1MoE
        return Q2P1SSDStore, FastSlab2P1MoE

    store_cls, cls = _resolve_store_and_cls(mode)
    store = store_cls(pack_path, nocache=True, io_threads=io_threads)
    esc_store = None
    esc_cls = cls
    if esc_set:
        esc_pack_name = esc_cfg.get("packfile")
        esc_pack_path = (model_dir / esc_pack_name) if esc_pack_name else None
        if esc_pack_path is None or not esc_pack_path.exists():
            raise FileNotFoundError(
                f"Escaped layer packfile missing in {model_dir}: expected {esc_pack_name}"
            )
        esc_mode = esc_cfg.get("bits")
        if not esc_mode and esc_pack_name:
            for cand in ("16p1", "4p1", "2p1"):
                if f"{cand}bit" in esc_pack_name:
                    esc_mode = cand
                    break
        esc_store_cls, esc_cls = _resolve_store_and_cls(str(esc_mode or mode))
        esc_store = esc_store_cls(esc_pack_path, nocache=True, io_threads=io_threads)

    num_experts = tc["num_experts"]
    if ple_store is not None:
        attach_ssd_ple(model, ple_store)

    if ple_store is not None or esc_store is not None:
        orig_close = store.close

        def _close_all():
            if ple_store is not None:
                ple_store.close()
            if esc_store is not None:
                esc_store.close()
            orig_close()

        store.close = _close_all

    model.load_weights(list(dense_weights.items()), strict=False)

    kf_cfg = cfg.get("nplus1_knowledge_first") or {}
    kf_enabled = bool(kf_cfg.get("enabled", False))
    kf_first_token = bool(kf_cfg.get("first_token_only", False))
    kf_adaptive_k = bool(kf_cfg.get("adaptive_k", False))
    kf_coord_top_p = float(coord_top_p) if coord_top_p is not None else float(kf_cfg.get("coord_top_p", 0.85))
    kf_coord_min_k = int(kf_cfg.get("coord_min_k", 1))
    kf_coord_max_k = int(kf_cfg.get("coord_max_k", num_experts))
    kf_interlinked = bool(kf_cfg.get("interlinked", False))
    kf_factorial = bool(kf_cfg.get("factorial_routing", False))
    kf_max_loops = int(kf_cfg.get("max_loops", 1))
    kf_loop_threshold = float(loop_threshold) if loop_threshold is not None else float(kf_cfg.get("loop_threshold", 0.75))
    kf_loop_tol = float(kf_cfg.get("loop_tol", 0.05))
    kf_cog_chunk = bool(kf_cfg.get("cognitive_chunking", False))
    kf_num_chunk_slots = int(kf_cfg.get("num_chunk_slots", 64))
    kf_energy_blocks = bool(kf_cfg.get("energy_blocks", False))
    kf_energy_stride = int(kf_cfg.get("energy_block_stride", 3))

    brahma_state: _BrahmaRuntimeState | None = None
    if kf_cog_chunk:
        from .pillar_compressor import CognitiveChunkBank, SubtleSystemController

        d_model_cfg = int(cfg.get("hidden_size", (cfg.get("text_config") or {}).get("hidden_size", 2048)))
        # Load 21 optional per-layer local CognitiveChunkBanks (21 local + 1 common master = 22 total)
        layer_banks: list[Any] = []
        lcb_prefix = "brahma.layer_chunk_banks."
        lcb_indices = sorted(
            {
                int(k[len(lcb_prefix) :].split(".", 1)[0])
                for k in dense_weights
                if k.startswith(lcb_prefix)
            }
        )
        for bi in lcb_indices:
            lb = CognitiveChunkBank(d_model=d_model_cfg, num_chunks=kf_num_chunk_slots)
            pfx = f"{lcb_prefix}{bi}."
            lb_w = [(k[len(pfx) :], v) for k, v in dense_weights.items() if k.startswith(pfx)]
            if lb_w:
                lb.load_weights(lb_w, strict=False)
            layer_banks.append(lb)
        mix_logits = dense_weights.get("brahma.layer_chunk_mix_logits")

        if kf_energy_blocks:
            ctrl = SubtleSystemController(d_model=d_model_cfg, num_chunks=kf_num_chunk_slots)
            ctrl_w = [
                (k[len("brahma.subtle_controller.") :], v)
                for k, v in dense_weights.items()
                if k.startswith("brahma.subtle_controller.")
            ]
            if ctrl_w:
                ctrl.load_weights(ctrl_w, strict=False)
            brahma_state = _BrahmaRuntimeState(
                subtle_controller=ctrl,
                layer_chunk_banks=layer_banks,
                layer_chunk_mix_logits=mix_logits,
                energy_stride=kf_energy_stride,
            )
        else:
            cb = CognitiveChunkBank(d_model=d_model_cfg, num_chunks=kf_num_chunk_slots)
            cb_w = [
                (k[len("brahma.chunk_bank.") :], v)
                for k, v in dense_weights.items()
                if k.startswith("brahma.chunk_bank.")
            ]
            if cb_w:
                cb.load_weights(cb_w, strict=False)
            brahma_state = _BrahmaRuntimeState(
                chunk_bank=cb,
                layer_chunk_banks=layer_banks,
                layer_chunk_mix_logits=mix_logits,
                energy_stride=kf_energy_stride,
            )
        model.brahma_state = brahma_state
        model.brahma_controller = brahma_state.subtle_controller

    layers = model.layers if hasattr(model, "layers") else model.model.layers
    moes = []
    comp_pos = 0
    esc_pos = 0
    missing_shared_warned = False
    for i, layer in enumerate(layers):
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "switch_mlp"):
            if i in esc_set and esc_store is not None:
                m = esc_cls(
                    layer.mlp,
                    i,
                    esc_num_experts,
                    esc_store,
                    top_p=top_p,
                    min_k=min_k,
                    entropy_pruning=entropy_pruning,
                    entropy_scale=entropy_scale,
                    warmth_boost=warmth_boost,
                    slot_base=esc_pos * esc_num_experts,
                )
                esc_pos += 1
            else:
                # For compact 4+1 checkpoints (<= 8 pillars, 100% resident in RAM), keep exact top-k
                # without cold-expert skipping unless the caller explicitly passed min_load_k.
                is_compact_pillars = int(num_experts) <= 8
                lp = _extract_layer_loop_params(dense_weights, i)
                m = cls(
                    layer.mlp,
                    i,
                    num_experts,
                    store,
                    top_p=top_p,
                    min_k=min_k,
                    entropy_pruning=entropy_pruning,
                    entropy_scale=entropy_scale,
                    warmth_boost=warmth_boost,
                    slot_base=comp_pos * num_experts,
                    knowledge_first=kf_enabled,
                    knowledge_first_token=kf_first_token,
                    min_load_k=(
                        min_load_k
                        if min_load_k is not None
                        else (max(1, min(int(min_k), int(layer.mlp.top_k))) if is_compact_pillars else None)
                    ),
                    adaptive_k=kf_adaptive_k,
                    coord_top_p=kf_coord_top_p,
                    coord_min_k=kf_coord_min_k,
                    coord_max_k=kf_coord_max_k,
                    interlinked=kf_interlinked,
                    max_loops=kf_max_loops,
                    loop_threshold=kf_loop_threshold,
                    loop_tol=kf_loop_tol,
                    pillar_link=lp["pillar_link"],
                    loop_scales=lp["loop_scales"],
                    loop_feedback=lp["loop_feedback"],
                    factorial_routing=kf_factorial or (lp["perm_gate_weight"] is not None),
                    perm_gate_weight=lp["perm_gate_weight"],
                    perm_rank_logits=lp["perm_rank_logits"],
                    indep_gate_logits=lp["indep_gate_logits"],
                    link_mix_gate_weight=lp["link_mix_gate_weight"],
                    factorial_strength=lp["factorial_strength"],
                    brahma_state=brahma_state,
                    brahma_comp_pos=comp_pos,
                )
                if kf_enabled and m.shared_expert is None and not missing_shared_warned:
                    print(
                        f"[1+4 Warning] nplus1_knowledge_first is enabled in {model_dir.name}, "
                        f"but layer {i} has no shared_expert (+1 Knowledge Pillar); falling back to gate(x)."
                    )
                    missing_shared_warned = True
                comp_pos += 1
            layer.mlp = m
            moes.append(m)

    # Optional on-the-fly dense core quantization (e.g. BF16 -> 8-bit or 4-bit, keeping router gates FP!)
    if dense_bits in (4, 8) and not quant_prefixes:
        def _dense_q_pred(p, m):
            if not hasattr(m, "to_quantized"):
                return False
            if (
                p.endswith("mlp.gate")
                or p.endswith("shared_expert_gate")
                or p.endswith("mlp.perm_gate")
                or p.endswith("mlp.link_mix_gate")
                or "vision_tower" in p
                or "brahma" in p
            ):
                return False
            w = getattr(m, "weight", None)
            if w is None or w.ndim < 2 or (w.shape[-1] % 64) != 0:
                return False
            return True

        nn.quantize(model, group_size=64, bits=int(dense_bits), class_predicate=_dense_q_pred)
        from mlx.utils import tree_reduce
        q_bytes = tree_reduce(
            lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
            model.parameters(),
            0,
        )
        print(f"[Dense Quant] Quantized dense core to {dense_bits}-bit (g64) -> {q_bytes / 1e9:.2f} GB in RAM")

    mx.eval(model.parameters())
    model.eval()

    if vision_cls is not None and vision_args is not None:
        _attach_lazy_vision_loader(
            model,
            dense_path,
            vision_cls,
            vision_args,
            q_cfg,
            keep_loaded=bool(load_vision),
        )

    if min_load_k is not None:
        for m in moes:
            m.set_min_load_k(min_load_k)

    if moes and (zero_sync or kf_first_token):
        ctrl = install_chunked_zero_sync(model, moes)
        ctrl.enabled = zero_sync

    tokenizer = load_tokenizer(model_dir)
    return model, tokenizer, store, moes, sum(m.num_experts for m in moes)
