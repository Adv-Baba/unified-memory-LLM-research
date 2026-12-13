"""Custom 2+1-bit (16:32 = 2.0 bpw, 8:32 = 1.5 bpw) Sorted Sparse Quantization + Fused Apple Metal Kernels.

Per 32-weight block (sorted by |w| to keep top K_active weights as True):
  - mask  : uint32 (4 B) -> 1 bit True/False per weight (False = 0 skipped completely in Metal via ctz!)
  - vals  : uint32 (4 B for 16:32) or uint16 (2 B for 8:32) -> packed 2-bit codes ONLY for True weights
  - scale : float16 per row + 4-entry symmetric LUT ([-1.42, -0.64, +0.64, +1.42] for 16:32)
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # Windows (Snapdragon X / Intel Windows)
    fcntl = None  # type: ignore[assignment]
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

MAGIC_2P1 = b"Q2P10001"
PAGE_SIZE = 4096
HEADER_SIZE = PAGE_SIZE
F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else 0
_O_RDONLY_BIN = os.O_RDONLY | getattr(os, "O_BINARY", 0)


def pread_exact(fd: int, size: int, offset: int, io_lock: threading.Lock | None = None) -> bytes:
    """Portable positioned read (os.pread on macOS/Linux; locked lseek+read on Windows/Snapdragon)."""
    if hasattr(os, "pread"):
        return os.pread(fd, size, offset)
    if io_lock is not None:
        with io_lock:
            os.lseek(fd, offset, os.SEEK_SET)
            return os.read(fd, size)
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, size)

LEVELS_16_32 = np.array([-1.42, -0.64, 0.64, 1.42], dtype=np.float32)
LEVELS_8_32 = np.array([-1.36, -0.76, 0.76, 1.36], dtype=np.float32)


def align_up(n: int, align: int = PAGE_SIZE) -> int:
    return (n + align - 1) // align * align


@dataclass
class StreamStats:
    ssd_reads: int = 0
    ssd_bytes_read: int = 0
    ssd_read_time_s: float = 0.0

    @property
    def effective_ssd_gbps(self) -> float:
        return (self.ssd_bytes_read / 1e9) / self.ssd_read_time_s if self.ssd_read_time_s > 0 else 0.0


# ---------------------------------------------------------------------------
# Custom Metal Kernels (2+1-bit)
# ---------------------------------------------------------------------------

_BATCHED_2P1_SRC = r"""
    const uint E = masks_shape[0];
    const uint M = masks_shape[1];
    const uint N_blk = masks_shape[2];
    const uint K = N_blk * 32;

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;
    const uint e         = threadgroup_position_in_grid.y;

    const uint m = tg_x * 8 + simd_id;
    if (e >= E || m >= M) return;

    float c0 = float(lut[0]), c1 = float(lut[1]), c2 = float(lut[2]), c3 = float(lut[3]);
    const device uint32_t* mask_row = masks + (e * M + m) * N_blk;
    const device uint32_t* val_row  = vals  + (e * M + m) * N_blk;
    const device half*     x_row    = x     + e * K;

    float acc = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        uint32_t mask = mask_row[b];
        uint32_t vpack = val_row[b];
        const uint k_base = b * 32;
        while (mask != 0u) {
            uint bit = ctz(mask);
            mask &= (mask - 1u);
            uint q = vpack & 3u;
            vpack >>= 2u;
            float w = (q == 0u) ? c0 : ((q == 1u) ? c1 : ((q == 2u) ? c2 : c3));
            acc += w * float(x_row[k_base + bit]);
        }
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) out[e * M + m] = half(acc * float(scales[e * M + m]));
"""

_FUSED_2P1_GATE_UP_SRC = r"""
    const uint E     = slot_ids_shape[0];
    const uint M     = g_masks_shape[1];
    const uint N_blk = g_masks_shape[2];

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;
    const uint e         = threadgroup_position_in_grid.y;

    const uint m = tg_x * 8 + simd_id;
    if (e >= E || m >= M) return;
    if (weights[e] == 0.0f) return;

    const uint slot = uint(slot_ids[e]);
    float lut_v[4] = { float(lut[0]), float(lut[1]), float(lut[2]), float(lut[3]) };

    const uint row_off = (slot * M + m) * N_blk;
    const device uint32_t* gm_row = g_masks + row_off;
    const device uint32_t* gv_row = g_vals  + row_off;
    const device uint32_t* um_row = u_masks + row_off;
    const device uint32_t* uv_row = u_vals  + row_off;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        const device half* xb = x + b * 32;
        uint32_t gm = gm_row[b], gv = gv_row[b];
        while (gm != 0u) {
            uint bit = ctz(gm); gm &= (gm - 1u);
            acc_g = metal::fma(lut_v[gv & 3u], float(xb[bit]), acc_g);
            gv >>= 2u;
        }
        uint32_t um = um_row[b], uv = uv_row[b];
        while (um != 0u) {
            uint bit = ctz(um); um &= (um - 1u);
            acc_u = metal::fma(lut_v[uv & 3u], float(xb[bit]), acc_u);
            uv >>= 2u;
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (simd_lane == 0) {
        float g = acc_g * float(g_scales[slot * M + m]);
        float u = acc_u * float(u_scales[slot * M + m]);
        act[e * M + m] = half((g / (1.0f + metal::exp(-g))) * u);
    }
"""

_FUSED_2P1_DOWN_SRC = r"""
    const uint E     = slot_ids_shape[0];
    const uint M     = d_masks_shape[1];
    const uint N_blk = d_masks_shape[2];
    const uint K_ff  = N_blk * 32;

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;

    const uint m = tg_x * 8 + simd_id;
    if (m >= M) return;

    float lut_v[4] = { float(lut[0]), float(lut[1]), float(lut[2]), float(lut[3]) };
    float total = 0.0f;

    for (uint e = 0; e < E; ++e) {
        const float w_e = weights[e];
        if (w_e == 0.0f) continue;
        const uint slot = uint(slot_ids[e]);
        const device uint32_t* dm_row = d_masks + (slot * M + m) * N_blk;
        const device uint32_t* dv_row = d_vals  + (slot * M + m) * N_blk;
        const device half*     a_row  = act     + e * K_ff;

        float acc = 0.0f;
        for (uint b = simd_lane; b < N_blk; b += 32) {
            uint32_t dm = dm_row[b], dv = dv_row[b];
            const device half* ab = a_row + b * 32;
            while (dm != 0u) {
                uint bit = ctz(dm); dm &= (dm - 1u);
                acc = metal::fma(lut_v[dv & 3u], float(ab[bit]), acc);
                dv >>= 2u;
            }
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) total = metal::fma(acc * float(d_scales[slot * M + m]), w_e, total);
    }
    if (simd_lane == 0) out[m] = half(total);
"""

_K2_BMV = _K2_GU = _K2_DN = None


def _get_2p1_kernels():
    global _K2_BMV, _K2_GU, _K2_DN
    if _K2_BMV is None:
        _K2_BMV = mx.fast.metal_kernel(
            name="nplus1_q2p1_batched_matvec",
            input_names=["x", "masks", "vals", "scales", "lut"],
            output_names=["out"],
            source=_BATCHED_2P1_SRC,
            ensure_row_contiguous=True,
        )
        _K2_GU = mx.fast.metal_kernel(
            name="nplus1_q2p1_fused_gate_up",
            input_names=["x", "slot_ids", "weights", "g_masks", "g_vals", "g_scales", "u_masks", "u_vals", "u_scales", "lut"],
            output_names=["act"],
            source=_FUSED_2P1_GATE_UP_SRC,
            ensure_row_contiguous=True,
        )
        _K2_DN = mx.fast.metal_kernel(
            name="nplus1_q2p1_fused_down",
            input_names=["act", "slot_ids", "weights", "d_masks", "d_vals", "d_scales", "lut"],
            output_names=["out"],
            source=_FUSED_2P1_DOWN_SRC,
            ensure_row_contiguous=True,
        )
    return _K2_BMV, _K2_GU, _K2_DN


def q2p1_batched_matvec(x: mx.array, masks: mx.array, vals: mx.array, scales: mx.array, lut: mx.array) -> mx.array:
    E, M, _ = masks.shape
    k_bmv, _, _ = _get_2p1_kernels()
    (out,) = k_bmv(
        inputs=[x.astype(mx.float16), masks, vals, scales.astype(mx.float16), lut.astype(mx.float16)],
        grid=(((M + 7) // 8) * 256, E, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(E, M)],
        output_dtypes=[mx.float16],
    )
    return out


def q2p1_fused_moe_forward(
    x: mx.array, slot_ids: mx.array, weights: mx.array,
    g_masks: mx.array, g_vals: mx.array, g_scales: mx.array,
    u_masks: mx.array, u_vals: mx.array, u_scales: mx.array,
    d_masks: mx.array, d_vals: mx.array, d_scales: mx.array,
    lut: mx.array,
) -> mx.array:
    E, d_ff, D = slot_ids.shape[0], g_masks.shape[1], d_masks.shape[1]
    _, k_gu, k_dn = _get_2p1_kernels()
    (act,) = k_gu(
        inputs=[x, slot_ids, weights, g_masks, g_vals, g_scales, u_masks, u_vals, u_scales, lut],
        grid=(((d_ff + 7) // 8) * 256, E, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(E, d_ff)],
        output_dtypes=[mx.float16],
    )
    (out,) = k_dn(
        inputs=[act, slot_ids, weights, d_masks, d_vals, d_scales, lut],
        grid=(((D + 7) // 8) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(D,)],
        output_dtypes=[mx.float16],
    )
    return out


def quantize_2p1bit_sorted(W: np.ndarray, k_active: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize W [M, K] (K % 32 == 0) into 1-bit True/False mask + 2-bit active values."""
    assert k_active in (8, 16)
    M, K = W.shape
    assert K % 32 == 0
    n_blk = K // 32

    W_blk = np.asarray(W, dtype=np.float32).reshape(M, n_blk, 32)
    top_idx = np.argpartition(-np.abs(W_blk), kth=k_active - 1, axis=-1)[..., :k_active]
    top_idx.sort(axis=-1)

    masks = np.bitwise_or.reduce(np.uint32(1) << top_idx.astype(np.uint32), axis=-1).astype(np.uint32)
    active_w = np.take_along_axis(W_blk, top_idx, axis=-1)

    row_rms = np.sqrt(np.mean(active_w * active_w, axis=(1, 2))) + 1e-8
    active_norm = active_w / row_rms[:, None, None]

    lut_f32 = LEVELS_16_32 if k_active == 16 else LEVELS_8_32
    q = np.argmin(np.abs(active_norm[..., None] - lut_f32[None, None, None, :]), axis=-1).astype(np.uint32)
    shifts = (np.arange(k_active, dtype=np.uint32) * 2)[None, None, :]
    packed = np.bitwise_or.reduce(q << shifts, axis=-1)

    vals_out = packed.astype(np.uint16) if k_active == 8 else packed.astype(np.uint32)
    return masks, vals_out, row_rms.astype(np.float16), lut_f32.astype(np.float16)


@dataclass(frozen=True)
class Q2P1PacketLayout:
    d_model: int
    d_ff: int
    k_active: int
    slices: tuple[tuple[str, int, int, tuple[int, ...], np.dtype], ...]
    raw_bytes: int
    aligned_bytes: int

    @staticmethod
    def build(d_model: int, d_ff: int, k_active: int = 16) -> "Q2P1PacketLayout":
        val_dt = np.dtype(np.uint16) if k_active == 8 else np.dtype(np.uint32)
        specs = [
            ("gate_mask",  (d_ff, d_model // 32), np.dtype(np.uint32)),
            ("gate_val",   (d_ff, d_model // 32), val_dt),
            ("gate_scale", (d_ff,),               np.dtype(np.float16)),
            ("up_mask",    (d_ff, d_model // 32), np.dtype(np.uint32)),
            ("up_val",     (d_ff, d_model // 32), val_dt),
            ("up_scale",   (d_ff,),               np.dtype(np.float16)),
            ("down_mask",  (d_model, d_ff // 32), np.dtype(np.uint32)),
            ("down_val",   (d_model, d_ff // 32), val_dt),
            ("down_scale", (d_model,),            np.dtype(np.float16)),
        ]
        slices, offset = [], 0
        for name, shape, dtype in specs:
            offset = align_up(offset, 16)
            nbytes = int(np.prod(shape)) * dtype.itemsize
            slices.append((name, offset, offset + nbytes, shape, dtype))
            offset += nbytes
        return Q2P1PacketLayout(d_model, d_ff, k_active, tuple(slices), offset, align_up(offset, PAGE_SIZE))


class Q2P1SSDStore:
    """4 KB-aligned pure-SSD reader for Custom 2+1-bit experts."""

    def __init__(self, packfile_path: str | Path, nocache: bool = True, io_threads: int = 8):
        self.path = Path(packfile_path)
        self.fd = os.open(str(self.path), _O_RDONLY_BIN)
        self._io_lock = threading.Lock()
        if nocache and fcntl is not None and F_NOCACHE:
            try:
                fcntl.fcntl(self.fd, F_NOCACHE, 1)
            except OSError:
                pass
        header = pread_exact(self.fd, HEADER_SIZE, 0, self._io_lock)
        magic, _ver, self.num_slots, self.d_model, self.d_ff, self.k_active, aligned_bytes = (
            struct.unpack("<8sIIIIII", header[:32])
        )
        assert magic == MAGIC_2P1, f"Bad 2+1-bit packfile magic: {magic!r}"
        self.layout = Q2P1PacketLayout.build(self.d_model, self.d_ff, self.k_active)
        assert self.layout.aligned_bytes == aligned_bytes
        self.lut = mx.array(np.frombuffer(header[64 : 64 + 8], dtype=np.float16).copy(), dtype=mx.float16)
        mx.eval(self.lut)
        self._pool = ThreadPoolExecutor(max_workers=io_threads) if io_threads > 1 else None
        self.stats = StreamStats()

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def reset_stats(self):
        self.stats = StreamStats()

    def _read_slot(self, slot: int) -> tuple[np.ndarray, ...]:
        offset = HEADER_SIZE + (slot % self.num_slots) * self.layout.aligned_bytes
        raw = pread_exact(self.fd, self.layout.aligned_bytes, offset, self._io_lock)
        mv = memoryview(raw)
        return tuple(
            np.frombuffer(mv[s:e], dtype=dt).reshape(sh)
            for (_n, s, e, sh, dt) in self.layout.slices
        )
