"""Custom 4+1-bit (16:32 = 3.0 bpw) Sorted Sparse Quantization + Fused Metal (M1-M6+) & Intel/Snapdragon CPU Kernels.

Per 32-weight block (sorted by |w| to keep top 16 weights as True, 50% False skipped):
  - mask  : uint32 (4 B) -> 1 bit True/False per weight (False = 0 skipped completely via ctz!)
  - vals  : uint64 (8 B) -> packed 16 x 4-bit codes (0..15) ONLY for True weights
  - scale : float16 per row -> dequantized in 1 FMA: w = (float(q) - 7.5f) * scale
"""

from __future__ import annotations

import ctypes
try:
    import fcntl
except ImportError:  # Windows (Snapdragon X Elite/Plus & Intel Windows)
    fcntl = None  # type: ignore[assignment]
import os
import platform
import shutil
import struct
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .q2p1 import F_NOCACHE, HEADER_SIZE, PAGE_SIZE, StreamStats, _O_RDONLY_BIN, align_up, pread_exact

MAGIC_4P1 = b"Q4P10001"

_BATCHED_4P1_SRC = r"""
    const uint E     = masks_shape[0];
    const uint M     = masks_shape[1];
    const uint N_blk = masks_shape[2];
    const uint K     = N_blk * 32;

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;
    const uint e         = threadgroup_position_in_grid.y;

    const uint m = tg_x * 8 + simd_id;
    if (e >= E || m >= M) return;

    const device uint32_t* mask_row = masks + (e * M + m) * N_blk;
    const device uint64_t* val_row  = vals  + (e * M + m) * N_blk;
    const device half*     x_row    = x     + e * K;

    float acc = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        uint32_t mask = mask_row[b];
        uint64_t vpack = val_row[b];
        const uint k_base = b * 32;
        while (mask != 0u) {
            uint bit = ctz(mask); mask &= (mask - 1u);
            uint q = uint(vpack & 15ull); vpack >>= 4ull;
            acc += (float(q) - 7.5f) * float(x_row[k_base + bit]);
        }
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) out[e * M + m] = half(acc * float(scales[e * M + m]));
"""

_FUSED_4P1_GATE_UP_SRC = r"""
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
    const uint row_off = (slot * M + m) * N_blk;
    const device uint32_t* gm_row = g_masks + row_off;
    const device uint64_t* gv_row = g_vals  + row_off;
    const device uint32_t* um_row = u_masks + row_off;
    const device uint64_t* uv_row = u_vals  + row_off;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        const device half* xb = x + b * 32;
        uint32_t gm = gm_row[b]; uint64_t gv64 = gv_row[b];
        uint32_t gv_lo = uint32_t(gv64), gv_hi = uint32_t(gv64 >> 32ull);
        uint bit;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(gm); gm &= (gm - 1u);
            acc_g = metal::fma(float(gv_lo & 15u) - 7.5f, float(xb[bit]), acc_g);
            gv_lo >>= 4u;
        }
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(gm); gm &= (gm - 1u);
            acc_g = metal::fma(float(gv_hi & 15u) - 7.5f, float(xb[bit]), acc_g);
            gv_hi >>= 4u;
        }
        uint32_t um = um_row[b]; uint64_t uv64 = uv_row[b];
        uint32_t uv_lo = uint32_t(uv64), uv_hi = uint32_t(uv64 >> 32ull);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(um); um &= (um - 1u);
            acc_u = metal::fma(float(uv_lo & 15u) - 7.5f, float(xb[bit]), acc_u);
            uv_lo >>= 4u;
        }
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(um); um &= (um - 1u);
            acc_u = metal::fma(float(uv_hi & 15u) - 7.5f, float(xb[bit]), acc_u);
            uv_hi >>= 4u;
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

_FUSED_4P1_DOWN_SRC = r"""
    const uint E     = slot_ids_shape[0];
    const uint M     = d_masks_shape[1];
    const uint N_blk = d_masks_shape[2];
    const uint K_ff  = N_blk * 32;

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;

    const uint m = tg_x * 8 + simd_id;
    if (m >= M) return;

    float total = 0.0f;
    for (uint e = 0; e < E; ++e) {
        const float w_e = weights[e];
        if (w_e == 0.0f) continue;
        const uint slot = uint(slot_ids[e]);
        const device uint32_t* dm_row = d_masks + (slot * M + m) * N_blk;
        const device uint64_t* dv_row = d_vals  + (slot * M + m) * N_blk;
        const device half*     a_row  = act     + e * K_ff;

        float acc = 0.0f;
        for (uint b = simd_lane; b < N_blk; b += 32) {
            uint32_t dm = dm_row[b]; uint64_t dv64 = dv_row[b];
            uint32_t dv_lo = uint32_t(dv64), dv_hi = uint32_t(dv64 >> 32ull);
            const device half* ab = a_row + b * 32;
            uint bit;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                bit = ctz(dm); dm &= (dm - 1u);
                acc = metal::fma(float(dv_lo & 15u) - 7.5f, float(ab[bit]), acc);
                dv_lo >>= 4u;
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                bit = ctz(dm); dm &= (dm - 1u);
                acc = metal::fma(float(dv_hi & 15u) - 7.5f, float(ab[bit]), acc);
                dv_hi >>= 4u;
            }
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) total = metal::fma(acc * float(d_scales[slot * M + m]), w_e, total);
    }
    if (simd_lane == 0) out[m] = half(total);
"""

_FUSED_4P1_GATE_UP_SRAM_SRC = r"""
    const uint E     = slot_ids_shape[0];
    const uint M     = g_masks_shape[1];
    const uint N_blk = g_masks_shape[2];
    const uint K_dim = N_blk * 32;

    const uint e = threadgroup_position_in_grid.y;
    if (e >= E || weights[e] == 0.0f) return;

    threadgroup half x_sh[K_SH];
    const uint tid = thread_position_in_threadgroup.x;
    for (uint i = tid; i < K_dim; i += 256) {
        x_sh[i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;
    const uint m         = tg_x * 8 + simd_id;
    if (m >= M) return;

    const uint slot = uint(slot_ids[e]);
    const uint row_off = (slot * M + m) * N_blk;
    const device uint32_t* gm_row = g_masks + row_off;
    const device uint64_t* gv_row = g_vals  + row_off;
    const device uint32_t* um_row = u_masks + row_off;
    const device uint64_t* uv_row = u_vals  + row_off;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        const threadgroup half* xb = x_sh + b * 32;
        uint32_t gm = gm_row[b]; uint64_t gv64 = gv_row[b];
        uint32_t gv_lo = uint32_t(gv64), gv_hi = uint32_t(gv64 >> 32ull);
        uint bit;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(gm); gm &= (gm - 1u);
            acc_g = metal::fma(float(gv_lo & 15u) - 7.5f, float(xb[bit]), acc_g);
            gv_lo >>= 4u;
        }
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(gm); gm &= (gm - 1u);
            acc_g = metal::fma(float(gv_hi & 15u) - 7.5f, float(xb[bit]), acc_g);
            gv_hi >>= 4u;
        }
        uint32_t um = um_row[b]; uint64_t uv64 = uv_row[b];
        uint32_t uv_lo = uint32_t(uv64), uv_hi = uint32_t(uv64 >> 32ull);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(um); um &= (um - 1u);
            acc_u = metal::fma(float(uv_lo & 15u) - 7.5f, float(xb[bit]), acc_u);
            uv_lo >>= 4u;
        }
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(um); um &= (um - 1u);
            acc_u = metal::fma(float(uv_hi & 15u) - 7.5f, float(xb[bit]), acc_u);
            uv_hi >>= 4u;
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

_FUSED_4P1_DOWN_HALF16_SRC = r"""
    const uint E     = slot_ids_shape[0];
    const uint M     = d_masks_shape[1];
    const uint N_blk = d_masks_shape[2];
    const uint K_ff  = N_blk * 32;

    const uint tid       = thread_position_in_threadgroup.x;
    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;

    // 2 output rows per 32-lane simdgroup (16 lanes/row) -> 100% SIMD occupancy for N_blk <= 16 (d_ff <= 512)!
    const uint half_id = simd_lane >> 4;
    const uint lane16  = simd_lane & 15u;
    const uint m       = tg_x * 16 + simd_id * 2 + half_id;

    threadgroup half a_sh[512];
    float total = 0.0f;
    for (uint e = 0; e < E; ++e) {
        const float w_e = weights[e];
        if (w_e == 0.0f) continue;
        const device half* a_row = act + e * K_ff;
        for (uint i = tid; i < K_ff; i += 256) {
            a_sh[i] = a_row[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc = 0.0f;
        if (m < M && lane16 < N_blk) {
            const uint slot = uint(slot_ids[e]);
            const uint off = (slot * M + m) * N_blk + lane16;
            uint32_t dm = d_masks[off];
            uint64_t dv64 = d_vals[off];
            uint32_t dv_lo = uint32_t(dv64), dv_hi = uint32_t(dv64 >> 32ull);
            const threadgroup half* ab = a_sh + lane16 * 32;
            uint bit;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                bit = ctz(dm); dm &= (dm - 1u);
                acc = metal::fma(float(dv_lo & 15u) - 7.5f, float(ab[bit]), acc);
                dv_lo >>= 4u;
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                bit = ctz(dm); dm &= (dm - 1u);
                acc = metal::fma(float(dv_hi & 15u) - 7.5f, float(ab[bit]), acc);
                dv_hi >>= 4u;
            }
        }
        acc += metal::simd_shuffle_down(acc, 8);
        acc += metal::simd_shuffle_down(acc, 4);
        acc += metal::simd_shuffle_down(acc, 2);
        acc += metal::simd_shuffle_down(acc, 1);
        if (m < M && lane16 == 0) {
            const uint slot = uint(slot_ids[e]);
            total = metal::fma(acc * float(d_scales[slot * M + m]), w_e, total);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m < M && lane16 == 0) out[m] = half(total);
"""

_FUSED_4P1_DOWN_SRAM_SRC = r"""
    const uint E     = slot_ids_shape[0];
    const uint M     = d_masks_shape[1];
    const uint N_blk = d_masks_shape[2];
    const uint K_ff  = N_blk * 32;

    const uint tid       = thread_position_in_threadgroup.x;
    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;
    const uint m         = tg_x * 8 + simd_id;

    threadgroup half a_sh[A_SH];
    float total = 0.0f;
    for (uint e = 0; e < E; ++e) {
        const float w_e = weights[e];
        if (w_e == 0.0f) continue;
        const device half* a_row = act + e * K_ff;
        for (uint i = tid; i < K_ff; i += 256) {
            a_sh[i] = a_row[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc = 0.0f;
        if (m < M) {
            const uint slot = uint(slot_ids[e]);
            const device uint32_t* dm_row = d_masks + (slot * M + m) * N_blk;
            const device uint64_t* dv_row = d_vals  + (slot * M + m) * N_blk;
            for (uint b = simd_lane; b < N_blk; b += 32) {
                uint32_t dm = dm_row[b]; uint64_t dv64 = dv_row[b];
                uint32_t dv_lo = uint32_t(dv64), dv_hi = uint32_t(dv64 >> 32ull);
                const threadgroup half* ab = a_sh + b * 32;
                uint bit;
                #pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    bit = ctz(dm); dm &= (dm - 1u);
                    acc = metal::fma(float(dv_lo & 15u) - 7.5f, float(ab[bit]), acc);
                    dv_lo >>= 4u;
                }
                #pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    bit = ctz(dm); dm &= (dm - 1u);
                    acc = metal::fma(float(dv_hi & 15u) - 7.5f, float(ab[bit]), acc);
                    dv_hi >>= 4u;
                }
            }
        }
        acc = simd_sum(acc);
        if (m < M && simd_lane == 0) {
            const uint slot = uint(slot_ids[e]);
            total = metal::fma(acc * float(d_scales[slot * M + m]), w_e, total);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m < M && simd_lane == 0) out[m] = half(total);
"""

_PREFILL_4P1_GATE_UP_TILED_SRC = r"""
    const uint T     = x_shape[0];
    const uint M     = g_masks_shape[0];
    const uint N_blk = g_masks_shape[1];
    const uint K     = N_blk * 32;

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;
    const uint tg_y      = threadgroup_position_in_grid.y;

    const uint m  = tg_x * 8 + simd_id;
    const uint t0 = tg_y * 8;
    if (m >= M || t0 >= T) return;

    const uint t_cnt = (t0 + 8u <= T) ? 8u : (T - t0);
    const device uint32_t* gm_row = g_masks + m * N_blk;
    const device uint64_t* gv_row = g_vals  + m * N_blk;
    const device uint32_t* um_row = u_masks + m * N_blk;
    const device uint64_t* uv_row = u_vals  + m * N_blk;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (t_cnt == 8u) {
        const device half* x0 = x + (t0 + 0u) * K;
        const device half* x1 = x + (t0 + 1u) * K;
        const device half* x2 = x + (t0 + 2u) * K;
        const device half* x3 = x + (t0 + 3u) * K;
        const device half* x4 = x + (t0 + 4u) * K;
        const device half* x5 = x + (t0 + 5u) * K;
        const device half* x6 = x + (t0 + 6u) * K;
        const device half* x7 = x + (t0 + 7u) * K;
        for (uint b = simd_lane; b < N_blk; b += 32) {
            const uint kb = b * 32;
            uint32_t gm = gm_row[b]; uint64_t gv64 = gv_row[b];
            uint32_t gv_lo = uint32_t(gv64), gv_hi = uint32_t(gv64 >> 32ull);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(gm); gm &= (gm - 1u);
                float w = float(gv_lo & 15u) - 7.5f; gv_lo >>= 4u;
                acc_g[0] = metal::fma(w, float(x0[idx]), acc_g[0]);
                acc_g[1] = metal::fma(w, float(x1[idx]), acc_g[1]);
                acc_g[2] = metal::fma(w, float(x2[idx]), acc_g[2]);
                acc_g[3] = metal::fma(w, float(x3[idx]), acc_g[3]);
                acc_g[4] = metal::fma(w, float(x4[idx]), acc_g[4]);
                acc_g[5] = metal::fma(w, float(x5[idx]), acc_g[5]);
                acc_g[6] = metal::fma(w, float(x6[idx]), acc_g[6]);
                acc_g[7] = metal::fma(w, float(x7[idx]), acc_g[7]);
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(gm); gm &= (gm - 1u);
                float w = float(gv_hi & 15u) - 7.5f; gv_hi >>= 4u;
                acc_g[0] = metal::fma(w, float(x0[idx]), acc_g[0]);
                acc_g[1] = metal::fma(w, float(x1[idx]), acc_g[1]);
                acc_g[2] = metal::fma(w, float(x2[idx]), acc_g[2]);
                acc_g[3] = metal::fma(w, float(x3[idx]), acc_g[3]);
                acc_g[4] = metal::fma(w, float(x4[idx]), acc_g[4]);
                acc_g[5] = metal::fma(w, float(x5[idx]), acc_g[5]);
                acc_g[6] = metal::fma(w, float(x6[idx]), acc_g[6]);
                acc_g[7] = metal::fma(w, float(x7[idx]), acc_g[7]);
            }
            uint32_t um = um_row[b]; uint64_t uv64 = uv_row[b];
            uint32_t uv_lo = uint32_t(uv64), uv_hi = uint32_t(uv64 >> 32ull);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(um); um &= (um - 1u);
                float w = float(uv_lo & 15u) - 7.5f; uv_lo >>= 4u;
                acc_u[0] = metal::fma(w, float(x0[idx]), acc_u[0]);
                acc_u[1] = metal::fma(w, float(x1[idx]), acc_u[1]);
                acc_u[2] = metal::fma(w, float(x2[idx]), acc_u[2]);
                acc_u[3] = metal::fma(w, float(x3[idx]), acc_u[3]);
                acc_u[4] = metal::fma(w, float(x4[idx]), acc_u[4]);
                acc_u[5] = metal::fma(w, float(x5[idx]), acc_u[5]);
                acc_u[6] = metal::fma(w, float(x6[idx]), acc_u[6]);
                acc_u[7] = metal::fma(w, float(x7[idx]), acc_u[7]);
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(um); um &= (um - 1u);
                float w = float(uv_hi & 15u) - 7.5f; uv_hi >>= 4u;
                acc_u[0] = metal::fma(w, float(x0[idx]), acc_u[0]);
                acc_u[1] = metal::fma(w, float(x1[idx]), acc_u[1]);
                acc_u[2] = metal::fma(w, float(x2[idx]), acc_u[2]);
                acc_u[3] = metal::fma(w, float(x3[idx]), acc_u[3]);
                acc_u[4] = metal::fma(w, float(x4[idx]), acc_u[4]);
                acc_u[5] = metal::fma(w, float(x5[idx]), acc_u[5]);
                acc_u[6] = metal::fma(w, float(x6[idx]), acc_u[6]);
                acc_u[7] = metal::fma(w, float(x7[idx]), acc_u[7]);
            }
        }
    } else {
        for (uint b = simd_lane; b < N_blk; b += 32) {
            const uint kb = b * 32;
            uint32_t gm = gm_row[b]; uint64_t gv64 = gv_row[b];
            uint32_t gv_lo = uint32_t(gv64), gv_hi = uint32_t(gv64 >> 32ull);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(gm); gm &= (gm - 1u);
                float w = float(gv_lo & 15u) - 7.5f; gv_lo >>= 4u;
                for (uint k = 0; k < t_cnt; ++k) acc_g[k] = metal::fma(w, float(x[(t0 + k) * K + idx]), acc_g[k]);
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(gm); gm &= (gm - 1u);
                float w = float(gv_hi & 15u) - 7.5f; gv_hi >>= 4u;
                for (uint k = 0; k < t_cnt; ++k) acc_g[k] = metal::fma(w, float(x[(t0 + k) * K + idx]), acc_g[k]);
            }
            uint32_t um = um_row[b]; uint64_t uv64 = uv_row[b];
            uint32_t uv_lo = uint32_t(uv64), uv_hi = uint32_t(uv64 >> 32ull);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(um); um &= (um - 1u);
                float w = float(uv_lo & 15u) - 7.5f; uv_lo >>= 4u;
                for (uint k = 0; k < t_cnt; ++k) acc_u[k] = metal::fma(w, float(x[(t0 + k) * K + idx]), acc_u[k]);
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(um); um &= (um - 1u);
                float w = float(uv_hi & 15u) - 7.5f; uv_hi >>= 4u;
                for (uint k = 0; k < t_cnt; ++k) acc_u[k] = metal::fma(w, float(x[(t0 + k) * K + idx]), acc_u[k]);
            }
        }
    }

    const float gs = float(g_scales[m]);
    const float us = float(u_scales[m]);
    for (uint k = 0; k < t_cnt; ++k) {
        float ag = simd_sum(acc_g[k]);
        float au = simd_sum(acc_u[k]);
        if (simd_lane == 0) {
            float g = ag * gs;
            float u = au * us;
            act[(t0 + k) * M + m] = half((g / (1.0f + metal::exp(-g))) * u);
        }
    }
"""

_PREFILL_4P1_DOWN_TILED_SRC = r"""
    const uint T     = act_shape[0];
    const uint M     = d_masks_shape[0];
    const uint N_blk = d_masks_shape[1];
    const uint K     = N_blk * 32;

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;
    const uint tg_y      = threadgroup_position_in_grid.y;

    const uint m  = tg_x * 8 + simd_id;
    const uint t0 = tg_y * 8;
    if (m >= M || t0 >= T) return;

    const uint t_cnt = (t0 + 8u <= T) ? 8u : (T - t0);
    const device uint32_t* dm_row = d_masks + m * N_blk;
    const device uint64_t* dv_row = d_vals  + m * N_blk;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (t_cnt == 8u) {
        const device half* a0 = act + (t0 + 0u) * K;
        const device half* a1 = act + (t0 + 1u) * K;
        const device half* a2 = act + (t0 + 2u) * K;
        const device half* a3 = act + (t0 + 3u) * K;
        const device half* a4 = act + (t0 + 4u) * K;
        const device half* a5 = act + (t0 + 5u) * K;
        const device half* a6 = act + (t0 + 6u) * K;
        const device half* a7 = act + (t0 + 7u) * K;
        for (uint b = simd_lane; b < N_blk; b += 32) {
            const uint kb = b * 32;
            uint32_t dm = dm_row[b]; uint64_t dv64 = dv_row[b];
            uint32_t dv_lo = uint32_t(dv64), dv_hi = uint32_t(dv64 >> 32ull);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(dm); dm &= (dm - 1u);
                float w = float(dv_lo & 15u) - 7.5f; dv_lo >>= 4u;
                acc[0] = metal::fma(w, float(a0[idx]), acc[0]);
                acc[1] = metal::fma(w, float(a1[idx]), acc[1]);
                acc[2] = metal::fma(w, float(a2[idx]), acc[2]);
                acc[3] = metal::fma(w, float(a3[idx]), acc[3]);
                acc[4] = metal::fma(w, float(a4[idx]), acc[4]);
                acc[5] = metal::fma(w, float(a5[idx]), acc[5]);
                acc[6] = metal::fma(w, float(a6[idx]), acc[6]);
                acc[7] = metal::fma(w, float(a7[idx]), acc[7]);
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(dm); dm &= (dm - 1u);
                float w = float(dv_hi & 15u) - 7.5f; dv_hi >>= 4u;
                acc[0] = metal::fma(w, float(a0[idx]), acc[0]);
                acc[1] = metal::fma(w, float(a1[idx]), acc[1]);
                acc[2] = metal::fma(w, float(a2[idx]), acc[2]);
                acc[3] = metal::fma(w, float(a3[idx]), acc[3]);
                acc[4] = metal::fma(w, float(a4[idx]), acc[4]);
                acc[5] = metal::fma(w, float(a5[idx]), acc[5]);
                acc[6] = metal::fma(w, float(a6[idx]), acc[6]);
                acc[7] = metal::fma(w, float(a7[idx]), acc[7]);
            }
        }
    } else {
        for (uint b = simd_lane; b < N_blk; b += 32) {
            const uint kb = b * 32;
            uint32_t dm = dm_row[b]; uint64_t dv64 = dv_row[b];
            uint32_t dv_lo = uint32_t(dv64), dv_hi = uint32_t(dv64 >> 32ull);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(dm); dm &= (dm - 1u);
                float w = float(dv_lo & 15u) - 7.5f; dv_lo >>= 4u;
                for (uint k = 0; k < t_cnt; ++k) acc[k] = metal::fma(w, float(act[(t0 + k) * K + idx]), acc[k]);
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                uint idx = kb + ctz(dm); dm &= (dm - 1u);
                float w = float(dv_hi & 15u) - 7.5f; dv_hi >>= 4u;
                for (uint k = 0; k < t_cnt; ++k) acc[k] = metal::fma(w, float(act[(t0 + k) * K + idx]), acc[k]);
            }
        }
    }

    const float ds = float(d_scales[m]);
    for (uint k = 0; k < t_cnt; ++k) {
        float a = simd_sum(acc[k]);
        if (simd_lane == 0) out[(t0 + k) * M + m] = half(a * ds);
    }
"""

_K4_BMV = _K4_GU = _K4_GU_SRAM = _K4_DN = _K4_DN_HALF16 = _K4_DN_SRAM = _K4_PF_GU = _K4_PF_DN = None
_METAL_OK: bool | None = None


def _metal_available() -> bool:
    global _METAL_OK
    if _METAL_OK is None:
        try:
            _METAL_OK = bool(hasattr(mx, "metal") and mx.metal.is_available())
        except Exception:
            _METAL_OK = False
    return _METAL_OK


def _get_4p1_kernels():
    global _K4_BMV, _K4_GU, _K4_GU_SRAM, _K4_DN, _K4_DN_HALF16, _K4_DN_SRAM, _K4_PF_GU, _K4_PF_DN
    if _K4_BMV is None:
        _K4_BMV = mx.fast.metal_kernel(
            name="nplus1_q4p1_batched_matvec",
            input_names=["x", "masks", "vals", "scales"],
            output_names=["out"],
            source=_BATCHED_4P1_SRC,
            ensure_row_contiguous=True,
        )
        _K4_GU = mx.fast.metal_kernel(
            name="nplus1_q4p1_fused_gate_up",
            input_names=["x", "slot_ids", "weights", "g_masks", "g_vals", "g_scales", "u_masks", "u_vals", "u_scales"],
            output_names=["act"],
            source=_FUSED_4P1_GATE_UP_SRC,
            ensure_row_contiguous=True,
        )
        _K4_GU_SRAM = mx.fast.metal_kernel(
            name="nplus1_q4p1_fused_gate_up_sram",
            input_names=["x", "slot_ids", "weights", "g_masks", "g_vals", "g_scales", "u_masks", "u_vals", "u_scales"],
            output_names=["act"],
            source=_FUSED_4P1_GATE_UP_SRAM_SRC,
            ensure_row_contiguous=True,
        )
        _K4_DN = mx.fast.metal_kernel(
            name="nplus1_q4p1_fused_down",
            input_names=["act", "slot_ids", "weights", "d_masks", "d_vals", "d_scales"],
            output_names=["out"],
            source=_FUSED_4P1_DOWN_SRC,
            ensure_row_contiguous=True,
        )
        _K4_DN_HALF16 = mx.fast.metal_kernel(
            name="nplus1_q4p1_fused_down_h16",
            input_names=["act", "slot_ids", "weights", "d_masks", "d_vals", "d_scales"],
            output_names=["out"],
            source=_FUSED_4P1_DOWN_HALF16_SRC,
            ensure_row_contiguous=True,
        )
        _K4_DN_SRAM = mx.fast.metal_kernel(
            name="nplus1_q4p1_fused_down_sram",
            input_names=["act", "slot_ids", "weights", "d_masks", "d_vals", "d_scales"],
            output_names=["out"],
            source=_FUSED_4P1_DOWN_SRAM_SRC,
            ensure_row_contiguous=True,
        )
        _K4_PF_GU = mx.fast.metal_kernel(
            name="nplus1_q4p1_prefill_gu_t8",
            input_names=["x", "g_masks", "g_vals", "g_scales", "u_masks", "u_vals", "u_scales"],
            output_names=["act"],
            source=_PREFILL_4P1_GATE_UP_TILED_SRC,
            ensure_row_contiguous=True,
        )
        _K4_PF_DN = mx.fast.metal_kernel(
            name="nplus1_q4p1_prefill_dn_t8",
            input_names=["act", "d_masks", "d_vals", "d_scales"],
            output_names=["out"],
            source=_PREFILL_4P1_DOWN_TILED_SRC,
            ensure_row_contiguous=True,
        )
    return _K4_BMV, _K4_GU, _K4_GU_SRAM, _K4_DN, _K4_DN_HALF16, _K4_DN_SRAM, _K4_PF_GU, _K4_PF_DN


# ---------------------------------------------------------------------------
# Cross-Platform Intel x86_64 (AVX2/TZCNT) & Snapdragon ARM64 (NEON/RBIT+CLZ) CPU Backend
# ---------------------------------------------------------------------------

_CPU_Q4P1_C_SRC = r"""
#include <stdint.h>
#include <math.h>
#include <stddef.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#ifdef _WIN32
#define Q4P1_EXPORT __declspec(dllexport)
#else
#define Q4P1_EXPORT
#endif
#ifdef _MSC_VER
#include <intrin.h>
static inline unsigned q4p1_ctz32(uint32_t m) {
    unsigned long idx = 0;
    _BitScanForward(&idx, m);
    return (unsigned)idx;
}
#else
static inline unsigned q4p1_ctz32(uint32_t m) {
    return (unsigned)__builtin_ctz(m);
}
#endif

static inline float q4p1_dot_row(
    const float* x,
    const uint32_t* masks,
    const uint64_t* vals,
    int n_blk
) {
    float acc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        uint32_t m = masks[b];
        uint64_t v = vals[b];
        const float* xb = x + ((size_t)b << 5);
        while (m) {
            unsigned bit = q4p1_ctz32(m);
            m &= (m - 1u);
            float w = (float)(v & 15ull) - 7.5f;
            v >>= 4ull;
            acc += w * xb[bit];
        }
    }
    return acc;
}

#ifdef __APPLE__
typedef struct {
    const float* x;
    const uint32_t* masks;
    const uint64_t* vals;
    const float* scales;
    float* out;
    int E, M, N_blk, chunk;
} BmvCtx;

static void bmv_worker(void* arg, size_t ci) {
    const BmvCtx* c = (const BmvCtx*)arg;
    const size_t total = (size_t)c->E * (size_t)c->M;
    const size_t start = ci * (size_t)c->chunk;
    size_t end = start + (size_t)c->chunk;
    if (end > total) end = total;
    const size_t K = (size_t)c->N_blk << 5;
    for (size_t row = start; row < end; ++row) {
        const size_t e = row / (size_t)c->M;
        const float* xr = c->x + e * K;
        float acc = q4p1_dot_row(xr, c->masks + row * (size_t)c->N_blk, c->vals + row * (size_t)c->N_blk, c->N_blk);
        c->out[row] = acc * c->scales[row];
    }
}

typedef struct {
    const float* x;
    const uint32_t *gm, *um;
    const uint64_t *gv, *uv;
    const float *gs, *us;
    float* act_buf;
    size_t slot;
    int d_ff, n_blk_in, chunk;
} GuCtx;

static void gu_worker(void* arg, size_t ci) {
    const GuCtx* c = (const GuCtx*)arg;
    const int start = (int)ci * c->chunk;
    int end = start + c->chunk;
    if (end > c->d_ff) end = c->d_ff;
    for (int m = start; m < end; ++m) {
        const size_t row = c->slot * (size_t)c->d_ff + (size_t)m;
        const size_t off = row * (size_t)c->n_blk_in;
        float g = q4p1_dot_row(c->x, c->gm + off, c->gv + off, c->n_blk_in) * c->gs[row];
        float u = q4p1_dot_row(c->x, c->um + off, c->uv + off, c->n_blk_in) * c->us[row];
        c->act_buf[m] = (g / (1.0f + expf(-g))) * u;
    }
}

typedef struct {
    const float* act_buf;
    const uint32_t* dm;
    const uint64_t* dv;
    const float* ds;
    float* out;
    size_t slot;
    float w_e;
    int D, n_blk_ff, chunk;
} DnCtx;

static void dn_worker(void* arg, size_t ci) {
    const DnCtx* c = (const DnCtx*)arg;
    const int start = (int)ci * c->chunk;
    int end = start + c->chunk;
    if (end > c->D) end = c->D;
    for (int m = start; m < end; ++m) {
        const size_t row = c->slot * (size_t)c->D + (size_t)m;
        const size_t off = row * (size_t)c->n_blk_ff;
        float acc = q4p1_dot_row(c->act_buf, c->dm + off, c->dv + off, c->n_blk_ff) * c->ds[row];
        c->out[m] += acc * c->w_e;
    }
}
#endif

Q4P1_EXPORT void q4p1_batched_matvec_f32(
    const float* x,
    const uint32_t* masks,
    const uint64_t* vals,
    const float* scales,
    float* out,
    int E, int M, int N_blk
) {
    const size_t total = (size_t)E * (size_t)M;
#ifdef __APPLE__
    if (total >= 256) {
        const int chunk = 64;
        BmvCtx ctx = { x, masks, vals, scales, out, E, M, N_blk, chunk };
        size_t n_chunks = (total + (size_t)chunk - 1u) / (size_t)chunk;
        dispatch_apply_f(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, bmv_worker);
        return;
    }
#endif
    const size_t K = (size_t)N_blk << 5;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(total >= 256)
#endif
    for (size_t row = 0; row < total; ++row) {
        const size_t e = row / (size_t)M;
        const float* xr = x + e * K;
        float acc = q4p1_dot_row(xr, masks + row * (size_t)N_blk, vals + row * (size_t)N_blk, N_blk);
        out[row] = acc * scales[row];
    }
}

Q4P1_EXPORT void q4p1_fused_moe_f32(
    const float* x,
    const int32_t* slot_ids,
    const float* weights,
    const uint32_t* g_masks, const uint64_t* g_vals, const float* g_scales,
    const uint32_t* u_masks, const uint64_t* u_vals, const float* u_scales,
    const uint32_t* d_masks, const uint64_t* d_vals, const float* d_scales,
    float* act_buf,
    float* out,
    int E, int d_ff, int D
) {
    const int n_blk_in = D >> 5;
    const int n_blk_ff = d_ff >> 5;
    for (int m = 0; m < D; ++m) out[m] = 0.0f;

    for (int e = 0; e < E; ++e) {
        const float w_e = weights[e];
        if (w_e == 0.0f) continue;
        const size_t slot = (size_t)slot_ids[e];
#ifdef __APPLE__
        if (d_ff >= 256) {
            const int chunk = 64;
            GuCtx ctx = { x, g_masks, u_masks, g_vals, u_vals, g_scales, u_scales, act_buf, slot, d_ff, n_blk_in, chunk };
            size_t n_chunks = ((size_t)d_ff + (size_t)chunk - 1u) / (size_t)chunk;
            dispatch_apply_f(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, gu_worker);
        } else
#endif
        {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(d_ff >= 256)
#endif
            for (int m = 0; m < d_ff; ++m) {
                const size_t row = slot * (size_t)d_ff + (size_t)m;
                const size_t off = row * (size_t)n_blk_in;
                float g = q4p1_dot_row(x, g_masks + off, g_vals + off, n_blk_in) * g_scales[row];
                float u = q4p1_dot_row(x, u_masks + off, u_vals + off, n_blk_in) * u_scales[row];
                act_buf[m] = (g / (1.0f + expf(-g))) * u;
            }
        }
#ifdef __APPLE__
        if (D >= 256) {
            const int chunk = 64;
            DnCtx ctx = { act_buf, d_masks, d_vals, d_scales, out, slot, w_e, D, n_blk_ff, chunk };
            size_t n_chunks = ((size_t)D + (size_t)chunk - 1u) / (size_t)chunk;
            dispatch_apply_f(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, dn_worker);
        } else
#endif
        {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(D >= 256)
#endif
            for (int m = 0; m < D; ++m) {
                const size_t row = slot * (size_t)D + (size_t)m;
                const size_t off = row * (size_t)n_blk_ff;
                float acc = q4p1_dot_row(act_buf, d_masks + off, d_vals + off, n_blk_ff) * d_scales[row];
                out[m] += acc * w_e;
            }
        }
    }
}
"""

_CPU_LIB: ctypes.CDLL | None = None
_CPU_LIB_TRIED = False
_BIT_POS_32_NP = np.arange(32, dtype=np.uint32)
_SHIFTS_16_NP = (np.arange(16, dtype=np.uint64) * 4)[None, None, :]


def _get_cpu_q4p1_lib() -> ctypes.CDLL | None:
    """Build or load native C99 AVX2/TZCNT/NEON shared library for Intel & non-Metal CPUs."""
    global _CPU_LIB, _CPU_LIB_TRIED
    if _CPU_LIB_TRIED:
        return _CPU_LIB
    _CPU_LIB_TRIED = True
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        return None
    sys_name = platform.system()
    cache_dir = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))) / "nplus1-moe" if sys_name == "Windows" else Path.home() / ".cache" / "nplus1-moe"
    arch = platform.machine().lower()
    ext = ".dylib" if sys_name == "Darwin" else (".dll" if sys_name == "Windows" else ".so")
    so_path = cache_dir / f"libq4p1_cpu_{arch}_v3{ext}"
    try:
        if not so_path.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            c_path = cache_dir / f"q4p1_cpu_{arch}_v3.c"
            c_path.write_text(_CPU_Q4P1_C_SRC)
            tmp_so = cache_dir / f"libq4p1_cpu_{arch}_v3.tmp{ext}"
            base_flags = [cc, "-O3", "-shared", str(c_path), "-o", str(tmp_so)]
            if sys_name != "Windows":
                base_flags.insert(3, "-fPIC")
                base_flags.append("-lm")
            if arch in ("x86_64", "amd64"):
                base_flags.insert(2, "-march=native")
            elif arch in ("arm64", "aarch64"):
                # Works on Apple Silicon AND Qualcomm Snapdragon X Elite/Plus Oryon ARM64
                base_flags.insert(2, "-mcpu=native" if sys_name != "Windows" else "-march=armv8.2-a")
            # Try OpenMP on non-Darwin (Intel & Snapdragon Linux/Windows) for multi-core bandwidth saturation
            built = False
            if sys_name != "Darwin":
                try:
                    subprocess.run(
                        base_flags[:2] + ["-fopenmp"] + base_flags[2:],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    built = True
                except Exception:
                    built = False
            if not built:
                try:
                    subprocess.run(base_flags, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    # Fallback without -mcpu=native/-march=native for older cross-compilers
                    safe_flags = [f for f in base_flags if not f.startswith(("-march=", "-mcpu="))]
                    subprocess.run(safe_flags, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(str(so_path))
        f32_p = ctypes.POINTER(ctypes.c_float)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        lib.q4p1_batched_matvec_f32.argtypes = [f32_p, u32_p, u64_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.q4p1_fused_moe_f32.argtypes = [
            f32_p, i32_p, f32_p,
            u32_p, u64_p, f32_p,
            u32_p, u64_p, f32_p,
            u32_p, u64_p, f32_p,
            f32_p, f32_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        _CPU_LIB = lib
    except Exception:
        _CPU_LIB = None
    return _CPU_LIB


def _dequant_4p1_np(masks: np.ndarray, vals: np.ndarray, scales: np.ndarray) -> np.ndarray:
    M, n_blk = masks.shape
    active = ((masks[..., None] >> _BIT_POS_32_NP) & np.uint32(1)).astype(bool)
    q = ((vals.astype(np.uint64)[..., None] >> _SHIFTS_16_NP) & np.uint64(15)).astype(np.float32)
    active_w = (q - 7.5) * scales.astype(np.float32)[:, None, None]
    W = np.zeros((M, n_blk, 32), dtype=np.float32)
    W[active] = active_w.ravel()
    return W.reshape(M, n_blk * 32)


def q4p1_batched_matvec_cpu(x: mx.array, masks: mx.array, vals: mx.array, scales: mx.array) -> mx.array:
    """CPU/Intel-compatible 4+1-bit batched matvec (native C AVX2/TZCNT with NumPy fallback)."""
    mx.eval(x, masks, vals, scales)
    x_np = np.ascontiguousarray(np.asarray(x.astype(mx.float32)), dtype=np.float32)
    m_np = np.ascontiguousarray(np.asarray(masks), dtype=np.uint32)
    v_np = np.ascontiguousarray(np.asarray(vals), dtype=np.uint64)
    s_np = np.ascontiguousarray(np.asarray(scales.astype(mx.float32)), dtype=np.float32)
    E, M, N_blk = m_np.shape
    lib = _get_cpu_q4p1_lib()
    if lib is not None:
        out_np = np.empty((E, M), dtype=np.float32)
        lib.q4p1_batched_matvec_f32(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            v_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            s_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            E, M, N_blk,
        )
        return mx.array(out_np, dtype=mx.float16)
    out_np = np.empty((E, M), dtype=np.float32)
    for e in range(E):
        W = _dequant_4p1_np(m_np[e], v_np[e], s_np[e])
        out_np[e] = W @ x_np[e]
    return mx.array(out_np, dtype=mx.float16)


def q4p1_fused_moe_forward_cpu(
    x: mx.array, slot_ids: mx.array, weights: mx.array,
    g_masks: mx.array, g_vals: mx.array, g_scales: mx.array,
    u_masks: mx.array, u_vals: mx.array, u_scales: mx.array,
    d_masks: mx.array, d_vals: mx.array, d_scales: mx.array,
) -> mx.array:
    """CPU/Intel-compatible fused 4+1-bit MoE forward (native C AVX2/TZCNT with NumPy fallback)."""
    mx.eval(x, slot_ids, weights, g_masks, g_vals, g_scales, u_masks, u_vals, u_scales, d_masks, d_vals, d_scales)
    x_np = np.ascontiguousarray(np.asarray(x.astype(mx.float32)), dtype=np.float32)
    sl_np = np.ascontiguousarray(np.asarray(slot_ids), dtype=np.int32)
    w_np = np.ascontiguousarray(np.asarray(weights.astype(mx.float32)), dtype=np.float32)
    gm_np = np.ascontiguousarray(np.asarray(g_masks), dtype=np.uint32)
    gv_np = np.ascontiguousarray(np.asarray(g_vals), dtype=np.uint64)
    gs_np = np.ascontiguousarray(np.asarray(g_scales.astype(mx.float32)), dtype=np.float32)
    um_np = np.ascontiguousarray(np.asarray(u_masks), dtype=np.uint32)
    uv_np = np.ascontiguousarray(np.asarray(u_vals), dtype=np.uint64)
    us_np = np.ascontiguousarray(np.asarray(u_scales.astype(mx.float32)), dtype=np.float32)
    dm_np = np.ascontiguousarray(np.asarray(d_masks), dtype=np.uint32)
    dv_np = np.ascontiguousarray(np.asarray(d_vals), dtype=np.uint64)
    ds_np = np.ascontiguousarray(np.asarray(d_scales.astype(mx.float32)), dtype=np.float32)
    E, d_ff, D = sl_np.shape[0], gm_np.shape[1], dm_np.shape[1]
    lib = _get_cpu_q4p1_lib()
    if lib is not None:
        act_buf = np.empty((d_ff,), dtype=np.float32)
        out_np = np.empty((D,), dtype=np.float32)
        lib.q4p1_fused_moe_f32(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gm_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            gv_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            gs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            um_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            uv_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            us_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dm_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            dv_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ds_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            act_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            E, d_ff, D,
        )
        return mx.array(out_np, dtype=mx.float16)

    out_np = np.zeros((D,), dtype=np.float32)
    for e in range(E):
        w_e = float(w_np[e])
        if w_e == 0.0:
            continue
        s = int(sl_np[e])
        g = _dequant_4p1_np(gm_np[s], gv_np[s], gs_np[s]) @ x_np
        u = _dequant_4p1_np(um_np[s], uv_np[s], us_np[s]) @ x_np
        act = (g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))) * u
        out_np += (_dequant_4p1_np(dm_np[s], dv_np[s], ds_np[s]) @ act) * w_e
    return mx.array(out_np, dtype=mx.float16)


def q4p1_batched_matvec(x: mx.array, masks: mx.array, vals: mx.array, scales: mx.array) -> mx.array:
    if not _metal_available():
        return q4p1_batched_matvec_cpu(x, masks, vals, scales)
    E, M, _ = masks.shape
    k_bmv, _, _, _, _, _, _, _ = _get_4p1_kernels()
    (out,) = k_bmv(
        inputs=[x.astype(mx.float16), masks, vals, scales.astype(mx.float16)],
        grid=(((M + 7) // 8) * 256, E, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(E, M)],
        output_dtypes=[mx.float16],
    )
    return out


def q4p1_prefill_mlp(
    x: mx.array,
    g_masks: mx.array, g_vals: mx.array, g_scales: mx.array,
    u_masks: mx.array, u_vals: mx.array, u_scales: mx.array,
    d_masks: mx.array, d_vals: mx.array, d_scales: mx.array,
) -> mx.array:
    """Zero-copy BT=8 register-tiled multi-token SwiGLU MLP for single 4+1-bit expert (8x less DRAM!).

    Accepts unbroadcasted 2D expert tensors `(M, N_blk)` (or `(1, M, N_blk)`) and `x` `(T, D)`.
    """
    gm = g_masks[0] if g_masks.ndim == 3 else g_masks
    gv = g_vals[0] if g_vals.ndim == 3 else g_vals
    gs = g_scales[0] if g_scales.ndim == 2 else g_scales
    um = u_masks[0] if u_masks.ndim == 3 else u_masks
    uv = u_vals[0] if u_vals.ndim == 3 else u_vals
    us = u_scales[0] if u_scales.ndim == 2 else u_scales
    dm = d_masks[0] if d_masks.ndim == 3 else d_masks
    dv = d_vals[0] if d_vals.ndim == 3 else d_vals
    ds = d_scales[0] if d_scales.ndim == 2 else d_scales

    T = x.shape[0]
    d_ff = gm.shape[0]
    D = dm.shape[0]
    if not _metal_available():
        mx.eval(x, gm, gv, gs, um, uv, us, dm, dv, ds)
        x_np = np.asarray(x.astype(mx.float32))
        Wg = _dequant_4p1_np(np.asarray(gm), np.asarray(gv), np.asarray(gs))
        Wu = _dequant_4p1_np(np.asarray(um), np.asarray(uv), np.asarray(us))
        Wd = _dequant_4p1_np(np.asarray(dm), np.asarray(dv), np.asarray(ds))
        g = x_np @ Wg.T
        u = x_np @ Wu.T
        act_np = (g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))) * u
        return mx.array(act_np @ Wd.T, dtype=mx.float16)

    _, _, _, _, _, _, k_pf_gu, k_pf_dn = _get_4p1_kernels()
    t_tiles = (T + 7) // 8
    (act,) = k_pf_gu(
        inputs=[x.astype(mx.float16), gm, gv, gs.astype(mx.float16), um, uv, us.astype(mx.float16)],
        grid=(((d_ff + 7) // 8) * 256, t_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, d_ff)],
        output_dtypes=[mx.float16],
    )
    (out,) = k_pf_dn(
        inputs=[act, dm, dv, ds.astype(mx.float16)],
        grid=(((D + 7) // 8) * 256, t_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, D)],
        output_dtypes=[mx.float16],
    )
    return out


def _pick_sram_bucket(dim: int) -> int:
    for b in (512, 1024, 2048, 4096, 8192):
        if dim <= b:
            return b
    return 0


def q4p1_fused_moe_forward(
    x: mx.array, slot_ids: mx.array, weights: mx.array,
    g_masks: mx.array, g_vals: mx.array, g_scales: mx.array,
    u_masks: mx.array, u_vals: mx.array, u_scales: mx.array,
    d_masks: mx.array, d_vals: mx.array, d_scales: mx.array,
) -> mx.array:
    if not _metal_available():
        return q4p1_fused_moe_forward_cpu(
            x, slot_ids, weights,
            g_masks, g_vals, g_scales, u_masks, u_vals, u_scales, d_masks, d_vals, d_scales,
        )
    E, d_ff, D = slot_ids.shape[0], g_masks.shape[1], d_masks.shape[1]
    n_blk_ff = d_masks.shape[2]
    _, k_gu, k_gu_sram, k_dn, k_dn_h16, _, _, _ = _get_4p1_kernels()

    k_sh = _pick_sram_bucket(D)
    if k_sh > 0:
        (act,) = k_gu_sram(
            inputs=[x, slot_ids, weights, g_masks, g_vals, g_scales, u_masks, u_vals, u_scales],
            template=[("K_SH", k_sh)],
            grid=(((d_ff + 7) // 8) * 256, E, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(E, d_ff)],
            output_dtypes=[mx.float16],
        )
    else:
        (act,) = k_gu(
            inputs=[x, slot_ids, weights, g_masks, g_vals, g_scales, u_masks, u_vals, u_scales],
            grid=(((d_ff + 7) // 8) * 256, E, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(E, d_ff)],
            output_dtypes=[mx.float16],
        )

    if n_blk_ff <= 16:
        # 2 rows per 32-lane simdgroup (16 lanes/row) -> 100% SIMD occupancy (+30% on d_ff <= 512!)
        (out,) = k_dn_h16(
            inputs=[act, slot_ids, weights, d_masks, d_vals, d_scales],
            grid=(((D + 15) // 16) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(D,)],
            output_dtypes=[mx.float16],
        )
    else:
        # Barrier-free 32-lane down-proj: act (4 KB for d_ff=2048) hits GPU L1 cache faster than SRAM barriers
        (out,) = k_dn(
            inputs=[act, slot_ids, weights, d_masks, d_vals, d_scales],
            grid=(((D + 7) // 8) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(D,)],
            output_dtypes=[mx.float16],
        )
    return out


def q4p1_prefill_mlp(
    x: mx.array,
    g_masks: mx.array, g_vals: mx.array, g_scales: mx.array,
    u_masks: mx.array, u_vals: mx.array, u_scales: mx.array,
    d_masks: mx.array, d_vals: mx.array, d_scales: mx.array,
) -> mx.array:
    """Zero-copy BT=8 register-tiled multi-token SwiGLU MLP for single 4+1-bit expert (8x less DRAM!).

    Accepts unbroadcasted 2D expert tensors `(M, N_blk)` (or `(1, M, N_blk)`) and `x` `(T, D)`.
    """
    gm = g_masks[0] if g_masks.ndim == 3 else g_masks
    gv = g_vals[0] if g_vals.ndim == 3 else g_vals
    gs = g_scales[0] if g_scales.ndim == 2 else g_scales
    um = u_masks[0] if u_masks.ndim == 3 else u_masks
    uv = u_vals[0] if u_vals.ndim == 3 else u_vals
    us = u_scales[0] if u_scales.ndim == 2 else u_scales
    dm = d_masks[0] if d_masks.ndim == 3 else d_masks
    dv = d_vals[0] if d_vals.ndim == 3 else d_vals
    ds = d_scales[0] if d_scales.ndim == 2 else d_scales

    T = x.shape[0]
    d_ff = gm.shape[0]
    D = dm.shape[0]
    if not _metal_available():
        mx.eval(x, gm, gv, gs, um, uv, us, dm, dv, ds)
        x_np = np.asarray(x.astype(mx.float32))
        Wg = _dequant_4p1_np(np.asarray(gm), np.asarray(gv), np.asarray(gs))
        Wu = _dequant_4p1_np(np.asarray(um), np.asarray(uv), np.asarray(us))
        Wd = _dequant_4p1_np(np.asarray(dm), np.asarray(dv), np.asarray(ds))
        g = x_np @ Wg.T
        u = x_np @ Wu.T
        act_np = (g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))) * u
        return mx.array(act_np @ Wd.T, dtype=mx.float16)

    _, _, _, _, _, _, k_pf_gu, k_pf_dn = _get_4p1_kernels()
    t_tiles = (T + 7) // 8
    (act,) = k_pf_gu(
        inputs=[x.astype(mx.float16), gm, gv, gs.astype(mx.float16), um, uv, us.astype(mx.float16)],
        grid=(((d_ff + 7) // 8) * 256, t_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, d_ff)],
        output_dtypes=[mx.float16],
    )
    (out,) = k_pf_dn(
        inputs=[act, dm, dv, ds.astype(mx.float16)],
        grid=(((D + 7) // 8) * 256, t_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, D)],
        output_dtypes=[mx.float16],
    )
    return out


def quantize_4p1bit_sorted(W: np.ndarray, k_active: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize W [M, K] (K % 32 == 0) into 1-bit True/False mask + 4-bit active values (3.0 bpw)."""
    assert k_active == 16
    M, K = W.shape
    assert K % 32 == 0
    n_blk = K // 32

    W_blk = np.asarray(W, dtype=np.float32).reshape(M, n_blk, 32)
    top_idx = np.argpartition(-np.abs(W_blk), kth=15, axis=-1)[..., :16]
    top_idx.sort(axis=-1)

    masks = np.bitwise_or.reduce(np.uint32(1) << top_idx.astype(np.uint32), axis=-1).astype(np.uint32)
    active_w = np.take_along_axis(W_blk, top_idx, axis=-1)

    flat_abs = np.abs(active_w).reshape(M, -1)
    scales = ((np.quantile(flat_abs, 0.995, axis=1) + 1e-8) / 7.5).astype(np.float32)

    q = np.clip(np.round(active_w / scales[:, None, None] + 7.5), 0, 15).astype(np.uint64)
    shifts = (np.arange(16, dtype=np.uint64) * 4)[None, None, :]
    vals = np.bitwise_or.reduce(q << shifts, axis=-1).astype(np.uint64)
    return masks, vals, scales.astype(np.float16)


@dataclass(frozen=True)
class Q4P1PacketLayout:
    d_model: int
    d_ff: int
    slices: tuple[tuple[str, int, int, tuple[int, ...], np.dtype], ...]
    raw_bytes: int
    aligned_bytes: int

    @staticmethod
    def build(d_model: int, d_ff: int) -> "Q4P1PacketLayout":
        specs = [
            ("gate_mask",  (d_ff, d_model // 32), np.dtype(np.uint32)),
            ("gate_val",   (d_ff, d_model // 32), np.dtype(np.uint64)),
            ("gate_scale", (d_ff,),               np.dtype(np.float16)),
            ("up_mask",    (d_ff, d_model // 32), np.dtype(np.uint32)),
            ("up_val",     (d_ff, d_model // 32), np.dtype(np.uint64)),
            ("up_scale",   (d_ff,),               np.dtype(np.float16)),
            ("down_mask",  (d_model, d_ff // 32), np.dtype(np.uint32)),
            ("down_val",   (d_model, d_ff // 32), np.dtype(np.uint64)),
            ("down_scale", (d_model,),            np.dtype(np.float16)),
        ]
        slices, offset = [], 0
        for name, shape, dtype in specs:
            offset = align_up(offset, 16)
            nbytes = int(np.prod(shape)) * dtype.itemsize
            slices.append((name, offset, offset + nbytes, shape, dtype))
            offset += nbytes
        return Q4P1PacketLayout(d_model, d_ff, tuple(slices), offset, align_up(offset, PAGE_SIZE))


class Q4P1SSDStore:
    """4 KB-aligned pure-SSD reader for Custom 4+1-bit experts."""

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
        magic, _ver, self.num_slots, self.d_model, self.d_ff, aligned_bytes = struct.unpack(
            "<8sIIIII", header[:28]
        )
        assert magic == MAGIC_4P1, f"Bad 4+1-bit packfile magic: {magic!r}"
        self.layout = Q4P1PacketLayout.build(self.d_model, self.d_ff)
        assert self.layout.aligned_bytes == aligned_bytes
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
