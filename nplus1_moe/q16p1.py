"""Custom 16+1-bit (16:32 = 9.0 bpw) Sorted Sparse FP16 + Fused Metal (M1-M6+) & Intel/Snapdragon CPU Kernels.

Per 32-weight block (sorted by |w| to keep top 16 weights as True, 50% False skipped):
  - mask : uint32 (4 B)        -> 1 bit True/False per weight (False = 0 skipped via Metal ctz / CPU TZCNT / RBIT+CLZ!)
  - vals : float16[16] (32 B)  -> EXACT lossless FP16 values ONLY for the 16 True weights (no scales needed!)

Total = 36 bytes / 32 weights = 9.0 bpw (nearly 2x smaller than FP16/BF16, 0% quantization error on kept weights,
50% fewer GPU/CPU multiplies via hardware ctz() bit-skipping).
"""

from __future__ import annotations

import ctypes
try:
    import fcntl
except ImportError:  # Windows (Snapdragon X / Intel Windows)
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

MAGIC_16P1 = b"Q16P1001"

_BATCHED_16P1_SRC = r"""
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
    const device half4*    val_row4 = (const device half4*)(vals + (e * M + m) * N_blk * 16);
    const device half*     x_row    = x     + e * K;

    float acc = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        uint32_t mask = mask_row[b];
        const device half4* vp4 = val_row4 + b * 4;
        const device half*  xb  = x_row + b * 32;
        half4 v0 = vp4[0]; half4 v1 = vp4[1]; half4 v2 = vp4[2]; half4 v3 = vp4[3];
        uint bit;
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v0.x), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v0.y), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v0.z), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v0.w), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v1.x), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v1.y), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v1.z), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v1.w), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v2.x), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v2.y), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v2.z), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v2.w), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v3.x), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v3.y), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v3.z), float(xb[bit]), acc);
        bit = ctz(mask);                    acc = metal::fma(float(v3.w), float(xb[bit]), acc);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) out[e * M + m] = half(acc);
"""

_FUSED_16P1_GATE_UP_SRC = r"""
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
    const device uint32_t* gm_row  = g_masks + row_off;
    const device half4*    gv_row4 = (const device half4*)(g_vals + row_off * 16);
    const device uint32_t* um_row  = u_masks + row_off;
    const device half4*    uv_row4 = (const device half4*)(u_vals + row_off * 16);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        const device half* xb = x + b * 32;
        uint32_t gm = gm_row[b];
        const device half4* gvp4 = gv_row4 + b * 4;
        half4 g0 = gvp4[0]; half4 g1 = gvp4[1]; half4 g2 = gvp4[2]; half4 g3 = gvp4[3];
        uint bit;
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.z), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.w), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.z), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.w), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.z), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.w), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g3.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g3.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g3.z), float(xb[bit]), acc_g);
        bit = ctz(gm);                acc_g = metal::fma(float(g3.w), float(xb[bit]), acc_g);

        uint32_t um = um_row[b];
        const device half4* uvp4 = uv_row4 + b * 4;
        half4 u0 = uvp4[0]; half4 u1 = uvp4[1]; half4 u2 = uvp4[2]; half4 u3 = uvp4[3];
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.z), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.w), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.z), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.w), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.z), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.w), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u3.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u3.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u3.z), float(xb[bit]), acc_u);
        bit = ctz(um);                acc_u = metal::fma(float(u3.w), float(xb[bit]), acc_u);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (simd_lane == 0) {
        act[e * M + m] = half((acc_g / (1.0f + metal::exp(-acc_g))) * acc_u);
    }
"""

_FUSED_16P1_DOWN_SRC = r"""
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
        const uint row_off = (slot * M + m) * N_blk;
        const device uint32_t* dm_row  = d_masks + row_off;
        const device half4*    dv_row4 = (const device half4*)(d_vals + row_off * 16);
        const device half*     a_row   = act     + e * K_ff;

        float acc = 0.0f;
        for (uint b = simd_lane; b < N_blk; b += 32) {
            uint32_t dm = dm_row[b];
            const device half4* dvp4 = dv_row4 + b * 4;
            const device half*  ab   = a_row + b * 32;
            half4 d0 = dvp4[0]; half4 d1 = dvp4[1]; half4 d2 = dvp4[2]; half4 d3 = dvp4[3];
            uint bit;
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.z), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.w), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.z), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.w), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.z), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.w), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d3.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d3.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d3.z), float(ab[bit]), acc);
            bit = ctz(dm);                acc = metal::fma(float(d3.w), float(ab[bit]), acc);
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) total = metal::fma(acc, w_e, total);
    }
    if (simd_lane == 0) out[m] = half(total);
"""

_FUSED_16P1_GATE_UP_SRAM_SRC = r"""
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
    const device uint32_t* gm_row  = g_masks + row_off;
    const device half4*    gv_row4 = (const device half4*)(g_vals + row_off * 16);
    const device uint32_t* um_row  = u_masks + row_off;
    const device half4*    uv_row4 = (const device half4*)(u_vals + row_off * 16);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        const threadgroup half* xb = x_sh + b * 32;
        uint32_t gm = gm_row[b];
        const device half4* gvp4 = gv_row4 + b * 4;
        half4 g0 = gvp4[0]; half4 g1 = gvp4[1]; half4 g2 = gvp4[2]; half4 g3 = gvp4[3];
        uint bit;
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.z), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.w), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.z), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.w), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.z), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.w), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g3.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g3.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g3.z), float(xb[bit]), acc_g);
        bit = ctz(gm);                acc_g = metal::fma(float(g3.w), float(xb[bit]), acc_g);

        uint32_t um = um_row[b];
        const device half4* uvp4 = uv_row4 + b * 4;
        half4 u0 = uvp4[0]; half4 u1 = uvp4[1]; half4 u2 = uvp4[2]; half4 u3 = uvp4[3];
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.z), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.w), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.z), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.w), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.z), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.w), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u3.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u3.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u3.z), float(xb[bit]), acc_u);
        bit = ctz(um);                acc_u = metal::fma(float(u3.w), float(xb[bit]), acc_u);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (simd_lane == 0) {
        act[e * M + m] = half((acc_g / (1.0f + metal::exp(-acc_g))) * acc_u);
    }
"""

_FUSED_16P1_DOWN_HALF16_SRC = r"""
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
            const device half4* dvp4 = (const device half4*)(d_vals + off * 16);
            const threadgroup half* ab = a_sh + lane16 * 32;
            half4 d0 = dvp4[0]; half4 d1 = dvp4[1]; half4 d2 = dvp4[2]; half4 d3 = dvp4[3];
            uint bit;
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.z), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.w), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.z), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.w), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.z), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.w), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d3.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d3.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d3.z), float(ab[bit]), acc);
            bit = ctz(dm);                acc = metal::fma(float(d3.w), float(ab[bit]), acc);
        }
        acc += metal::simd_shuffle_down(acc, 8);
        acc += metal::simd_shuffle_down(acc, 4);
        acc += metal::simd_shuffle_down(acc, 2);
        acc += metal::simd_shuffle_down(acc, 1);
        if (m < M && lane16 == 0) total = metal::fma(acc, w_e, total);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m < M && lane16 == 0) out[m] = half(total);
"""

_PREFILL_16P1_GATE_UP_TILED_SRC = r"""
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
    const device uint32_t* gm_row  = g_masks + m * N_blk;
    const device half*     gv_row  = g_vals  + m * N_blk * 16;
    const device uint32_t* um_row  = u_masks + m * N_blk;
    const device half*     uv_row  = u_vals  + m * N_blk * 16;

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
            uint32_t gm = gm_row[b];
            const device half* gvp = gv_row + b * 16;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint idx = kb + ctz(gm); gm &= (gm - 1u);
                float w = float(gvp[i]);
                acc_g[0] = metal::fma(w, float(x0[idx]), acc_g[0]);
                acc_g[1] = metal::fma(w, float(x1[idx]), acc_g[1]);
                acc_g[2] = metal::fma(w, float(x2[idx]), acc_g[2]);
                acc_g[3] = metal::fma(w, float(x3[idx]), acc_g[3]);
                acc_g[4] = metal::fma(w, float(x4[idx]), acc_g[4]);
                acc_g[5] = metal::fma(w, float(x5[idx]), acc_g[5]);
                acc_g[6] = metal::fma(w, float(x6[idx]), acc_g[6]);
                acc_g[7] = metal::fma(w, float(x7[idx]), acc_g[7]);
            }
            uint32_t um = um_row[b];
            const device half* uvp = uv_row + b * 16;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint idx = kb + ctz(um); um &= (um - 1u);
                float w = float(uvp[i]);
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
            uint32_t gm = gm_row[b];
            const device half* gvp = gv_row + b * 16;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint idx = kb + ctz(gm); gm &= (gm - 1u);
                float w = float(gvp[i]);
                for (uint k = 0; k < t_cnt; ++k) acc_g[k] = metal::fma(w, float(x[(t0 + k) * K + idx]), acc_g[k]);
            }
            uint32_t um = um_row[b];
            const device half* uvp = uv_row + b * 16;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint idx = kb + ctz(um); um &= (um - 1u);
                float w = float(uvp[i]);
                for (uint k = 0; k < t_cnt; ++k) acc_u[k] = metal::fma(w, float(x[(t0 + k) * K + idx]), acc_u[k]);
            }
        }
    }

    for (uint k = 0; k < t_cnt; ++k) {
        float g = simd_sum(acc_g[k]);
        float u = simd_sum(acc_u[k]);
        if (simd_lane == 0) act[(t0 + k) * M + m] = half((g / (1.0f + metal::exp(-g))) * u);
    }
"""

_PREFILL_16P1_DOWN_TILED_SRC = r"""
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
    const device half*     dv_row = d_vals  + m * N_blk * 16;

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
            uint32_t dm = dm_row[b];
            const device half* dvp = dv_row + b * 16;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint idx = kb + ctz(dm); dm &= (dm - 1u);
                float w = float(dvp[i]);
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
            uint32_t dm = dm_row[b];
            const device half* dvp = dv_row + b * 16;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint idx = kb + ctz(dm); dm &= (dm - 1u);
                float w = float(dvp[i]);
                for (uint k = 0; k < t_cnt; ++k) acc[k] = metal::fma(w, float(act[(t0 + k) * K + idx]), acc[k]);
            }
        }
    }

    for (uint k = 0; k < t_cnt; ++k) {
        float a = simd_sum(acc[k]);
        if (simd_lane == 0) out[(t0 + k) * M + m] = half(a);
    }
"""

_K16_BMV = _K16_GU = _K16_GU_SRAM = _K16_DN = _K16_DN_HALF16 = _K16_PF_GU = _K16_PF_DN = None
_METAL_OK: bool | None = None


def _metal_available() -> bool:
    global _METAL_OK
    if _METAL_OK is None:
        try:
            _METAL_OK = bool(hasattr(mx, "metal") and mx.metal.is_available())
        except Exception:
            _METAL_OK = False
    return _METAL_OK


_BACKENDS = ("metal", "mlx_gpu", "cpu")
_BACKEND: str | None = None


def cuda_available() -> bool:
    """True when MLX has a non-Metal GPU (the CUDA backend from ``mlx[cuda]``)."""
    try:
        if hasattr(mx, "cuda"):
            return bool(mx.cuda.is_available())
        return not _metal_available() and bool(mx.is_available(mx.gpu))
    except Exception:
        return False


def q16p1_backend() -> str:
    """Pick the 16+1-bit expert backend once per process.

    - ``metal``  : fused Metal kernels (Apple Silicon).
    - ``mlx_gpu``: portable MLX GPU ops (NVIDIA CUDA via ``mlx[cuda]``, e.g. Google Colab).
    - ``cpu``    : native C99 / NumPy fallback.

    ``NPLUS1_Q16P1_BACKEND`` overrides the choice (``mlx_gpu`` on a Mac checks the CUDA path against Metal).
    """
    global _BACKEND
    if _BACKEND is None:
        forced = os.environ.get("NPLUS1_Q16P1_BACKEND", "").strip().lower()
        if forced:
            if forced not in _BACKENDS:
                raise ValueError(f"NPLUS1_Q16P1_BACKEND must be one of {_BACKENDS}, got {forced!r}")
            if forced == "metal" and not _metal_available():
                raise RuntimeError("NPLUS1_Q16P1_BACKEND=metal but Metal is unavailable")
            _BACKEND = forced
        elif _metal_available():
            _BACKEND = "metal"
        elif cuda_available():
            _BACKEND = "mlx_gpu"
        else:
            _BACKEND = "cpu"
    return _BACKEND


def _get_kernels():
    global _K16_BMV, _K16_GU, _K16_GU_SRAM, _K16_DN, _K16_DN_HALF16, _K16_PF_GU, _K16_PF_DN
    if _K16_BMV is None:
        _K16_BMV = mx.fast.metal_kernel(
            name="q16p1_batched_mv",
            input_names=["x", "masks", "vals"],
            output_names=["out"],
            source=_BATCHED_16P1_SRC,
            ensure_row_contiguous=True,
        )
        _K16_GU = mx.fast.metal_kernel(
            name="q16p1_fused_gu",
            input_names=["x", "slot_ids", "weights", "g_masks", "g_vals", "u_masks", "u_vals"],
            output_names=["act"],
            source=_FUSED_16P1_GATE_UP_SRC,
            ensure_row_contiguous=True,
        )
        _K16_GU_SRAM = mx.fast.metal_kernel(
            name="q16p1_fused_gu_sram",
            input_names=["x", "slot_ids", "weights", "g_masks", "g_vals", "u_masks", "u_vals"],
            output_names=["act"],
            source=_FUSED_16P1_GATE_UP_SRAM_SRC,
            ensure_row_contiguous=True,
        )
        _K16_DN = mx.fast.metal_kernel(
            name="q16p1_fused_dn",
            input_names=["act", "slot_ids", "weights", "d_masks", "d_vals"],
            output_names=["out"],
            source=_FUSED_16P1_DOWN_SRC,
            ensure_row_contiguous=True,
        )
        _K16_DN_HALF16 = mx.fast.metal_kernel(
            name="q16p1_fused_dn_h16",
            input_names=["act", "slot_ids", "weights", "d_masks", "d_vals"],
            output_names=["out"],
            source=_FUSED_16P1_DOWN_HALF16_SRC,
            ensure_row_contiguous=True,
        )
        _K16_PF_GU = mx.fast.metal_kernel(
            name="q16p1_prefill_gu_t8",
            input_names=["x", "g_masks", "g_vals", "u_masks", "u_vals"],
            output_names=["act"],
            source=_PREFILL_16P1_GATE_UP_TILED_SRC,
            ensure_row_contiguous=True,
        )
        _K16_PF_DN = mx.fast.metal_kernel(
            name="q16p1_prefill_dn_t8",
            input_names=["act", "d_masks", "d_vals"],
            output_names=["out"],
            source=_PREFILL_16P1_DOWN_TILED_SRC,
            ensure_row_contiguous=True,
        )
    return _K16_BMV, _K16_GU, _K16_GU_SRAM, _K16_DN, _K16_DN_HALF16, _K16_PF_GU, _K16_PF_DN


# ---------------------------------------------------------------------------
# Cross-Platform Intel x86_64 (AVX2/F16C/TZCNT) & Snapdragon ARM64 (NEON/FP16/RBIT+CLZ) CPU Backend
# ---------------------------------------------------------------------------

_CPU_Q16P1_C_SRC = r"""
#include <stdint.h>
#include <math.h>
#include <stddef.h>
#include <string.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#ifdef _WIN32
#define Q16P1_EXPORT __declspec(dllexport)
#else
#define Q16P1_EXPORT
#endif
#ifdef _MSC_VER
#include <intrin.h>
static inline unsigned q16p1_ctz32(uint32_t m) {
    unsigned long idx = 0;
    _BitScanForward(&idx, m);
    return (unsigned)idx;
}
#else
static inline unsigned q16p1_ctz32(uint32_t m) {
    return (unsigned)__builtin_ctz(m);
}
#endif

#if defined(__F16C__)
#include <immintrin.h>
static inline float fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}
#elif defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
static inline float fp16_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, sizeof(v));
    return (float)v;
}
#else
static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}
#endif

static inline float q16p1_dot_row(
    const float* x,
    const uint32_t* masks,
    const uint16_t* vals,
    int n_blk
) {
    float acc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        uint32_t m = masks[b];
        const uint16_t* vb = vals + ((size_t)b << 4);
        const float* xb = x + ((size_t)b << 5);
        int i = 0;
        while (m) {
            unsigned bit = q16p1_ctz32(m);
            m &= (m - 1u);
            acc += fp16_to_f32(vb[i++]) * xb[bit];
        }
    }
    return acc;
}

#ifdef __APPLE__
typedef struct {
    const float* x;
    const uint32_t* masks;
    const uint16_t* vals;
    float* out;
    int E, M, N_blk, chunk;
} Bmv16Ctx;

static void bmv16_worker(void* arg, size_t ci) {
    const Bmv16Ctx* c = (const Bmv16Ctx*)arg;
    const size_t total = (size_t)c->E * (size_t)c->M;
    const size_t start = ci * (size_t)c->chunk;
    size_t end = start + (size_t)c->chunk;
    if (end > total) end = total;
    const size_t K = (size_t)c->N_blk << 5;
    for (size_t row = start; row < end; ++row) {
        const size_t e = row / (size_t)c->M;
        const float* xr = c->x + e * K;
        const size_t off = row * (size_t)c->N_blk;
        c->out[row] = q16p1_dot_row(xr, c->masks + off, c->vals + (off << 4), c->N_blk);
    }
}

typedef struct {
    const float* x;
    const uint32_t *gm, *um;
    const uint16_t *gv, *uv;
    float* act_buf;
    size_t slot;
    int d_ff, n_blk_in, chunk;
} Gu16Ctx;

static void gu16_worker(void* arg, size_t ci) {
    const Gu16Ctx* c = (const Gu16Ctx*)arg;
    const int start = (int)ci * c->chunk;
    int end = start + c->chunk;
    if (end > c->d_ff) end = c->d_ff;
    for (int m = start; m < end; ++m) {
        const size_t row = c->slot * (size_t)c->d_ff + (size_t)m;
        const size_t off = row * (size_t)c->n_blk_in;
        float g = q16p1_dot_row(c->x, c->gm + off, c->gv + (off << 4), c->n_blk_in);
        float u = q16p1_dot_row(c->x, c->um + off, c->uv + (off << 4), c->n_blk_in);
        c->act_buf[m] = (g / (1.0f + expf(-g))) * u;
    }
}

typedef struct {
    const float* act_buf;
    const uint32_t* dm;
    const uint16_t* dv;
    float* out;
    size_t slot;
    float w_e;
    int D, n_blk_ff, chunk;
} Dn16Ctx;

static void dn16_worker(void* arg, size_t ci) {
    const Dn16Ctx* c = (const Dn16Ctx*)arg;
    const int start = (int)ci * c->chunk;
    int end = start + c->chunk;
    if (end > c->D) end = c->D;
    for (int m = start; m < end; ++m) {
        const size_t row = c->slot * (size_t)c->D + (size_t)m;
        const size_t off = row * (size_t)c->n_blk_ff;
        float acc = q16p1_dot_row(c->act_buf, c->dm + off, c->dv + (off << 4), c->n_blk_ff);
        c->out[m] += acc * c->w_e;
    }
}
#endif

Q16P1_EXPORT void q16p1_batched_matvec_f32(
    const float* x,
    const uint32_t* masks,
    const uint16_t* vals,
    float* out,
    int E, int M, int N_blk
) {
    const size_t total = (size_t)E * (size_t)M;
#ifdef __APPLE__
    if (total >= 256) {
        const int chunk = 64;
        Bmv16Ctx ctx = { x, masks, vals, out, E, M, N_blk, chunk };
        size_t n_chunks = (total + (size_t)chunk - 1u) / (size_t)chunk;
        dispatch_apply_f(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, bmv16_worker);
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
        const size_t off = row * (size_t)N_blk;
        out[row] = q16p1_dot_row(xr, masks + off, vals + (off << 4), N_blk);
    }
}

Q16P1_EXPORT void q16p1_fused_moe_f32(
    const float* x,
    const int32_t* slot_ids,
    const float* weights,
    const uint32_t* g_masks, const uint16_t* g_vals,
    const uint32_t* u_masks, const uint16_t* u_vals,
    const uint32_t* d_masks, const uint16_t* d_vals,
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
            Gu16Ctx ctx = { x, g_masks, u_masks, g_vals, u_vals, act_buf, slot, d_ff, n_blk_in, chunk };
            size_t n_chunks = ((size_t)d_ff + (size_t)chunk - 1u) / (size_t)chunk;
            dispatch_apply_f(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, gu16_worker);
        } else
#endif
        {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(d_ff >= 256)
#endif
            for (int m = 0; m < d_ff; ++m) {
                const size_t row = slot * (size_t)d_ff + (size_t)m;
                const size_t off = row * (size_t)n_blk_in;
                float g = q16p1_dot_row(x, g_masks + off, g_vals + (off << 4), n_blk_in);
                float u = q16p1_dot_row(x, u_masks + off, u_vals + (off << 4), n_blk_in);
                act_buf[m] = (g / (1.0f + expf(-g))) * u;
            }
        }
#ifdef __APPLE__
        if (D >= 256) {
            const int chunk = 64;
            Dn16Ctx ctx = { act_buf, d_masks, d_vals, out, slot, w_e, D, n_blk_ff, chunk };
            size_t n_chunks = ((size_t)D + (size_t)chunk - 1u) / (size_t)chunk;
            dispatch_apply_f(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, dn16_worker);
        } else
#endif
        {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(D >= 256)
#endif
            for (int m = 0; m < D; ++m) {
                const size_t row = slot * (size_t)D + (size_t)m;
                const size_t off = row * (size_t)n_blk_ff;
                float acc = q16p1_dot_row(act_buf, d_masks + off, d_vals + (off << 4), n_blk_ff);
                out[m] += acc * w_e;
            }
        }
    }
}
"""

_CPU_LIB: ctypes.CDLL | None = None
_CPU_LIB_TRIED = False
_BIT_POS_32_NP = np.arange(32, dtype=np.uint32)


def _get_cpu_q16p1_lib() -> ctypes.CDLL | None:
    """Build or load native C99 AVX2/F16C/TZCNT or Snapdragon ARM64/NEON shared library."""
    global _CPU_LIB, _CPU_LIB_TRIED
    if _CPU_LIB_TRIED:
        return _CPU_LIB
    _CPU_LIB_TRIED = True
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        return None
    sys_name = platform.system()
    cache_dir = (
        Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))) / "nplus1-moe"
        if sys_name == "Windows"
        else Path.home() / ".cache" / "nplus1-moe"
    )
    arch = platform.machine().lower()
    ext = ".dylib" if sys_name == "Darwin" else (".dll" if sys_name == "Windows" else ".so")
    so_path = cache_dir / f"libq16p1_cpu_{arch}_v1{ext}"
    try:
        if not so_path.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            c_path = cache_dir / f"q16p1_cpu_{arch}_v1.c"
            c_path.write_text(_CPU_Q16P1_C_SRC)
            tmp_so = cache_dir / f"libq16p1_cpu_{arch}_v1.tmp{ext}"
            base_flags = [cc, "-O3", "-shared", str(c_path), "-o", str(tmp_so)]
            if sys_name != "Windows":
                base_flags.insert(3, "-fPIC")
                base_flags.append("-lm")
            if arch in ("x86_64", "amd64"):
                base_flags.insert(2, "-march=native")
            elif arch in ("arm64", "aarch64"):
                base_flags.insert(2, "-mcpu=native" if sys_name != "Windows" else "-march=armv8.2-a+fp16")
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
                    safe_flags = [f for f in base_flags if not f.startswith(("-march=", "-mcpu="))]
                    subprocess.run(safe_flags, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(str(so_path))
        f32_p = ctypes.POINTER(ctypes.c_float)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u16_p = ctypes.POINTER(ctypes.c_uint16)
        lib.q16p1_batched_matvec_f32.argtypes = [f32_p, u32_p, u16_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.q16p1_fused_moe_f32.argtypes = [
            f32_p, i32_p, f32_p,
            u32_p, u16_p,
            u32_p, u16_p,
            u32_p, u16_p,
            f32_p, f32_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        _CPU_LIB = lib
    except Exception:
        _CPU_LIB = None
    return _CPU_LIB


def _dequant_16p1_np(masks: np.ndarray, vals: np.ndarray) -> np.ndarray:
    M, n_blk = masks.shape
    active = ((masks[..., None] >> _BIT_POS_32_NP) & np.uint32(1)).astype(bool)
    W = np.zeros((M, n_blk, 32), dtype=np.float32)
    W[active] = vals.astype(np.float32).ravel()
    return W.reshape(M, n_blk * 32)


def q16p1_batched_matvec_cpu(x: mx.array, masks: mx.array, vals: mx.array) -> mx.array:
    """CPU/Intel/Snapdragon-compatible 16+1-bit batched matvec (native C99 with NumPy fallback)."""
    mx.eval(x, masks, vals)
    x_np = np.ascontiguousarray(np.asarray(x.astype(mx.float32)), dtype=np.float32)
    m_np = np.ascontiguousarray(np.asarray(masks), dtype=np.uint32)
    v_f16 = np.ascontiguousarray(np.asarray(vals), dtype=np.float16)
    v_u16 = v_f16.view(np.uint16)
    E, M, N_blk = m_np.shape
    lib = _get_cpu_q16p1_lib()
    if lib is not None:
        out_np = np.empty((E, M), dtype=np.float32)
        lib.q16p1_batched_matvec_f32(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            v_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            E, M, N_blk,
        )
        return mx.array(out_np, dtype=mx.float16)
    out_np = np.empty((E, M), dtype=np.float32)
    for e in range(E):
        out_np[e] = _dequant_16p1_np(m_np[e], v_f16[e]) @ x_np[e]
    return mx.array(out_np, dtype=mx.float16)


def q16p1_fused_moe_forward_cpu(
    x_1d: mx.array,
    slot_ids: mx.array,
    weights: mx.array,
    g_masks: mx.array,
    g_vals: mx.array,
    u_masks: mx.array,
    u_vals: mx.array,
    d_masks: mx.array,
    d_vals: mx.array,
) -> mx.array:
    """CPU/Intel/Snapdragon-compatible fused 16+1-bit MoE forward (native C99 with NumPy fallback)."""
    mx.eval(x_1d, slot_ids, weights, g_masks, g_vals, u_masks, u_vals, d_masks, d_vals)
    x_np = np.ascontiguousarray(np.asarray(x_1d.astype(mx.float32)), dtype=np.float32)
    sl_np = np.ascontiguousarray(np.asarray(slot_ids), dtype=np.int32)
    w_np = np.ascontiguousarray(np.asarray(weights.astype(mx.float32)), dtype=np.float32)
    gm_np = np.ascontiguousarray(np.asarray(g_masks), dtype=np.uint32)
    gv_f16 = np.ascontiguousarray(np.asarray(g_vals), dtype=np.float16)
    um_np = np.ascontiguousarray(np.asarray(u_masks), dtype=np.uint32)
    uv_f16 = np.ascontiguousarray(np.asarray(u_vals), dtype=np.float16)
    dm_np = np.ascontiguousarray(np.asarray(d_masks), dtype=np.uint32)
    dv_f16 = np.ascontiguousarray(np.asarray(d_vals), dtype=np.float16)
    E, d_ff, D = sl_np.shape[0], gm_np.shape[1], dm_np.shape[1]
    lib = _get_cpu_q16p1_lib()
    if lib is not None:
        act_buf = np.empty((d_ff,), dtype=np.float32)
        out_np = np.empty((D,), dtype=np.float32)
        lib.q16p1_fused_moe_f32(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gm_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            gv_f16.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            um_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            uv_f16.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            dm_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            dv_f16.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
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
        g = _dequant_16p1_np(gm_np[s], gv_f16[s]) @ x_np
        u = _dequant_16p1_np(um_np[s], uv_f16[s]) @ x_np
        act = (g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))) * u
        out_np += (_dequant_16p1_np(dm_np[s], dv_f16[s]) @ act) * w_e
    return mx.array(out_np, dtype=mx.float16)


_BIT_POS_32_MX: mx.array | None = None


def _dequant_16p1_ops(masks: mx.array, vals: mx.array) -> mx.array:
    """Reference MLX-ops dequant of 16+1-bit weights: masks ``(..., M, N_blk)`` + vals ``(..., M, N_blk, 16)`` -> ``(..., M, N_blk*32)`` fp16.

    The i-th kept value belongs to the i-th set mask bit in ascending bit order (same as Metal ``ctz``).
    """
    global _BIT_POS_32_MX
    if _BIT_POS_32_MX is None:
        _BIT_POS_32_MX = mx.arange(32, dtype=mx.uint32)
    vals = vals.reshape(*masks.shape, 16).astype(mx.float16)
    bits = (masks[..., None] >> _BIT_POS_32_MX) & mx.array(1, dtype=mx.uint32)
    pos = mx.clip(mx.cumsum(bits.astype(mx.int32), axis=-1) - 1, 0, 15)
    W = mx.where(bits.astype(mx.bool_), mx.take_along_axis(vals, pos, axis=-1), mx.array(0.0, dtype=mx.float16))
    return W.reshape(*masks.shape[:-1], masks.shape[-1] * 32)


# One CUDA thread per 32-weight block: same result as _dequant_16p1_ops in a single launch
# (the ops version is ~8 kernels with large uint32/int32 temporaries per weight matrix).
_DEQUANT_CUDA_SOURCE = """
    int total = 1;
    for (int i = 0; i < masks_ndim; ++i) total *= masks_shape[i];
    const size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= (size_t)total) return;
    const uint32_t m = masks[blk];
    const auto* v = vals + blk * 16;
    auto* w = W + blk * 32;
    int j = 0;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
      if ((m >> b) & 1u) {
        w[b] = static_cast<OutT>(static_cast<float>(v[j < 16 ? j : 15]));
        ++j;
      } else {
        w[b] = static_cast<OutT>(0.0f);
      }
    }
"""
_DEQUANT_CUDA_KERNEL = None
_DEQUANT_CUDA_OK: bool | None = None


def _cuda_dequant_enabled() -> bool:
    """Use the CUDA dequant kernel on NVIDIA GPUs (``NPLUS1_CUDA_DEQUANT=0`` keeps the ops version)."""
    global _DEQUANT_CUDA_OK
    if _DEQUANT_CUDA_OK is None:
        _DEQUANT_CUDA_OK = (
            os.environ.get("NPLUS1_CUDA_DEQUANT", "1") != "0"
            and not _metal_available()
            and cuda_available()
            and hasattr(mx.fast, "cuda_kernel")
        )
    return _DEQUANT_CUDA_OK


def _dequant_16p1_cuda(masks: mx.array, vals: mx.array, dtype=mx.float16) -> mx.array:
    global _DEQUANT_CUDA_KERNEL
    if _DEQUANT_CUDA_KERNEL is None:
        _DEQUANT_CUDA_KERNEL = mx.fast.cuda_kernel(
            name="nplus1_dequant_16p1",
            input_names=["masks", "vals"],
            output_names=["W"],
            source=_DEQUANT_CUDA_SOURCE,
        )
    n_blocks = 1
    for d in masks.shape:
        n_blocks *= int(d)
    out_shape = (*masks.shape[:-1], masks.shape[-1] * 32)
    return _DEQUANT_CUDA_KERNEL(
        inputs=[masks.astype(mx.uint32), vals.reshape(*masks.shape, 16).astype(mx.float16)],
        template=[("OutT", dtype)],
        grid=(n_blocks, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )[0]


def _dequant_16p1_mx(masks: mx.array, vals: mx.array, dtype=mx.float16) -> mx.array:
    """Exact on-GPU dequant of 16+1-bit weights to ``dtype``: masks ``(..., M, N_blk)`` + vals ``(..., M, N_blk, 16)`` -> ``(..., M, N_blk*32)``."""
    if _cuda_dequant_enabled():
        return _dequant_16p1_cuda(masks, vals, dtype)
    W = _dequant_16p1_ops(masks, vals)
    return W if dtype == mx.float16 else W.astype(dtype)


def _silu_f32(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def q16p1_batched_matvec_mx(x: mx.array, masks: mx.array, vals: mx.array) -> mx.array:
    """Portable MLX GPU batched matvec: x ``(E, K)`` @ W_16p1^T -> ``(E, M)`` fp16 (fp32 accumulation)."""
    W = _dequant_16p1_mx(masks, vals, mx.float32)
    return mx.matmul(W, x.astype(mx.float32)[..., None])[..., 0].astype(mx.float16)


def q16p1_fused_moe_forward_mx(
    x_1d: mx.array,
    slot_ids: mx.array,
    weights: mx.array,
    g_masks: mx.array,
    g_vals: mx.array,
    u_masks: mx.array,
    u_vals: mx.array,
    d_masks: mx.array,
    d_vals: mx.array,
) -> mx.array:
    """Portable MLX GPU fused MoE decode: dequantizes only the selected slab slots, SwiGLU, weighted sum."""
    x = x_1d.reshape(-1).astype(mx.float32)
    Wg = _dequant_16p1_mx(g_masks[slot_ids], g_vals[slot_ids], mx.float32)
    Wu = _dequant_16p1_mx(u_masks[slot_ids], u_vals[slot_ids], mx.float32)
    Wd = _dequant_16p1_mx(d_masks[slot_ids], d_vals[slot_ids], mx.float32)
    g = mx.matmul(Wg, x[:, None])[..., 0]
    u = mx.matmul(Wu, x[:, None])[..., 0]
    act = (_silu_f32(g) * u).astype(mx.float16).astype(mx.float32)  # Metal stores act as fp16
    outs = mx.matmul(Wd, act[..., None])[..., 0]
    return mx.sum(outs * weights.astype(mx.float32)[:, None], axis=0).astype(mx.float16)


def q16p1_prefill_mlp_mx(
    x: mx.array,
    gm: mx.array, gv: mx.array,
    um: mx.array, uv: mx.array,
    dm: mx.array, dv: mx.array,
) -> mx.array:
    """Portable MLX GPU multi-token SwiGLU for one 16+1-bit expert: x ``(T, D)`` -> ``(T, D)`` fp16."""
    xf = x.astype(mx.float32)
    g = mx.matmul(xf, _dequant_16p1_mx(gm, gv, mx.float32).T)
    u = mx.matmul(xf, _dequant_16p1_mx(um, uv, mx.float32).T)
    act = (_silu_f32(g) * u).astype(mx.float16).astype(mx.float32)
    return mx.matmul(act, _dequant_16p1_mx(dm, dv, mx.float32).T).astype(mx.float16)


def q16p1_prefill_experts_mx(
    x: mx.array,
    slots: list[int],
    tokens: list[np.ndarray],
    weights: list[np.ndarray],
    slabs,
    max_experts: int = 32,
) -> mx.array:
    """Weighted sum of many resident 16+1-bit experts over their routed tokens: x ``(T, D)`` -> ``(T, D)`` fp32.

    Same math as calling :func:`q16p1_prefill_mlp_mx` per expert, but experts with a similar token
    count share one batched matmul (padded with zero-weight rows). ~250 experts per layer then need
    a few dozen GPU launches instead of thousands, which is what limits CUDA throughput.
    """
    T, D = x.shape
    xf = x.astype(mx.float32)
    y_acc = mx.zeros((T, D), dtype=mx.float32)
    buckets: dict[int, list[int]] = {}
    for i, tok in enumerate(tokens):
        buckets.setdefault(1 << (len(tok) - 1).bit_length(), []).append(i)
    for n, members in sorted(buckets.items()):
        for start in range(0, len(members), max_experts):
            part = members[start : start + max_experts]
            tok_np = np.zeros((len(part), n), dtype=np.int32)
            wt_np = np.zeros((len(part), n), dtype=np.float32)
            for row, i in enumerate(part):
                tok_np[row, : len(tokens[i])] = tokens[i]
                wt_np[row, : len(weights[i])] = weights[i]
            tok = mx.array(tok_np)
            slot = mx.array([slots[i] for i in part], dtype=mx.int32)
            gm, gv, um, uv, dm, dv = (t[slot] for t in slabs)
            xs = xf[tok]  # (E, n, D)
            g = mx.matmul(xs, _dequant_16p1_mx(gm, gv, mx.float32).swapaxes(-1, -2))
            u = mx.matmul(xs, _dequant_16p1_mx(um, uv, mx.float32).swapaxes(-1, -2))
            act = (_silu_f32(g) * u).astype(mx.float16).astype(mx.float32)
            y = mx.matmul(act, _dequant_16p1_mx(dm, dv, mx.float32).swapaxes(-1, -2)).astype(mx.float16)
            y = y.astype(mx.float32) * mx.array(wt_np)[..., None]
            y_acc = y_acc.at[tok.reshape(-1)].add(y.reshape(-1, D))
            mx.eval(y_acc)  # frees this group's dequantized weights
    return y_acc


def _pick_sram_bucket(dim: int) -> int:
    for b in (512, 1024, 2048, 4096, 8192):
        if dim <= b:
            return b
    return 0


def q16p1_batched_matvec(x: mx.array, masks: mx.array, vals: mx.array) -> mx.array:
    """Batched 16+1-bit Metal/MLX-GPU/CPU matvec for prefill: x (E, K) @ W_16p1^T -> (E, M)."""
    backend = q16p1_backend()
    if backend == "mlx_gpu":
        return q16p1_batched_matvec_mx(x, masks, vals)
    if backend == "cpu":
        return q16p1_batched_matvec_cpu(x, masks, vals)
    bmv, _, _, _, _, _, _ = _get_kernels()
    E, M, _ = masks.shape
    return bmv(
        inputs=[x.astype(mx.float16), masks, vals],
        grid=(((M + 7) // 8) * 256, E, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(E, M)],
        output_dtypes=[mx.float16],
    )[0]


def q16p1_fused_moe_forward(
    x_1d: mx.array,
    slot_ids: mx.array,
    weights: mx.array,
    g_masks: mx.array,
    g_vals: mx.array,
    u_masks: mx.array,
    u_vals: mx.array,
    d_masks: mx.array,
    d_vals: mx.array,
) -> mx.array:
    """2-launch zero-copy fused Metal (M1-M6+), portable MLX GPU (CUDA), or CPU forward for 16+1-bit (9.0 bpw)."""
    backend = q16p1_backend()
    if backend == "mlx_gpu":
        return q16p1_fused_moe_forward_mx(x_1d, slot_ids, weights, g_masks, g_vals, u_masks, u_vals, d_masks, d_vals)
    if backend == "cpu":
        return q16p1_fused_moe_forward_cpu(x_1d, slot_ids, weights, g_masks, g_vals, u_masks, u_vals, d_masks, d_vals)
    _, k_gu, k_gu_sram, k_dn, k_dn_h16, _, _ = _get_kernels()
    K = slot_ids.shape[0]
    D_ff = g_masks.shape[1]
    D = d_masks.shape[1]
    n_blk_ff = d_masks.shape[2]
    x_f16 = x_1d.astype(mx.float16)
    w_f32 = weights.astype(mx.float32)

    k_sh = _pick_sram_bucket(D)
    if k_sh > 0:
        act = k_gu_sram(
            inputs=[x_f16, slot_ids, w_f32, g_masks, g_vals, u_masks, u_vals],
            template=[("K_SH", k_sh)],
            grid=(((D_ff + 7) // 8) * 256, K, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(K, D_ff)],
            output_dtypes=[mx.float16],
        )[0]
    else:
        act = k_gu(
            inputs=[x_f16, slot_ids, w_f32, g_masks, g_vals, u_masks, u_vals],
            grid=(((D_ff + 7) // 8) * 256, K, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(K, D_ff)],
            output_dtypes=[mx.float16],
        )[0]

    if n_blk_ff <= 16:
        return k_dn_h16(
            inputs=[act, slot_ids, w_f32, d_masks, d_vals],
            grid=(((D + 15) // 16) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(D,)],
            output_dtypes=[mx.float16],
        )[0]
    return k_dn(
        inputs=[act, slot_ids, w_f32, d_masks, d_vals],
        grid=(((D + 7) // 8) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(D,)],
        output_dtypes=[mx.float16],
    )[0]


def q16p1_prefill_mlp(
    x: mx.array,
    g_masks: mx.array, g_vals: mx.array,
    u_masks: mx.array, u_vals: mx.array,
    d_masks: mx.array, d_vals: mx.array,
) -> mx.array:
    """Zero-copy BT=8 register-tiled multi-token SwiGLU MLP for single 16+1-bit expert (8x less DRAM!)."""
    gm = g_masks[0] if g_masks.ndim == 3 else g_masks
    gv = g_vals[0] if g_vals.ndim == 4 else g_vals
    um = u_masks[0] if u_masks.ndim == 3 else u_masks
    uv = u_vals[0] if u_vals.ndim == 4 else u_vals
    dm = d_masks[0] if d_masks.ndim == 3 else d_masks
    dv = d_vals[0] if d_vals.ndim == 4 else d_vals

    T = x.shape[0]
    d_ff = gm.shape[0]
    D = dm.shape[0]
    backend = q16p1_backend()
    if backend == "mlx_gpu":
        return q16p1_prefill_mlp_mx(x, gm, gv, um, uv, dm, dv)
    if backend == "cpu":
        mx.eval(x, gm, gv, um, uv, dm, dv)
        x_np = np.asarray(x.astype(mx.float32))
        Wg = _dequant_16p1_np(np.asarray(gm), np.asarray(gv))
        Wu = _dequant_16p1_np(np.asarray(um), np.asarray(uv))
        Wd = _dequant_16p1_np(np.asarray(dm), np.asarray(dv))
        g = x_np @ Wg.T
        u = x_np @ Wu.T
        act_np = (g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))) * u
        return mx.array(act_np @ Wd.T, dtype=mx.float16)

    _, _, _, _, _, k_pf_gu, k_pf_dn = _get_kernels()
    t_tiles = (T + 7) // 8
    (act,) = k_pf_gu(
        inputs=[x.astype(mx.float16), gm, gv, um, uv],
        grid=(((d_ff + 7) // 8) * 256, t_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, d_ff)],
        output_dtypes=[mx.float16],
    )
    (out,) = k_pf_dn(
        inputs=[act, dm, dv],
        grid=(((D + 7) // 8) * 256, t_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, D)],
        output_dtypes=[mx.float16],
    )
    return out


def quantize_16p1bit_sorted(W: np.ndarray, k_active: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude-sort each 32-weight block, keep top-16 True weights in exact lossless FP16.

    Returns:
        masks : uint32 (M, K//32)      — 1-bit True/False mask
        vals  : float16 (M, K//32, 16) — exact FP16 values of the 16 True weights in ascending bit order
    """
    assert k_active == 16, "16+1-bit uses k_active=16 (50% skip, 9.0 bpw)"
    W_f16 = np.ascontiguousarray(W, dtype=np.float16)
    M, K = W_f16.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    N_blk = K // 32

    W_blk = W_f16.reshape(M, N_blk, 32)
    top_idx = np.argpartition(-np.abs(W_blk), 15, axis=-1)[..., :16]
    top_idx = np.sort(top_idx, axis=-1)  # Ascending bit order to match Metal ctz()

    masks = np.bitwise_or.reduce((np.uint32(1) << top_idx.astype(np.uint32)), axis=-1)
    vals = np.take_along_axis(W_blk, top_idx, axis=-1)  # (M, N_blk, 16) float16
    return masks.astype(np.uint32), np.ascontiguousarray(vals, dtype=np.float16)


@dataclass(frozen=True)
class Q16P1PacketLayout:
    """4 KB-aligned SSD packet layout for 1 MoE expert in Custom 16+1-bit (9.0 bpw)."""

    d_model: int
    d_ff: int
    slices: tuple[tuple[str, int, int, tuple[int, ...], np.dtype], ...]
    raw_bytes: int
    aligned_bytes: int

    @classmethod
    def build(cls, d_model: int, d_ff: int) -> "Q16P1PacketLayout":
        nb_d = d_model // 32
        nb_f = d_ff // 32
        specs = [
            ("gate_mask", (d_ff, nb_d), np.dtype(np.uint32)),
            ("gate_val", (d_ff, nb_d, 16), np.dtype(np.float16)),
            ("up_mask", (d_ff, nb_d), np.dtype(np.uint32)),
            ("up_val", (d_ff, nb_d, 16), np.dtype(np.float16)),
            ("down_mask", (d_model, nb_f), np.dtype(np.uint32)),
            ("down_val", (d_model, nb_f, 16), np.dtype(np.float16)),
        ]
        slices = []
        off = 0
        for name, shape, dt in specs:
            off = align_up(off, 8)
            sz = int(np.prod(shape)) * dt.itemsize
            slices.append((name, off, off + sz, shape, dt))
            off += sz
        return cls(d_model, d_ff, tuple(slices), off, align_up(off, PAGE_SIZE))


class Q16P1SSDStore:
    """4 KB-aligned direct-IO SSD reader for Custom 16+1-bit (9.0 bpw) MoE packfiles."""

    def __init__(self, path: str | Path, nocache: bool = True, io_threads: int = 8):
        self.path = Path(path)
        self.fd = os.open(str(self.path), _O_RDONLY_BIN)
        self._io_lock = threading.Lock()
        if nocache and fcntl is not None and F_NOCACHE:
            try:
                fcntl.fcntl(self.fd, F_NOCACHE, 1)
            except OSError:
                pass
        hdr = pread_exact(self.fd, HEADER_SIZE, 0, self._io_lock)
        magic, _ver, total_slots, d_model, d_ff, aligned_bytes = struct.unpack("<8sIIIII", hdr[:28])
        if magic != MAGIC_16P1:
            raise ValueError(f"Bad Q16P1 magic {magic!r} in {self.path}")
        self.num_slots = total_slots
        self.total_slots = total_slots
        self.d_model = d_model
        self.d_ff = d_ff
        self.layout = Q16P1PacketLayout.build(d_model, d_ff)
        assert self.layout.aligned_bytes == aligned_bytes
        self.stats = StreamStats()
        self._pool = ThreadPoolExecutor(max_workers=io_threads) if io_threads > 1 else None

    def reset_stats(self):
        self.stats = StreamStats()

    def _read_slot(self, slot: int) -> tuple[np.ndarray, ...]:
        buf = pread_exact(self.fd, self.layout.aligned_bytes, HEADER_SIZE + (slot % self.num_slots) * self.layout.aligned_bytes, self._io_lock)
        mv = memoryview(buf)
        return tuple(np.frombuffer(mv[s:e], dtype=dt).reshape(sh) for _, s, e, sh, dt in self.layout.slices)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
