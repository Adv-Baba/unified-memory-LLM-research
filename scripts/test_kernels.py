#!/usr/bin/env python3
"""Fast Self-Test (<3s, zero model download): Verify Custom 2+1-bit & 4+1-bit Metal Kernels."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nplus1_moe.moe_runtime import detect_hardware_profile
from nplus1_moe.q2p1 import q2p1_batched_matvec, q2p1_fused_moe_forward, quantize_2p1bit_sorted
from nplus1_moe import q4p1, q16p1
from nplus1_moe.q4p1 import (
    q4p1_batched_matvec,
    q4p1_batched_matvec_cpu,
    q4p1_fused_moe_forward,
    q4p1_fused_moe_forward_cpu,
    q4p1_prefill_mlp,
    quantize_4p1bit_sorted,
)
from nplus1_moe.q16p1 import (
    q16p1_batched_matvec,
    q16p1_batched_matvec_cpu,
    q16p1_fused_moe_forward,
    q16p1_fused_moe_forward_cpu,
    q16p1_prefill_mlp,
    quantize_16p1bit_sorted,
)


def _dequant_2p1(masks, vals, scales, lut):
    M, n_blk = masks.shape
    W = np.zeros((M, n_blk * 32), dtype=np.float32)
    lut_f, sc_f = lut.astype(np.float32), scales.astype(np.float32)
    for m in range(M):
        for b in range(n_blk):
            mask, vp = int(masks[m, b]), int(vals[m, b])
            base = b * 32
            while mask:
                lsb = mask & -mask
                bit = lsb.bit_length() - 1
                mask ^= lsb
                W[m, base + bit] = lut_f[vp & 3] * sc_f[m]
                vp >>= 2
    return W


def _dequant_4p1(masks, vals, scales):
    M, n_blk = masks.shape
    W = np.zeros((M, n_blk * 32), dtype=np.float32)
    sc_f = scales.astype(np.float32)
    for m in range(M):
        for b in range(n_blk):
            mask, vp = int(masks[m, b]), int(vals[m, b])
            base = b * 32
            while mask:
                lsb = mask & -mask
                bit = lsb.bit_length() - 1
                mask ^= lsb
                W[m, base + bit] = ((vp & 15) - 7.5) * sc_f[m]
                vp >>= 4
    return W


def _dequant_16p1(masks, vals):
    M, n_blk = masks.shape
    W = np.zeros((M, n_blk * 32), dtype=np.float32)
    vals_f = vals.astype(np.float32)
    for m in range(M):
        for b in range(n_blk):
            mask = int(masks[m, b])
            base = b * 32
            i = 0
            while mask:
                lsb = mask & -mask
                bit = lsb.bit_length() - 1
                mask ^= lsb
                W[m, base + bit] = vals_f[m, b, i]
                i += 1
    return W


def main():
    rng = np.random.default_rng(42)
    D, F = 512, 256
    Wg = rng.standard_normal((F, D)).astype(np.float32) * 0.02
    Wu = rng.standard_normal((F, D)).astype(np.float32) * 0.02
    Wd = rng.standard_normal((D, F)).astype(np.float32) * 0.02
    x_np = rng.standard_normal(D).astype(np.float32)
    x_f16 = mx.array(x_np, dtype=mx.float16)

    # 1. Test 2+1-bit (16:32)
    gm, gv, gs, lut = quantize_2p1bit_sorted(Wg, 16)
    um, uv, us, _   = quantize_2p1bit_sorted(Wu, 16)
    dm, dv, ds, _   = quantize_2p1bit_sorted(Wd, 16)
    Wg_r, Wu_r, Wd_r = _dequant_2p1(gm, gv, gs, lut), _dequant_2p1(um, uv, us, lut), _dequant_2p1(dm, dv, ds, lut)
    g_r = Wg_r @ x_np
    y_ref2 = Wd_r @ ((g_r / (1.0 + np.exp(-g_r))) * (Wu_r @ x_np))

    y_m2 = q2p1_fused_moe_forward(
        x_f16, mx.array([0], dtype=mx.int32), mx.array([1.0], dtype=mx.float32),
        mx.array(gm)[None], mx.array(gv)[None], mx.array(gs)[None],
        mx.array(um)[None], mx.array(uv)[None], mx.array(us)[None],
        mx.array(dm)[None], mx.array(dv)[None], mx.array(ds)[None],
        mx.array(lut),
    )
    mx.eval(y_m2)
    err2 = float(np.linalg.norm(np.asarray(y_m2, dtype=np.float32) - y_ref2) / (np.linalg.norm(y_ref2) + 1e-9))
    print(f"2+1-bit Fused Metal Kernel Parity: rel_err={err2:.6f} -> PASS")
    assert err2 < 2e-3

    # 2. Test 4+1-bit (16:32)
    gm4, gv4, gs4 = quantize_4p1bit_sorted(Wg, 16)
    um4, uv4, us4 = quantize_4p1bit_sorted(Wu, 16)
    dm4, dv4, ds4 = quantize_4p1bit_sorted(Wd, 16)
    Wg4, Wu4, Wd4 = _dequant_4p1(gm4, gv4, gs4), _dequant_4p1(um4, uv4, us4), _dequant_4p1(dm4, dv4, ds4)
    g4 = Wg4 @ x_np
    y_ref4 = Wd4 @ ((g4 / (1.0 + np.exp(-g4))) * (Wu4 @ x_np))

    y_m4 = q4p1_fused_moe_forward(
        x_f16, mx.array([0], dtype=mx.int32), mx.array([1.0], dtype=mx.float32),
        mx.array(gm4)[None], mx.array(gv4)[None], mx.array(gs4)[None],
        mx.array(um4)[None], mx.array(uv4)[None], mx.array(us4)[None],
        mx.array(dm4)[None], mx.array(dv4)[None], mx.array(ds4)[None],
    )
    mx.eval(y_m4)
    err4 = float(np.linalg.norm(np.asarray(y_m4, dtype=np.float32) - y_ref4) / (np.linalg.norm(y_ref4) + 1e-9))
    print(f"4+1-bit Fused Metal Kernel Parity (Half16 D=512,F=256): rel_err={err4:.6f} -> PASS")
    assert err4 < 2e-3

    # 3. Test 4+1-bit Metal SRAM + Half16 (D=2048, F=512) & 32-lane SRAM (D=2048, F=2048) + zero-weight skip
    for label, D_t, F_t in [("Half16 D=2048,F=512", 2048, 512), ("SRAM32 D=2048,F=2048", 2048, 2048)]:
        E_s = 3
        gm_l, gv_l, gs_l = [], [], []
        um_l, uv_l, us_l = [], [], []
        dm_l, dv_l, ds_l = [], [], []
        x_t = rng.standard_normal(D_t).astype(np.float32)
        w_t = np.array([0.65, 0.0, 0.35], dtype=np.float32)
        y_ref_t = np.zeros((D_t,), dtype=np.float32)
        for ei in range(E_s):
            Wg_e = rng.standard_normal((F_t, D_t)).astype(np.float32) * 0.02
            Wu_e = rng.standard_normal((F_t, D_t)).astype(np.float32) * 0.02
            Wd_e = rng.standard_normal((D_t, F_t)).astype(np.float32) * 0.02
            gm_e, gv_e, gs_e = quantize_4p1bit_sorted(Wg_e, 16)
            um_e, uv_e, us_e = quantize_4p1bit_sorted(Wu_e, 16)
            dm_e, dv_e, ds_e = quantize_4p1bit_sorted(Wd_e, 16)
            gm_l.append(gm_e); gv_l.append(gv_e); gs_l.append(gs_e)
            um_l.append(um_e); uv_l.append(uv_e); us_l.append(us_e)
            dm_l.append(dm_e); dv_l.append(dv_e); ds_l.append(ds_e)
            if w_t[ei] != 0.0:
                g_e = _dequant_4p1(gm_e, gv_e, gs_e) @ x_t
                u_e = _dequant_4p1(um_e, uv_e, us_e) @ x_t
                y_ref_t += (_dequant_4p1(dm_e, dv_e, ds_e) @ ((g_e / (1.0 + np.exp(-g_e))) * u_e)) * w_t[ei]

        sl_mx = mx.array([0, 1, 2], dtype=mx.int32)
        wt_mx = mx.array(w_t, dtype=mx.float32)
        args_mx = (
            mx.array(x_t, dtype=mx.float16), sl_mx, wt_mx,
            mx.array(np.stack(gm_l)), mx.array(np.stack(gv_l)), mx.array(np.stack(gs_l)),
            mx.array(np.stack(um_l)), mx.array(np.stack(uv_l)), mx.array(np.stack(us_l)),
            mx.array(np.stack(dm_l)), mx.array(np.stack(dv_l)), mx.array(np.stack(ds_l)),
        )
        y_metal = q4p1_fused_moe_forward(*args_mx)
        mx.eval(y_metal)
        err_m = float(np.linalg.norm(np.asarray(y_metal, dtype=np.float32) - y_ref_t) / (np.linalg.norm(y_ref_t) + 1e-9))
        print(f"4+1-bit Metal {label} (multi-expert + 0-wt skip): rel_err={err_m:.6f} -> PASS")
        assert err_m < 2e-3

        # 4. Test Intel/CPU native C99 multi-core backend parity
        y_cpu_c = q4p1_fused_moe_forward_cpu(*args_mx)
        mx.eval(y_cpu_c)
        err_c = float(np.linalg.norm(np.asarray(y_cpu_c, dtype=np.float32) - y_ref_t) / (np.linalg.norm(y_ref_t) + 1e-9))
        print(f"4+1-bit CPU/Intel C99 {label}: rel_err={err_c:.6f} -> PASS")
        assert err_c < 2e-3

    # 5. Test CPU/Intel pure NumPy fallback + batched matvec CPU parity
    saved_lib, saved_tried = q4p1._CPU_LIB, q4p1._CPU_LIB_TRIED
    try:
        q4p1._CPU_LIB, q4p1._CPU_LIB_TRIED = None, True
        y_cpu_np = q4p1_fused_moe_forward_cpu(
            x_f16, mx.array([0], dtype=mx.int32), mx.array([1.0], dtype=mx.float32),
            mx.array(gm4)[None], mx.array(gv4)[None], mx.array(gs4)[None],
            mx.array(um4)[None], mx.array(uv4)[None], mx.array(us4)[None],
            mx.array(dm4)[None], mx.array(dv4)[None], mx.array(ds4)[None],
        )
        mx.eval(y_cpu_np)
        err_np = float(np.linalg.norm(np.asarray(y_cpu_np, dtype=np.float32) - y_ref4) / (np.linalg.norm(y_ref4) + 1e-9))
        print(f"4+1-bit CPU NumPy Fallback Parity: rel_err={err_np:.6f} -> PASS")
        assert err_np < 2e-3
    finally:
        q4p1._CPU_LIB, q4p1._CPU_LIB_TRIED = saved_lib, saved_tried

    bmv_m = q4p1_batched_matvec(x_f16[None], mx.array(gm4)[None], mx.array(gv4)[None], mx.array(gs4)[None])
    bmv_c = q4p1_batched_matvec_cpu(x_f16[None], mx.array(gm4)[None], mx.array(gv4)[None], mx.array(gs4)[None])
    mx.eval(bmv_m, bmv_c)
    err_bmv = float(
        np.linalg.norm(np.asarray(bmv_m, dtype=np.float32) - np.asarray(bmv_c, dtype=np.float32))
        / (np.linalg.norm(np.asarray(bmv_m, dtype=np.float32)) + 1e-9)
    )
    print(f"4+1-bit Batched Matvec Metal vs CPU Parity: rel_err={err_bmv:.6f} -> PASS")
    assert err_bmv < 2e-3

    # 5b. Test 16+1-bit (9.0 bpw) Metal SRAM + Half16 (D=2048, F=512) & Barrier-Free (D=2048, F=2048) + CPU/Intel/Snapdragon C99 & NumPy
    for label, D_t, F_t in [("Half16 D=2048,F=512", 2048, 512), ("BarrierFree D=2048,F=2048", 2048, 2048)]:
        E_s = 3
        gm_l, gv_l, um_l, uv_l, dm_l, dv_l = [], [], [], [], [], []
        x_t = rng.standard_normal(D_t).astype(np.float32)
        w_t = np.array([0.65, 0.0, 0.35], dtype=np.float32)
        y_ref16 = np.zeros((D_t,), dtype=np.float32)
        for ei in range(E_s):
            Wg_e = rng.standard_normal((F_t, D_t)).astype(np.float32) * 0.02
            Wu_e = rng.standard_normal((F_t, D_t)).astype(np.float32) * 0.02
            Wd_e = rng.standard_normal((D_t, F_t)).astype(np.float32) * 0.02
            gm_e, gv_e = quantize_16p1bit_sorted(Wg_e, 16)
            um_e, uv_e = quantize_16p1bit_sorted(Wu_e, 16)
            dm_e, dv_e = quantize_16p1bit_sorted(Wd_e, 16)
            gm_l.append(gm_e); gv_l.append(gv_e)
            um_l.append(um_e); uv_l.append(uv_e)
            dm_l.append(dm_e); dv_l.append(dv_e)
            if w_t[ei] != 0.0:
                g_e = _dequant_16p1(gm_e, gv_e) @ x_t
                u_e = _dequant_16p1(um_e, uv_e) @ x_t
                y_ref16 += (_dequant_16p1(dm_e, dv_e) @ ((g_e / (1.0 + np.exp(-g_e))) * u_e)) * w_t[ei]

        args16 = (
            mx.array(x_t, dtype=mx.float16), mx.array([0, 1, 2], dtype=mx.int32), mx.array(w_t, dtype=mx.float32),
            mx.array(np.stack(gm_l)), mx.array(np.stack(gv_l)),
            mx.array(np.stack(um_l)), mx.array(np.stack(uv_l)),
            mx.array(np.stack(dm_l)), mx.array(np.stack(dv_l)),
        )
        y16_m = q16p1_fused_moe_forward(*args16)
        y16_c = q16p1_fused_moe_forward_cpu(*args16)
        mx.eval(y16_m, y16_c)
        err16_m = float(np.linalg.norm(np.asarray(y16_m, dtype=np.float32) - y_ref16) / (np.linalg.norm(y_ref16) + 1e-9))
        err16_c = float(np.linalg.norm(np.asarray(y16_c, dtype=np.float32) - y_ref16) / (np.linalg.norm(y_ref16) + 1e-9))
        print(f"16+1-bit Metal {label} (multi-expert + 0-wt skip): rel_err={err16_m:.6f} -> PASS")
        print(f"16+1-bit CPU/Intel/Snapdragon C99 {label}: rel_err={err16_c:.6f} -> PASS")
        assert err16_m < 2e-3 and err16_c < 2e-3

    # 16+1 NumPy fallback & batched matvec parity
    gm16, gv16 = quantize_16p1bit_sorted(Wg, 16)
    um16, uv16 = quantize_16p1bit_sorted(Wu, 16)
    dm16, dv16 = quantize_16p1bit_sorted(Wd, 16)
    g16_r = _dequant_16p1(gm16, gv16) @ x_np
    y_ref16_s = _dequant_16p1(dm16, dv16) @ ((g16_r / (1.0 + np.exp(-g16_r))) * (_dequant_16p1(um16, uv16) @ x_np))
    saved16_lib, saved16_tried = q16p1._CPU_LIB, q16p1._CPU_LIB_TRIED
    try:
        q16p1._CPU_LIB, q16p1._CPU_LIB_TRIED = None, True
        y16_np = q16p1_fused_moe_forward_cpu(
            x_f16, mx.array([0], dtype=mx.int32), mx.array([1.0], dtype=mx.float32),
            mx.array(gm16)[None], mx.array(gv16)[None],
            mx.array(um16)[None], mx.array(uv16)[None],
            mx.array(dm16)[None], mx.array(dv16)[None],
        )
        mx.eval(y16_np)
        err16_np = float(np.linalg.norm(np.asarray(y16_np, dtype=np.float32) - y_ref16_s) / (np.linalg.norm(y_ref16_s) + 1e-9))
        print(f"16+1-bit CPU NumPy Fallback Parity: rel_err={err16_np:.6f} -> PASS")
        assert err16_np < 2e-3
    finally:
        q16p1._CPU_LIB, q16p1._CPU_LIB_TRIED = saved16_lib, saved16_tried

    bmv16_m = q16p1_batched_matvec(x_f16[None], mx.array(gm16)[None], mx.array(gv16)[None])
    bmv16_c = q16p1_batched_matvec_cpu(x_f16[None], mx.array(gm16)[None], mx.array(gv16)[None])
    mx.eval(bmv16_m, bmv16_c)
    err16_bmv = float(
        np.linalg.norm(np.asarray(bmv16_m, dtype=np.float32) - np.asarray(bmv16_c, dtype=np.float32))
        / (np.linalg.norm(np.asarray(bmv16_m, dtype=np.float32)) + 1e-9)
    )
    print(f"16+1-bit Batched Matvec Metal vs CPU Parity: rel_err={err16_bmv:.6f} -> PASS")
    assert err16_bmv < 2e-3

    # 5c. Test zero-copy BT=8 tiled prefill MLP kernels (T=1, T=7 partial tile, T=19 multi-tile)
    for T_pf in (1, 7, 19):
        x_pf = rng.standard_normal((T_pf, D)).astype(np.float32)
        g4_pf = x_pf @ Wg4.T
        y_pf4_ref = ((g4_pf / (1.0 + np.exp(-g4_pf))) * (x_pf @ Wu4.T)) @ Wd4.T
        y_pf4 = q4p1_prefill_mlp(
            mx.array(x_pf, dtype=mx.float16),
            mx.array(gm4), mx.array(gv4), mx.array(gs4),
            mx.array(um4), mx.array(uv4), mx.array(us4),
            mx.array(dm4), mx.array(dv4), mx.array(ds4),
        )
        g16_pf = x_pf @ _dequant_16p1(gm16, gv16).T
        y_pf16_ref = ((g16_pf / (1.0 + np.exp(-g16_pf))) * (x_pf @ _dequant_16p1(um16, uv16).T)) @ _dequant_16p1(dm16, dv16).T
        y_pf16 = q16p1_prefill_mlp(
            mx.array(x_pf, dtype=mx.float16),
            mx.array(gm16), mx.array(gv16),
            mx.array(um16), mx.array(uv16),
            mx.array(dm16), mx.array(dv16),
        )
        mx.eval(y_pf4, y_pf16)
        e4 = float(np.linalg.norm(np.asarray(y_pf4, dtype=np.float32) - y_pf4_ref) / (np.linalg.norm(y_pf4_ref) + 1e-9))
        e16 = float(np.linalg.norm(np.asarray(y_pf16, dtype=np.float32) - y_pf16_ref) / (np.linalg.norm(y_pf16_ref) + 1e-9))
        print(f"Prefill BT=8 Tiled MLP Parity (T={T_pf:2d}): 4p1={e4:.6f}, 16p1={e16:.6f} -> PASS")
        assert e4 < 2e-3 and e16 < 2e-3

    # 6. Hardware auto-tuner profile detection (M1-M4, Intel & Snapdragon)
    from unittest import mock

    hw = detect_hardware_profile()
    print(
        f"HardwareProfile: {hw.device_name} ({hw.backend}, {hw.arch}, {hw.total_memory_gb:.1f}GB, ws={hw.working_set_gb:.1f}GB) -> "
        f"dense={hw.recommended_dense_bits}b, kv={hw.recommended_kv_bits}b, "
        f"loop_thr={hw.recommended_loop_threshold}, top_p={hw.recommended_coord_top_p}, "
        f"zero_sync={hw.recommended_zero_sync} -> PASS"
    )
    assert hw.total_memory_gb > 0 and hw.recommended_dense_bits in (4, 8)

    with mock.patch("mlx.core.metal.is_available", return_value=True), \
         mock.patch("mlx.core.device_info", return_value={"architecture": "applegpu_g18s", "memory_size": 64 * 1024**3, "max_recommended_working_set_size": 48 * 1024**3}):
        hw_m6 = detect_hardware_profile()
        assert hw_m6.backend == "apple_metal" and hw_m6.recommended_zero_sync_chunk == 12
        print(f"Apple M5/M6+ Profile Mock: {hw_m6.device_name} ({hw_m6.total_memory_gb:.0f}GB) -> chunk={hw_m6.recommended_zero_sync_chunk}, max_um={hw_m6.recommended_max_um_gb}GB -> PASS")

    with mock.patch("mlx.core.metal.is_available", return_value=False), \
         mock.patch("platform.machine", return_value="arm64"), \
         mock.patch("platform.system", return_value="Linux"), \
         mock.patch("platform.processor", return_value="Qualcomm Snapdragon X Elite X1E-80-100"):
        hw_sd = detect_hardware_profile()
        assert hw_sd.backend == "snapdragon_arm64_cpu", f"Expected snapdragon_arm64_cpu, got {hw_sd.backend}"
        assert hw_sd.recommended_dense_bits == 4 and hw_sd.recommended_zero_sync is False
        print(f"Snapdragon Profile Mock: {hw_sd.backend} ({hw_sd.device_name}) -> dense={hw_sd.recommended_dense_bits}b, zero_sync={hw_sd.recommended_zero_sync} -> PASS")

    with mock.patch("mlx.core.metal.is_available", return_value=False), \
         mock.patch("platform.machine", return_value="x86_64"), \
         mock.patch("platform.system", return_value="Linux"), \
         mock.patch("platform.processor", return_value="Intel(R) Core(TM) Ultra 7 258V"):
        hw_intel = detect_hardware_profile()
        assert hw_intel.backend == "intel_x86_cpu", f"Expected intel_x86_cpu, got {hw_intel.backend}"
        assert hw_intel.recommended_dense_bits == 4 and hw_intel.recommended_zero_sync is False
        print(f"Intel Profile Mock: {hw_intel.backend} ({hw_intel.device_name}) -> dense={hw_intel.recommended_dense_bits}b, zero_sync={hw_intel.recommended_zero_sync} -> PASS")
    print("ALL METAL & CPU KERNEL TESTS PASSED!")


if __name__ == "__main__":
    main()
