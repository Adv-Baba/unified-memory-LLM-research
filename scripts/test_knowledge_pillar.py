#!/usr/bin/env python3
"""Fast Self-Test (<3s, zero model download): Verify +1 Knowledge Pillar Formation."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from nplus1_moe.knowledge_pillar import (
    KnowledgePillarBuilder,
    KnowledgePillarConfig,
    compute_low_rank_projection,
    dequantize_2p1_matrix,
    dequantize_4p1_matrix,
    dequantize_16p1_matrix,
    inspect_shared_experts,
    select_broad_experts,
    subtract_pillar_subspace,
)
from nplus1_moe.q2p1 import HEADER_SIZE, quantize_2p1bit_sorted
from nplus1_moe.q4p1 import MAGIC_4P1, Q4P1PacketLayout, quantize_4p1bit_sorted
from nplus1_moe.q16p1 import quantize_16p1bit_sorted


def _ref_dequant_4p1(masks, vals, scales):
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


def _write_synthetic_4p1_packfile(path: Path, experts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    d_ff, d_model = experts[0][0].shape
    layout = Q4P1PacketLayout.build(d_model, d_ff)
    hdr = bytearray(HEADER_SIZE)
    hdr[:28] = struct.pack("<8sIIIII", MAGIC_4P1, 1, len(experts), d_model, d_ff, layout.aligned_bytes)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    try:
        os.pwrite(fd, hdr, 0)
        for slot, (wg, wu, wd) in enumerate(experts):
            gm, gv, gs = quantize_4p1bit_sorted(wg)
            um, uv, us = quantize_4p1bit_sorted(wu)
            dm, dv, ds = quantize_4p1bit_sorted(wd)
            tmap = {
                "gate_mask": gm, "gate_val": gv, "gate_scale": gs,
                "up_mask": um, "up_val": uv, "up_scale": us,
                "down_mask": dm, "down_val": dv, "down_scale": ds,
            }
            buf = bytearray(layout.aligned_bytes)
            for name, s, e, _sh, dt in layout.slices:
                buf[s:e] = np.ascontiguousarray(tmap[name], dtype=dt).tobytes()
            os.pwrite(fd, buf, HEADER_SIZE + slot * layout.aligned_bytes)
    finally:
        os.close(fd)


def test_vectorized_dequantizers() -> None:
    rng = np.random.default_rng(7)
    W = rng.standard_normal((64, 128)).astype(np.float32) * 0.05

    # 4+1-bit exact parity
    m4, v4, s4 = quantize_4p1bit_sorted(W)
    w4_vec = dequantize_4p1_matrix(m4, v4, s4)
    w4_ref = _ref_dequant_4p1(m4, v4, s4)
    assert np.allclose(w4_vec, w4_ref, atol=1e-6), "4+1 vectorized dequant mismatch"

    # 2+1-bit (16:32 and 8:32)
    for k_act in (16, 8):
        m2, v2, s2, lut2 = quantize_2p1bit_sorted(W, k_active=k_act)
        w2_vec = dequantize_2p1_matrix(m2, v2, s2, lut2, k_active=k_act)
        assert w2_vec.shape == W.shape
        # Check exact 50% / 25% non-zero density
        nnz = int(np.count_nonzero(w2_vec))
        assert nnz == W.shape[0] * (W.shape[1] // 32) * k_act

    # 16+1-bit lossless on kept weights
    m16, v16 = quantize_16p1bit_sorted(W)
    w16_vec = dequantize_16p1_matrix(m16, v16)
    mask_bool = w16_vec != 0
    assert np.allclose(w16_vec[mask_bool], W.astype(np.float16).astype(np.float32)[mask_bool], atol=1e-4)
    print("1. Vectorized 2+1 / 4+1 / 16+1 dequantization parity -> PASS")


def test_keep_existing_shared_expert() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "model_with_shared"
        out_dir = Path(tmp) / "out_shared"
        model_dir.mkdir()

        cfg = {
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 2,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "hidden_size": 64,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
            },
        }
        (model_dir / "config.json").write_text(json.dumps(cfg))

        rng = np.random.default_rng(11)
        dense = {}
        for i in range(2):
            dense[f"model.layers.{i}.mlp.shared_expert.gate_proj.weight"] = mx.array(
                rng.standard_normal((32, 64)).astype(np.float32)
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert.up_proj.weight"] = mx.array(
                rng.standard_normal((32, 64)).astype(np.float32)
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert.down_proj.weight"] = mx.array(
                rng.standard_normal((64, 32)).astype(np.float32)
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert_gate.weight"] = mx.array(
                rng.standard_normal((1, 64)).astype(np.float32)
            ).astype(mx.bfloat16)
        mx.save_safetensors(str(model_dir / "dense_weights.safetensors"), dense)

        info = inspect_shared_experts(model_dir)
        assert info["has_shared_expert"] is True
        assert info["shared_expert_layers"] == [0, 1]

        res = KnowledgePillarBuilder().build(model_dir, out_dir, KnowledgePillarConfig(mode="auto"))
        assert res.strategy == "keep_shared_expert"
        assert res.num_layers == 2
        assert all(l.has_shared_gate for l in res.layers)

        saved = mx.load(res.weights_path)
        assert set(saved.keys()) == set(dense.keys())
        for k in dense:
            assert np.allclose(
                np.asarray(saved[k].astype(mx.float32)),
                np.asarray(dense[k].astype(mx.float32)),
                atol=1e-5,
            )
    print("2. Auto-detect & keep existing shared_expert as +1 anchor -> PASS")


def test_synthesize_centroid_and_low_rank() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "model_no_shared"
        out_mean = Path(tmp) / "out_freq_mean"
        out_lr = Path(tmp) / "out_low_rank"
        model_dir.mkdir()

        num_layers, num_experts, D, F = 2, 8, 64, 32
        cfg = {
            "model_type": "mixtral",
            "num_hidden_layers": num_layers,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "hidden_size": D,
            "moe_intermediate_size": F,
        }
        (model_dir / "config.json").write_text(json.dumps(cfg))
        mx.save_safetensors(
            str(model_dir / "dense_weights.safetensors"),
            {"model.layers.0.mlp.gate.weight": mx.zeros((num_experts, D), dtype=mx.bfloat16)},
        )

        # Build synthetic routed experts where experts 0 and 1 carry a strong shared subspace
        rng = np.random.default_rng(19)
        shared_g = rng.standard_normal((F, D)).astype(np.float32) * 0.1
        shared_u = rng.standard_normal((F, D)).astype(np.float32) * 0.1
        shared_d = rng.standard_normal((D, F)).astype(np.float32) * 0.1

        experts = []
        for _l in range(num_layers):
            for e in range(num_experts):
                scale = 1.0 if e in (0, 1) else 0.05
                wg = scale * shared_g + rng.standard_normal((F, D)).astype(np.float32) * 0.005
                wu = scale * shared_u + rng.standard_normal((F, D)).astype(np.float32) * 0.005
                wd = scale * shared_d + rng.standard_normal((D, F)).astype(np.float32) * 0.005
                experts.append((wg, wu, wd))
        _write_synthetic_4p1_packfile(model_dir / "experts_4p1bit_k16.bin", experts)

        # Simulated calibration scores: experts 0 and 1 dominate general language prompts
        scores = np.array(
            [
                [0.45, 0.35, 0.05, 0.04, 0.03, 0.03, 0.03, 0.02],
                [0.50, 0.30, 0.05, 0.05, 0.03, 0.03, 0.02, 0.02],
            ],
            dtype=np.float64,
        )

        ids, w, frac = select_broad_experts(scores[0], top_broad_experts=4, broad_mass_threshold=0.75)
        assert list(ids) == [0, 1] and abs(frac - 0.80) < 1e-6 and abs(w.sum() - 1.0) < 1e-6

        # Auto mode on model without shared_expert -> synthesizes freq_mean
        res_mean = KnowledgePillarBuilder().build(
            model_dir,
            out_mean,
            KnowledgePillarConfig(mode="auto", aggregation="freq_mean", broad_mass_threshold=0.75, output_dtype="float32"),
            calibration_scores=scores,
        )
        assert res_mean.strategy == "calibration_centroid"
        assert res_mean.has_existing_shared_expert is False
        assert res_mean.layers[0].selected_experts == [0, 1]

        # Low-rank centroid mode -> rank <= 8
        res_lr = KnowledgePillarBuilder().build(
            model_dir,
            out_lr,
            KnowledgePillarConfig(
                mode="auto",
                aggregation="low_rank_centroid",
                svd_rank=8,
                broad_mass_threshold=0.75,
                output_dtype="float32",
            ),
            calibration_scores=scores,
        )
        assert res_lr.layers[0].svd_rank == 8
        assert (res_lr.layers[0].svd_energy_retained or 0.0) > 0.0

        saved_lr = mx.load(res_lr.weights_path)
        wg_lr = np.asarray(saved_lr["model.layers.0.mlp.shared_expert.gate_proj.weight"], dtype=np.float32)
        assert np.linalg.matrix_rank(wg_lr, tol=1e-4) <= 8

        # Residual subtraction reduces norm of the common subspace on expert 0
        resid = subtract_pillar_subspace(experts[0][0], wg_lr, alpha=1.0)
        assert np.linalg.norm(resid) < np.linalg.norm(experts[0][0])
    print("3. Synthesize +1 via freq_mean, low_rank_centroid & residual subtraction -> PASS")


def main() -> None:
    test_vectorized_dequantizers()
    test_keep_existing_shared_expert()
    test_synthesize_centroid_and_low_rank()
    print("ALL +1 KNOWLEDGE PILLAR TESTS PASSED!")


if __name__ == "__main__":
    main()
