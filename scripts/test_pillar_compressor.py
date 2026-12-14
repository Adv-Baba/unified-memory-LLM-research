#!/usr/bin/env python3
"""Fast Self-Test (<3s, zero model download): Verify Steps 2-4 (Cluster, Align/Merge, Collapse 256 -> 4+1)."""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nplus1_moe.gemma_repair import project_gemma_mlp_to_pillar_basis
from nplus1_moe.knowledge_pillar import dequantize_expert_slot
from nplus1_moe.moe_runtime import (
    FastSlab4P1MoE,
    _ChunkController,
    _ChunkedDecoderLayer,
    _attach_synthesized_shared_experts,
    build_factorial_basis,
    configure_dynamic_slab,
)
from nplus1_moe.pillar_compressor import (
    CoActivationClusterer,
    FourPlusOneCompressor,
    FrequencyWeightedMerger,
    PillarCompressionConfig,
    RoutingProfile,
    _Differentiable4P1MoE,
    _LayerIOCapture,
    _MLPInputOnlyCapture,
    _capture_student_layer_entry,
    _ste_q4p1,
    adaptive_coord_probs,
    align_expert_neurons,
    collapse_router_gate,
    distill_single_layer_moe,
    select_safe_compressed_layers,
)
from nplus1_moe.q2p1 import HEADER_SIZE
from nplus1_moe.q4p1 import MAGIC_4P1, Q4P1PacketLayout, Q4P1SSDStore, quantize_4p1bit_sorted


def _write_4p1_pack(path: Path, experts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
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


def test_coactivation_clusterer() -> None:
    rng = np.random.default_rng(101)
    E, P, D = 16, 4, 64
    # Plant 4 distinct domain clusters (experts 0..3 -> dom 0, 4..7 -> dom 1, etc.)
    dom_mass = np.full((E, P), 0.02, dtype=np.float64)
    coact = np.zeros((E, E), dtype=np.float64)
    router = rng.standard_normal((E, D)).astype(np.float32) * 0.05
    for p in range(P):
        sl = slice(p * 4, (p + 1) * 4)
        dom_mass[sl, p] = 1.0 + rng.uniform(0, 0.2, size=4)
        coact[sl, sl] = 5.0
        np.fill_diagonal(coact, 0.0)
        base_vec = rng.standard_normal((D,)).astype(np.float32)
        router[sl] += base_vec[None, :]

    labels = CoActivationClusterer().cluster_layer(dom_mass, coact, router, num_pillars=P)
    assert labels.shape == (E,)
    assert len(set(labels.tolist())) == P
    # Each planted block of 4 should map to the same pillar
    for p in range(P):
        block = set(labels[p * 4 : (p + 1) * 4].tolist())
        assert len(block) == 1, f"Planted cluster {p} split across {block}"

    # Verify active-first clustering never creates a 0-mass pillar when many experts are cold
    dom_sparse = np.zeros((32, P), dtype=np.float64)
    coact_sparse = np.zeros((32, 32), dtype=np.float64)
    router_sparse = rng.standard_normal((32, D)).astype(np.float32) * 0.05
    for p in range(P):
        dom_sparse[p * 2 : p * 2 + 2, p] = 1.0  # only 8 active, 24 cold
    labels_sparse = CoActivationClusterer().cluster_layer(dom_sparse, coact_sparse, router_sparse, num_pillars=P)
    for p in range(P):
        assert dom_sparse[labels_sparse == p].sum() > 0.0, f"Dead 0-mass pillar {p}!"

    # Verify mass-balanced clustering prevents a 75% mega-pillar when high-mass experts cluster together
    dom_skew = np.full((64, P), 0.01, dtype=np.float64)
    dom_skew[:40, 0] = 1.0  # 40 high-mass experts all leaning toward domain 0
    router_skew = rng.standard_normal((64, D)).astype(np.float32) * 0.05
    labels_bal = CoActivationClusterer().cluster_layer(dom_skew, None, router_skew, num_pillars=P)
    tot_skew = dom_skew.sum()
    max_frac = max(float(dom_skew[labels_bal == p].sum() / tot_skew) for p in range(P))
    assert max_frac < 0.45, f"Expected mass-balanced pillars (<0.45 max), got {max_frac:.3f}"
    print("1. Active-first mass-balanced co-activation + domain clustering -> PASS")


def test_neuron_alignment_and_merge() -> None:
    rng = np.random.default_rng(202)
    D, F = 64, 32
    wg0 = rng.standard_normal((F, D)).astype(np.float32) * 0.1
    wu0 = rng.standard_normal((F, D)).astype(np.float32) * 0.1
    wd0 = rng.standard_normal((D, F)).astype(np.float32) * 0.1

    # Expert 1 is an exact hidden-neuron permutation of Expert 0
    perm = rng.permutation(F)
    wg1, wu1, wd1 = wg0[perm].copy(), wu0[perm].copy(), wd0[:, perm].copy()

    wg1_al, wu1_al, wd1_al = align_expert_neurons(wg0, wu0, wd0, wg1, wu1, wd1)
    assert np.allclose(wg1_al, wg0, atol=1e-5)
    assert np.allclose(wu1_al, wu0, atol=1e-5)
    assert np.allclose(wd1_al, wd0, atol=1e-5)

    # Compare SwiGLU output parity: aligned merge should be exact
    x = rng.standard_normal((D,)).astype(np.float32)
    def _swiglu(wg, wu, wd, inp):
        g = wg @ inp
        return wd @ ((g / (1.0 + np.exp(-g))) * (wu @ inp))

    y_true = _swiglu(wg0, wu0, wd0, x)
    merger = FrequencyWeightedMerger()
    wg_m, wu_m, wd_m = merger.merge_cluster([(wg0, wu0, wd0), (wg1, wu1, wd1)], np.array([0.6, 0.4]), align_neurons=True)
    y_aligned = _swiglu(wg_m, wu_m, wd_m, x)
    assert np.allclose(y_aligned, y_true, atol=1e-5)

    # Verify Frobenius norm restoration prevents variance collapse across uncorrelated experts
    uncorr = [
        (
            rng.standard_normal((F, D)).astype(np.float32) * 0.1,
            rng.standard_normal((F, D)).astype(np.float32) * 0.1,
            rng.standard_normal((D, F)).astype(np.float32) * 0.1,
        )
        for _ in range(8)
    ]
    mean_norm = float(np.mean([np.linalg.norm(e[0]) for e in uncorr]))
    wg_nr, _, _ = merger.merge_cluster(uncorr, np.ones(8), align_neurons=False, preserve_norm=True)
    assert abs(float(np.linalg.norm(wg_nr)) - mean_norm) / mean_norm < 1e-4

    # Test wider pillar (2x intermediate dim)
    wg_w, wu_w, wd_w = merger.merge_cluster(
        [(wg0, wu0, wd0), (wg1, wu1, wd1)],
        np.array([0.6, 0.4]),
        target_d_ff=2 * F,
        align_neurons=True,
    )
    assert wg_w.shape == (2 * F, D) and wu_w.shape == (2 * F, D) and wd_w.shape == (D, 2 * F)
    # Single-expert cluster widened 2x must zero-pad unused sub-block (no sqrt(2) amplification)
    wg_s1, wu_s1, wd_s1 = merger.merge_cluster(
        [(wg0, wu0, wd0)], np.array([1.0]), target_d_ff=2 * F, align_neurons=False
    )
    assert np.allclose(_swiglu(wg_s1, wu_s1, wd_s1, x), y_true, atol=1e-5)
    # Mass-weighted 2x widening gives dominant sub-block larger norm than weak sub-block while preserving RMS
    wg_mw, wu_mw, wd_mw = merger.merge_cluster(
        [(wg0, wu0, wd0), (wg1, wu1, wd1)], np.array([0.9, 0.1]), target_d_ff=2 * F, align_neurons=False, merge_top_m=1
    )
    assert np.linalg.norm(wd_mw[:, :F]) > np.linalg.norm(wd_mw[:, F:]) * 2.0
    print("2. Neuron alignment + norm-preserving & mass-weighted 2x-wide merge -> PASS")


def test_router_collapse_and_e2e_pipeline() -> None:
    rng = np.random.default_rng(303)
    num_layers, num_experts, D, F = 2, 16, 64, 32
    P = 4

    # Router collapse unit check
    W_gate = rng.standard_normal((num_experts, D)).astype(np.float32)
    cids = np.repeat(np.arange(P, dtype=np.int32), num_experts // P)
    collapsed = collapse_router_gate(W_gate, cids, num_pillars=P)
    assert collapsed.shape == (P, D)
    orig_norm = float(np.mean(np.linalg.norm(W_gate, axis=1)))
    new_norm = float(np.mean(np.linalg.norm(collapsed, axis=1)))
    assert abs(orig_norm - new_norm) / orig_norm < 1e-4

    # End-to-end FourPlusOneCompressor on a synthetic 16-expert Qwen4-like model
    with tempfile.TemporaryDirectory() as tmp:
        src_dir = Path(tmp) / "src_16e"
        dst_dir = Path(tmp) / "dst_4plus1"
        src_dir.mkdir()

        cfg = {
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": num_layers,
                "num_experts": num_experts,
                "num_experts_per_tok": 4,
                "hidden_size": D,
                "moe_intermediate_size": F,
                "shared_expert_intermediate_size": F,
            },
        }
        (src_dir / "config.json").write_text(json.dumps(cfg))
        (src_dir / "tokenizer.json").write_text("{}")

        dense = {}
        experts = []
        for i in range(num_layers):
            dense[f"model.layers.{i}.mlp.gate.weight"] = mx.array(
                rng.standard_normal((num_experts, D)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert.gate_proj.weight"] = mx.array(
                rng.standard_normal((F, D)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert.up_proj.weight"] = mx.array(
                rng.standard_normal((F, D)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert.down_proj.weight"] = mx.array(
                rng.standard_normal((D, F)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert_gate.weight"] = mx.array(
                rng.standard_normal((1, D)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16)
            for _e in range(num_experts):
                experts.append((
                    rng.standard_normal((F, D)).astype(np.float32) * 0.05,
                    rng.standard_normal((F, D)).astype(np.float32) * 0.05,
                    rng.standard_normal((D, F)).astype(np.float32) * 0.05,
                ))
        mx.save_safetensors(str(src_dir / "dense_weights.safetensors"), dense)
        _write_4p1_pack(src_dir / "experts_4p1bit_k16.bin", experts)

        # Provide synthetic routing profile to verify full pipeline without needing a real tokenizer/model
        dom_mass = rng.uniform(0.1, 1.0, size=(num_layers, num_experts, P))
        tot_mass = dom_mass.sum(axis=-1)
        coact = np.zeros((num_layers, num_experts, num_experts), dtype=np.float64)
        profile = RoutingProfile(
            domain_mass=dom_mass,
            total_mass=tot_mass,
            coact_counts=coact,
            domain_names=("reasoning_logic", "code_math", "world_facts", "language_synthesis"),
        )

        res = FourPlusOneCompressor().compress(
            src_dir,
            dst_dir,
            PillarCompressionConfig(num_pillars=P, top_k=2, output_bits="4p1", align_neurons=True),
            routing_profile=profile,
        )

        assert res.num_layers == num_layers
        assert res.num_pillars == P and res.top_k == 2
        assert res.pillar1_strategy == "keep_shared_expert"
        assert res.knowledge_first is True  # 1+4 route is always enabled by default

        out_cfg = json.loads((dst_dir / "config.json").read_text())
        assert out_cfg["text_config"]["num_experts"] == P
        assert out_cfg["text_config"]["num_experts_per_tok"] == 2
        assert out_cfg["nplus1_knowledge_first"]["enabled"] is True
        assert out_cfg["nplus1_knowledge_first"]["adaptive_k"] is True
        assert out_cfg["nplus1_knowledge_first"]["interlinked"] is True
        assert out_cfg["nplus1_knowledge_first"]["max_loops"] == 3

        out_dense = mx.load(str(dst_dir / "dense_weights.safetensors"))
        assert out_dense["model.layers.0.mlp.gate.weight"].shape == (P, D)
        assert out_dense["model.layers.0.mlp.shared_expert.gate_proj.weight"].shape == (F, D)
        assert out_dense["model.layers.0.mlp.pillar_link"].shape == (P, P)
        assert out_dense["model.layers.0.mlp.loop_scales"].shape == (3,)
        assert out_dense["model.layers.0.mlp.loop_feedback"].shape == (1,)

        store = Q4P1SSDStore(res.packfile_path)
        try:
            assert store.num_slots == num_layers * P
            wg, wu, wd = dequantize_expert_slot(store, 0)
            assert wg.shape == (F, D) and wu.shape == (F, D) and wd.shape == (D, F)
        finally:
            store.close()
    print("3. Router collapse (N -> 4) & End-to-End 4 + 1 checkpoint assembly -> PASS")


def test_layer_local_distillation() -> None:
    rng = np.random.default_rng(404)
    D, F, P = 64, 32, 4

    class _DummyShared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, F, bias=False)
            self.up_proj = nn.Linear(D, F, bias=False)
            self.down_proj = nn.Linear(F, D, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DummyOrigMoE:
        layer_idx = 0
        num_experts = P
        top_k = 2
        gate = nn.Linear(D, P, bias=False)
        shared_expert = _DummyShared()
        shared_expert_gate = None

    wg = mx.array(rng.standard_normal((P, F, D)).astype(np.float16) * 0.08)
    wu = mx.array(rng.standard_normal((P, F, D)).astype(np.float16) * 0.08)
    wd = mx.array(rng.standard_normal((P, D, F)).astype(np.float16) * 0.08)
    dm = _Differentiable4P1MoE(_DummyOrigMoE(), wg, wu, wd, lora_rank=8)

    wg_before = np.asarray(dm.wg_stack).copy()
    x_in = mx.array(rng.standard_normal((1, 24, D)).astype(np.float16))
    y_teacher = mx.array(rng.standard_normal((1, 24, D)).astype(np.float16) * 0.5)
    init_loss, final_loss = distill_single_layer_moe(dm, x_in, y_teacher, steps=20, lr=5e-3)
    assert final_loss < init_loss * 0.85, f"Expected distillation loss drop, got {init_loss:.4f} -> {final_loss:.4f}"
    # Verify base pillar weights stayed strictly frozen while merged LoRA weights adapted
    wg_merged, _, _ = dm.merged_pillar_weights()
    mx.eval(dm.wg_stack, wg_merged)
    assert np.array_equal(np.asarray(dm.wg_stack), wg_before), "Base wg_stack should remain frozen during LoRA distillation"
    assert not np.allclose(np.asarray(wg_merged), wg_before), "Merged pillar weights should include non-zero LoRA delta"
    print(f"4. Layer-local differentiable 5-expert LoRA distillation ({init_loss:.4f} -> {final_loss:.4f}) -> PASS")


def test_escape_layers() -> None:
    rng = np.random.default_rng(505)
    num_layers, num_experts, D, F, P = 2, 16, 64, 32, 4

    with tempfile.TemporaryDirectory() as tmp:
        src_dir = Path(tmp) / "src_16e"
        dst_dir = Path(tmp) / "dst_39_esc"
        src_dir.mkdir()

        cfg = {
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": num_layers,
                "num_experts": num_experts,
                "num_experts_per_tok": 4,
                "hidden_size": D,
                "moe_intermediate_size": F,
                "shared_expert_intermediate_size": F,
            },
        }
        (src_dir / "config.json").write_text(json.dumps(cfg))
        (src_dir / "tokenizer.json").write_text("{}")

        dense = {}
        experts = []
        for i in range(num_layers):
            dense[f"model.layers.{i}.mlp.gate.weight"] = mx.array(
                rng.standard_normal((num_experts, D)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert.gate_proj.weight"] = mx.array(
                rng.standard_normal((F, D)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert.up_proj.weight"] = mx.array(
                rng.standard_normal((F, D)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16)
            dense[f"model.layers.{i}.mlp.shared_expert.down_proj.weight"] = mx.array(
                rng.standard_normal((D, F)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16)
            for _e in range(num_experts):
                experts.append((
                    rng.standard_normal((F, D)).astype(np.float32) * 0.05,
                    rng.standard_normal((F, D)).astype(np.float32) * 0.05,
                    rng.standard_normal((D, F)).astype(np.float32) * 0.05,
                ))
        mx.save_safetensors(str(src_dir / "dense_weights.safetensors"), dense)
        _write_4p1_pack(src_dir / "experts_4p1bit_k16.bin", experts)

        dom_mass = rng.uniform(0.1, 1.0, size=(num_layers, num_experts, P))
        profile = RoutingProfile(
            domain_mass=dom_mass,
            total_mass=dom_mass.sum(axis=-1),
            coact_counts=np.zeros((num_layers, num_experts, num_experts), dtype=np.float64),
            domain_names=("reasoning_logic", "code_math", "world_facts", "language_synthesis"),
        )

        res = FourPlusOneCompressor().compress(
            src_dir,
            dst_dir,
            PillarCompressionConfig(
                num_pillars=P,
                top_k=2,
                output_bits="4p1",
                pillar_intermediate_size=2 * F,
                escape_layers=(-1,),
            ),
            routing_profile=profile,
        )

        assert res.num_layers == 1
        assert res.escaped_layers == [1]
        out_cfg = json.loads((dst_dir / "config.json").read_text())
        esc_meta = out_cfg["nplus1_escape_layers"]
        assert esc_meta["layers"] == [1]
        assert esc_meta["num_experts"] == num_experts
        assert esc_meta["top_k"] == 4
        assert esc_meta["moe_intermediate_size"] == F

        out_dense = mx.load(str(dst_dir / "dense_weights.safetensors"))
        assert out_dense["model.layers.0.mlp.gate.weight"].shape == (P, D)
        assert out_dense["model.layers.1.mlp.gate.weight"].shape == (num_experts, D)

        comp_store = Q4P1SSDStore(res.packfile_path)
        esc_store = Q4P1SSDStore(dst_dir / esc_meta["packfile"])
        src_store = Q4P1SSDStore(src_dir / "experts_4p1bit_k16.bin")
        try:
            assert comp_store.num_slots == 1 * P
            assert esc_store.num_slots == 1 * num_experts
            wg_e, wu_e, wd_e = dequantize_expert_slot(esc_store, 0)
            wg_s, wu_s, wd_s = dequantize_expert_slot(src_store, num_experts)
            assert np.array_equal(wg_e, wg_s) and np.array_equal(wu_e, wu_s) and np.array_equal(wd_e, wd_s)
        finally:
            comp_store.close()
            esc_store.close()
            src_store.close()
    print("5. Escaped layer lossless preservation (companion packfile + untouched gate) -> PASS")


def test_knowledge_first_routing() -> None:
    rng = np.random.default_rng(606)
    D, F, P = 64, 32, 4

    class _DummyShared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, F, bias=False)
            self.up_proj = nn.Linear(D, F, bias=False)
            self.down_proj = nn.Linear(F, D, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DummyOrigMoE:
        layer_idx = 0
        num_experts = P
        top_k = 2
        gate = nn.Linear(D, P, bias=False)
        shared_expert = _DummyShared()
        shared_expert_gate = None

    wg = mx.array(rng.standard_normal((P, F, D)).astype(np.float16) * 0.08)
    wu = mx.array(rng.standard_normal((P, F, D)).astype(np.float16) * 0.08)
    wd = mx.array(rng.standard_normal((P, D, F)).astype(np.float16) * 0.08)
    dm = _Differentiable4P1MoE(
        _DummyOrigMoE(),
        wg,
        wu,
        wd,
        lora_rank=8,
        knowledge_first=True,
        knowledge_first_token=True,
    )

    x_in = mx.array(rng.standard_normal((1, 24, D)).astype(np.float16))
    # Verify token 0 output equals +1 Knowledge output alone (zero routed pillar contribution)
    y_out = dm(x_in)
    k_tok0 = dm._compute_shared(x_in[:, :1, :])
    mx.eval(y_out, k_tok0)
    assert np.allclose(np.asarray(y_out[:, :1, :]), np.asarray(k_tok0), atol=1e-3)
    # Distillation batches contain several concatenated prompts of unequal length.
    starts = mx.arange(24) == 7
    packed = dm(x_in, starts)
    assert np.allclose(np.asarray(packed[:, 7:8]), np.asarray(dm._compute_shared(x_in[:, 7:8])), atol=1e-3)
    assert np.allclose(np.asarray(packed[:, 1:7]), np.asarray(y_out[:, 1:7]))
    x_rows, y_rows = [], []
    capture = _LayerIOCapture(lambda x: x * 2, x_rows, y_rows, max_per_prompt=8)
    capture(x_in)
    np.testing.assert_array_equal(x_rows[0][[0, -1]], np.asarray(x_in)[0, [0, -1]])
    np.testing.assert_array_equal(y_rows[0], x_rows[0] * 2)

    y_teacher = mx.array(rng.standard_normal((1, 24, D)).astype(np.float16) * 0.5)
    init_loss, final_loss = distill_single_layer_moe(dm, x_in, y_teacher, steps=20, lr=5e-3)
    assert final_loss < init_loss * 0.85, f"Expected Knowledge-First distillation drop, got {init_loss:.4f} -> {final_loss:.4f}"
    print(f"6. Knowledge-First (+1 -> 4, token-0 Knowledge-only) distillation ({init_loss:.4f} -> {final_loss:.4f}) -> PASS")


def test_chunked_first_token() -> None:
    # Known branch outputs make routing decisions observable without a model download.
    moe = SimpleNamespace(
        knowledge_first=True, knowledge_first_token=True, shared_expert=True,
        _decode_step=0, _spec_active=False, top_k=2,
        _compute_shared=mx.zeros_like, gate=lambda x: mx.zeros((*x.shape[:-1], 4)),
        forward_routed=lambda x, *_: mx.ones_like(x),
        _select_decode_experts=lambda _: ([0, 1], [0.5, 0.5]),
        _run_1tok_sync=lambda x, *_: mx.ones_like(x),
    )

    class Inner(nn.Module):
        def __call__(self, h, cache):
            cache.tokens += h.shape[1]
            return FastSlab4P1MoE.__call__(moe, h)

    class Cache:
        tokens = 0

        def empty(self):
            return self.tokens == 0

    ctrl = _ChunkController([])
    ctrl.enabled = False
    layer = _ChunkedDecoderLayer(Inner(), 0, 1, moe, ctrl)
    for chunks in ((7,), (3, 3, 1), (1, 1, 3, 2)):
        cache = Cache()
        outputs = [layer(mx.ones((1, n, 4)), cache=cache) for n in chunks]
        actual = np.asarray(mx.concatenate(outputs, axis=1))[0, :, 0]
        np.testing.assert_array_equal(actual, [0, 1, 1, 1, 1, 1, 1])
    print("7. Knowledge-only exactly once across prompt chunks and fresh chats -> PASS")


def test_1plus4_and_4plus1_edge_cases() -> None:
    rng = np.random.default_rng(707)
    D, F, P = 64, 32, 4

    # 1. Verify _ste_q4p1 enforces 16:32 (50% sparsity) per block
    w_dense = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.1)
    w_q = _ste_q4p1(w_dense)
    mx.eval(w_q)
    w_q_np = np.asarray(w_q).reshape(P, F, D // 32, 32)
    nnz_per_blk = np.count_nonzero(w_q_np, axis=-1)
    assert np.all(nnz_per_blk == 16), f"Expected 16 active weights per 32-block, got {np.unique(nnz_per_blk)}"

    # 2. Verify exact top-k on ties + shared_expert_gate training in 1+4 distillation
    class _DummyShared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, F, bias=False)
            self.up_proj = nn.Linear(D, F, bias=False)
            self.down_proj = nn.Linear(F, D, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DummyOrigMoE:
        layer_idx = 0
        num_experts = P
        top_k = 2
        gate = nn.Linear(D, P, bias=False)
        shared_expert = _DummyShared()
        shared_expert_gate = nn.Linear(D, 1, bias=False)

    orig = _DummyOrigMoE()
    orig.gate.weight = mx.zeros((P, D), dtype=mx.float32)  # force exact tie across all 4 logits
    sg_before = np.asarray(orig.shared_expert_gate.weight).copy()
    se_before = np.asarray(orig.shared_expert.down_proj.weight).copy()
    wg = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.08)
    wu = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.08)
    wd = mx.array(rng.standard_normal((P, D, F)).astype(np.float32) * 0.08)
    dm = _Differentiable4P1MoE(
        orig, wg, wu, wd, lora_rank=8, shared_lora_rank=0, knowledge_first=True, quant_bits="4p1"
    )
    assert dm.has_lora is False and dm.has_pillar_lora is True
    x_in = mx.array(rng.standard_normal((1, 16, D)).astype(np.float32))
    y_tgt = mx.array(rng.standard_normal((1, 16, D)).astype(np.float32) * 0.5)
    init_l, final_l = distill_single_layer_moe(dm, x_in, y_tgt, steps=10, lr=5e-3)
    assert final_l < init_l
    mx.eval(dm.shared_expert_gate.weight, dm.shared_expert.down_proj.weight)
    assert not np.allclose(np.asarray(dm.shared_expert_gate.weight), sg_before), "shared_expert_gate should train in 1+4 mode"
    assert np.array_equal(np.asarray(dm.shared_expert.down_proj.weight), se_before), "pretrained +1 shared_expert must stay frozen when shared_lora_rank=0"

    # 3. Verify synthesized +1 pillar attaches onto non-shared-expert MLP
    fake_model = SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(switch_mlp=True))])
    synth_w = {
        "model.layers.0.mlp.shared_expert.gate_proj.weight": mx.zeros((F, D), dtype=mx.bfloat16),
        "model.layers.0.mlp.shared_expert.up_proj.weight": mx.zeros((F, D), dtype=mx.bfloat16),
        "model.layers.0.mlp.shared_expert.down_proj.weight": mx.zeros((D, F), dtype=mx.bfloat16),
    }
    assert _attach_synthesized_shared_experts(fake_model, synth_w) == 1
    assert getattr(fake_model.layers[0].mlp, "shared_expert", None) is not None

    # 4. Verify water-filling slab budget gives 4-pillar layers 100% residency + extra budget to escaped layer
    class _FakeMoE:
        def __init__(self, num_experts: int, store: object):
            self.num_experts = num_experts
            self.store = store

    comp_store = SimpleNamespace(layout=SimpleNamespace(slices=None, raw_bytes=2 * 1024 * 1024))
    esc_store = SimpleNamespace(layout=SimpleNamespace(slices=None, raw_bytes=1 * 1024 * 1024))
    fake_moes = [_FakeMoE(4, comp_store) for _ in range(39)]
    fake_moes.append(_FakeMoE(256, esc_store))
    configure_dynamic_slab(fake_moes, comp_store, max_um_gb=0.5, model=None)
    assert all(m.max_slab_experts == 4 for m in fake_moes[:39])
    # 512 MB total - 39 * (4 * 2 MB) = 200 MB remaining -> 200 escaped experts (vs 6 under uniform split!)
    assert fake_moes[39].max_slab_experts == 200, f"Expected 200 escaped experts, got {fake_moes[39].max_slab_experts}"

    # 5. Verify hybrid model with dense layer 0 + custom layer prefix compresses MoE layer 1 cleanly
    with tempfile.TemporaryDirectory() as tmp:
        src_dir = Path(tmp) / "src_hybrid"
        dst_dir = Path(tmp) / "dst_hybrid"
        src_dir.mkdir()
        num_experts = 8
        cfg = {
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 2,
                "num_experts": num_experts,
                "num_experts_per_tok": 2,
                "hidden_size": D,
                "moe_intermediate_size": F,
            },
        }
        (src_dir / "config.json").write_text(json.dumps(cfg))
        (src_dir / "tokenizer.json").write_text("{}")
        dense = {
            # Layer 0 is dense (no mlp.gate.weight); layer 1 is MoE under custom prefix without shared_expert
            "model.language_model.layers.0.mlp.down_proj.weight": mx.zeros((D, F), dtype=mx.bfloat16),
            "model.language_model.layers.1.mlp.gate.weight": mx.array(
                rng.standard_normal((num_experts, D)).astype(np.float32) * 0.05
            ).astype(mx.bfloat16),
        }
        mx.save_safetensors(str(src_dir / "dense_weights.safetensors"), dense)
        experts = [
            (
                rng.standard_normal((F, D)).astype(np.float32) * 0.05,
                rng.standard_normal((F, D)).astype(np.float32) * 0.05,
                rng.standard_normal((D, F)).astype(np.float32) * 0.05,
            )
            for _ in range(num_experts)
        ]
        _write_4p1_pack(src_dir / "experts_4p1bit_k16.bin", experts)
        dom_mass = rng.uniform(0.1, 1.0, size=(1, num_experts, P))
        profile = RoutingProfile(
            domain_mass=dom_mass,
            total_mass=dom_mass.sum(axis=-1),
            coact_counts=np.zeros((1, num_experts, num_experts), dtype=np.float64),
            domain_names=("reasoning_logic", "code_math", "world_facts", "language_synthesis"),
        )
        res = FourPlusOneCompressor().compress(
            src_dir,
            dst_dir,
            PillarCompressionConfig(num_pillars=P, top_k=2, output_bits="4p1", use_calibration=False),
            routing_profile=profile,
        )
        assert res.num_layers == 1 and res.layers[0].layer_idx == 1
        out_dense = mx.load(str(dst_dir / "dense_weights.safetensors"))
        assert out_dense["model.language_model.layers.1.mlp.gate.weight"].shape == (P, D)
        assert "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight" in out_dense
    print("8. 1+4 & 4+1 STE, synthesized +1 attach, water-filling slab, hybrid dense/prefix -> PASS")


def test_coordinated_interlinked_loop() -> None:
    rng = np.random.default_rng(808)
    D, F, P = 64, 32, 4

    # 1. Verify adaptive_coord_probs dynamically activates 1, 2, or all 4 pillars per token
    logits_3tok = mx.array([
        [6.0, 0.0, 0.0, 0.0],   # confident -> 1 pillar
        [2.5, 2.2, -3.0, -3.0], # dual-domain -> 2 pillars
        [0.1, 0.05, 0.0, -0.05], # ambiguous -> all 4 pillars
    ], dtype=mx.float32)
    probs, conf = adaptive_coord_probs(logits_3tok, coord_top_p=0.85, coord_min_k=1, coord_max_k=4)
    mx.eval(probs, conf)
    probs_np = np.asarray(probs)
    active_counts = [int(np.sum(probs_np[i] > 1e-6)) for i in range(3)]
    assert active_counts == [1, 2, 4], f"Expected dynamic [1, 2, 4] active pillars, got {active_counts}"
    assert np.allclose(probs_np.sum(axis=-1), 1.0, atol=1e-5)

    # 2. Verify differentiable distillation trains pillar_link, loop_scales & loop_feedback
    class _DummyShared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, F, bias=False)
            self.up_proj = nn.Linear(D, F, bias=False)
            self.down_proj = nn.Linear(F, D, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DummyOrigMoE:
        layer_idx = 0
        num_experts = P
        top_k = 2
        gate = nn.Linear(D, P, bias=False)
        shared_expert = _DummyShared()
        shared_expert_gate = nn.Linear(D, 1, bias=False)

    orig = _DummyOrigMoE()
    orig.gate.weight = mx.array(rng.standard_normal((P, D)).astype(np.float32) * 0.05)
    wg = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.08)
    wu = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.08)
    wd = mx.array(rng.standard_normal((P, D, F)).astype(np.float32) * 0.08)
    dm = _Differentiable4P1MoE(
        orig,
        wg,
        wu,
        wd,
        lora_rank=8,
        shared_lora_rank=0,
        knowledge_first=True,
        quant_bits="4p1",
        adaptive_k=True,
        coord_top_p=0.85,
        coord_min_k=1,
        coord_max_k=4,
        interlinked=True,
        max_loops=3,
        loop_threshold=0.75,
        loop_tol=0.01,
    )
    x_in = mx.array(rng.standard_normal((1, 16, D)).astype(np.float32))
    y_tgt = mx.array(rng.standard_normal((1, 16, D)).astype(np.float32) * 0.5)
    init_l, final_l = distill_single_layer_moe(dm, x_in, y_tgt, steps=15, lr=5e-3)
    assert final_l < init_l * 0.85, f"Expected interlinked loop distillation drop, got {init_l:.4f} -> {final_l:.4f}"
    mx.eval(dm.pillar_link, dm.loop_scales, dm.loop_feedback)
    assert float(mx.max(mx.abs(dm.pillar_link)).item()) > 1e-4, "pillar_link should learn non-zero interlinking"

    # 3. Verify runtime FastSlab4P1MoE sync vs zero-sync GPU vs prefill parity AND early-exit looping!
    with tempfile.TemporaryDirectory() as tmp:
        pack_path = Path(tmp) / "experts_4p1bit_k16.bin"
        wg_m, wu_m, wd_m = dm.merged_pillar_weights()
        mx.eval(wg_m, wu_m, wd_m, dm.pillar_scale)
        experts_4 = [
            (
                np.asarray(wg_m[p], dtype=np.float32),
                np.asarray(wu_m[p], dtype=np.float32),
                (np.asarray(wd_m[p], dtype=np.float32) * float(dm.pillar_scale[p].item())).astype(np.float32),
            )
            for p in range(P)
        ]
        _write_4p1_pack(pack_path, experts_4)
        store = Q4P1SSDStore(pack_path)
        try:
            rt_orig = SimpleNamespace(
                layer_idx=0,
                num_experts=P,
                gate=dm.gate,
                top_k=2,
                shared_expert=dm.shared_expert,
                shared_expert_gate=dm.shared_expert_gate,
            )
            rt = FastSlab4P1MoE(
                rt_orig,
                0,
                P,
                store,
                knowledge_first=True,
                adaptive_k=True,
                coord_top_p=0.85,
                coord_min_k=1,
                coord_max_k=4,
                interlinked=True,
                max_loops=3,
                loop_threshold=0.75,
                loop_tol=0.01,
                pillar_link=dm.pillar_link,
                loop_scales=dm.loop_scales,
                loop_feedback=dm.loop_feedback,
            )
            rt.max_slab_experts = P

            # Sync 1-token vs Prefill vs Zero-Sync GPU parity on ambiguous input (should trigger looping)
            x_tok = mx.array(rng.standard_normal((1, 1, D)).astype(np.float16))
            rt.reset_stats()
            y_sync = rt(x_tok)
            mx.eval(y_sync)
            assert rt.coord_loops_total >= 2, f"Expected iterative loop on low-confidence token, got {rt.coord_loops_total}"

            # Now slab has all 4 pillars resident -> test zero-sync GPU path matches sync path!
            rt._ensure_loaded([0, 1, 2, 3], into_slab=True)
            rt._spec_active = True
            rt._spec_record = None
            y_gpu = rt(x_tok)
            mx.eval(y_gpu)
            rt._spec_active = False
            assert np.allclose(np.asarray(y_sync, dtype=np.float32), np.asarray(y_gpu, dtype=np.float32), atol=2e-2), (
                f"Sync vs zero-sync GPU mismatch: max diff {float(mx.max(mx.abs(y_sync - y_gpu)).item()):.4f}"
            )

            # Test prefill path (L=2) matches 1-token sync path on token 0!
            x_2 = mx.concatenate([x_tok, x_tok * 0.5], axis=1)
            y_pre = rt(x_2)
            mx.eval(y_pre)
            assert np.allclose(np.asarray(y_sync, dtype=np.float32), np.asarray(y_pre[:, :1, :], dtype=np.float32), atol=2e-2)

            # Force high confidence -> verify early exit in 1 loop!
            rt.gate.weight = mx.zeros((P, D), dtype=mx.float32)
            rt.gate.weight[0] = 5.0
            x_conf = mx.ones((1, 1, D), dtype=mx.float16)
            rt.reset_stats()
            _ = rt(x_conf)
            assert rt.coord_loops_total == 1, f"Confident token should halt in 1 loop, got {rt.coord_loops_total}"
            assert rt.coord_active_pillars_total == 1, f"Confident token should use 1 pillar, got {rt.coord_active_pillars_total}"
        finally:
            store.close()
    print("9. 1+4 Coordinated adaptive (1..4) + interlinked iterative threshold loop parity -> PASS")


def test_closed_loop_sequential_distillation() -> None:
    rng = np.random.default_rng(909)
    D, F, P = 64, 32, 4

    # 1. Verify _capture_student_layer_entry captures exact h0 and per-layer kwargs for arbitrary model containers
    class _ToyLayer(nn.Module):
        def __call__(self, h, mask=None, tag=None):
            return h + 1.0

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, D)
            self.layers = [_ToyLayer(), _ToyLayer()]

        def __call__(self, ids):
            h = self.embed(ids)
            for idx, lyr in enumerate(self.layers):
                h = lyr(h, mask=f"m{idx}", tag=idx)
            return h

    toy = _ToyModel()
    sh, meta = _capture_student_layer_entry(toy, toy, ((1, 2, 3, 4), (5, 6, 7)))
    assert len(sh) == 2 and sh[0].shape == (1, 4, D) and sh[1].shape == (1, 3, D)
    assert meta[0][0][1]["mask"] == "m0" and meta[0][1][1]["mask"] == "m1"
    assert isinstance(toy.layers[0], _ToyLayer) and isinstance(toy.layers[1], _ToyLayer)

    # 2. Verify _MLPInputOnlyCapture subsamples identically to _LayerIOCapture
    x_buf: list[np.ndarray] = []
    cap = _MLPInputOnlyCapture(x_buf, max_per_prompt=4)
    x_full = mx.array(rng.standard_normal((1, 10, D)).astype(np.float32))
    z_out = cap(x_full)
    assert z_out.shape == x_full.shape and float(mx.max(mx.abs(z_out)).item()) == 0.0
    assert x_buf[0].shape == (4, D)

    # 3. Verify closed-loop blended distillation corrects drifted x_student toward y_teacher
    class _DummyShared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, F, bias=False)
            self.up_proj = nn.Linear(D, F, bias=False)
            self.down_proj = nn.Linear(F, D, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    orig = SimpleNamespace(
        layer_idx=1,
        num_experts=P,
        top_k=2,
        gate=nn.Linear(D, P, bias=False),
        shared_expert=_DummyShared(),
        shared_expert_gate=nn.Linear(D, 1, bias=False),
    )
    wg = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.08)
    wu = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.08)
    wd = mx.array(rng.standard_normal((P, D, F)).astype(np.float32) * 0.08)
    dm = _Differentiable4P1MoE(
        orig, wg, wu, wd, lora_rank=8, shared_lora_rank=0,
        knowledge_first=True, quant_bits="4p1", adaptive_k=True, interlinked=True, max_loops=3,
    )
    x_teacher = mx.array(rng.standard_normal((1, 16, D)).astype(np.float32))
    x_student = x_teacher + mx.array(rng.standard_normal((1, 16, D)).astype(np.float32) * 0.25)
    y_teacher = mx.array(rng.standard_normal((1, 16, D)).astype(np.float32) * 0.5)
    init_l, final_l = distill_single_layer_moe(
        dm, x_student, y_teacher, steps=15, lr=5e-3, x_teacher_in=x_teacher, closed_loop_weight=0.75
    )
    assert final_l < init_l * 0.85, f"Expected closed-loop loss drop, got {init_l:.4f} -> {final_l:.4f}"
    print(f"10. Closed-loop sequential student propagation & blended distillation ({init_l:.4f} -> {final_l:.4f}) -> PASS")


def test_factorial_4way_and_independent_pillars() -> None:
    rng = np.random.default_rng(1024)
    D, F, P = 64, 32, 4

    # 1. Exact 4! = 24 symmetric-group basis
    pos_oh, adj = build_factorial_basis(P)
    assert pos_oh.shape == (24, P, P) and adj.shape == (24, P, P)
    pos_np = np.asarray(pos_oh)
    adj_np = np.asarray(adj)
    # Every permutation is a valid permutation matrix (row sums == col sums == 1) and all 24 are distinct
    assert np.allclose(pos_np.sum(axis=1), 1.0) and np.allclose(pos_np.sum(axis=2), 1.0)
    unique_perms = {tuple(int(np.argmax(pos_np[k, r])) for r in range(P)) for k in range(24)}
    assert len(unique_perms) == 24
    # Every directed chain a0->a1->a2->a3 has exactly P-1 = 3 edges (normalized to sum 1.0) and zero self-loops
    assert np.allclose(np.einsum("kii->k", adj_np), 0.0)
    assert np.all((adj_np > 0).sum(axis=(1, 2)) == (P - 1))
    assert np.allclose(adj_np.sum(axis=(1, 2)), 1.0)

    # 2. Distillation trains 4! factorial params + independent solo & orthogonality capabilities
    class _DummyShared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, F, bias=False)
            self.up_proj = nn.Linear(D, F, bias=False)
            self.down_proj = nn.Linear(F, D, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    orig = SimpleNamespace(
        layer_idx=0,
        num_experts=P,
        top_k=2,
        gate=nn.Linear(D, P, bias=False),
        shared_expert=_DummyShared(),
        shared_expert_gate=nn.Linear(D, 1, bias=False),
    )
    orig.gate.weight = mx.array(rng.standard_normal((P, D)).astype(np.float32) * 0.05)
    wg = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.08)
    wu = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.08)
    wd = mx.array(rng.standard_normal((P, D, F)).astype(np.float32) * 0.08)
    dm = _Differentiable4P1MoE(
        orig,
        wg,
        wu,
        wd,
        lora_rank=8,
        shared_lora_rank=0,
        knowledge_first=True,
        quant_bits="4p1",
        adaptive_k=True,
        coord_top_p=0.85,
        coord_min_k=1,
        coord_max_k=4,
        interlinked=True,
        factorial_routing=True,
        independent_pillars=True,
        max_loops=3,
        loop_threshold=0.75,
        loop_tol=0.01,
    )
    x_in = mx.array(rng.standard_normal((1, 20, D)).astype(np.float32))
    y_tgt = mx.array(rng.standard_normal((1, 20, D)).astype(np.float32) * 0.5)
    init_l, final_l = distill_single_layer_moe(
        dm, x_in, y_tgt, steps=18, lr=5e-3, indep_solo_weight=0.15, indep_ortho_weight=0.05
    )
    assert final_l < init_l * 0.85, f"Expected 4! independent distillation drop, got {init_l:.4f} -> {final_l:.4f}"
    assert dm.perm_gate is not None and dm.link_mix_gate is not None
    mx.eval(
        dm.perm_gate.weight,
        dm.link_mix_gate.weight,
        dm.indep_gate_logits,
        dm.perm_rank_logits,
        dm.factorial_strength,
    )
    assert float(mx.max(mx.abs(dm.perm_gate.weight)).item()) > 1e-4, "perm_gate must learn on below-threshold tokens"
    assert float(mx.max(mx.abs(dm.indep_gate_logits)).item()) > 1e-4, "indep_gate_logits must learn"

    # 3. Runtime FastSlab4P1MoE: threshold-gated 4! early-exit + sync/GPU/prefill parity + standalone pillars
    with tempfile.TemporaryDirectory() as tmp:
        pack_path = Path(tmp) / "experts_4p1bit_k16.bin"
        wg_m, wu_m, wd_m = dm.merged_pillar_weights()
        mx.eval(wg_m, wu_m, wd_m, dm.pillar_scale)
        experts_4 = [
            (
                np.asarray(wg_m[p], dtype=np.float32),
                np.asarray(wu_m[p], dtype=np.float32),
                (np.asarray(wd_m[p], dtype=np.float32) * float(dm.pillar_scale[p].item())).astype(np.float32),
            )
            for p in range(P)
        ]
        _write_4p1_pack(pack_path, experts_4)
        store = Q4P1SSDStore(pack_path)
        try:
            rt_orig = SimpleNamespace(
                layer_idx=0,
                num_experts=P,
                gate=dm.gate,
                top_k=2,
                shared_expert=dm.shared_expert,
                shared_expert_gate=dm.shared_expert_gate,
            )
            rt = FastSlab4P1MoE(
                rt_orig,
                0,
                P,
                store,
                knowledge_first=True,
                adaptive_k=True,
                coord_top_p=0.85,
                coord_min_k=1,
                coord_max_k=4,
                interlinked=True,
                max_loops=3,
                loop_threshold=0.75,
                loop_tol=0.01,
                pillar_link=dm.pillar_link,
                loop_scales=dm.loop_scales,
                loop_feedback=dm.loop_feedback,
                factorial_routing=True,
                perm_gate_weight=dm.perm_gate.weight,
                perm_rank_logits=dm.perm_rank_logits,
                indep_gate_logits=dm.indep_gate_logits,
                link_mix_gate_weight=dm.link_mix_gate.weight,
                factorial_strength=dm.factorial_strength,
            )
            rt.max_slab_experts = P
            rt._ensure_loaded([0, 1, 2, 3], into_slab=True)

            # Build exact dequantized reference dm_q so runtime vs differentiable parity is verified to < 2e-3!
            dq = [dequantize_expert_slot(store, p) for p in range(P)]
            dm_q = _Differentiable4P1MoE(
                rt_orig,
                mx.array(np.stack([t[0] for t in dq], axis=0), dtype=mx.float32),
                mx.array(np.stack([t[1] for t in dq], axis=0), dtype=mx.float32),
                mx.array(np.stack([t[2] for t in dq], axis=0), dtype=mx.float32),
                lora_rank=0,
                shared_lora_rank=0,
                knowledge_first=True,
                quant_bits="none",
                adaptive_k=True,
                coord_top_p=0.85,
                coord_min_k=1,
                coord_max_k=4,
                interlinked=True,
                factorial_routing=True,
                independent_pillars=True,
                max_loops=3,
                loop_threshold=0.75,
                loop_tol=0.01,
            )
            dm_q.pillar_link = dm.pillar_link
            dm_q.loop_scales = dm.loop_scales
            dm_q.loop_feedback = dm.loop_feedback
            assert dm_q.perm_gate is not None and dm_q.link_mix_gate is not None
            dm_q.perm_gate.weight = dm.perm_gate.weight
            dm_q.link_mix_gate.weight = dm.link_mix_gate.weight
            dm_q.perm_rank_logits = dm.perm_rank_logits
            dm_q.indep_gate_logits = dm.indep_gate_logits
            dm_q.factorial_strength = dm.factorial_strength

            # Wrap perm_gate to prove physical skip when direct +1 -> 4 already hits threshold!
            perm_calls = [0]
            orig_pg = rt.perm_gate

            def _counting_pg(inp):
                perm_calls[0] += 1
                return orig_pg(inp)

            rt.perm_gate = _counting_pg  # type: ignore[assignment]

            # Case A: Low-confidence token -> MUST trigger 4! factorial coordination
            x_hard = mx.array(rng.standard_normal((1, 1, D)).astype(np.float16))
            rt.reset_stats()
            perm_calls[0] = 0
            y_hard_sync = rt(x_hard)
            mx.eval(y_hard_sync)
            assert rt.factorial_triggered >= 1 and perm_calls[0] >= 1, (
                f"Low-confidence token must trigger 4! (triggered={rt.factorial_triggered}, calls={perm_calls[0]})"
            )

            # Zero-sync GPU & differentiable parity on hard token (4! active)
            rt._spec_active = True
            rt._spec_record = None
            y_hard_gpu = rt(x_hard)
            mx.eval(y_hard_gpu)
            rt._spec_active = False
            y_hard_dmq = dm_q(x_hard.astype(mx.float32))
            mx.eval(y_hard_dmq)
            assert np.allclose(
                np.asarray(y_hard_sync, dtype=np.float32),
                np.asarray(y_hard_gpu, dtype=np.float32),
                atol=2e-3,
            ), "4! sync vs zero-sync GPU parity failed on hard token"
            assert np.allclose(
                np.asarray(y_hard_sync, dtype=np.float32),
                np.asarray(y_hard_dmq, dtype=np.float32),
                atol=2e-3,
            ), "4! runtime vs differentiable parity failed on hard token"

            # Case B: High-confidence token where direct +1 Knowledge -> 4 Pillars hits loop_threshold
            # -> MUST SKIP 4! completely (0 perm_gate calls, 1 loop!)
            saved_gate_w = rt.gate.weight
            sharp_w = mx.zeros((P, D), dtype=mx.float32)
            sharp_w[0] = 6.0
            rt.gate.weight = sharp_w
            dm_q.gate.weight = sharp_w
            x_easy = mx.ones((1, 1, D), dtype=mx.float16)
            rt.reset_stats()
            perm_calls[0] = 0
            y_easy_sync = rt(x_easy)
            mx.eval(y_easy_sync)
            assert rt.factorial_skipped == 1 and rt.factorial_triggered == 0 and perm_calls[0] == 0, (
                f"Confident token must bypass 4! completely (skipped={rt.factorial_skipped}, "
                f"triggered={rt.factorial_triggered}, perm_calls={perm_calls[0]})"
            )
            assert rt.coord_loops_total == 1, f"Confident token must exit in 1 loop, got {rt.coord_loops_total}"

            # Zero-sync GPU & differentiable parity on threshold-bypassed easy token
            rt._spec_active = True
            rt._spec_record = None
            y_easy_gpu = rt(x_easy)
            mx.eval(y_easy_gpu)
            rt._spec_active = False
            y_easy_dmq = dm_q(x_easy.astype(mx.float32))
            mx.eval(y_easy_dmq)
            assert np.allclose(
                np.asarray(y_easy_sync, dtype=np.float32),
                np.asarray(y_easy_gpu, dtype=np.float32),
                atol=2e-3,
            ), "Threshold-bypassed sync vs GPU parity failed"
            assert np.allclose(
                np.asarray(y_easy_sync, dtype=np.float32),
                np.asarray(y_easy_dmq, dtype=np.float32),
                atol=2e-3,
            ), "Threshold-bypassed runtime vs differentiable parity failed"

            # Case C: Mixed prefill (1 easy + 1 hard token) skips 4! on easy token and runs 4! ONLY on hard token!
            rt.gate.weight = saved_gate_w
            dm_q.gate.weight = saved_gate_w
            g0 = saved_gate_w[0]
            x_conf_vec = (g0 / (mx.sqrt(mx.sum(g0 * g0)) + 1e-6) * 20.0).reshape(1, 1, D).astype(mx.float16)
            x_mix = mx.concatenate([x_conf_vec, x_hard], axis=1)
            rt.reset_stats()
            y_mix_pre = rt(x_mix)
            mx.eval(y_mix_pre)
            assert rt.factorial_skipped >= 1 and rt.factorial_triggered >= 1, (
                f"Mixed prefill must skip 4! on confident tokens and run 4! on hard tokens "
                f"(skipped={rt.factorial_skipped}, triggered={rt.factorial_triggered})"
            )
            assert np.allclose(
                np.asarray(y_hard_sync, dtype=np.float32),
                np.asarray(y_mix_pre[:, 1:2, :], dtype=np.float32),
                atol=2e-3,
            ), "Mixed prefill hard-token output must match 1-tok sync"

            # Case D: Every one of the 4 pillars can execute independently (1-tok AND batched) matching dm_q!
            for p in range(P):
                y_ind_1 = rt.run_independent_pillar(p, x_hard, include_knowledge=True)
                y_ind_dm = dm_q.forward_independent_pillar(p, x_hard.astype(mx.float32), include_knowledge=True)
                mx.eval(y_ind_1, y_ind_dm)
                assert np.allclose(
                    np.asarray(y_ind_1, dtype=np.float32),
                    np.asarray(y_ind_dm, dtype=np.float32),
                    atol=2e-3,
                ), f"Independent pillar {p} 1-tok parity failed"
                y_ind_b = rt.run_independent_pillar(p, x_mix, include_knowledge=False)
                mx.eval(y_ind_b)
                assert y_ind_b.shape == x_mix.shape
        finally:
            store.close()

    # 4. E2E checkpoint save writes all 4! tensors & config metadata cleanly
    with tempfile.TemporaryDirectory() as tmp:
        src_dir = Path(tmp) / "src"
        dst_dir = Path(tmp) / "dst"
        src_dir.mkdir()
        num_e = 8
        (src_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3_moe",
                    "hidden_size": D,
                    "moe_intermediate_size": F,
                    "shared_expert_intermediate_size": F,
                    "num_hidden_layers": 1,
                    "num_experts": num_e,
                    "num_experts_per_tok": 2,
                }
            )
        )
        dense = {
            "model.layers.0.mlp.gate.weight": mx.array(rng.standard_normal((num_e, D)).astype(np.float32) * 0.05),
            "model.layers.0.mlp.shared_expert.gate_proj.weight": mx.array(rng.standard_normal((F, D)).astype(np.float32) * 0.05),
            "model.layers.0.mlp.shared_expert.up_proj.weight": mx.array(rng.standard_normal((F, D)).astype(np.float32) * 0.05),
            "model.layers.0.mlp.shared_expert.down_proj.weight": mx.array(rng.standard_normal((D, F)).astype(np.float32) * 0.05),
        }
        mx.save_safetensors(str(src_dir / "dense_weights.safetensors"), dense)
        _write_4p1_pack(
            src_dir / "experts_4p1bit_k16.bin",
            [
                (
                    rng.standard_normal((F, D)).astype(np.float32) * 0.05,
                    rng.standard_normal((F, D)).astype(np.float32) * 0.05,
                    rng.standard_normal((D, F)).astype(np.float32) * 0.05,
                )
                for _ in range(num_e)
            ],
        )
        dom = rng.uniform(0.1, 1.0, size=(1, num_e, P))
        prof = RoutingProfile(
            domain_mass=dom,
            total_mass=dom.sum(axis=-1),
            coact_counts=np.zeros((1, num_e, num_e), dtype=np.float64),
            domain_names=("reasoning_logic", "code_math", "world_facts", "language_synthesis"),
        )
        res = FourPlusOneCompressor().compress(
            src_dir,
            dst_dir,
            PillarCompressionConfig(num_pillars=P, top_k=2, output_bits="4p1", use_calibration=False),
            routing_profile=prof,
        )
        assert res.factorial_routing and res.num_factorial_paths == 24 and res.independent_pillars
        saved_cfg = json.loads((dst_dir / "config.json").read_text())["nplus1_knowledge_first"]
        assert saved_cfg["factorial_routing"] is True
        assert saved_cfg["num_factorial_paths"] == 24
        assert saved_cfg["factorial_early_exit"] is True
        assert saved_cfg["independent_pillars"] is True
        saved_dense = mx.load(str(dst_dir / "dense_weights.safetensors"))
        assert saved_dense["model.layers.0.mlp.perm_gate.weight"].shape == (24, D)
        assert saved_dense["model.layers.0.mlp.link_mix_gate.weight"].shape == (1, D)
        assert saved_dense["model.layers.0.mlp.perm_rank_logits"].shape == (P,)
        assert saved_dense["model.layers.0.mlp.indep_gate_logits"].shape == (P,)
        assert saved_dense["model.layers.0.mlp.factorial_strength"].shape == (1,)

    print(
        f"11. 4! (24-way) threshold-gated factorial early-exit + independent/coupled 4 pillars "
        f"({init_l:.4f} -> {final_l:.4f}) -> PASS"
    )


def test_21l_selection_and_gemma_weak_point_repair() -> None:
    # 1. Verify select_safe_compressed_layers picks exact 21 safest layers while protecting boundaries (0, 1, 39)
    errs = {i: (0.05 if i in (0, 1, 39) else float((i * 17) % 40) / 40.0) for i in range(40)}
    comp21, esc19 = select_safe_compressed_layers(errs, target_compressed=21, protect_layers=(0, 1, -1))
    assert len(comp21) == 21 and len(esc19) == 19
    assert 0 in esc19 and 1 in esc19 and 39 in esc19
    assert len(set(comp21) | set(esc19)) == 40 and not (set(comp21) & set(esc19))

    # 2. Verify cross-dimension Gemma-3-27B-IT MLP projection (D_g=192, F_g=512 -> D_t=64, F_t=128) reduces residual error!
    rng = np.random.default_rng(2700)
    D_g, F_g = 192, 512
    D_t, F_t, N = 64, 128, 96
    gemma_gate = rng.standard_normal((F_g, D_g)).astype(np.float32) * 0.05
    gemma_up = rng.standard_normal((F_g, D_g)).astype(np.float32) * 0.05
    gemma_down = rng.standard_normal((D_g, F_g)).astype(np.float32) * 0.05
    x_in = rng.standard_normal((N, D_t)).astype(np.float32)
    # Synthetic nonlinear residual (teacher - student) in D_t space
    w_true = rng.standard_normal((D_t, 16)).astype(np.float32) * 0.2
    h_true = np.maximum(0.0, x_in @ rng.standard_normal((D_t, 16)).astype(np.float32))
    y_res = (h_true @ w_true.T).astype(np.float32)

    wg_p, wu_p, wd_p = project_gemma_mlp_to_pillar_basis(
        gemma_gate, gemma_up, gemma_down, x_in, y_res, target_d_ff=F_t, projection_rank=32, ridge_lambda=1e-2
    )
    assert wg_p.shape == (F_t, D_t) and wu_p.shape == (F_t, D_t) and wd_p.shape == (D_t, F_t)
    g_a = x_in @ wg_p.T
    u_a = x_in @ wu_p.T
    y_pred = ((g_a / (1.0 + np.exp(-np.clip(g_a, -30.0, 30.0)))) * u_a) @ wd_p.T
    err_before = float(np.linalg.norm(y_res))
    err_after = float(np.linalg.norm(y_res - y_pred))
    assert err_after < err_before * 0.75, f"Gemma projection failed to reduce residual: {err_before:.4f} -> {err_after:.4f}"
    print(
        f"12. 21-layer auto-selection + Gemma-3-27B cross-dim MLP residual projection "
        f"({err_before:.3f} -> {err_after:.3f}) -> PASS"
    )


def check_saved_chat(model_dir: Path, bits: str, dense_bits: int) -> None:
    from mlx_lm.generate import stream_generate
    from nplus1_moe import configure_dynamic_slab, load_nplus1_model

    model, tokenizer, store, moes, _ = load_nplus1_model(
        model_dir, mode=bits, dense_bits=dense_bits
    )
    try:
        configure_dynamic_slab(moes, store, 12.0, model=model)
        cases = [
            ("hi", r"\b(hi|hey|hello|help|assist|welcome|greetings)\b"),
            ("What is 7 + 5? Answer with the number.", r"\b(12|twelve)\b"),
            ("What is the capital of Italy? Answer with the city name.", r"\bRome\b"),
        ]
        failures = []
        for question, expected in cases:
            for moe in moes:
                moe.reset_context_warmth()
            messages = [{"role": "system", "content": "You are a helpful, concise AI assistant."},
                        {"role": "user", "content": question}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            chunks = []
            finish_reason = None
            for response in stream_generate(model, tokenizer, prompt=tokenizer.encode(prompt), max_tokens=160):
                chunks.append(response.text)
                finish_reason = response.finish_reason
            reply = "".join(chunks)
            expects_thought_end = prompt.rfind("<think>") > prompt.rfind("</think>") or "<think>" in reply
            answer = reply.rsplit("</think>", 1)[-1].strip()
            if expects_thought_end and "</think>" not in reply:
                answer = ""
            loop = re.search(r"(.{2,80}?)\1{4,}", answer, re.DOTALL)
            if finish_reason != "stop" or loop or not re.search(expected, answer, re.IGNORECASE):
                failures.append(question)
            print(f"  {question!r} -> {answer[:120]!r}" if answer else f"  {question!r} -> no final answer")
        assert not failures, f"Saved checkpoint failed chat on {failures}"
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Also test greedy chat from a saved checkpoint")
    parser.add_argument("--bits", default="4p1", choices=("4p1", "2p1", "16p1"))
    parser.add_argument("--dense-bits", type=int, default=8, choices=(4, 8))
    args = parser.parse_args()
    test_coactivation_clusterer()
    test_neuron_alignment_and_merge()
    test_router_collapse_and_e2e_pipeline()
    test_layer_local_distillation()
    test_escape_layers()
    test_knowledge_first_routing()
    test_chunked_first_token()
    test_1plus4_and_4plus1_edge_cases()
    test_coordinated_interlinked_loop()
    test_closed_loop_sequential_distillation()
    test_factorial_4way_and_independent_pillars()
    test_21l_selection_and_gemma_weak_point_repair()
    if args.model_dir is not None:
        check_saved_chat(args.model_dir, args.bits, args.dense_bits)
    print("ALL 4 + 1 PILLAR COMPRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
