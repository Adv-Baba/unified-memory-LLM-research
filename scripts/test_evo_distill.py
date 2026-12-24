#!/usr/bin/env python3
"""Unit Test Suite for Evolutionary Knowledge Distillation + Deep Mutual Learning + Elitism (`evo_distill.py`)."""

from __future__ import annotations

import json
from dataclasses import replace
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nplus1_moe.evo_distill import (
    CandidateEval,
    CandidateGenome,
    EvoDistillConfig,
    ImmutableEliteArchive,
    PROGRESSIVE_FREEZE_LAYER_LR,
    freeze_layers_from_elite,
    layer_lr_scale,
    parse_layer_lr_scales,
    validate_layer_lr_scales,
    LayerDelta,
    _TEACHER_CACHE_VERSION,
    _load_teacher_cache_dir,
    _make_initial_genome_from_moes,
    _merged_pillar_weights_from_delta,
    _qr_svd_lora_blend,
    _train_single_layer_evo,
    balanced_source_coefs,
    source_targets,
    normalized_source_weights,
    rescale_genome_lora,
    resize_genome_lora_rank,
    standard_lora_scale,
    stage_config,
    compose_best_pillars_genome,
    compute_candidate_fitness,
    compute_confidence_peer_weights,
    compute_four_source_loss,
    compute_ground_truth_highway_nll,
    crossover_genomes,
    elite_replacement_block_reason,
    load_genome_npz,
    mutate_genome,
    quick_validation_regressed,
    mutate_genome,
    save_genome_npz,
)
from nplus1_moe.p1_curriculum import PillarMixSampler, TaggedExample, TokenLabels, build_phase_plan
from nplus1_moe.pillar_compressor import _Differentiable4P1MoE


def _make_dummy_genome(
    cand_id: str,
    seed: int,
    *,
    P: int = 4,
    D: int = 32,
    F: int = 64,
    r: int = 8,
    layers: tuple[int, ...] = (4, 8),
) -> CandidateGenome:
    rng = np.random.default_rng(seed)
    ld_map: dict[int, LayerDelta] = {}
    for lid in layers:
        ld_map[lid] = LayerDelta(
            layer_idx=lid,
            wg_a=(rng.standard_normal((P, r, D)) * 0.05).astype(np.float16),
            wg_b=(rng.standard_normal((P, F, r)) * 0.05).astype(np.float16),
            wu_a=(rng.standard_normal((P, r, D)) * 0.05).astype(np.float16),
            wu_b=(rng.standard_normal((P, F, r)) * 0.05).astype(np.float16),
            wd_a=(rng.standard_normal((P, r, F)) * 0.05).astype(np.float16),
            wd_b=(rng.standard_normal((P, D, r)) * 0.05).astype(np.float16),
            lora_scale=1.0 / float(np.sqrt(r)),
            pillar_scale=np.ones((P,), dtype=np.float32),
            gate_weight=(rng.standard_normal((P, D)) * 0.1).astype(np.float32),
            pillar_link=np.zeros((P, P), dtype=np.float32),
            loop_scales=np.array([1.0, 0.25, 0.125], dtype=np.float32),
            loop_feedback=np.array([0.25], dtype=np.float32),
        )
    return CandidateGenome(candidate_id=cand_id, generation=1, layers=ld_map)


def test_qr_svd_crossover_mutation_and_composition() -> None:
    rng = np.random.default_rng(1)
    # 1. Exact reconstruction when parent LoRAs each have effective rank <= r/2
    r, D, F = 8, 32, 48
    a1 = np.zeros((r, D), dtype=np.float16); b1 = np.zeros((F, r), dtype=np.float16)
    a2 = np.zeros((r, D), dtype=np.float16); b2 = np.zeros((F, r), dtype=np.float16)
    a1[:4] = rng.standard_normal((4, D)).astype(np.float16) * 0.2
    b1[:, :4] = rng.standard_normal((F, 4)).astype(np.float16) * 0.2
    a2[:4] = rng.standard_normal((4, D)).astype(np.float16) * 0.2
    b2[:, :4] = rng.standard_normal((F, 4)).astype(np.float16) * 0.2
    exact = 0.6 * (b1.astype(np.float32) @ a1.astype(np.float32)) + 0.4 * (b2.astype(np.float32) @ a2.astype(np.float32))
    ac, bc = _qr_svd_lora_blend(a1, b1, a2, b2, lam=0.6)
    approx = bc.astype(np.float32) @ ac.astype(np.float32)
    rel_err = float(np.linalg.norm(exact - approx) / (np.linalg.norm(exact) + 1e-8))
    assert rel_err < 1e-2, f"QR-SVD LoRA crossover error too high: {rel_err:.4f}"

    # 2. Crossover & mutation MUST keep locked P3 bit-exact
    gA = _make_dummy_genome("A", seed=10)
    gB = _make_dummy_genome("B", seed=20)
    child = crossover_genomes(gA, gB, child_id="C", generation=2, lam=0.6, locked_pillars=frozenset({3}))
    assert np.array_equal(child.layers[4].wg_a[3], gA.layers[4].wg_a[3])
    assert np.array_equal(child.layers[4].wg_b[3], gA.layers[4].wg_b[3])
    assert not np.array_equal(child.layers[4].wg_a[1], gA.layers[4].wg_a[1])

    mut = mutate_genome(child, rng=rng, mutation_scale=0.05, locked_pillars=frozenset({3}))
    assert np.array_equal(mut.layers[4].wg_a[3], child.layers[4].wg_a[3])
    assert np.array_equal(mut.layers[4].gate_weight[3], child.layers[4].gate_weight[3])
    assert not np.array_equal(mut.layers[4].wg_a[1], child.layers[4].wg_a[1])

    # 3. Composite Best P0+P1+P2+P3 slices each pillar from its winning champion
    gC = _make_dummy_genome("C", seed=30)
    gD = _make_dummy_genome("D", seed=40)
    comp = compose_best_pillars_genome(gA, {0: gA, 1: gB, 2: gC, 3: gD}, child_id="comp", generation=2)
    assert np.array_equal(comp.layers[8].wg_a[0], gA.layers[8].wg_a[0])
    assert np.array_equal(comp.layers[8].wg_a[1], gB.layers[8].wg_a[1])
    assert np.array_equal(comp.layers[8].wg_a[2], gC.layers[8].wg_a[2])
    assert np.array_equal(comp.layers[8].wg_a[3], gD.layers[8].wg_a[3])
    print(f"1. QR-SVD LoRA crossover (rel_err={rel_err:.4f}), locked-pillar mutation & Best-P0..P3 composition -> PASS")


def test_immutable_elite_archive_and_fitness() -> None:
    cfg = EvoDistillConfig()
    # Protection penalty check: dropping P0 from 1.0 -> 0.67 hurts fitness
    f_good = compute_candidate_fitness({0: 1.0, 1: 0.6, 2: 0.9, 3: 1.0}, 1.0, cfg)
    f_regressed = compute_candidate_fitness({0: 0.67, 1: 0.6, 2: 0.9, 3: 1.0}, 1.0, cfg)
    assert f_good > f_regressed + 0.05

    with tempfile.TemporaryDirectory() as tmp:
        arch = ImmutableEliteArchive(tmp, cfg)
        g1 = _make_dummy_genome("g1_s1", seed=1)
        g1.eval_result = CandidateEval("g1_s1", 1, {0: 0.67, 1: 0.40, 2: 0.88, 3: 1.00}, 0.75, 0.74, 1.0, f_regressed)
        imp1, locked1 = arch.register(g1)
        assert imp1 is True and locked1 == [3]  # P3 hits 1.000 target -> auto-locked!
        assert 3 in arch.locked_pillars
        assert arch.best_global_path is not None and arch.best_global_path.exists()

        # Immutability check: refusing overwrite + exact round-trip load
        try:
            save_genome_npz(g1, arch.best_global_path)
            raise AssertionError("Expected FileExistsError on overwriting immutable elite")
        except FileExistsError:
            pass
        loaded = load_genome_npz(arch.best_global_path)
        assert loaded.candidate_id == "g1_s1"
        assert np.array_equal(loaded.layers[4].wg_a, g1.layers[4].wg_a)
        assert loaded.eval_result is not None and loaded.eval_result.pillar_scores[3] == 1.0

        # Per-pillar champion persistence (even when overall pass rate < 0.75) + load_existing() resume
        g_p2 = _make_dummy_genome("g1_p2champ", seed=99)
        f_p2 = compute_candidate_fitness({0: 0.67, 1: 0.20, 2: 0.94, 3: 0.80}, 1.0, cfg)
        g_p2.eval_result = CandidateEval("g1_p2champ", 1, {0: 0.67, 1: 0.20, 2: 0.94, 3: 0.80}, 0.56, 0.65, 1.0, f_p2)
        imp_p2, _ = arch.register(g_p2)
        assert imp_p2 is False and 2 in arch.best_by_pillar_paths and arch.best_by_pillar_paths[2].exists()

        arch2 = ImmutableEliteArchive(tmp, cfg)
        last_g = arch2.load_existing()
        assert last_g == 1 and arch2.best_global is not None and 2 in arch2.best_by_pillar and 3 in arch2.locked_pillars

        # Target completion check
        g2 = _make_dummy_genome("g2_s1", seed=2)
        f_win = compute_candidate_fitness({0: 1.0, 1: 0.95, 2: 0.96, 3: 1.0}, 1.0, cfg)
        g2.eval_result = CandidateEval("g2_s1", 2, {0: 1.0, 1: 0.95, 2: 0.96, 3: 1.0}, 1.0, 0.98, 1.0, f_win)
        imp2, _ = arch.register(g2)
        assert imp2 is True and arch.all_targets_met() is True
    print("2. ImmutableEliteArchive (auto-lock P3, write-once .npz round-trip, protection fitness) -> PASS")


def test_confidence_peers_and_four_source_loss_with_lock() -> None:
    # 1. Confidence peer weights must ignore weaker peers (zero error reinforcement)
    w_strong = compute_confidence_peer_weights([0.85, 0.95, 0.50], self_fitness=0.70, temperature=0.15)
    assert w_strong[2] == 0.0 and w_strong[1] > w_strong[0] > 0.0 and abs(float(np.sum(w_strong)) - 1.0) < 1e-5
    w_none = compute_confidence_peer_weights([0.40, 0.55], self_fitness=0.80, temperature=0.15)
    assert float(np.sum(w_none)) == 0.0

    # 2. Four-source loss + Ground-truth NLL deduplication + zero-gradient locked P3 training
    cfg = EvoDistillConfig(steps_per_layer=16, batch_size=32, lora_rank=8, lr=5e-3)
    B, D, F, V, K, P = 48, 32, 64, 128, 8, 4
    mx.random.seed(42)
    rng = np.random.default_rng(42)

    x_np = rng.standard_normal((B, D)).astype(np.float32) * 0.5
    y_t_np = rng.standard_normal((B, D)).astype(np.float32) * 0.5
    h_f_np = rng.standard_normal((B, D)).astype(np.float32) * 0.5
    lm_w = mx.array(rng.standard_normal((V, D)).astype(np.float32) * 0.1)
    norm_w = mx.ones((D,), dtype=mx.float32)
    top_ids_np = np.tile(np.arange(K, dtype=np.int32)[None, :], (B, 1))
    top_logits_np = rng.standard_normal((B, K)).astype(np.float32)
    # Half gt_ids inside top_ids (dedup path), half outside top_ids
    gt_ids_np = np.array([2 if i % 2 == 0 else K + 5 for i in range(B)], dtype=np.int32)
    gt_mask_np = np.array([1.0 if i >= 8 else 0.0 for i in range(B)], dtype=np.float32)

    nll = compute_ground_truth_highway_nll(
        mx.array(y_t_np), mx.array(y_t_np), mx.array(h_f_np),
        mx.array(top_ids_np), mx.array(gt_ids_np), mx.array(gt_mask_np),
        lm_w, norm_w, 1e-6,
    )
    tot, parts = compute_four_source_loss(
        mx.array(y_t_np * 0.8), mx.array(y_t_np), mx.array(h_f_np),
        mx.array(top_ids_np), mx.array(top_logits_np),
        mx.array(gt_ids_np), mx.array(gt_mask_np),
        lm_w, norm_w, 1e-6, cfg=cfg,
        peer_y=mx.array(y_t_np * 0.95), peer_logits=mx.array(top_logits_np),
        elite_y=mx.array(y_t_np * 0.98), elite_logits=mx.array(top_logits_np),
    )
    mx.eval(nll, tot, *parts.values())
    assert float(nll.item()) >= 0.0 and set(parts.keys()) == {"teacher", "gt", "peers", "elite"}

    # Build lightweight dummy MoE container for _Differentiable4P1MoE
    class _DummyMoE:
        layer_idx = 4
        num_experts = P
        top_k = 2
        gate = nn.Linear(D, P, bias=False)
        shared_expert = None
        shared_expert_gate = None
        interlinked = False
        factorial_routing = False

    wg_s = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.1)
    wu_s = mx.array(rng.standard_normal((P, F, D)).astype(np.float32) * 0.1)
    wd_s = mx.array(rng.standard_normal((P, D, F)).astype(np.float32) * 0.1)
    dm = _Differentiable4P1MoE(
        _DummyMoE(), wg_s, wu_s, wd_s,
        lora_rank=8, shared_lora_rank=0, knowledge_first=False, quant_bits="16p1",
        adaptive_k=False, interlinked=False, factorial_routing=False, independent_pillars=False,
    )
    p3_a_before = np.asarray(dm.wg_lora_a[3]).copy()
    p3_b_before = np.asarray(dm.wg_lora_b[3]).copy()
    p3_ps_before = float(dm.pillar_scale[3].item())
    p3_gate_before = np.asarray(dm.gate.weight[3]).copy()

    l0, l1, y_c16, z_c16 = _train_single_layer_evo(
        dm, x_np, y_t_np, h_f_np, top_ids_np, top_logits_np, gt_ids_np, gt_mask_np,
        lm_w, norm_w, 1e-6,
        cfg=cfg, lr=5e-3, steps=20, temperature=2.0,
        locked_pillars=frozenset({3}),
        pillar_loss_weights=(1.0, 2.0, 2.0, 2.0),
        peer_y=y_t_np, peer_logits=top_logits_np,
        elite_y=y_t_np, elite_logits=top_logits_np,
    )
    mx.eval(dm.wg_lora_a, dm.wg_lora_b, dm.pillar_scale, dm.gate.weight)
    assert l1 < l0, f"Expected 4-source evolutionary training to reduce loss: {l0:.4f} -> {l1:.4f}"
    # Locked P3 (MLPs + router gate row!) must be 100% bit-exact untouched!
    assert np.allclose(np.asarray(dm.wg_lora_a[3]), p3_a_before, atol=0.0)
    assert np.allclose(np.asarray(dm.wg_lora_b[3]), p3_b_before, atol=0.0)
    assert float(dm.pillar_scale[3].item()) == p3_ps_before
    assert np.allclose(np.asarray(dm.gate.weight[3]), p3_gate_before, atol=0.0)
    # Unlocked P1 must have moved
    assert float(np.linalg.norm(np.asarray(dm.wg_lora_b[1]))) > 1e-5
    assert y_c16.shape == (B, D) and y_c16.dtype == np.float16
    assert z_c16.shape == (B, K) and z_c16.dtype == np.float16
    print(f"3. Confidence peers + 4-source loss ({l0:.4f} -> {l1:.4f}) + bit-exact P3 lock -> PASS")


def _dummy_moe_and_dm(rng: np.random.Generator, *, D: int = 32, F: int = 64, P: int = 4, rank: int = 32):
    class _DummyMoE:
        layer_idx = 7
        num_experts = P
        top_k = 2
        d_ff = F
        gate = nn.Linear(D, P, bias=False)
        shared_expert = None
        shared_expert_gate = None
        interlinked = False
        factorial_routing = False

    base = tuple(
        (rng.standard_normal(shape).astype(np.float32) * 0.1)
        for shape in ((P, F, D), (P, F, D), (P, D, F))
    )
    m = _DummyMoE()
    dm = _Differentiable4P1MoE(
        m, *(mx.array(b) for b in base),
        lora_rank=rank, shared_lora_rank=0, knowledge_first=False, quant_bits="16p1",
        adaptive_k=False, interlinked=False, factorial_routing=False, independent_pillars=False,
    )
    return m, dm, base


def test_lora_scale_train_eval_consistency_and_rank_growth() -> None:
    rng = np.random.default_rng(7)
    m, dm, base = _dummy_moe_and_dm(rng, rank=32)
    genome = _make_initial_genome_from_moes([m], lora_rank=32, d_ff=64)
    ld = genome.layers[7]
    # Regression: the genome scale used by eval/export must equal the scale used during training
    assert abs(ld.lora_scale - dm.pillar_lora_scale) < 1e-7, (ld.lora_scale, dm.pillar_lora_scale)

    # Non-zero learned delta: eval/export fold must reproduce the trained weights exactly
    ld.wg_b = (rng.standard_normal(ld.wg_b.shape) * 0.05).astype(np.float16)
    ld.wd_b = (rng.standard_normal(ld.wd_b.shape) * 0.05).astype(np.float16)
    ld.pillar_scale = np.array([1.0, 1.2, 0.8, 1.0], dtype=np.float32)
    dm.pillar_lora_scale = float(ld.lora_scale)
    for k_np, k_mx in (("wg_a", "wg_lora_a"), ("wg_b", "wg_lora_b"), ("wu_a", "wu_lora_a"), ("wu_b", "wu_lora_b"), ("wd_a", "wd_lora_a"), ("wd_b", "wd_lora_b")):
        setattr(dm, k_mx, mx.array(getattr(ld, k_np), dtype=mx.float32))
    wg_t, wu_t, wd_t = (np.asarray(w) for w in dm.merged_pillar_weights())
    wg_e, wu_e, wd_e = _merged_pillar_weights_from_delta(base, ld)
    assert np.allclose(wg_t, wg_e, atol=1e-5) and np.allclose(wu_t, wu_e, atol=1e-5)
    assert np.allclose(wd_t * ld.pillar_scale[:, None, None], wd_e, atol=1e-5)

    # Growing rank 32 -> 48 keeps the function bit-identical (B pads with zeros)
    grown = resize_genome_lora_rank(genome, 48, seed=1)
    gl = grown.layers[7]
    assert gl.wg_a.shape[1] == 48 and gl.wd_b.shape[2] == 48 and np.any(gl.wg_a[:, 32:] != 0)
    for a, b in zip(_merged_pillar_weights_from_delta(base, ld), _merged_pillar_weights_from_delta(base, gl)):
        assert np.allclose(a, b, atol=1e-6)
    assert resize_genome_lora_rank(genome, 16).layers[7].wg_a.shape[1] == 32  # never shrinks

    # Legacy genomes saved with lora_scale = 1/sqrt(r) are re-expressed at the rsLoRA scale losslessly
    legacy = genome.clone("legacy", 2)
    legacy.layers[7].lora_scale = 1.0 / np.sqrt(32.0)
    fixed = rescale_genome_lora(legacy)
    assert abs(fixed.layers[7].lora_scale - standard_lora_scale(32, 64, 32)) < 1e-9
    for a, b in zip(_merged_pillar_weights_from_delta(base, legacy.layers[7]), _merged_pillar_weights_from_delta(base, fixed.layers[7])):
        assert np.allclose(a, b, atol=2e-4)
    print(f"4. LoRA scale train==eval ({ld.lora_scale:.4f}), exact fold, lossless rank growth 32->48 -> PASS")


def test_staged_sources_batch_plan_and_grad_contributions() -> None:
    cfg = EvoDistillConfig(batch_size=32, lora_rank=8)
    f = stage_config(cfg, "foundation")
    a = stage_config(cfg, "advanced")
    assert (f.alpha_teacher, f.beta_peers, f.gamma_elite, f.delta_ground_truth) == (0.30, 0.0, 0.0, 0.70)
    assert (a.beta_peers, a.gamma_elite, a.delta_ground_truth) == (0.10, 0.15, 0.45)
    assert stage_config(EvoDistillConfig(staged_sources=False), "foundation").beta_peers == 0.20
    w = normalized_source_weights(f, has_peers=True, has_elite=True)
    assert w["peers"] == 0.0 and w["elite"] == 0.0 and abs(w["gt"] - 0.70) < 1e-9

    rng = np.random.default_rng(11)
    D, K, V, N = 32, 8, 128, 96
    m, dm, _ = _dummy_moe_and_dm(rng, rank=8)
    x = rng.standard_normal((N, D)).astype(np.float16)
    y = (rng.standard_normal((N, D)) * 0.5).astype(np.float16)
    h = (rng.standard_normal((N, D)) * 0.5).astype(np.float16)
    top_ids = np.tile(np.arange(K, dtype=np.int32)[None, :], (N, 1))
    top_logits = rng.standard_normal((N, K)).astype(np.float16)
    gt_ids = rng.integers(0, V, size=(N,)).astype(np.int32)
    gt_mask = (np.arange(N) % 3 != 0).astype(np.float32)
    lm_w = mx.array(rng.standard_normal((V, D)).astype(np.float32) * 0.1)
    norm_w = mx.ones((D,), dtype=mx.float32)

    exs = [TaggedExample("s", str(i), "a", p, lv, cat) for i, (p, lv, cat) in enumerate([(0, 0, "base"), (1, 1, "math.basic"), (1, 5, "math.word"), (2, 0, "base")])]
    labels = TokenLabels.from_sequences(exs, [24, 24, 24, 24])
    plan = PillarMixSampler(labels).batch_plan(build_phase_plan(curriculum=True, pillar_mix=(0.2, 0.6, 0.2, 0.0)), 9, 32, rng)
    g_out: dict[str, float] = {}
    l0, l1, yc, zc = _train_single_layer_evo(
        dm, x, y, h, top_ids, top_logits, gt_ids, gt_mask, lm_w, norm_w, 1e-6,
        cfg=f, lr=5e-3, steps=999, temperature=2.0, locked_pillars=frozenset(),
        pillar_loss_weights=(1.0, 2.0, 1.0, 1.0),
        peer_y=y, peer_logits=top_logits, elite_y=y, elite_logits=top_logits,
        batch_plan=plan, return_cache=False, grad_contrib_out=g_out,
    )
    assert yc is None and zc is None
    assert l1 < l0, f"plan-driven training did not reduce loss: {l0:.4f} -> {l1:.4f}"
    # Foundation stage: peers/elite have zero weight, so they are not probed and contribute no gradient
    shares = {k: v for k, v in g_out.items() if not k.startswith("boost:")}
    assert set(shares) == {"teacher", "gt"} and all(v > 0.0 for v in shares.values()), g_out
    print(f"5. Staged sources, batch-plan training ({l0:.4f} -> {l1:.4f}), grad norms {g_out} -> PASS")


def test_gradient_balanced_sources() -> None:
    # Pure math: shares follow targets, step magnitude kept, boosts clamped, silent sources untouched.
    t = {"teacher": 0.3, "gt": 0.7}
    c = balanced_source_coefs(t, {"teacher": 323.0, "gt": 4.29})
    eff = {k: c[k] * n for k, n in {"teacher": 323.0, "gt": 4.29}.items()}
    tot = sum(eff.values())
    assert abs(eff["gt"] / tot - 0.7) < 1e-9 and abs(tot - (0.3 * 323.0 + 0.7 * 4.29)) < 1e-6
    capped = balanced_source_coefs(t, {"teacher": 1.0, "gt": 1e-6}, max_boost=10.0)
    assert abs(capped["gt"] / 0.7 - 10.0) < 1e-9
    assert balanced_source_coefs(t, {"teacher": 2.0, "gt": 0.0})["gt"] == 0.7
    f = stage_config(EvoDistillConfig(), "foundation")
    st = source_targets(f, has_peers=False, has_elite=False, anchor_weight=0.25)
    assert abs(st["teacher"] - 0.225) < 1e-9 and abs(st["anchor"] - 0.075) < 1e-9 and abs(st["gt"] - 0.7) < 1e-9

    # Live layer: with balancing on, the measured GT gradient share matches its 70% target
    # (it is a small minority with the legacy fixed weights), and training still reduces the loss.
    rng = np.random.default_rng(5)
    D, K, V, N = 32, 8, 128, 96
    x = rng.standard_normal((N, D)).astype(np.float16)
    y = (rng.standard_normal((N, D)) * 0.5).astype(np.float16)
    h = (rng.standard_normal((N, D)) * 0.5).astype(np.float16)
    top_ids = np.tile(np.arange(K, dtype=np.int32)[None, :], (N, 1))
    top_logits = rng.standard_normal((N, K)).astype(np.float16)
    gt_ids = rng.integers(0, V, size=(N,)).astype(np.int32)
    gt_mask = np.ones((N,), dtype=np.float32)
    lm_w = mx.array(rng.standard_normal((V, D)).astype(np.float32) * 0.1)
    norm_w = mx.ones((D,), dtype=mx.float32)
    anchor = x + (rng.standard_normal((N, D)) * 0.05).astype(np.float16)

    def _run(balance: bool):
        _m, dm, _ = _dummy_moe_and_dm(np.random.default_rng(7), rank=8)
        cfg = replace(f, grad_balance_sources=balance, grad_balance_every=3, batch_size=32)
        g: dict[str, float] = {}
        l0, l1, _, _ = _train_single_layer_evo(
            dm, x, y, h, top_ids, top_logits, gt_ids, gt_mask, lm_w, norm_w, 1e-6,
            cfg=cfg, lr=5e-3, steps=8, temperature=2.0, locked_pillars=frozenset({0}),
            pillar_loss_weights=(1.0, 2.0, 1.0, 1.0), x_teacher_anchor=anchor,
            return_cache=False, grad_contrib_out=g,
        )
        sh = {k: v for k, v in g.items() if not k.startswith("boost:")}
        return l0, l1, {k: v / sum(sh.values()) for k, v in sh.items()}, g

    l0, l1, bal, g_bal = _run(True)
    _, _, leg, _ = _run(False)
    assert set(bal) == {"teacher", "anchor", "gt"}, bal
    assert abs(bal["gt"] - 0.70) < 0.01 and abs(bal["anchor"] - 0.075) < 0.01, bal
    assert l1 < l0, f"balanced training did not reduce loss: {l0:.4f} -> {l1:.4f}"
    print(f"7. Gradient-balanced sources: GT share legacy {leg['gt']:.0%} -> balanced {bal['gt']:.0%} "
          f"(boost x{g_bal['boost:gt']:.2g}), loss {l0:.4f} -> {l1:.4f} -> PASS")


def test_memmap_teacher_cache_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "teacher_cache"
        d.mkdir()
        T, D, K = 40, 16, 4
        rng = np.random.default_rng(3)
        fp = {"version": _TEACHER_CACHE_VERSION, "corpus_sha": "abc"}
        for lid in (1, 2):
            np.save(d / f"x_{lid}.npy", rng.standard_normal((T, D)).astype(np.float16))
            np.save(d / f"y_{lid}.npy", rng.standard_normal((T, D)).astype(np.float16))
        np.save(d / "h_final.npy", np.zeros((T, D), np.float16))
        np.save(d / "top_ids.npy", np.zeros((T, K), np.int32))
        np.save(d / "top_logits.npy", np.zeros((T, K), np.float16))
        np.save(d / "gt_ids.npy", np.zeros((T,), np.int32))
        np.save(d / "gt_mask.npy", np.ones((T,), np.float32))
        np.save(d / "lm_head_w.npy", np.zeros((8, D), np.float16))
        np.save(d / "norm_w.npy", np.ones((D,), np.float32))
        lab = TokenLabels.from_sequences([TaggedExample("s", "u", "a", 1, 2, "math.mul")], [T])
        for k in ("pillar", "level", "category", "reserve"):
            np.save(d / f"tok_{k}.npy", getattr(lab, k))
        (d / "meta.json").write_text(json.dumps({
            "fingerprint": fp, "norm_eps": 1e-6, "has_final_norm": True,
            "categories": lab.categories, "token_seqs": [list(range(T))],
        }))
        tc = _load_teacher_cache_dir(d, fp, [1, 2])
        assert tc is not None and isinstance(tc["x"][1], np.memmap) and tc["x"][1].shape == (T, D)
        assert tc["labels"].categories == ["math.mul"] and int(tc["labels"].level[0]) == 2
        assert _load_teacher_cache_dir(d, {**fp, "corpus_sha": "changed"}, [1, 2]) is None  # stale -> recapture
    print("6. Memory-mapped teacher cache round-trip + stale-fingerprint rejection -> PASS")


def test_early_rollback_and_elite_protection() -> None:
    cfg = EvoDistillConfig()
    assert cfg.grad_balance_sources is False and cfg.quick_val_every_layers == 5 and cfg.export_policy == "if_improved"

    # Quick check: real Gen 1 elite vs the collapsed grad-balanced Gen 2 candidate (g2_s1) on the default subset.
    elite_cases = {"syllogism": 1.0, "arith_add": 1.0, "fact_capital_italy": 1.0,
                   "p2_session_recall": 1.0, "french_injection": 1.0, "p3_empathy_comfort": 1.0}
    collapsed = {c: 0.0 for c in elite_cases}
    bad, ref, got = quick_validation_regressed(elite_cases, collapsed, cfg.quick_val_cases, cfg.quick_val_max_drop)
    assert bad and ref == 1.0 and got == 0.0
    one_miss = dict(elite_cases, arith_add=0.0)  # losing a single case is noise, not a collapse
    assert quick_validation_regressed(elite_cases, one_miss, cfg.quick_val_cases, cfg.quick_val_max_drop)[0] is False
    two_miss = dict(one_miss, syllogism=0.0)
    assert quick_validation_regressed(elite_cases, two_miss, cfg.quick_val_cases, cfg.quick_val_max_drop)[0] is False
    three_miss = dict(two_miss, french_injection=0.0)
    assert quick_validation_regressed(elite_cases, three_miss, cfg.quick_val_cases, cfg.quick_val_max_drop)[0] is True
    assert quick_validation_regressed({}, collapsed, cfg.quick_val_cases, 0.3)[0] is False

    # Elite guard: higher fitness is not enough if a locked pillar or held-out P1 regresses.
    elite_ev = CandidateEval("g1_composite", 1, {0: 1.0, 1: 0.466, 2: 0.92, 3: 1.0}, 0.75, 0.81, 0.99, 0.7825, heldout_p1=0.1458)
    p3_drop = CandidateEval("g2_a", 2, {0: 1.0, 1: 0.9, 2: 0.95, 3: 0.94}, 0.8, 0.9, 1.0, 0.85, heldout_p1=0.30)
    ho_drop = CandidateEval("g2_b", 2, {0: 1.0, 1: 0.6, 2: 0.95, 3: 1.0}, 0.8, 0.9, 1.0, 0.85, heldout_p1=0.10)
    good = CandidateEval("g2_c", 2, {0: 1.0, 1: 0.6, 2: 0.95, 3: 1.0}, 0.8, 0.9, 1.0, 0.85, heldout_p1=0.20)
    assert "locked P3" in (elite_replacement_block_reason(p3_drop, elite_ev, {0, 3}, cfg) or "")
    assert "held-out" in (elite_replacement_block_reason(ho_drop, elite_ev, {0, 3}, cfg) or "")
    assert elite_replacement_block_reason(good, elite_ev, {0, 3}, cfg) is None
    assert elite_replacement_block_reason(ho_drop, elite_ev, {0, 3}, replace(cfg, max_heldout_drop_on_replace=None)) is None
    assert elite_replacement_block_reason(p3_drop, elite_ev, {0, 3}, replace(cfg, protect_locked_on_replace=False)) is None

    with tempfile.TemporaryDirectory() as tmp:
        arch = ImmutableEliteArchive(tmp, replace(cfg, initial_locked_pillars=(0, 3)))
        g1 = _make_dummy_genome("g1_composite", seed=1)
        g1.eval_result = elite_ev
        assert arch.register(g1)[0] is True
        elite_path = arch.best_global_path

        g2 = _make_dummy_genome("g2_a", seed=2)
        g2.eval_result = p3_drop
        imp, _ = arch.register(g2)
        assert imp is False and arch.best_global_path == elite_path  # blocked: elite NOT replaced
        rec = arch.saved_records[-1]  # still archived as a P1/P2 champion, with the reason recorded
        assert rec["improved_pillars"] and "locked P3" in rec["replacement_blocked"]

        g3 = _make_dummy_genome("g2_c", seed=3)
        g3.eval_result = good
        assert arch.register(g3)[0] is True and arch.best_global_path != elite_path

        # Held-out record (0.198 from a non-elite candidate) and the export marker survive a reload.
        assert arch.note_heldout(0.198) is False  # 0.30 from g2_a is already the record
        arch2 = ImmutableEliteArchive(tmp, cfg)
        arch2.load_existing()
        assert abs((arch2.best_heldout_p1 or 0) - 0.30) < 1e-6 and arch2.exported is None
        arch2.mark_exported(arch2.best_global_path, Path(tmp))
        arch3 = ImmutableEliteArchive(tmp, cfg)
        arch3.load_existing()
        assert arch3.exported and arch3.exported["checkpoint"] == str(Path(tmp).resolve())

    # Regression (g5_s2): a candidate whose ONLY gain is a held-out P1 record must still be snapshotted,
    # and the record must not reach the manifest without its weights.
    with tempfile.TemporaryDirectory() as tmp:
        arch = ImmutableEliteArchive(tmp, replace(cfg, initial_locked_pillars=(0, 3)))
        g1 = _make_dummy_genome("g1_composite", seed=1)
        g1.eval_result = elite_ev
        arch.register(g1)
        assert arch.best_heldout_path is not None  # g1 holds the record with weights
        assert arch.note_heldout(0.276) is True and arch.best_heldout_path is None  # record without weights
        n_saved = len(arch.saved_records)
        g5 = _make_dummy_genome("g5_s2", seed=5)
        g5.eval_result = CandidateEval("g5_s2", 5, {0: 1.0, 1: 0.4, 2: 0.63, 3: 0.74}, 0.56, 0.5, 0.9, 0.462, heldout_p1=0.302)
        assert arch.register(g5) == (False, [])
        assert len(arch.saved_records) == n_saved + 1, "held-out champion was not snapshotted"
        rec = arch.saved_records[-1]
        assert rec["improved_heldout"] is True and not rec["improved_global"] and not rec["improved_pillars"]
        assert arch.best_heldout_path == Path(rec["path"]) and abs(arch.best_heldout_p1 - 0.302) < 1e-6
        assert arch.note_heldout(0.302) is False  # the loop's follow-up call is a no-op, not a lost save
        arch2 = ImmutableEliteArchive(tmp, cfg)
        arch2.load_existing()
        assert abs((arch2.best_heldout_p1 or 0) - 0.302) < 1e-6 and arch2.best_heldout_path == Path(rec["path"])
        reloaded = load_genome_npz(arch2.best_heldout_path)
        assert reloaded.eval_result and abs(reloaded.eval_result.heldout_p1 - 0.302) < 1e-6
        # A lower held-out score with no other gain is not saved.
        g6 = _make_dummy_genome("g6_s1", seed=6)
        g6.eval_result = CandidateEval("g6_s1", 6, {0: 1.0, 1: 0.27, 2: 0.61, 3: 0.80}, 0.5, 0.5, 0.9, 0.332, heldout_p1=0.167)
        arch.register(g6)
        assert len(arch.saved_records) == n_saved + 1
    print("8. Early rollback check (collapse detected, 1-2 lost cases tolerated) + elite replacement guard "
          "+ held-out record & export marker persistence -> PASS")


def test_layer_lr_scales_and_progressive_freeze() -> None:
    assert EvoDistillConfig().layer_lr_scales is None  # off by default: every layer trains at the full LR
    assert layer_lr_scale(30, None) == 1.0

    # The real 21 compressed layers of the 35B checkpoint, under the progressive preset.
    comp = [4, 5, 8, 9, 10, 12, 13, 16, 17, 20, 21, 22, 25, 28, 29, 30, 32, 33, 34, 36, 37]
    spec = parse_layer_lr_scales("progressive")
    assert spec == PROGRESSIVE_FREEZE_LAYER_LR
    bands: dict[float, list[int]] = {}
    for lid in comp:
        bands.setdefault(layer_lr_scale(lid, spec), []).append(lid)
    assert bands == {1.0: [4, 5, 8, 9, 10, 12, 13], 0.5: [16, 17, 20], 0.2: [21, 22, 25],
                     0.0: [28, 29, 30, 32, 33, 34, 36, 37]}
    assert layer_lr_scale(40, spec) == 1.0  # outside every range -> full LR

    assert parse_layer_lr_scales("4-13:1, 16-20:0.5,21-25:0.2,26-37:0") == PROGRESSIVE_FREEZE_LAYER_LR
    assert parse_layer_lr_scales("7:0.5") == ((7, 7, 0.5),)
    assert parse_layer_lr_scales("") is None and parse_layer_lr_scales("off") is None
    for bad in ("4-13:1,10-20:0.5", "13-4:1", "4-13:-0.5", "4-13", "a-b:1", "4-13:nan"):
        try:
            parse_layer_lr_scales(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad spec {bad!r}")
    assert validate_layer_lr_scales([(1, 2, 1)]) == ((1, 2, 1.0),)

    # Freezing resets layers to the elite's delta, undoing crossover/mutation; trainable layers are untouched.
    def eff(ld: LayerDelta) -> np.ndarray:
        return float(ld.lora_scale) * np.einsum("pfr,prd->pfd", ld.wg_b.astype(np.float32), ld.wg_a.astype(np.float32))

    elite = _make_dummy_genome("elite", seed=1, r=8, layers=(13, 28, 30))
    elite_snapshot = {lid: eff(ld) for lid, ld in elite.layers.items()}
    cand = resize_genome_lora_rank(elite, 12, seed=3)  # a resumed candidate at a larger rank
    cand = mutate_genome(cand, rng=np.random.default_rng(7), mutation_scale=0.2)
    before_13 = cand.layers[13].wg_a.copy()
    assert not np.allclose(eff(cand.layers[28]), elite_snapshot[28], atol=1e-3)
    done = freeze_layers_from_elite(cand, elite, [28, 30, 99], seed=0)
    assert done == [28, 30]
    for lid in (28, 30):
        assert cand.layers[lid].wg_a.shape == (4, 12, 32)  # elite grown to the candidate's rank
        assert np.allclose(eff(cand.layers[lid]), elite_snapshot[lid], atol=2e-3)  # same function as the elite
        assert cand.layers[lid] is not elite.layers[lid]
    assert np.array_equal(cand.layers[13].wg_a, before_13)
    for lid, e in elite_snapshot.items():  # the elite itself is never modified
        assert np.array_equal(eff(elite.layers[lid]), e) and elite.layers[lid].wg_a.shape[1] == 8
    cand.layers[28].wg_a[:] = 0  # the copy is independent of the elite
    assert not np.allclose(eff(elite.layers[28]), 0)
    assert freeze_layers_from_elite(cand, None, [28]) == []
    print("9. Per-layer LR scales (progressive preset bands, parser validation) + elite-weight freezing -> PASS")


def main() -> None:
    test_qr_svd_crossover_mutation_and_composition()
    test_immutable_elite_archive_and_fitness()
    test_confidence_peers_and_four_source_loss_with_lock()
    test_lora_scale_train_eval_consistency_and_rank_growth()
    test_staged_sources_batch_plan_and_grad_contributions()
    test_memmap_teacher_cache_roundtrip()
    test_gradient_balanced_sources()
    test_early_rollback_and_elite_protection()
    test_layer_lr_scales_and_progressive_freeze()
    print("ALL EVOLUTIONARY 1+4 DISTILLATION TESTS PASSED!")


if __name__ == "__main__":
    main()
