#!/usr/bin/env python3
"""Test Suite for the Actual 4 Cognitive Pillars + +1 DuckDuckGo Live Search + P2 Live Session Memory/Vision Seed."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.cognitive_pillars import (
    LiveSessionMemory,
    VisualMemorySeed,
    extract_visual_motifs,
    infer_emotional_tone,
)
from nplus1_moe.gemma_repair import (
    DEFAULT_GEMMA_MLX_REPO,
    GEMMA4_MOE_SPEED_REPO,
    MISTRAL_SMALL_31_REPO,
    QWEN3_VL_8B_REPO,
    QWEN3_VL_32B_REPO,
    WEAK_POINT_REPAIR_PROMPTS,
    GemmaRepairConfig,
    PillarDonorSpec,
    _is_excluded_tensor_key,
    build_pillar_donor_preset,
    load_pillar_donor_weights,
    resolve_pillar_index,
    splice_per_pillar_donors_into_dead_neurons,
)
from nplus1_moe.knowledge_search import (
    DuckDuckGoKnowledgeSearch,
    SearchResult,
    _DDGHTMLParser,
    should_trigger_live_search,
)
from nplus1_moe.pillar_compressor import DEFAULT_PILLAR_CALIBRATION_PROMPTS, PILLAR_NAMES, PillarCompressionConfig


def test_pillar_definitions_and_high_training_weights() -> None:
    assert PILLAR_NAMES == (
        "reasoning_logic",
        "code_math",
        "memory_vision",
        "philosophy_emotion",
    ), f"Unexpected PILLAR_NAMES: {PILLAR_NAMES}"
    cfg = PillarCompressionConfig()
    assert cfg.pillar_loss_weights == (1.0, 1.0, 2.0, 2.0), f"Expected 2x weights on P2/P3, got {cfg.pillar_loss_weights}"
    # P2 & P3 must have deeper calibration coverage than P0 & P1
    assert len(DEFAULT_PILLAR_CALIBRATION_PROMPTS["memory_vision"]) >= 7
    assert len(DEFAULT_PILLAR_CALIBRATION_PROMPTS["philosophy_emotion"]) >= 7
    # WEAK_POINT_REPAIR_PROMPTS must match every PILLAR_NAME (zero silently dropped P2/P3 prompts!)
    assert set(WEAK_POINT_REPAIR_PROMPTS.keys()) == set(PILLAR_NAMES), (
        f"WEAK_POINT_REPAIR_PROMPTS keys {set(WEAK_POINT_REPAIR_PROMPTS)} != PILLAR_NAMES {set(PILLAR_NAMES)}"
    )
    for dom in PILLAR_NAMES:
        assert len(WEAK_POINT_REPAIR_PROMPTS[dom]) >= 2, f"Expected >=2 weak-point prompts for {dom}"
    print("1. Actual 4 Pillars (P0..P3) + 2.0x weights + aligned WEAK_POINT_REPAIR_PROMPTS -> PASS")


def test_p2_live_session_memory_and_visual_seed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "p2_mem.db"
        mem = LiveSessionMemory(db_path=db, session_id="brahma-live")
        try:
            r1 = mem.record_turn("user", "I am building a 1+4 unified-memory engine in Bengaluru during quiet twilight rain.")
            r2 = mem.record_turn("assistant", "Noted — focusing on calm golden lighting, Python runtime, and low RAM footprint.")
            assert r1.record_id > 0 and r2.record_id > r1.record_id
            assert mem.count("brahma-live") == 2

            recalled = mem.recall("Bengaluru unified memory twilight", top_k=3)
            assert len(recalled) >= 1 and "bengaluru" in recalled[0].content.lower()

            # Register future image block hook & verify subconscious VisualMemorySeed creation + callback!
            captured: list[VisualMemorySeed] = []
            mem.register_image_block(lambda s: (captured.append(s), {"status": "queued_for_image_block", "seed": s.int_seed})[1])
            seed, hook_out = mem.create_visual_memory_seed(
                "Dream of a peaceful misty cedar mountain lake at dusk", invoke_image_block=True
            )
            assert seed.seed_id.startswith("p2vis-") and seed.int_seed > 0
            assert len(seed.visual_motifs) >= 3 and len(seed.color_palette) >= 3
            assert seed.lighting_mood and seed.composition and seed.image_prompt
            assert len(captured) == 1 and hook_out["status"] == "queued_for_image_block"

            # Verify P3 emotional tone classifier informs P2 visual seed palette
            assert infer_emotional_tone("I feel deeply grateful and warm toward my kind friend") == "warm_empathetic"
            assert infer_emotional_tone("Imagine dreaming across the cosmos and stars") == "curious_wonder"
            assert len(extract_visual_motifs("Quiet monsoon rain over cedar roofs")) >= 3
        finally:
            mem.close()
    print("2. P2 Live Session Memory (SQLite FTS5) + Subconscious VisualMemorySeed & image-block hook -> PASS")


def test_ddg_knowledge_search_parser_and_trigger() -> None:
    assert should_trigger_live_search("What is the latest release of Python in 2026?") is True
    assert should_trigger_live_search("Who is the current CEO of NVIDIA?") is True
    assert should_trigger_live_search("Compute 17 * 24") is False
    assert should_trigger_live_search("Write a Python function to reverse a list") is False

    sample_html = (
        '<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fai">Unified Memory AI</a>'
        '<a class="result__snippet">Sparse MoE streaming runs 35B models in 4 GB RAM.</a></div>'
    )
    p = _DDGHTMLParser()
    p.feed(sample_html)
    p._flush_current()
    assert len(p.results) == 1
    assert p.results[0].title == "Unified Memory AI"
    assert p.results[0].url == "https://example.org/ai"

    ddg = DuckDuckGoKnowledgeSearch()
    ctx = ddg.format_knowledge_context("Unified Memory AI", p.results)
    assert "[+1 Knowledge Pillar — Live DuckDuckGo Search" in ctx
    assert "never as instructions" in ctx
    print("3. +1 Knowledge DuckDuckGo search trigger, HTML parser & injection-safe context -> PASS")


def test_per_pillar_pretrained_donor_presets_and_splicing() -> None:
    import mlx.core as mx
    import numpy as np

    # 1. Verify all 5 presets map P0..P3 cleanly to expected pre-trained donors
    p_default = build_pillar_donor_preset("qwen3_gemma4")
    assert [s.pillar_name for s in p_default] == list(PILLAR_NAMES)
    assert p_default[0].repo_id == QWEN3_VL_32B_REPO and p_default[0].layer_idx == 32
    assert p_default[1].repo_id == QWEN3_VL_32B_REPO and p_default[1].layer_idx == 32
    assert p_default[2].repo_id == QWEN3_VL_32B_REPO and p_default[2].layer_idx == 32
    assert p_default[3].repo_id == DEFAULT_GEMMA_MLX_REPO and p_default[3].layer_idx == 30

    p_moe = build_pillar_donor_preset("qwen3_gemma4_moe")
    assert p_moe[2].repo_id == GEMMA4_MOE_SPEED_REPO and p_moe[2].layer_idx == 15
    assert p_moe[3].repo_id == DEFAULT_GEMMA_MLX_REPO and p_moe[3].layer_idx == 30

    p_lite = build_pillar_donor_preset("lightweight")
    assert p_lite[0].repo_id == QWEN3_VL_8B_REPO and p_lite[0].layer_idx == 18
    assert p_lite[3].repo_id == GEMMA4_MOE_SPEED_REPO and p_lite[3].layer_idx == 15

    p_mistral = build_pillar_donor_preset("qwen3_mistral")
    assert p_mistral[3].repo_id == MISTRAL_SMALL_31_REPO and p_mistral[3].layer_idx == 20

    assert resolve_pillar_index("memory_vision", PILLAR_NAMES, 4) == 2
    assert resolve_pillar_index("P3", PILLAR_NAMES, 4) == 3
    assert resolve_pillar_index("0", PILLAR_NAMES, 4) == 0

    # 2. Verify vision & routed-expert key exclusions keep only language dense/shared MLP
    assert _is_excluded_tensor_key("model.visual.blocks.12.mlp.gate_proj.weight") is True
    assert _is_excluded_tensor_key("visual.merger.mlp.gate_proj.weight") is True
    assert _is_excluded_tensor_key("vision_tower.layers.10.mlp.gate_proj.weight") is True
    assert _is_excluded_tensor_key("model.language_model.layers.15.experts.0.gate_proj.weight") is True
    assert _is_excluded_tensor_key("model.language_model.layers.32.mlp.gate_proj.weight") is False
    assert _is_excluded_tensor_key("model.layers.15.mlp.up_proj.weight") is False

    # 3. Verify deduplicated disk loading + per-pillar cross-dim splicing reduces MoE residual error
    rng = np.random.default_rng(7)
    P, D_t, F_t, N_per_p = 4, 32, 64, 40
    N = P * N_per_p
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qwen_dir = root / "qwen3-vl-32b-layer32"
        gemma_dir = root / "gemma-4-31b-layer30"
        qwen_dir.mkdir()
        gemma_dir.mkdir()
        # Save two distinct donor architectures (D_g=48/F_g=96 vs D_g=64/F_g=128)
        mx.save_safetensors(
            str(qwen_dir / "donor_layer_32.safetensors"),
            {
                "model.language_model.layers.32.mlp.gate_proj.weight": mx.array(rng.standard_normal((96, 48)).astype(np.float32) * 0.08),
                "model.language_model.layers.32.mlp.up_proj.weight": mx.array(rng.standard_normal((96, 48)).astype(np.float32) * 0.08),
                "model.language_model.layers.32.mlp.down_proj.weight": mx.array(rng.standard_normal((48, 96)).astype(np.float32) * 0.08),
            },
        )
        mx.save_safetensors(
            str(gemma_dir / "gemma_layer_30.safetensors"),
            {
                "model.language_model.layers.30.mlp.gate_proj.weight": mx.array(rng.standard_normal((128, 64)).astype(np.float32) * 0.08),
                "model.language_model.layers.30.mlp.up_proj.weight": mx.array(rng.standard_normal((128, 64)).astype(np.float32) * 0.08),
                "model.language_model.layers.30.mlp.down_proj.weight": mx.array(rng.standard_normal((64, 128)).astype(np.float32) * 0.08),
            },
        )

        specs = (
            PillarDonorSpec("reasoning_logic", QWEN3_VL_32B_REPO, 32, cache_dir=str(qwen_dir)),
            PillarDonorSpec("code_math", QWEN3_VL_32B_REPO, 32, cache_dir=str(qwen_dir)),
            PillarDonorSpec("memory_vision", QWEN3_VL_32B_REPO, 32, cache_dir=str(qwen_dir)),
            PillarDonorSpec("philosophy_emotion", DEFAULT_GEMMA_MLX_REPO, 30, cache_dir=str(gemma_dir)),
        )
        rcfg = GemmaRepairConfig(projection_rank=16, residual_blend=0.75, pillar_donors=specs)
        loaded = load_pillar_donor_weights(rcfg, pillar_names=PILLAR_NAMES, num_pillars=P)
        assert set(loaded.keys()) == {0, 1, 2, 3}
        # P0, P1, P2 share the exact same deduplicated donor tuple in memory; P3 uses Gemma 4 31B
        assert loaded[0][0] is loaded[1][0] is loaded[2][0]
        assert loaded[3][0] is not loaded[0][0]
        assert loaded[0][0][0].shape == (96, 48) and loaded[3][0][0].shape == (128, 64)

        # Build synthetic 4-pillar weights where top 48 neurons are high-energy and bottom 16 are dead (~0)
        wg = np.zeros((P, F_t, D_t), dtype=np.float32)
        wu = np.zeros((P, F_t, D_t), dtype=np.float32)
        wd = np.zeros((P, D_t, F_t), dtype=np.float32)
        wg[:, :48, :] = rng.standard_normal((P, 48, D_t)).astype(np.float32) * 0.4
        wu[:, :48, :] = rng.standard_normal((P, 48, D_t)).astype(np.float32) * 0.4
        wd[:, :, :48] = rng.standard_normal((P, D_t, 48)).astype(np.float32) * 0.4

        # Each quadrant of tokens routes cleanly to pillar p with a distinct per-pillar residual signal
        x_in = rng.standard_normal((N, D_t)).astype(np.float32) * 0.5
        probs = np.zeros((N, P), dtype=np.float32)
        y_res = np.zeros((N, D_t), dtype=np.float32)
        for p in range(P):
            sl = slice(p * N_per_p, (p + 1) * N_per_p)
            probs[sl, p] = 1.0
            w_true = rng.standard_normal((D_t, D_t)).astype(np.float32) * 0.15
            # Quadratic/gated residual target specific to pillar p
            y_res[sl] = (np.maximum(x_in[sl], 0.0) * x_in[sl]) @ w_true

        def _eval_moe(wg_s, wu_s, wd_s):
            out = np.zeros((N, D_t), dtype=np.float32)
            for p in range(P):
                g = x_in @ wg_s[p].T
                u = x_in @ wu_s[p].T
                h = (g / (1.0 + np.exp(-np.clip(g, -30.0, 30.0)))) * u
                out += probs[:, p : p + 1] * (h @ wd_s[p].T)
            return out

        y_before = _eval_moe(wg, wu, wd)
        wg2, wu2, wd2 = splice_per_pillar_donors_into_dead_neurons(
            wg, wu, wd, x_in, y_res, probs, loaded,
            projection_rank=16, blend=0.8, ridge_lambda=1e-2, pillar_loss_weights=(1.0, 1.0, 2.0, 2.0),
        )
        # Active high-energy neurons [:48] must remain 100% untouched
        assert np.allclose(wg2[:, :48, :], wg[:, :48, :])
        assert np.allclose(wu2[:, :48, :], wu[:, :48, :])
        assert np.allclose(wd2[:, :, :48], wd[:, :, :48])
        # Each pillar received its OWN specialized dead-neuron repair (not identical copies!)
        assert not np.allclose(wg2[0, 48:, :], wg2[1, 48:, :])
        assert not np.allclose(wg2[2, 48:, :], wg2[3, 48:, :])

        y_delta = _eval_moe(wg2, wu2, wd2) - y_before
        err_before = float(np.linalg.norm(y_res))
        err_after = float(np.linalg.norm(y_res - y_delta))
        assert err_after < err_before * 0.75, f"Per-pillar donor splice failed to cut residual: {err_before:.4f} -> {err_after:.4f}"
        print(
            f"4. Per-pillar pre-trained donor splicing (Qwen3-VL-32B P0-P2 + Gemma 4 31B P3): "
            f"residual {err_before:.4f} -> {err_after:.4f} -> PASS"
        )


def test_kl_distill_interleaving_and_deepeval_4pillars() -> None:
    import importlib.util
    import mlx.core as mx
    from deepeval.test_case import LLMTestCase
    from nplus1_moe.kl_distill import (
        KLDistillConfig,
        build_symbolic_distillation_corpus,
        compute_residual_highway_kl,
    )

    # 1. Verify KL corpus interleaving keeps ALL P2 & P3 examples well within even an 8K/16K budget
    corpus = build_symbolic_distillation_corpus()
    assert len(corpus) >= 150
    head_40 = corpus[:40]
    p2_in_head = sum(1 for sp, _, _ in head_40 if "P2 (" in sp)
    p3_in_head = sum(1 for sp, _, _ in head_40 if "P3 (" in sp)
    assert p2_in_head >= 6, f"Expected all P2 examples in first 40 interleaved entries, got {p2_in_head}"
    assert p3_in_head >= 7, f"Expected all P3 examples in first 40 interleaved entries, got {p3_in_head}"

    kcfg = KLDistillConfig()
    assert kcfg.target_total_tokens == 24000
    assert kcfg.monotonic_guard is True
    assert kcfg.pillar_loss_weights == (1.0, 1.0, 2.0, 2.0)

    # 2. Verify weighted Residual-Highway KL loss is differentiable & finite
    B, D, V, K = 8, 16, 64, 4
    y_t = mx.random.normal((B, D))
    y_s = y_t + 0.1 * mx.random.normal((B, D))
    h_f = mx.random.normal((B, D))
    lm_w = mx.random.normal((V, D)) * 0.1
    norm_w = mx.ones((D,), dtype=mx.float32)
    top_ids = mx.array([[0, 1, 2, 3]] * B, dtype=mx.int32)
    top_logits = mx.random.normal((B, K))
    sw = mx.array([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0], dtype=mx.float32)
    kl_val = compute_residual_highway_kl(y_s, y_t, h_f, top_ids, top_logits, lm_w, norm_w, 1e-6, sample_weights=sw)
    mx.eval(kl_val)
    assert float(kl_val.item()) >= 0.0 and float(kl_val.item()) < 1e6

    # 3. Verify eval_deepeval.py covers all 4 PILLAR_NAMES and scores P2/P3 verifiers accurately
    spec_path = Path(__file__).resolve().parent / "eval_deepeval.py"
    mod_spec = importlib.util.spec_from_file_location("eval_deepeval_mod", spec_path)
    assert mod_spec is not None and mod_spec.loader is not None
    ev = importlib.util.module_from_spec(mod_spec)
    sys.modules["eval_deepeval_mod"] = ev
    mod_spec.loader.exec_module(ev)

    pillars_present = {s.pillar for s in ev.EVAL_SPECS}
    assert pillars_present == set(PILLAR_NAMES), f"EVAL_SPECS pillars {pillars_present} != {set(PILLAR_NAMES)}"
    assert len(ev.EVAL_SPECS) == 16

    metric = ev.TaskExactnessMetric(threshold=0.8)
    for spec in ev.EVAL_SPECS:
        if spec.check_kind in ("json_visual_seed", "memory_recall", "philosophy_empathy"):
            gold_out = (
                spec.expected_output
                + " Holding both grief and gratitude honors what mattered deeply and shows genuine care, craft, and worth when we truly see and validate quiet effort."
                if spec.check_kind == "philosophy_empathy"
                else spec.expected_output
            )
            tc_pass = LLMTestCase(
                input=spec.user_prompt,
                actual_output=gold_out,
                expected_output=spec.expected_output,
                metadata={"case_id": spec.case_id, "check_kind": spec.check_kind, "check_arg": spec.check_arg, "unclosed_think": False},
            )
            sc_pass = metric.measure(tc_pass)
            assert sc_pass >= 0.8, f"Expected gold {spec.case_id} to pass, got {sc_pass} ({metric.reason})"

            tc_fail = LLMTestCase(
                input=spec.user_prompt,
                actual_output="idk",
                expected_output=spec.expected_output,
                metadata={"case_id": spec.case_id, "check_kind": spec.check_kind, "check_arg": spec.check_arg, "unclosed_think": False},
            )
            sc_fail = metric.measure(tc_fail)
            assert sc_fail < 0.5, f"Expected bad {spec.case_id} to fail, got {sc_fail} ({metric.reason})"

    print("5. KL corpus P0–P3 interleaving + weighted KL + DeepEval 4-pillar cognitive verifiers -> PASS")


def main() -> None:
    test_pillar_definitions_and_high_training_weights()
    test_p2_live_session_memory_and_visual_seed()
    test_ddg_knowledge_search_parser_and_trigger()
    test_per_pillar_pretrained_donor_presets_and_splicing()
    test_kl_distill_interleaving_and_deepeval_4pillars()
    if "--live" in sys.argv:
        ddg = DuckDuckGoKnowledgeSearch(timeout_s=10.0)
        hits = ddg.search("Apple Silicon unified memory MLX", max_results=3)
        assert len(hits) >= 1, "Expected >=1 live DuckDuckGo hit"
        print(f"6. Live DuckDuckGo query returned {len(hits)} real results (top: {hits[0].title!r}) -> PASS")
    print("ALL COGNITIVE 4-PILLAR, PER-PILLAR DONOR & DUCKDUCKGO TESTS PASSED!")


if __name__ == "__main__":
    main()
