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
    print("1. Actual 4 Pillars (P0..P3) + 2.0x high-training weights on P2 & P3 -> PASS")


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


def main() -> None:
    test_pillar_definitions_and_high_training_weights()
    test_p2_live_session_memory_and_visual_seed()
    test_ddg_knowledge_search_parser_and_trigger()
    if "--live" in sys.argv:
        ddg = DuckDuckGoKnowledgeSearch(timeout_s=10.0)
        hits = ddg.search("Apple Silicon unified memory MLX", max_results=3)
        assert len(hits) >= 1, "Expected >=1 live DuckDuckGo hit"
        print(f"4. Live DuckDuckGo query returned {len(hits)} real results (top: {hits[0].title!r}) -> PASS")
    print("ALL COGNITIVE 4-PILLAR & DUCKDUCKGO TESTS PASSED!")


if __name__ == "__main__":
    main()
