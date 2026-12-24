#!/usr/bin/env python3
"""End-to-End 256 -> 4 + 1 MoE Compressor CLI for `nplus1-moe`.

Combines:
  Step 1: +1 Knowledge Pillar (reuses --pillar1-dir or auto-extracts shared_expert / centroid)
  Step 2: Active-First Co-Activation + Domain Calibration Clustering (zero 0-mass pillars)
  Step 3: Top-M Norm-Preserving Frequency-Weighted Merging (+ neuron alignment & optional wider d_ff)
  Step 4: Router Collapse (256 -> 4) + Layer-Local Differentiable Distillation (routers + pillar scales + +1 LoRA)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.gemma_repair import (
    DEFAULT_GEMMA_TEACHER_MODEL,
    GemmaRepairConfig,
    build_pillar_donor_preset,
    fetch_pillar_donor_layers,
)
from nplus1_moe.pillar_compressor import (
    QWEN4_35B_21L_ESCAPE_LAYERS,
    FourPlusOneCompressor,
    PillarCompressionConfig,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress a 256-expert nplus1-moe model into a 4 + 1 architecture")
    parser.add_argument("--model-dir", required=True, help="Source converted nplus1-moe model directory")
    parser.add_argument("--out-dir", required=True, help="Output directory for the runnable 4 + 1 checkpoint")
    parser.add_argument("--pillar1-dir", default=None, help="Optional Step 1 +1 Knowledge Pillar directory to reuse")
    parser.add_argument("--num-pillars", type=int, default=4, help="Number of routed pillar experts per layer (default: 4)")
    parser.add_argument("--top-k", type=int, default=2, help="Active pillars per token (1 or 2; +1 always runs)")
    parser.add_argument("--source-bits", choices=["2p1", "4p1", "16p1"], default=None, help="Source packfile format")
    parser.add_argument("--bits", choices=["2p1", "4p1", "16p1"], default="4p1", help="Output pillar packfile format")
    parser.add_argument(
        "--escaped-bits",
        choices=["2p1", "4p1", "16p1"],
        default=None,
        help="Optional separate format for escaped layers (e.g. --bits 16p1 --escaped-bits 4p1 for lossless FP16 pillars + compact 4+1 escaped)",
    )
    parser.add_argument(
        "--pillar-intermediate-size",
        type=int,
        default=None,
        help="Optional wider intermediate dim (multiple of base moe_intermediate_size, e.g. 1024 or 2048)",
    )
    parser.add_argument("--merge-top-m", type=int, default=8, help="Merge top-M highest-mass experts per cluster (0 = all)")
    parser.add_argument("--no-preserve-norm", action="store_true", help="Disable Frobenius norm restoration on merged pillars")
    parser.add_argument("--no-align-neurons", action="store_true", help="Disable neuron permutation alignment before merge")
    parser.add_argument("--no-calibration", action="store_true", help="Skip calibration forward pass (cluster via router weights only)")
    parser.add_argument("--max-um-gb", type=float, default=10.0, help="Unified Memory slab cap during calibration")
    parser.add_argument("--calibrate-steps", type=int, default=0, help="Per-layer differentiable distillation steps (routers + 5-expert LoRA)")
    parser.add_argument("--calibrate-lr", type=float, default=1e-3, help="Learning rate for layer-local distillation")
    parser.add_argument("--calibrate-temp", type=float, default=2.0, help="Reserved temperature arg")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA rank on the 4 routed pillars during distillation (0 = disable)")
    parser.add_argument(
        "--shared-lora-rank",
        type=int,
        default=None,
        help="Optional LoRA rank on +1 Knowledge Pillar (default: auto = 0 when keeping pretrained shared_expert)",
    )
    parser.add_argument("--copy-ple", action="store_true", help="Copy PLE file instead of symlinking it")
    parser.add_argument(
        "--escape-layers",
        type=str,
        default="",
        help="Comma-separated MoE layer indices to keep uncompressed (e.g. 39 or -1 for the final layer)",
    )
    parser.add_argument(
        "--preset-21l",
        action="store_true",
        help="Use the sensitivity-optimal 21-layer 1+4 layout for 40-layer Qwen4-35B (escapes 19 anchor layers)",
    )
    parser.add_argument(
        "--donor-preset",
        choices=["qwen3_gemma4", "qwen3_gemma4_moe", "lightweight", "qwen3_mistral", "gemma4_only"],
        default=None,
        help="Optional per-pillar pre-trained donor splicing preset (P0..P3 matched to Qwen3-VL / Gemma 4 / Mistral)",
    )
    parser.add_argument(
        "--donor-cache-root",
        type=str,
        default="./models/donors",
        help="Root cache directory for --donor-preset single-layer donor weights",
    )
    parser.add_argument(
        "--gemma-model-dir",
        type=str,
        default=None,
        help="Optional local Gemma 4 / Gemma 3 directory for single-donor cross-model projected MLP weak-point repair",
    )
    parser.add_argument(
        "--gemma-layer-idx",
        type=int,
        default=31,
        help="Gemma-3-27B-IT dense MLP layer index to project into weak pillars (default: 31)",
    )
    parser.add_argument(
        "--gemma-teacher-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible URL serving google/gemma-3-27b-it for weak-point trace distillation",
    )
    parser.add_argument(
        "--gemma-teacher-model",
        type=str,
        default=DEFAULT_GEMMA_TEACHER_MODEL,
        help=f"Teacher model name for --gemma-teacher-url (default: {DEFAULT_GEMMA_TEACHER_MODEL})",
    )
    parser.add_argument(
        "--knowledge-first",
        action="store_true",
        default=True,
        help="Hierarchical 1+4 dispatch (+1 Knowledge runs first and drives gate(x + k_out); enabled by default)",
    )
    parser.add_argument(
        "--no-knowledge-first",
        action="store_true",
        help="Disable 1+4 Knowledge-First routing and use standard parallel gate(x) routing",
    )
    parser.add_argument(
        "--knowledge-first-token",
        action="store_true",
        help="First token handled by +1 Knowledge only; onward +1 Knowledge routes to the 4 pillars (implies 1+4 route)",
    )
    parser.add_argument(
        "--no-adaptive-k",
        action="store_true",
        help="Disable dynamic 1..4 pillar coordination (use fixed --top-k instead)",
    )
    parser.add_argument(
        "--coord-top-p",
        type=float,
        default=0.85,
        help="Cumulative probability threshold for +1 Knowledge coordinating 1..4 pillars (default: 0.85)",
    )
    parser.add_argument(
        "--coord-min-k",
        type=int,
        default=1,
        help="Minimum pillars activated per token by +1 coordinator (default: 1)",
    )
    parser.add_argument(
        "--coord-max-k",
        type=int,
        default=4,
        help="Maximum pillars activated per token by +1 coordinator (default: 4 = all pillars)",
    )
    parser.add_argument(
        "--no-interlinked",
        action="store_true",
        help="Disable 4-pillar interlinking and iterative threshold loop",
    )
    parser.add_argument(
        "--no-factorial-routing",
        action="store_true",
        help="Disable threshold-gated 4! (24-way) Knowledge-to-Pillar factorial coordination",
    )
    parser.add_argument(
        "--no-independent-pillars",
        action="store_true",
        help="Disable independent-pillar solo + orthogonality distillation objectives",
    )
    parser.add_argument(
        "--indep-solo-weight",
        type=float,
        default=0.05,
        help="Auxiliary distillation weight ensuring each pillar can act independently on its top-1 tokens (default: 0.05)",
    )
    parser.add_argument(
        "--indep-ortho-weight",
        type=float,
        default=0.01,
        help="Auxiliary distillation weight encouraging distinct capabilities across the 4 pillars (default: 0.01)",
    )
    parser.add_argument(
        "--pillar-weights",
        type=str,
        default="1.0,1.0,2.0,2.0",
        help="Per-pillar distillation emphasis weights P0,P1,P2,P3 (default: 1.0,1.0,2.0,2.0 -> 2x high training on P2 memory_vision & P3 philosophy_emotion)",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=3,
        help="Max iterative loops across interlinked 4 pillars when token confidence < --loop-threshold (default: 3)",
    )
    parser.add_argument(
        "--loop-threshold",
        type=float,
        default=0.75,
        help="Coordinator confidence threshold to halt iterative looping early (default: 0.75)",
    )
    parser.add_argument(
        "--loop-tol",
        type=float,
        default=0.05,
        help="Relative residual delta tolerance for early loop convergence on loop >= 2 (default: 0.05)",
    )
    parser.add_argument(
        "--no-closed-loop",
        action="store_true",
        help="Disable closed-loop sequential student-activation distillation (use open-loop teacher inputs)",
    )
    parser.add_argument(
        "--closed-loop-weight",
        type=float,
        default=0.75,
        help="Blend weight on closed-loop student activations vs teacher anchor (default: 0.75)",
    )
    parser.add_argument(
        "--cognitive-chunking",
        action="store_true",
        help="Enable 21L Cognitive Chunk Bank + cross-layer working-memory chunk state + per-pillar mini-loops",
    )
    parser.add_argument(
        "--num-chunk-slots",
        type=int,
        default=64,
        help="Number of reusable schema chunks in CognitiveChunkBank (default: 64)",
    )
    parser.add_argument(
        "--pillar-mini-loops",
        type=int,
        default=3,
        help="Per-pillar mini-loop iterations when --cognitive-chunking is enabled (default: 3)",
    )
    parser.add_argument(
        "--mini-loop-tol",
        type=float,
        default=0.05,
        help="Early-exit relative delta tolerance inside each pillar mini-loop (default: 0.05)",
    )
    parser.add_argument(
        "--energy-blocks",
        action="store_true",
        help="Enable 7 closed-loop internal Energy Blocks (Mooladhara..Sahastrar) + 3 Nadi sub-networks (no external connection)",
    )
    parser.add_argument(
        "--energy-block-stride",
        type=int,
        default=3,
        help="Compressed-layer stride between Energy Blocks (default: 3 -> 7 blocks across 21L)",
    )
    parser.add_argument("--max-layers", type=int, default=0, help="Limit layers for quick experiments (0 = all)")
    args = parser.parse_args()

    escape_layers = tuple(
        int(tok.strip()) for tok in args.escape_layers.split(",") if tok.strip()
    )
    if args.preset_21l and not escape_layers:
        escape_layers = QWEN4_35B_21L_ESCAPE_LAYERS

    donor_specs = ()
    if args.donor_preset:
        donor_specs = build_pillar_donor_preset(args.donor_preset, cache_root=args.donor_cache_root)
        fetch_pillar_donor_layers(donor_specs, cache_root=args.donor_cache_root)

    gemma_repair = (
        GemmaRepairConfig(
            teacher_model=args.gemma_teacher_model,
            gemma_model_dir=args.gemma_model_dir,
            gemma_layer_idx=args.gemma_layer_idx,
            teacher_api_url=args.gemma_teacher_url,
            pillar_donors=donor_specs,
        )
        if (args.gemma_model_dir or args.gemma_teacher_url or donor_specs)
        else None
    )

    pillar_weights = tuple(float(tok.strip()) for tok in args.pillar_weights.split(",") if tok.strip())
    if not pillar_weights:
        pillar_weights = (1.0, 1.0, 2.0, 2.0)

    cfg = PillarCompressionConfig(
        num_pillars=args.num_pillars,
        top_k=args.top_k,
        source_bits=args.source_bits,
        output_bits=args.bits,
        escaped_bits=args.escaped_bits,
        pillar_intermediate_size=args.pillar_intermediate_size,
        align_neurons=not args.no_align_neurons,
        merge_top_m=args.merge_top_m,
        preserve_norm=not args.no_preserve_norm,
        use_calibration=not args.no_calibration,
        max_um_gb=args.max_um_gb,
        calibrate_kl_steps=args.calibrate_steps,
        calibrate_kl_lr=args.calibrate_lr,
        calibrate_kl_temp=args.calibrate_temp,
        calibrate_lora_rank=args.lora_rank,
        calibrate_shared_lora_rank=args.shared_lora_rank,
        copy_ple=args.copy_ple,
        escape_layers=escape_layers,
        knowledge_first=bool((not args.no_knowledge_first) or args.knowledge_first_token),
        knowledge_first_token=bool(args.knowledge_first_token),
        adaptive_k=not args.no_adaptive_k,
        coord_top_p=args.coord_top_p,
        coord_min_k=args.coord_min_k,
        coord_max_k=args.coord_max_k,
        interlinked=not args.no_interlinked,
        factorial_routing=not args.no_factorial_routing,
        independent_pillars=not args.no_independent_pillars,
        indep_solo_weight=args.indep_solo_weight,
        indep_ortho_weight=args.indep_ortho_weight,
        pillar_loss_weights=pillar_weights,
        max_loops=args.max_loops,
        loop_threshold=args.loop_threshold,
        loop_tol=args.loop_tol,
        cognitive_chunking=bool(args.cognitive_chunking or args.energy_blocks),
        num_chunk_slots=args.num_chunk_slots,
        pillar_mini_loops=args.pillar_mini_loops if (args.cognitive_chunking or args.energy_blocks) else 1,
        mini_loop_tol=args.mini_loop_tol,
        energy_blocks=bool(args.energy_blocks),
        energy_block_stride=args.energy_block_stride,
        closed_loop_distill=not args.no_closed_loop,
        closed_loop_weight=args.closed_loop_weight,
        gemma_repair=gemma_repair,
        max_layers=args.max_layers,
    )

    compressor = FourPlusOneCompressor()
    res = compressor.compress(
        args.model_dir,
        args.out_dir,
        cfg,
        pillar1_dir=args.pillar1_dir,
    )

    zero_mass_layers = sum(1 for l in res.layers if any(m == 0.0 for m in l.cluster_mass_fractions))
    print(
        f"\n[4 + 1 Compression Complete] {res.num_experts_in} -> {res.num_pillars} + 1 "
        f"(top-{res.top_k} + shared) | compressed_layers={res.num_layers} | bits={res.output_bits} | "
        f"packfile={res.packfile_mb:.1f} MB | zero_mass_layers={zero_mass_layers} | time={res.elapsed_s:.1f}s"
    )
    if res.escaped_layers:
        print(
            f"  escaped     : layers={res.escaped_layers} (kept full {res.num_experts_in} experts, "
            f"{res.escaped_packfile_mb:.1f} MB)"
        )
    if res.knowledge_first:
        mode_desc = "token-0 Knowledge-only + onward Knowledge -> 4 pillars" if res.knowledge_first_token else "per-layer Knowledge -> 4 pillars"
        coord_desc = f"adaptive {cfg.coord_min_k}..{min(cfg.coord_max_k, res.num_pillars)} (top_p={cfg.coord_top_p})" if res.adaptive_k else f"fixed top-{res.top_k}"
        loop_desc = (
            f"interlinked (max_loops={res.max_loops}, threshold={res.loop_threshold}"
            + (f", 4!={res.num_factorial_paths}-way threshold-gated" if res.factorial_routing else "")
            + (", independent+coupled" if res.independent_pillars else "")
            + ")"
            if res.interlinked
            else "single-pass"
        )
        print(f"  routing     : 1+4 Knowledge-First ({mode_desc}) | {coord_desc} | {loop_desc}")
        if cfg.cognitive_chunking:
            eb_desc = (
                f" + {len(range(0, res.num_layers, max(1, cfg.energy_block_stride)))} closed-loop Energy Blocks (stride={cfg.energy_block_stride}, internal-only)"
                if cfg.energy_blocks
                else ""
            )
            print(
                f"  chunking    : CognitiveChunkBank (slots={cfg.num_chunk_slots}, "
                f"pillar_mini_loops={cfg.pillar_mini_loops}){eb_desc}"
            )
        if res.kl_steps == 0:
            print(
                "  [Hint]      : --calibrate-steps 0 kept x-space router centroids for gate(x + k_out). "
                "Pass --calibrate-steps 32 to distill the 1+4 router + 4+1 pillars."
            )
    print(f"  +1 strategy : {res.pillar1_strategy}")
    print(f"  aligned     : {res.aligned_neurons} | merge_top_m={cfg.merge_top_m} | preserve_norm={cfg.preserve_norm}")
    if res.kl_steps > 0 and res.kl_initial_loss is not None:
        distill_mode = "closed-loop sequential" if res.closed_loop_distill else "open-loop"
        print(f"  Layer distil: {res.kl_steps} steps/layer ({distill_mode}, loss {res.kl_initial_loss:.4f} -> {res.kl_final_loss:.4f})")
    print(f"  checkpoint  : {res.out_dir}")
    print(f"  manifest    : {Path(res.out_dir) / 'compression_manifest.json'}")


if __name__ == "__main__":
    main()
