#!/usr/bin/env python3
"""Surgical Weak-Point Repair for `1+4` / `4+1` Checkpoints using a `google/gemma-3-27b-it` Layer.

Fetches ONLY the requested Gemma-3-27B-IT dense MLP layer (~195 MB via HTTP Range if not already cached),
captures teacher activations on weak-point precision prompts from the base 256-expert checkpoint,
projects Gemma's `(5376, 21504)` MLP subspace into each weak pillar's lowest-energy neurons,
and runs strictly monotonic closed-loop sequential refinement on all compressed `1+4` layers.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.gemma_repair import (
    DEFAULT_GEMMA_MLX_REPO,
    WEAK_POINT_REPAIR_PROMPTS,
    GemmaRepairConfig,
    fetch_gemma_layer_safetensors,
)
from nplus1_moe.pillar_compressor import (
    DEFAULT_PILLAR_CALIBRATION_PROMPTS,
    PillarCompressionConfig,
    calibrate_4plus1_routers_kl,
    collect_routing_profiles,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-dir", required=True, help="Base 256-expert nplus1-moe model directory (teacher)")
    parser.add_argument("--target-model-dir", required=True, help="Existing 1+4 compressed checkpoint to repair in-place")
    parser.add_argument("--gemma-cache-dir", default="./models/gemma-4-31b-it-layer30", help="Cache directory for single Gemma 4 layer")
    parser.add_argument("--gemma-repo", default=DEFAULT_GEMMA_MLX_REPO, help="HuggingFace repo (google/gemma-4-31B-it or google/gemma-4-26B-A4B-it)")
    parser.add_argument("--gemma-layer-idx", type=int, default=30, help="Gemma 4 dense MLP layer index (default: 30 for 31B-it, 15 for 26B-A4B-it)")
    parser.add_argument("--projection-rank", type=int, default=128, help="Number of dead pillar neurons to replace with Gemma residual basis")
    parser.add_argument("--residual-blend", type=float, default=0.5, help="Blend factor for spliced Gemma residual (0..1)")
    parser.add_argument("--source-bits", default=None, choices=("2p1", "4p1", "16p1"), help="Base teacher packfile format (auto-detect if omitted)")
    parser.add_argument("--bits", default="4p1", choices=("2p1", "4p1", "16p1"), help="Target 1+4 checkpoint pillar format")
    parser.add_argument("--steps", type=int, default=48, help="Closed-loop refinement steps per compressed layer")
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--lora-rank", type=int, default=24)
    parser.add_argument("--max-um-gb", type=float, default=12.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    gemma_file = fetch_gemma_layer_safetensors(
        args.gemma_cache_dir,
        layer_idx=args.gemma_layer_idx,
        repo_id=args.gemma_repo,
    )
    print(f"[Gemma-4 Repair] Ready: {gemma_file} ({gemma_file.stat().st_size / 1e6:.1f} MB)", flush=True)

    merged_prompts = {
        dom: tuple(DEFAULT_PILLAR_CALIBRATION_PROMPTS.get(dom, ())) + tuple(WEAK_POINT_REPAIR_PROMPTS.get(dom, ()))
        for dom in DEFAULT_PILLAR_CALIBRATION_PROMPTS
    }
    cal_cfg = PillarCompressionConfig(
        source_bits=args.source_bits,
        output_bits=args.bits,
        use_calibration=True,
        calibration_prompts=merged_prompts,
        max_calibration_tokens=192,
        max_layer_io_tokens=1024,
        max_um_gb=args.max_um_gb,
    )
    print(f"[Gemma-4 Repair] Capturing weak-point teacher activations from {args.base_model_dir}...", flush=True)
    prof = collect_routing_profiles(Path(args.base_model_dir), cal_cfg, capture_layer_io=True)

    repair_cfg = GemmaRepairConfig(
        gemma_model_dir=str(args.gemma_cache_dir),
        gemma_layer_idx=args.gemma_layer_idx,
        gemma_hf_repo=args.gemma_repo,
        projection_rank=args.projection_rank,
        residual_blend=args.residual_blend,
    )
    print(
        f"[Gemma-4 Repair] Splicing {args.gemma_repo} Layer {args.gemma_layer_idx} (rank={args.projection_rank}) "
        f"& refining {args.target_model_dir}...",
        flush=True,
    )
    l_init, l_final = calibrate_4plus1_routers_kl(
        Path(args.target_model_dir),
        prof.layer_io,
        bits=args.bits,
        steps=args.steps,
        lr=args.lr,
        lora_rank=args.lora_rank,
        shared_lora_rank=0,
        max_um_gb=args.max_um_gb,
        prompt_starts=prof.prompt_starts or (0,),
        closed_loop=True,
        closed_loop_weight=0.75,
        calibration_samples=prof.calibration_samples,
        max_per_prompt=prof.max_per_prompt,
        max_layer_io_tokens=prof.max_layer_io_tokens,
        indep_solo_weight=0.02,
        indep_ortho_weight=0.005,
        gemma_repair=repair_cfg,
    )
    print(
        f"\n[Gemma-4 Repair Complete] loss {l_init:.4f} -> {l_final:.4f} | "
        f"elapsed {time.perf_counter() - t0:.1f}s | checkpoint={args.target_model_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
