#!/usr/bin/env python3
"""Surgical Weak-Point & Per-Pillar Pre-Trained Donor Repair for `1+4` / `4+1` Checkpoints.

Supports both:
  1. **Per-Pillar Pre-Trained Donors (`--donor-preset` or `--p0-donor .. --p3-donor`)**:
     Fetches ONLY one dense/shared MLP layer per unique donor model via HTTP Range requests
     (e.g. `Qwen/Qwen3-VL-32B-Instruct` L32 for P0/P1/P2 + `google/gemma-4-31B-it` L30 for P3,
     or `--donor-preset qwen3_gemma4_moe` using `google/gemma-4-26B-A4B-it` L15 for P2),
     projects each donor onto its pillar's router-weighted calibration residuals, and surgically
     implants it ONLY into that pillar's lowest-energy neurons.
  2. **Legacy Single-Donor Mode (default if no `--donor-preset` or `--p*-donor` is passed)**:
     Fetches a single Gemma 4 (`google/gemma-4-31B-it` / `26B-A4B-it`) MLP layer and repairs all pillars.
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
    PillarDonorSpec,
    build_pillar_donor_preset,
    fetch_gemma_layer_safetensors,
    fetch_pillar_donor_layers,
)
from nplus1_moe.pillar_compressor import (
    DEFAULT_PILLAR_CALIBRATION_PROMPTS,
    PILLAR_NAMES,
    PillarCompressionConfig,
    calibrate_4plus1_routers_kl,
    collect_routing_profiles,
)


def _parse_donor_override(pillar_name: str, spec_str: str, cache_root: str) -> PillarDonorSpec:
    """Parse `REPO:LAYER` (e.g. `Qwen/Qwen3-VL-32B-Instruct:32`) into a `PillarDonorSpec`."""
    if ":" not in spec_str:
        raise ValueError(f"Expected REPO:LAYER for {pillar_name}, got {spec_str!r}")
    repo_id, layer_s = spec_str.rsplit(":", 1)
    spec = PillarDonorSpec(pillar_name=pillar_name, repo_id=repo_id.strip(), layer_idx=int(layer_s.strip()))
    return PillarDonorSpec(
        pillar_name=spec.pillar_name,
        repo_id=spec.repo_id,
        layer_idx=spec.layer_idx,
        cache_dir=str(spec.resolved_cache_dir(cache_root)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-dir", required=True, help="Base 256-expert nplus1-moe model directory (teacher)")
    parser.add_argument("--target-model-dir", required=True, help="Existing 1+4 compressed checkpoint to repair in-place")
    parser.add_argument(
        "--donor-preset",
        default=None,
        choices=("qwen3_gemma4", "qwen3_gemma4_moe", "lightweight", "qwen3_mistral", "gemma4_only"),
        help="Per-pillar pre-trained donor preset (recommended: qwen3_gemma4 or qwen3_gemma4_moe)",
    )
    parser.add_argument("--donor-cache-root", default="./models/donors", help="Root cache directory for per-pillar donor layers")
    parser.add_argument("--p0-donor", default=None, help="Override P0 (reasoning_logic) donor as REPO:LAYER")
    parser.add_argument("--p1-donor", default=None, help="Override P1 (code_math) donor as REPO:LAYER")
    parser.add_argument("--p2-donor", default=None, help="Override P2 (memory_vision) donor as REPO:LAYER")
    parser.add_argument("--p3-donor", default=None, help="Override P3 (philosophy_emotion) donor as REPO:LAYER")
    parser.add_argument("--hf-token", default=None, help="Optional HuggingFace token for gated donor repos")
    parser.add_argument("--gemma-cache-dir", default="./models/gemma-4-31b-it-layer30", help="Cache directory for single-donor mode")
    parser.add_argument("--gemma-repo", default=DEFAULT_GEMMA_MLX_REPO, help="Single-donor HuggingFace repo (google/gemma-4-31B-it or google/gemma-4-26B-A4B-it)")
    parser.add_argument("--gemma-layer-idx", type=int, default=30, help="Single-donor dense MLP layer index (default: 30 for 31B-it, 15 for 26B-A4B-it)")
    parser.add_argument("--projection-rank", type=int, default=128, help="Number of dead pillar neurons to replace with donor residual basis")
    parser.add_argument("--residual-blend", type=float, default=0.5, help="Blend factor for spliced donor residual (0..1)")
    parser.add_argument("--pillar-weights", default="1.0,1.0,2.0,2.0", help="Per-pillar emphasis weights P0,P1,P2,P3 (default: 1.0,1.0,2.0,2.0)")
    parser.add_argument("--source-bits", default=None, choices=("2p1", "4p1", "16p1"), help="Base teacher packfile format (auto-detect if omitted)")
    parser.add_argument("--bits", default="4p1", choices=("2p1", "4p1", "16p1"), help="Target 1+4 checkpoint pillar format")
    parser.add_argument("--steps", type=int, default=48, help="Closed-loop refinement steps per compressed layer")
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--lora-rank", type=int, default=24)
    parser.add_argument("--max-um-gb", type=float, default=12.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    pillar_weights = tuple(float(x.strip()) for x in args.pillar_weights.split(",") if x.strip()) or (1.0, 1.0, 2.0, 2.0)

    # Resolve per-pillar pre-trained donor configuration if preset or explicit overrides are provided
    overrides = {
        PILLAR_NAMES[0]: args.p0_donor,
        PILLAR_NAMES[1]: args.p1_donor,
        PILLAR_NAMES[2]: args.p2_donor,
        PILLAR_NAMES[3]: args.p3_donor,
    }
    has_per_pillar = bool(args.donor_preset or any(overrides.values()))
    donor_specs: tuple[PillarDonorSpec, ...] = ()

    if has_per_pillar:
        base_specs = {
            s.pillar_name: s
            for s in build_pillar_donor_preset(args.donor_preset or "qwen3_gemma4", cache_root=args.donor_cache_root)
        }
        for pname, spec_str in overrides.items():
            if spec_str:
                base_specs[pname] = _parse_donor_override(pname, spec_str, args.donor_cache_root)
        donor_specs = tuple(base_specs[p] for p in PILLAR_NAMES if p in base_specs)
        fetched = fetch_pillar_donor_layers(donor_specs, cache_root=args.donor_cache_root, hf_token=args.hf_token)
        print("[4-Pillar Donor Repair] Ready:", flush=True)
        for spec in donor_specs:
            fpath = fetched[spec.pillar_name]
            print(
                f"  - {spec.pillar_name:<20} <- {spec.repo_id} L{spec.layer_idx} "
                f"({fpath}, {fpath.stat().st_size / 1e6:.1f} MB)",
                flush=True,
            )
    else:
        gemma_file = fetch_gemma_layer_safetensors(
            args.gemma_cache_dir,
            layer_idx=args.gemma_layer_idx,
            repo_id=args.gemma_repo,
            hf_token=args.hf_token,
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
        pillar_loss_weights=pillar_weights,
    )
    print(f"[Repair] Capturing weak-point teacher activations from {args.base_model_dir}...", flush=True)
    prof = collect_routing_profiles(Path(args.base_model_dir), cal_cfg, capture_layer_io=True)

    repair_cfg = GemmaRepairConfig(
        gemma_model_dir=None if has_per_pillar else str(args.gemma_cache_dir),
        gemma_layer_idx=args.gemma_layer_idx,
        gemma_hf_repo=args.gemma_repo,
        projection_rank=args.projection_rank,
        residual_blend=args.residual_blend,
        pillar_donors=donor_specs,
    )
    desc = (
        f"per-pillar preset={args.donor_preset or 'custom'}"
        if has_per_pillar
        else f"{args.gemma_repo} Layer {args.gemma_layer_idx}"
    )
    print(
        f"[Repair] Splicing {desc} (rank={args.projection_rank}, weights={pillar_weights}) "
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
        pillar_loss_weights=pillar_weights,
        gemma_repair=repair_cfg,
    )
    print(
        f"\n[Repair Complete] loss {l_init:.4f} -> {l_final:.4f} | "
        f"elapsed {time.perf_counter() - t0:.1f}s | checkpoint={args.target_model_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
