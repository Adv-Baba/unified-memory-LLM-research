#!/usr/bin/env python3
"""CLI for Step 1 of 4 + 1 MoE Compression: Form the +1 Knowledge Pillar (Always Active).

Examples:
  # Inspect a converted model (zero RAM load) to see if it already has a shared_expert:
  python3 nplus1-moe/scripts/build_knowledge_pillar.py \\
      --model-dir ./models/convert/qwen4-35b-a3b-gguf-4p1 --inspect-only

  # Auto-form the +1 Knowledge Pillar (keeps existing shared_expert if present, else calibrates):
  python3 nplus1-moe/scripts/build_knowledge_pillar.py \\
      --model-dir ./models/convert/qwen4-35b-a3b-gguf-4p1 \\
      --out-dir ./models/convert/qwen4-35b-4p1-pillar1

  # Force synthesizing a low-rank centroid +1 pillar from routed experts via calibration:
  python3 nplus1-moe/scripts/build_knowledge_pillar.py \\
      --model-dir ./models/convert/my-256e-model \\
      --out-dir ./models/convert/my-256e-pillar1 \\
      --mode synthesize --aggregation low_rank_centroid --svd-rank 128
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.knowledge_pillar import (
    DEFAULT_GENERAL_CALIBRATION_PROMPTS,
    KnowledgePillarBuilder,
    KnowledgePillarConfig,
    inspect_shared_experts,
)


def _load_prompts(path: str | None) -> tuple[str, ...]:
    if not path:
        return DEFAULT_GENERAL_CALIBRATION_PROMPTS
    p = Path(path)
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Calibration file {path} is empty")
    return tuple(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Form the +1 Knowledge Pillar (Always Active) for a 4 + 1 MoE model"
    )
    parser.add_argument("--model-dir", required=True, help="Converted nplus1-moe model directory")
    parser.add_argument("--out-dir", default=None, help="Output directory for +1 pillar weights & manifest")
    parser.add_argument(
        "--mode",
        choices=["auto", "keep_shared", "synthesize"],
        default="auto",
        help="auto: keep shared_expert if present, else synthesize from routed experts",
    )
    parser.add_argument(
        "--aggregation",
        choices=["freq_mean", "low_rank_centroid"],
        default="freq_mean",
        help="Aggregation method when synthesizing +1 from routed experts",
    )
    parser.add_argument("--svd-rank", type=int, default=128, help="Rank for low_rank_centroid SVD")
    parser.add_argument("--top-broad", type=int, default=32, help="Max broadly activated experts per layer")
    parser.add_argument(
        "--mass-threshold",
        type=float,
        default=0.60,
        help="Cumulative router probability/frequency mass threshold (0 to disable)",
    )
    parser.add_argument(
        "--count-frequency",
        action="store_true",
        help="Use raw top-k activation counts instead of router probability mass",
    )
    parser.add_argument("--calibration-file", default=None, help="Optional newline-delimited calibration prompts")
    parser.add_argument("--bits", choices=["2p1", "4p1", "16p1"], default=None, help="Expert packfile format")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--max-layers", type=int, default=0, help="Limit number of layers (0 = all)")
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect shared_expert presence")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    info = inspect_shared_experts(model_dir)
    summary = {k: v for k, v in info.items() if k not in ("header", "shared_keys_by_layer")}
    summary["num_shared_expert_layers"] = len(info["shared_expert_layers"])

    if args.inspect_only:
        print(json.dumps(summary, indent=2))
        return

    out_dir = Path(args.out_dir) if args.out_dir else model_dir / "pillar_plus1"
    cfg = KnowledgePillarConfig(
        mode=args.mode,
        aggregation=args.aggregation,
        svd_rank=args.svd_rank,
        top_broad_experts=args.top_broad,
        broad_mass_threshold=args.mass_threshold,
        use_probability_mass=not args.count_frequency,
        calibration_prompts=_load_prompts(args.calibration_file),
        bits=args.bits,
        output_dtype=args.dtype,
        max_layers=args.max_layers,
    )

    builder = KnowledgePillarBuilder()
    result = builder.build(model_dir, out_dir, cfg)
    print(
        f"[+1 Knowledge Pillar] strategy={result.strategy} | "
        f"layers={result.num_layers} | existing_shared={result.has_existing_shared_expert} | "
        f"time={result.elapsed_s:.2f}s"
    )
    print(f"  weights : {result.weights_path}")
    print(f"  manifest: {result.manifest_path}")


if __name__ == "__main__":
    main()
