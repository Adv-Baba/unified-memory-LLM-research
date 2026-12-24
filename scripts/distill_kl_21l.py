#!/usr/bin/env python3
"""Large-Corpus (16K–32K Token) End-to-End Residual-Highway Logit-KL Distillation CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.kl_distill import KLDistillConfig, run_large_corpus_kl_distillation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-dir", required=True, help="Uncompressed 256-expert teacher model directory")
    parser.add_argument("--target-model-dir", required=True, help="Existing 1+4 compressed checkpoint to KL-distill in-place")
    parser.add_argument("--base-bits", default=None, choices=("2p1", "4p1", "16p1"))
    parser.add_argument("--bits", default="16p1", choices=("2p1", "4p1", "16p1"))
    parser.add_argument("--target-tokens", type=int, default=24000, help="Total symbolic corpus tokens to capture across interleaved P0–P3 (default: 24000)")
    parser.add_argument("--steps", type=int, default=160, help="Mini-batch optimizer steps per compressed layer (default: 160)")
    parser.add_argument("--batch-size", type=int, default=256, help="Tokens per mini-batch step (default: 256)")
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--kl-weight", type=float, default=0.35, help="Weight on Residual-Highway End-to-End Logit-KL loss")
    parser.add_argument("--lora-rank", type=int, default=24)
    parser.add_argument("--pillar-weights", default="1.0,1.0,2.0,2.0", help="Per-pillar KL/MSE emphasis weights P0,P1,P2,P3 (default: 1.0,1.0,2.0,2.0)")
    parser.add_argument("--no-monotonic", action="store_true", help="Disable per-layer monotonic rollback guard")
    parser.add_argument("--max-um-gb", type=float, default=12.0)
    args = parser.parse_args()

    pillar_weights = tuple(float(x.strip()) for x in args.pillar_weights.split(",") if x.strip()) or (1.0, 1.0, 2.0, 2.0)
    cfg = KLDistillConfig(
        target_total_tokens=args.target_tokens,
        steps_per_layer=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        kl_weight=args.kl_weight,
        lora_rank=args.lora_rank,
        pillar_loss_weights=pillar_weights,
        monotonic_guard=not args.no_monotonic,
        max_um_gb=args.max_um_gb,
    )
    run_large_corpus_kl_distillation(
        args.base_model_dir,
        args.target_model_dir,
        target_bits=args.bits,
        base_bits=args.base_bits,
        cfg=cfg,
    )


if __name__ == "__main__":
    main()
