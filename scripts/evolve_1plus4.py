#!/usr/bin/env python3
"""Evolutionary Knowledge Distillation + Deep Mutual Learning + Elitism CLI for `1+4` MoE.

Optimized for Apple Silicon Unified Memory (e.g. M3 Max 48 GB):
  - Captures frozen 256-expert teacher activations, top-K logits & ground-truth targets ONCE
    (disk-backed, memory-mapped shards) over a decontaminated P0–P3 corpus + verified P1 curriculum.
  - Trains with explicit pillar sampling (default 15/60/15/10), an easy->hard curriculum, full epochs
    per layer, failure-based remediation, and staged knowledge sources (peers/elite off until held-out
    P1 >= --foundation-exit-p1).
  - Evolves a population of lightweight LoRA/router candidate genomes (~49 MB each) sequentially
    on a single resident `1+4` student model in closed-loop mode.
  - Combines 4 knowledge sources: 40% Teacher + 20% Confidence-Weighted Peers + 15% Immutable Elite + 25% Ground Truth.
  - Saves immutable elite snapshots when pillar thresholds are met, auto-locks preserved pillars (e.g. P3=1.000),
    composes Best P0+P1+P2+P3 with router reconciliation, and folds the winning elite into the `1+4` checkpoint
    with ZERO inference overhead.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.evo_distill import EvoDistillConfig, parse_layer_lr_scales, run_evolutionary_1plus4_distillation


def _parse_floats(s: str, default: tuple[float, ...]) -> tuple[float, ...]:
    vals = tuple(float(x.strip()) for x in s.split(",") if x.strip())
    return vals if vals else default


def _parse_ints(s: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-dir", required=True, help="Frozen uncompressed 256-expert teacher model directory")
    parser.add_argument("--target-model-dir", required=True, help="Existing 1+4 compressed checkpoint to evolve in-place")
    parser.add_argument("--base-bits", default=None, choices=("2p1", "4p1", "16p1"))
    parser.add_argument("--bits", default="16p1", choices=("2p1", "4p1", "16p1"))
    parser.add_argument("--elite-dir", default=None, help="Directory for immutable elite `.npz` archive (default: <target>/evo_elites)")

    # Population & evolution schedule
    parser.add_argument("--population", type=int, default=2, help="Students per generation (default: 2)")
    parser.add_argument("--generations", type=int, default=10, help="Maximum generations (default: 10)")
    parser.add_argument("--patience", type=int, default=3, help="Early-stopping patience in generations (default: 3)")

    # 4-Source Knowledge-Sharing Weights (Teacher / Peers / Elite / Ground Truth)
    parser.add_argument("--alpha", type=float, default=0.40, help="Weight on original frozen teacher (default: 0.40)")
    parser.add_argument("--beta", type=float, default=0.20, help="Weight on confidence-weighted peer students (default: 0.20)")
    parser.add_argument("--gamma", type=float, default=0.15, help="Weight on frozen immutable elites (default: 0.15)")
    parser.add_argument("--delta", type=float, default=0.25, help="Weight on ground-truth answer NLL (default: 0.25)")

    # Per-pillar thresholds & locking
    parser.add_argument("--protection", default="1.0,0.332,0.88,1.0", help="Minimum protection floors P0,P1,P2,P3")
    parser.add_argument("--targets", default="1.0,0.90,0.95,1.0", help="Target scores P0,P1,P2,P3 for elite saving & auto-lock")
    parser.add_argument("--pillar-weights", default="1.0,2.0,2.0,2.0", help="Per-pillar training emphasis P0,P1,P2,P3")
    parser.add_argument("--lock-pillars", default="", help="Comma-separated pillar indices to lock from gen 0 (e.g. '3' to preserve P3)")
    parser.add_argument("--no-auto-lock", action="store_true", help="Disable auto-locking pillars once they hit --targets")

    # Optimization settings
    parser.add_argument("--target-tokens", type=int, default=24000, help="Token budget for the legacy P0–P3 base corpus (default: 24000)")
    parser.add_argument("--steps", type=int, default=0, help="Fixed steps per layer per candidate; 0 = auto from --epochs (default: 0)")
    parser.add_argument("--epochs", type=float, default=3.0, help="Epochs per layer per candidate when --steps 0 (default: 3)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.0e-3, help="Peak LR (sweep e.g. 1e-5..1e-3; default: 1e-3)")
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank for new genomes; resumed genomes are grown losslessly (default: 32)")

    # P1 curriculum, pillar sampling & failure-based retraining
    parser.add_argument("--no-curriculum", action="store_true", help="Disable the verified P1 curriculum + remediation reserve")
    parser.add_argument("--curriculum-examples", type=int, default=1000, help="Main P1 curriculum examples (default: 1000)")
    parser.add_argument("--remediation-per-category", type=int, default=50, help="Reserve examples per failure category (default: 50)")
    parser.add_argument("--pillar-mix", default="0.15,0.60,0.15,0.10", help="P0,P1,P2,P3 token sampling share, or 'natural'")
    parser.add_argument("--mixed-phase-mix", default="", help="P0..P3 share for the final mixed phase (default: same as --pillar-mix)")
    parser.add_argument("--failure-boost", type=float, default=3.0, help="Sampling boost for failing categories (default: 3.0)")
    parser.add_argument("--max-pillar-repeat", type=float, default=8.0, help="Max per-epoch repeats of a small pillar pool; 0 = uncapped (default: 8)")
    parser.add_argument("--allow-eval-overlap", action="store_true", help="Keep base-corpus examples that duplicate DeepEval questions (old behaviour)")
    parser.add_argument("--heldout-p1", type=int, default=16, help="Independent unseen P1 validation questions; 0 disables (default: 16)")

    # Staged knowledge sources (Teacher / Peers / Elite / Ground Truth)
    parser.add_argument("--no-staged-sources", action="store_true", help="Use fixed --alpha/--beta/--gamma/--delta for all generations")
    parser.add_argument("--foundation-sources", default="0.30,0,0,0.70", help="T,P,E,GT weights before P1 is reliable")
    parser.add_argument("--advanced-sources", default="0.30,0.10,0.15,0.45", help="T,P,E,GT weights once held-out P1 >= --foundation-exit-p1")
    parser.add_argument("--foundation-exit-p1", type=float, default=0.60, help="Held-out P1 needed to enable peer/elite learning (default: 0.60)")
    parser.add_argument("--no-grad-log", action="store_true", help="Skip per-source gradient-norm diagnostics")
    parser.add_argument("--grad-balance", action="store_true",
                        help="Match each source's gradient share to its weight (off by default: a 70%% GT share collapsed the 21L model)")
    parser.add_argument("--no-grad-balance", action="store_true", help="Raw fixed loss weights (the default; kept for old commands)")
    parser.add_argument("--grad-balance-every", type=int, default=400, help="Re-measure source gradient norms every N steps (0 = once per layer)")
    parser.add_argument("--grad-balance-max-boost", type=float, default=50.0, help="Clamp each source's balancing multiplier to [1/x, x]")
    parser.add_argument("--kl-scale", type=float, default=25.0, help="Scale multiplier balancing Residual-Highway KL with MSE (default: 25.0)")
    parser.add_argument("--mutation-scale", type=float, default=0.015, help="Relative Gaussian mutation strength on unlocked pillars (default: 0.015)")
    parser.add_argument("--no-closed-loop", action="store_true", help="Disable closed-loop sequential student propagation")
    parser.add_argument("--resume", action="store_true", help="Resume from existing ImmutableEliteArchive in --elite-dir")

    # Early failure detection & elite protection
    parser.add_argument("--quick-val-every", type=int, default=5,
                        help="Quick full-model check every N trained compressed layers; 0 disables (default: 5)")
    parser.add_argument("--quick-val-cases", default="",
                        help="Comma-separated DeepEval case ids for the quick check (default: 6 cases across P0-P3)")
    parser.add_argument("--quick-val-max-drop", type=float, default=0.34,
                        help="Roll a candidate back if its quick-check mean falls more than this below the elite (default: 0.34)")
    parser.add_argument("--max-heldout-drop", type=float, default=0.0,
                        help="Max held-out P1 drop vs the elite allowed for a new elite; negative disables (default: 0)")
    parser.add_argument("--no-replace-guard", action="store_true",
                        help="Let any higher-fitness candidate replace the elite even if a locked pillar or held-out P1 regresses")
    parser.add_argument("--heldout-p1-record", type=float, default=None,
                        help="Best held-out P1 already measured (e.g. 0.198); held-out progress must beat it")
    parser.add_argument("--export", default="if_improved", choices=("never", "if_improved", "always"),
                        help="Fold the winner into --target-model-dir: never, only if a new elite qualified (default), or always")
    parser.add_argument("--layer-lr-scales", default="off",
                        help="Per-layer LR multipliers as FIRST-LAST:SCALE ranges, e.g. '4-13:1,16-20:0.5,21-25:0.2,26-37:0' "
                             "(0 = freeze at the elite's weights; unlisted layers 1.0). 'progressive' = that preset; "
                             "'off' = full LR everywhere (default)")
    parser.add_argument("--no-teacher-cache", action="store_true", help="Disable disk caching of frozen teacher activations/logits")
    parser.add_argument("--max-um-gb", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default=None, help="Optional path to save full evolutionary summary JSON")
    args = parser.parse_args()
    try:
        layer_lr_scales = parse_layer_lr_scales(args.layer_lr_scales)
    except ValueError as e:
        parser.error(f"--layer-lr-scales: {e}")

    cfg = EvoDistillConfig(
        population_size=max(1, args.population),
        max_generations=max(1, args.generations),
        patience=max(1, args.patience),
        alpha_teacher=args.alpha,
        beta_peers=args.beta,
        gamma_elite=args.gamma,
        delta_ground_truth=args.delta,
        pillar_min_protection=_parse_floats(args.protection, (1.0, 0.332, 0.88, 1.0)),
        pillar_targets=_parse_floats(args.targets, (1.0, 0.90, 0.95, 1.0)),
        pillar_loss_weights=_parse_floats(args.pillar_weights, (1.0, 2.0, 2.0, 2.0)),
        initial_locked_pillars=_parse_ints(args.lock_pillars),
        auto_lock_at_target=not args.no_auto_lock,
        target_total_tokens=args.target_tokens,
        steps_per_layer=max(0, args.steps),
        epochs_per_layer=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lora_rank=args.lora_rank,
        kl_scale=args.kl_scale,
        mutation_scale=args.mutation_scale,
        closed_loop=not args.no_closed_loop,
        resume=args.resume,
        cache_teacher=not args.no_teacher_cache,
        max_um_gb=args.max_um_gb,
        seed=args.seed,
        curriculum=not args.no_curriculum,
        curriculum_examples=max(0, args.curriculum_examples),
        remediation_per_category=max(0, args.remediation_per_category),
        pillar_mix=None if args.pillar_mix.strip().lower() == "natural" else _parse_floats(args.pillar_mix, (0.15, 0.60, 0.15, 0.10)),
        mixed_phase_mix=_parse_floats(args.mixed_phase_mix, ()) or None,
        failure_boost=args.failure_boost,
        max_pillar_repeat=args.max_pillar_repeat,
        exclude_eval_from_training=not args.allow_eval_overlap,
        heldout_p1_size=max(0, args.heldout_p1),
        staged_sources=not args.no_staged_sources,
        foundation_sources=_parse_floats(args.foundation_sources, (0.30, 0.0, 0.0, 0.70)),
        advanced_sources=_parse_floats(args.advanced_sources, (0.30, 0.10, 0.15, 0.45)),
        foundation_exit_p1=args.foundation_exit_p1,
        log_grad_contributions=not args.no_grad_log,
        grad_balance_sources=args.grad_balance and not args.no_grad_balance,
        grad_balance_every=args.grad_balance_every,
        grad_balance_max_boost=args.grad_balance_max_boost,
        quick_val_every_layers=max(0, args.quick_val_every),
        quick_val_max_drop=args.quick_val_max_drop,
        protect_locked_on_replace=not args.no_replace_guard,
        max_heldout_drop_on_replace=(None if (args.no_replace_guard or args.max_heldout_drop < 0) else args.max_heldout_drop),
        heldout_p1_record=args.heldout_p1_record,
        export_policy=args.export,
        layer_lr_scales=layer_lr_scales,
        **({"quick_val_cases": tuple(c.strip() for c in args.quick_val_cases.split(",") if c.strip())} if args.quick_val_cases.strip() else {}),
    )

    summary = run_evolutionary_1plus4_distillation(
        args.base_model_dir,
        args.target_model_dir,
        target_bits=args.bits,
        base_bits=args.base_bits,
        elite_dir=args.elite_dir,
        cfg=cfg,
    )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
        print(f"Saved evolutionary summary -> {args.out_json}")


if __name__ == "__main__":
    main()
