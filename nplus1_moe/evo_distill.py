"""Evolutionary Knowledge Distillation + Deep Mutual Learning + Elitism for `1+4` MoE.

Implements population-based multi-generation distillation for `nplus1-moe` optimized for Apple Silicon
Unified Memory (e.g. M3 Max 48 GB):

  1. **Frozen 256-Expert Teacher (cached once)**:
     Captures layer I/O `(x_teacher, y_teacher)`, final pre-norm hidden states `h_final`, top-K teacher
     logits `(top_ids, top_logits)`, and assistant ground-truth next-token targets `(gt_ids, gt_mask)`
     across the interleaved P0–P3 corpus, then unloads the teacher completely.
  2. **Lightweight Candidate Population (4–8 students, ~49 MB each)**:
     Stores each candidate purely as per-layer rank-`r` FP16 LoRA deltas + router/interlinked/factorial
     parameters (`CandidateGenome`), executing sequentially on ONE resident `1+4` model in Unified Memory.
  3. **Four-Source Knowledge-Sharing Loss**:
     `L_i = alpha * L_teacher + beta * L_peers + gamma * L_elite + delta * L_ground_truth`
     with default weights `(0.40, 0.20, 0.15, 0.25)`, confidence-weighted peer mutual learning (preventing
     error reinforcement), frozen immutable elite teaching, and exact Residual-Highway ground-truth NLL.
  4. **Threshold-Based Elitism, Per-Pillar Locking & Composite Assembly**:
     Protects high-scoring pillars (e.g. P3 `philosophy_emotion = 1.000` locked with zero gradient),
     saves immutable elite snapshots whenever thresholds are met, performs exact QR-SVD rank-`r` LoRA
     crossover + mutation across generations, assembles `Best P0 + Best P1 + Best P2 + Best P3` with a
     router-only reconciliation pass, and folds the winning elite cleanly into the `1+4` checkpoint with
     **zero inference overhead**.
  5. **P1 Training Quality** (`p1_curriculum.py`): verified math/code curriculum (levels 1-5) with the
     DeepEval questions excluded, explicit pillar sampling (default 15/60/15/10), full epochs per layer
     (`steps_per_layer=0` -> auto), staged sources (peers/elite off until held-out P1 >= 0.60, then
     30/10/15/45), failure-based remediation from the previous generation's mistakes, an independent
     held-out P1 validation set for stage gating/early stopping, and per-source gradient-norm logging.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from .converters.encoders import EncoderRegistry
from .p1_curriculum import (
    CurriculumPhase,
    EvalHoldout,
    HeldoutItem,
    HeldoutResult,
    PillarMixSampler,
    TaggedExample,
    TokenLabels,
    auto_steps_per_layer,
    build_heldout_p1_set,
    build_p1_curriculum,
    build_phase_plan,
    corpus_fingerprint,
    decontaminate,
    failing_categories_from_eval,
    heldout_as_holdout,
    score_heldout,
    tag_base_corpus,
)
from .kl_distill import (
    _extract_lm_head_and_norm,
    _rms_norm_f32,
    build_symbolic_distillation_corpus,
    compute_residual_highway_kl,
)
from .knowledge_pillar import dequantize_expert_slot, inspect_shared_experts
from .moe_runtime import (
    _build_pillar_link_matrix,
    _build_pillar_link_offdiag,
    build_factorial_basis,
)
from .pillar_compressor import (
    PILLAR_NAMES,
    _Differentiable4P1MoE,
    _MLPInputOnlyCapture,
    _capture_student_layer_entry,
    _clip_grads,
    _patch_safetensors_streaming,
)


# ---------------------------------------------------------------------------
# 1. Configuration & Lightweight Candidate Representation (~49 MB / candidate)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvoDistillConfig:
    """Configuration for Evolutionary Knowledge Distillation + Deep Mutual Learning + Elitism."""

    # Population & evolution schedule (M3 Max 48 GB friendly)
    population_size: int = 2
    max_generations: int = 10
    patience: int = 3

    # 4-Source Knowledge-Sharing Weights: L = alpha*teacher + beta*peers + gamma*elite + delta*ground_truth
    alpha_teacher: float = 0.40
    beta_peers: float = 0.20
    gamma_elite: float = 0.15
    delta_ground_truth: float = 0.25

    # Per-pillar protection floors & target thresholds (P0 Reasoning, P1 Code/Math, P2 Memory/Vision, P3 Philosophy)
    pillar_min_protection: tuple[float, ...] = (1.000, 0.332, 0.880, 1.000)
    pillar_targets: tuple[float, ...] = (1.000, 0.900, 0.950, 1.000)
    pillar_fitness_weights: tuple[float, ...] = (1.0, 2.0, 1.5, 1.0)
    pillar_loss_weights: tuple[float, ...] = (1.0, 2.0, 2.0, 2.0)
    initial_locked_pillars: tuple[int, ...] = ()
    auto_lock_at_target: bool = True

    # Peer mutual learning, crossover & mutation
    peer_confidence_temp: float = 0.15
    mutation_scale: float = 0.015
    reconcile_composite_steps: int = 20

    # Distillation & Residual-Highway optimization
    max_tokens_per_sample: int = 256
    target_total_tokens: int = 24000  # token budget for the legacy P0–P3 base corpus
    top_k_logits: int = 32
    temperature: float = 2.0
    kl_scale: float = 25.0  # Brings Residual-Highway KL (~0.002-0.01) to O(0.1-0.3), matching MSE scale
    # 0 = auto: ceil(epoch_tokens / batch_size) * epochs_per_layer (keeps the final partial batch).
    # The old fixed 48 steps covered only ~57% of a 21.5K-token corpus once per candidate/layer.
    steps_per_layer: int = 0
    epochs_per_layer: float = 3.0
    batch_size: int = 256
    lr: float = 1.0e-3
    lora_rank: int = 32
    closed_loop: bool = True
    closed_loop_weight: float = 0.75
    max_um_gb: float = 12.0

    # DeepEval evaluation guard settings
    eval_repetition_penalty: float = 1.08
    eval_max_think_ratio: float = 0.60
    resume: bool = False  # Resume from existing ImmutableEliteArchive in elite_dir
    cache_teacher: bool = True  # Persist teacher activations/logits to disk to skip 225s recapture on restarts
    seed: int = 42

    # P1 curriculum, explicit pillar sampling & failure-based retraining (see `p1_curriculum.py`)
    curriculum: bool = True
    curriculum_examples: int = 1000
    curriculum_code_fraction: float = 0.4
    curriculum_max_tokens: int = 250_000
    remediation_per_category: int = 50
    pillar_mix: tuple[float, ...] | None = (0.15, 0.60, 0.15, 0.10)  # P0, P1, P2, P3 token share; None = natural
    mixed_phase_mix: tuple[float, ...] | None = None  # final "mixed" phase; None = same as pillar_mix
    curriculum_phase_fracs: tuple[float, ...] = (0.15, 0.15, 0.25, 0.20, 0.25)
    failure_boost: float = 3.0
    max_pillar_repeat: float = 8.0  # cap per-epoch repeats of small pillar pools (excess share -> other pillars)
    exclude_eval_from_training: bool = True  # never train on the DeepEval questions themselves

    # Staged knowledge sources (teacher, peers, elite, ground truth). Foundation stage turns peer/elite
    # learning off until held-out P1 reaches `foundation_exit_p1`, so students never copy failing peers.
    staged_sources: bool = True
    foundation_sources: tuple[float, float, float, float] = (0.30, 0.0, 0.0, 0.70)
    advanced_sources: tuple[float, float, float, float] = (0.30, 0.10, 0.15, 0.45)
    foundation_exit_p1: float = 0.60

    # Independent validation & diagnostics
    heldout_p1_size: int = 16  # unseen P1 questions (math + whole code tasks), never trained on
    log_grad_contributions: bool = True  # per-source gradient norms (equal weights != equal influence)

    # Gradient-balanced sources: the raw losses differ in gradient scale by ~30x (teacher MSE+KL vs
    # ground-truth NLL), so a 30/70 loss weighting gave the GT term only ~3% of the update. When on, each
    # source's coefficient is set per layer so its *gradient-norm share* equals its target weight; the
    # closed-loop teacher anchor takes its share out of the teacher budget. Re-measured every
    # `grad_balance_every` steps; per-source boosts are clamped to [1/max_boost, max_boost].
    # OFF by default: forcing GT to a 70% gradient share on every compressed layer collapsed the 21L
    # model (Gen 2: 12/16 -> 1/16, P0 1.00 -> 0.00). The ~97/3 teacher/GT share of raw weights is the
    # configuration that produced the 12/16 Gen 1 elite.
    grad_balance_sources: bool = False
    grad_balance_every: int = 400
    grad_balance_max_boost: float = 50.0

    # Early failure detection: after every `quick_val_every_layers` trained compressed layers, hot-swap the
    # partial candidate into the live model and score a small DeepEval subset. If its mean exactness falls
    # more than `quick_val_max_drop` below the protected elite's scores on the same cases, the candidate is
    # rolled back (its untrained genome is restored) instead of spending the rest of its ~2h on a dead run.
    quick_val_every_layers: int = 5  # 0 disables
    quick_val_cases: tuple[str, ...] = (
        "syllogism", "arith_add", "fact_capital_italy", "p2_session_recall", "french_injection", "p3_empathy_comfort",
    )
    quick_val_max_drop: float = 0.34

    # Elite protection: a candidate with higher fitness only replaces the best global elite (the genome that
    # gets exported) if it keeps the elite's score on every locked pillar and its held-out P1 does not fall
    # more than `max_heldout_drop_on_replace` below the elite's. None disables the held-out check.
    protect_locked_on_replace: bool = True
    max_heldout_drop_on_replace: float | None = 0.0
    heldout_p1_record: float | None = None  # best held-out P1 seen so far (e.g. a non-elite candidate)
    # "never" | "if_improved" (only a new elite from this run) | "always" (legacy: always fold the winner in)
    export_policy: str = "if_improved"

    # Progressive freezing: per-layer LR multiplier as inclusive (first_layer, last_layer, scale) model-layer
    # ranges; layers outside every range train at 1.0. Scale 0 freezes a layer: before training, each candidate's
    # frozen layers are reset to the best_global elite's delta (undoing crossover/mutation), then not trained.
    # None (default) trains every compressed layer at the full LR. See PROGRESSIVE_FREEZE_LAYER_LR.
    layer_lr_scales: tuple[tuple[int, int, float], ...] | None = None


# Experimental starting point for the 21L 35B checkpoint (compressed layers 4..37): full LR on the early layers,
# tapering to frozen elite weights on 26-37. Not tuned: the quick checks show when degradation appears, not where.
PROGRESSIVE_FREEZE_LAYER_LR: tuple[tuple[int, int, float], ...] = (
    (4, 13, 1.0),
    (16, 20, 0.5),
    (21, 25, 0.2),
    (26, 37, 0.0),
)


def validate_layer_lr_scales(spec: Sequence[tuple[int, int, float]] | None) -> tuple[tuple[int, int, float], ...] | None:
    """Normalise and check a layer-LR spec: ranges ordered (lo <= hi), scales >= 0, no overlapping layers."""
    if spec is None:
        return None
    out = tuple((int(lo), int(hi), float(sc)) for lo, hi, sc in spec)
    seen: dict[int, tuple[int, int]] = {}
    for lo, hi, sc in out:
        if lo < 0 or hi < lo:
            raise ValueError(f"layer range {lo}-{hi} is invalid (need 0 <= first <= last)")
        if not math.isfinite(sc) or sc < 0.0:
            raise ValueError(f"layer range {lo}-{hi}: LR scale {sc} must be >= 0")
        for lid in range(lo, hi + 1):
            if lid in seen:
                raise ValueError(f"layer {lid} is in both {seen[lid][0]}-{seen[lid][1]} and {lo}-{hi}")
            seen[lid] = (lo, hi)
    return out


def parse_layer_lr_scales(text: str | None) -> tuple[tuple[int, int, float], ...] | None:
    """Parse `"4-13:1,16-20:0.5,26-37:0"` (a single layer may be written `"7:0.5"`).

    `""`/`"off"`/`"none"` -> None (no scaling); `"progressive"` -> PROGRESSIVE_FREEZE_LAYER_LR.
    """
    t = (text or "").strip().lower()
    if t in ("", "off", "none"):
        return None
    if t == "progressive":
        return PROGRESSIVE_FREEZE_LAYER_LR
    ranges: list[tuple[int, int, float]] = []
    for part in t.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            rng_s, sc_s = part.split(":")
            lo_s, _, hi_s = rng_s.partition("-")
            ranges.append((int(lo_s), int(hi_s or lo_s), float(sc_s)))
        except ValueError as e:
            raise ValueError(f"bad layer-LR entry {part!r}: expected FIRST-LAST:SCALE, e.g. 16-20:0.5") from e
    return validate_layer_lr_scales(ranges)


def layer_lr_scale(lid: int, spec: Sequence[tuple[int, int, float]] | None) -> float:
    """LR multiplier for model layer `lid` (1.0 when no range covers it or scaling is off)."""
    for lo, hi, sc in spec or ():
        if lo <= int(lid) <= hi:
            return float(sc)
    return 1.0


def freeze_layers_from_elite(
    genome: "CandidateGenome", elite: "CandidateGenome | None", frozen_lids: Sequence[int], *, seed: int = 0
) -> list[int]:
    """Reset `genome`'s frozen layers, in place, to the elite's delta. Returns the layers reset.

    The elite is grown to the genome's LoRA rank and re-expressed at the standard scale first (both lossless),
    so the copied layers compute exactly what the elite's do. A layer whose shapes still differ is left alone.
    """
    if elite is None:
        return []
    lids = [lid for lid in frozen_lids if lid in elite.layers and lid in genome.layers]
    if not lids:
        return []
    rank = max(int(genome.layers[lid].wg_a.shape[1]) for lid in lids)
    src = rescale_genome_lora(resize_genome_lora_rank(elite, rank, seed=seed))
    done: list[int] = []
    for lid in lids:
        if src.layers[lid].wg_a.shape != genome.layers[lid].wg_a.shape or src.layers[lid].wd_a.shape != genome.layers[lid].wd_a.shape:
            print(f"  [Freeze] layer {lid}: elite LoRA shape differs from candidate's; left unfrozen", flush=True)
            continue
        genome.layers[lid] = src.layers[lid]
        done.append(lid)
    return done


@dataclass
class LayerDelta:
    """Compact rank-`r` LoRA pillar deltas + router/coordination parameters for ONE compressed layer.

    Each layer weighs ~2.3 MB in FP16 (`r=24`, `P=4`, `D=2048`, `F=2048`), so a full 21-layer
    candidate genome occupies ~49 MB in RAM/disk instead of duplicating the 35B model.
    """

    layer_idx: int
    wg_a: np.ndarray          # (P, r, D) float16
    wg_b: np.ndarray          # (P, F, r) float16
    wu_a: np.ndarray          # (P, r, D) float16
    wu_b: np.ndarray          # (P, F, r) float16
    wd_a: np.ndarray          # (P, r, F) float16
    wd_b: np.ndarray          # (P, D, r) float16
    lora_scale: float
    pillar_scale: np.ndarray  # (P,) float32
    gate_weight: np.ndarray   # (P, D) float32
    shared_expert_gate_weight: np.ndarray | None = None
    pillar_link: np.ndarray | None = None
    loop_scales: np.ndarray | None = None
    loop_feedback: np.ndarray | None = None
    perm_gate_weight: np.ndarray | None = None
    perm_rank_logits: np.ndarray | None = None
    indep_gate_logits: np.ndarray | None = None
    link_mix_gate_weight: np.ndarray | None = None
    factorial_strength: np.ndarray | None = None

    def clone(self) -> "LayerDelta":
        def _cp(x: np.ndarray | None) -> np.ndarray | None:
            return None if x is None else x.copy()

        return LayerDelta(
            layer_idx=self.layer_idx,
            wg_a=self.wg_a.copy(),
            wg_b=self.wg_b.copy(),
            wu_a=self.wu_a.copy(),
            wu_b=self.wu_b.copy(),
            wd_a=self.wd_a.copy(),
            wd_b=self.wd_b.copy(),
            lora_scale=float(self.lora_scale),
            pillar_scale=self.pillar_scale.copy(),
            gate_weight=self.gate_weight.copy(),
            shared_expert_gate_weight=_cp(self.shared_expert_gate_weight),
            pillar_link=_cp(self.pillar_link),
            loop_scales=_cp(self.loop_scales),
            loop_feedback=_cp(self.loop_feedback),
            perm_gate_weight=_cp(self.perm_gate_weight),
            perm_rank_logits=_cp(self.perm_rank_logits),
            indep_gate_logits=_cp(self.indep_gate_logits),
            link_mix_gate_weight=_cp(self.link_mix_gate_weight),
            factorial_strength=_cp(self.factorial_strength),
        )

    def nbytes(self) -> int:
        arrs = [
            self.wg_a, self.wg_b, self.wu_a, self.wu_b, self.wd_a, self.wd_b,
            self.pillar_scale, self.gate_weight, self.shared_expert_gate_weight,
            self.pillar_link, self.loop_scales, self.loop_feedback,
            self.perm_gate_weight, self.perm_rank_logits, self.indep_gate_logits,
            self.link_mix_gate_weight, self.factorial_strength,
        ]
        return sum(a.nbytes for a in arrs if a is not None)


@dataclass
class CandidateEval:
    """Validated per-pillar benchmark scores and scalar fitness for one student candidate."""

    candidate_id: str
    generation: int
    pillar_scores: dict[int, float]  # {0: p0, 1: p1, 2: p2, 3: p3}
    overall_pass_rate: float
    mean_exactness: float
    format_compliance: float
    fitness: float
    mean_train_loss: float = 0.0
    per_case: dict[str, float] = field(default_factory=dict)
    heldout_p1: float | None = None  # independent unseen-P1 validation score (never trained on)
    failing_categories: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "generation": self.generation,
            "pillar_scores": {str(k): round(float(v), 4) for k, v in self.pillar_scores.items()},
            "overall_pass_rate": round(float(self.overall_pass_rate), 4),
            "mean_exactness": round(float(self.mean_exactness), 4),
            "format_compliance": round(float(self.format_compliance), 4),
            "fitness": round(float(self.fitness), 4),
            "mean_train_loss": round(float(self.mean_train_loss), 4),
            "per_case": {k: round(float(v), 3) for k, v in self.per_case.items()},
        }
        if self.heldout_p1 is not None:
            out["heldout_p1"] = round(float(self.heldout_p1), 4)
        if self.failing_categories:
            out["failing_categories"] = sorted(self.failing_categories)
        return out


@dataclass
class CandidateGenome:
    """Full lightweight genome for one student across all compressed `1+4` layers."""

    candidate_id: str
    generation: int
    layers: dict[int, LayerDelta]  # {layer_idx: LayerDelta}
    lr_mult: float = 1.0
    temp_mult: float = 1.0
    focus_pillar: int | None = None
    eval_result: CandidateEval | None = None

    def clone(self, new_id: str, new_gen: int) -> "CandidateGenome":
        return CandidateGenome(
            candidate_id=new_id,
            generation=new_gen,
            layers={lid: ld.clone() for lid, ld in self.layers.items()},
            lr_mult=self.lr_mult,
            temp_mult=self.temp_mult,
            focus_pillar=self.focus_pillar,
            eval_result=None,
        )

    def total_mb(self) -> float:
        return sum(ld.nbytes() for ld in self.layers.values()) / (1024.0 * 1024.0)


def save_genome_npz(genome: CandidateGenome, path: str | Path) -> Path:
    """Persist a `CandidateGenome` to an immutable `.npz` archive (never overwrites existing file)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(f"Refusing to overwrite immutable elite snapshot: {dst}")
    arrays: dict[str, np.ndarray] = {}
    layer_ids = sorted(genome.layers.keys())
    meta: dict[str, Any] = {
        "candidate_id": genome.candidate_id,
        "generation": genome.generation,
        "layer_ids": layer_ids,
        "lr_mult": genome.lr_mult,
        "temp_mult": genome.temp_mult,
        "focus_pillar": genome.focus_pillar,
        "eval_result": genome.eval_result.to_dict() if genome.eval_result else None,
        "lora_scales": {},
    }
    for lid in layer_ids:
        ld = genome.layers[lid]
        meta["lora_scales"][str(lid)] = float(ld.lora_scale)
        p = f"L{lid}_"
        arrays[p + "wg_a"] = ld.wg_a
        arrays[p + "wg_b"] = ld.wg_b
        arrays[p + "wu_a"] = ld.wu_a
        arrays[p + "wu_b"] = ld.wu_b
        arrays[p + "wd_a"] = ld.wd_a
        arrays[p + "wd_b"] = ld.wd_b
        arrays[p + "pillar_scale"] = ld.pillar_scale
        arrays[p + "gate_weight"] = ld.gate_weight
        for opt_name in (
            "shared_expert_gate_weight", "pillar_link", "loop_scales", "loop_feedback",
            "perm_gate_weight", "perm_rank_logits", "indep_gate_logits",
            "link_mix_gate_weight", "factorial_strength",
        ):
            val = getattr(ld, opt_name)
            if val is not None:
                arrays[p + opt_name] = val
    arrays["__meta_json__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(str(tmp), **arrays)
    os.replace(str(tmp), str(dst))
    return dst


def load_genome_npz(path: str | Path) -> CandidateGenome:
    """Load an immutable `CandidateGenome` snapshot from `.npz`."""
    with np.load(str(path), allow_pickle=False) as z:
        meta = json.loads(bytes(z["__meta_json__"].tolist()).decode("utf-8"))
        layers: dict[int, LayerDelta] = {}
        for lid in meta["layer_ids"]:
            p = f"L{lid}_"
            opt = lambda name: z[p + name].copy() if (p + name) in z else None
            layers[int(lid)] = LayerDelta(
                layer_idx=int(lid),
                wg_a=z[p + "wg_a"].copy(),
                wg_b=z[p + "wg_b"].copy(),
                wu_a=z[p + "wu_a"].copy(),
                wu_b=z[p + "wu_b"].copy(),
                wd_a=z[p + "wd_a"].copy(),
                wd_b=z[p + "wd_b"].copy(),
                lora_scale=float(meta["lora_scales"][str(lid)]),
                pillar_scale=z[p + "pillar_scale"].copy(),
                gate_weight=z[p + "gate_weight"].copy(),
                shared_expert_gate_weight=opt("shared_expert_gate_weight"),
                pillar_link=opt("pillar_link"),
                loop_scales=opt("loop_scales"),
                loop_feedback=opt("loop_feedback"),
                perm_gate_weight=opt("perm_gate_weight"),
                perm_rank_logits=opt("perm_rank_logits"),
                indep_gate_logits=opt("indep_gate_logits"),
                link_mix_gate_weight=opt("link_mix_gate_weight"),
                factorial_strength=opt("factorial_strength"),
            )
    ev_dict = meta.get("eval_result")
    ev_obj: CandidateEval | None = None
    if ev_dict:
        ev_obj = CandidateEval(
            candidate_id=ev_dict["candidate_id"],
            generation=int(ev_dict["generation"]),
            pillar_scores={int(k): float(v) for k, v in ev_dict["pillar_scores"].items()},
            overall_pass_rate=float(ev_dict["overall_pass_rate"]),
            mean_exactness=float(ev_dict["mean_exactness"]),
            format_compliance=float(ev_dict["format_compliance"]),
            fitness=float(ev_dict["fitness"]),
            mean_train_loss=float(ev_dict.get("mean_train_loss", 0.0)),
            per_case=dict(ev_dict.get("per_case") or {}),
            heldout_p1=(float(ev_dict["heldout_p1"]) if ev_dict.get("heldout_p1") is not None else None),
            failing_categories=list(ev_dict.get("failing_categories") or []),
        )
    return CandidateGenome(
        candidate_id=str(meta["candidate_id"]),
        generation=int(meta["generation"]),
        layers=layers,
        lr_mult=float(meta.get("lr_mult", 1.0)),
        temp_mult=float(meta.get("temp_mult", 1.0)),
        focus_pillar=meta.get("focus_pillar"),
        eval_result=ev_obj,
    )


# ---------------------------------------------------------------------------
# 2. QR-SVD Exact Rank-r LoRA Crossover, Mutation & Per-Pillar Composition
# ---------------------------------------------------------------------------

def _qr_svd_lora_blend(
    a1: np.ndarray,  # (r, D_in)
    b1: np.ndarray,  # (D_out, r)
    a2: np.ndarray,  # (r, D_in)
    b2: np.ndarray,  # (D_out, r)
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact optimal rank-`r` Frobenius approximation of `lam * (b1 @ a1) + (1 - lam) * (b2 @ a2)`.

    Uses thin QR on `(D_out, 2r)` and `(D_in, 2r)` followed by a tiny `(2r x 2r)` SVD (< 1 ms!).
    """
    r = int(a1.shape[0])
    w1 = float(np.clip(lam, 0.0, 1.0))
    w2 = 1.0 - w1
    if w1 >= 1.0 - 1e-6:
        return a1.astype(np.float16), b1.astype(np.float16)
    if w2 >= 1.0 - 1e-6:
        return a2.astype(np.float16), b2.astype(np.float16)

    b_cat = np.concatenate([b1.astype(np.float32) * w1, b2.astype(np.float32) * w2], axis=1)  # (D_out, 2r)
    a_cat = np.concatenate([a1.astype(np.float32), a2.astype(np.float32)], axis=0)            # (2r, D_in)
    if float(np.linalg.norm(b_cat)) < 1e-9 or float(np.linalg.norm(a_cat)) < 1e-9:
        return np.zeros_like(a1, dtype=np.float16), np.zeros_like(b1, dtype=np.float16)

    qb, rb = np.linalg.qr(b_cat, mode="reduced")       # qb: (D_out, k), rb: (k, 2r)
    qa, ra = np.linalg.qr(a_cat.T, mode="reduced")     # qa: (D_in, k), ra: (k, 2r)
    core = rb @ ra.T                                   # (k, k), at most (2r, 2r)
    u, s, vt = np.linalg.svd(core, full_matrices=False)
    k_eff = min(r, s.shape[0])
    sqrt_s = np.sqrt(np.maximum(s[:k_eff], 0.0))

    b_out = np.zeros_like(b1, dtype=np.float32)
    a_out = np.zeros_like(a1, dtype=np.float32)
    b_out[:, :k_eff] = (qb @ u[:, :k_eff]) * sqrt_s[None, :]
    a_out[:k_eff, :] = sqrt_s[:, None] * (vt[:k_eff, :] @ qa.T)
    return a_out.astype(np.float16), b_out.astype(np.float16)


def crossover_genomes(
    parent_a: CandidateGenome,
    parent_b: CandidateGenome,
    *,
    child_id: str,
    generation: int,
    lam: float = 0.6,
    locked_pillars: frozenset[int] = frozenset(),
) -> CandidateGenome:
    """Mix knowledge from two top students via exact QR-SVD LoRA crossover + router interpolation."""
    w = float(np.clip(lam, 0.0, 1.0))
    layers_out: dict[int, LayerDelta] = {}
    for lid, la in parent_a.layers.items():
        lb = parent_b.layers[lid]
        P = int(la.wg_a.shape[0])
        wg_a = la.wg_a.copy(); wg_b = la.wg_b.copy()
        wu_a = la.wu_a.copy(); wu_b = la.wu_b.copy()
        wd_a = la.wd_a.copy(); wd_b = la.wd_b.copy()
        ps = la.pillar_scale.copy()
        for p in range(P):
            if p in locked_pillars:
                continue
            wg_a[p], wg_b[p] = _qr_svd_lora_blend(la.wg_a[p], la.wg_b[p], lb.wg_a[p], lb.wg_b[p], w)
            wu_a[p], wu_b[p] = _qr_svd_lora_blend(la.wu_a[p], la.wu_b[p], lb.wu_a[p], lb.wu_b[p], w)
            wd_a[p], wd_b[p] = _qr_svd_lora_blend(la.wd_a[p], la.wd_b[p], lb.wd_a[p], lb.wd_b[p], w)
            ps[p] = float(w * la.pillar_scale[p] + (1.0 - w) * lb.pillar_scale[p])

        def _mix(xa: np.ndarray | None, xb: np.ndarray | None) -> np.ndarray | None:
            if xa is None or xb is None:
                return None if xa is None else xa.copy()
            return (w * xa + (1.0 - w) * xb).astype(np.float32)

        layers_out[lid] = LayerDelta(
            layer_idx=lid,
            wg_a=wg_a, wg_b=wg_b, wu_a=wu_a, wu_b=wu_b, wd_a=wd_a, wd_b=wd_b,
            lora_scale=float(la.lora_scale),
            pillar_scale=ps,
            gate_weight=(w * la.gate_weight + (1.0 - w) * lb.gate_weight).astype(np.float32),
            shared_expert_gate_weight=_mix(la.shared_expert_gate_weight, lb.shared_expert_gate_weight),
            pillar_link=_mix(la.pillar_link, lb.pillar_link),
            loop_scales=_mix(la.loop_scales, lb.loop_scales),
            loop_feedback=_mix(la.loop_feedback, lb.loop_feedback),
            perm_gate_weight=_mix(la.perm_gate_weight, lb.perm_gate_weight),
            perm_rank_logits=_mix(la.perm_rank_logits, lb.perm_rank_logits),
            indep_gate_logits=_mix(la.indep_gate_logits, lb.indep_gate_logits),
            link_mix_gate_weight=_mix(la.link_mix_gate_weight, lb.link_mix_gate_weight),
            factorial_strength=_mix(la.factorial_strength, lb.factorial_strength),
        )
    return CandidateGenome(
        candidate_id=child_id,
        generation=generation,
        layers=layers_out,
        lr_mult=float(w * parent_a.lr_mult + (1.0 - w) * parent_b.lr_mult),
        temp_mult=float(w * parent_a.temp_mult + (1.0 - w) * parent_b.temp_mult),
    )


def mutate_genome(
    genome: CandidateGenome,
    *,
    rng: np.random.Generator,
    mutation_scale: float = 0.015,
    locked_pillars: frozenset[int] = frozenset(),
) -> CandidateGenome:
    """Apply bounded relative Gaussian mutation ONLY to unlocked pillars & router weights."""
    out = genome.clone(genome.candidate_id, genome.generation)
    if mutation_scale <= 0.0:
        return out
    for ld in out.layers.values():
        P = int(ld.wg_a.shape[0])
        for p in range(P):
            if p in locked_pillars:
                continue
            for arr in (ld.wg_a, ld.wg_b, ld.wu_a, ld.wu_b, ld.wd_a, ld.wd_b):
                sl = arr[p].astype(np.float32)
                std = max(float(np.std(sl)), 1e-4)
                arr[p] = (sl + rng.standard_normal(sl.shape).astype(np.float32) * (std * mutation_scale)).astype(np.float16)
        g_std = max(float(np.std(ld.gate_weight)), 1e-4)
        mask_p = np.array([0.0 if p in locked_pillars else 1.0 for p in range(P)], dtype=np.float32)[:, None]
        ld.gate_weight = (
            ld.gate_weight + mask_p * rng.standard_normal(ld.gate_weight.shape).astype(np.float32) * (g_std * mutation_scale * 0.5)
        ).astype(np.float32)
    return out


def resize_genome_lora_rank(genome: CandidateGenome, rank: int, *, seed: int = 0) -> CandidateGenome:
    """Grow every layer's LoRA rank to `rank` without changing the function the genome computes.

    New `B` columns are zero (so `B @ A` is unchanged) and new `A` rows get the usual small random init
    (so the new directions still receive gradient). Shrinking is never done: the genome is returned as is.
    """
    out = genome.clone(genome.candidate_id, genome.generation)
    rng = np.random.default_rng(seed)
    for ld in out.layers.values():
        r_old = int(ld.wg_a.shape[1])
        if rank <= r_old:
            continue
        add = rank - r_old
        P, _, D = ld.wg_a.shape
        F = int(ld.wd_a.shape[2])

        def _grow_a(a: np.ndarray, d_in: int) -> np.ndarray:
            extra = (rng.standard_normal((P, add, d_in)) * (0.02 / math.sqrt(d_in))).astype(np.float16)
            return np.concatenate([a, extra], axis=1)

        def _grow_b(b: np.ndarray) -> np.ndarray:
            return np.concatenate([b, np.zeros((b.shape[0], b.shape[1], add), dtype=np.float16)], axis=2)

        ld.wg_a, ld.wg_b = _grow_a(ld.wg_a, D), _grow_b(ld.wg_b)
        ld.wu_a, ld.wu_b = _grow_a(ld.wu_a, D), _grow_b(ld.wu_b)
        ld.wd_a, ld.wd_b = _grow_a(ld.wd_a, F), _grow_b(ld.wd_b)
    return out


def standard_lora_scale(rank: int, d_ff: int | None = None, d_model: int | None = None) -> float:
    """rsLoRA scale used by `_Differentiable4P1MoE`: `1 / sqrt(max(r_eff / 16, 1))`."""
    r_eff = min(int(rank), *(v for v in (d_ff, d_model) if v))
    return 1.0 / math.sqrt(max(r_eff / 16.0, 1.0))


def rescale_genome_lora(genome: CandidateGenome) -> CandidateGenome:
    """Re-express every layer at the standard rsLoRA scale without changing what the genome computes.

    `scale * B @ A` is preserved by multiplying `B` by `old_scale / new_scale`. Genomes saved before the
    scale fix (`1/sqrt(r)`) thereby keep their evaluated behaviour but train at the same speed as new ones.
    """
    out = genome.clone(genome.candidate_id, genome.generation)
    for ld in out.layers.values():
        r = int(ld.wg_a.shape[1])
        new = standard_lora_scale(r, int(ld.wg_b.shape[1]), int(ld.wg_a.shape[2]))
        old = float(ld.lora_scale)
        if abs(new - old) < 1e-9:
            continue
        f = old / new
        ld.wg_b = (ld.wg_b.astype(np.float32) * f).astype(np.float16)
        ld.wu_b = (ld.wu_b.astype(np.float32) * f).astype(np.float16)
        ld.wd_b = (ld.wd_b.astype(np.float32) * f).astype(np.float16)
        ld.lora_scale = new
    return out


def compose_best_pillars_genome(
    base_genome: CandidateGenome,
    best_by_pillar: dict[int, CandidateGenome],
    *,
    child_id: str,
    generation: int,
) -> CandidateGenome:
    """Assemble composite `Best P0 + Best P1 + Best P2 + Best P3` genome (Diagram 2)."""
    out = base_genome.clone(child_id, generation)
    for lid, ld in out.layers.items():
        P = int(ld.wg_a.shape[0])
        for p in range(P):
            donor = best_by_pillar.get(p)
            if donor is None or lid not in donor.layers:
                continue
            dld = donor.layers[lid]
            ld.wg_a[p] = dld.wg_a[p].copy()
            ld.wg_b[p] = dld.wg_b[p].copy()
            ld.wu_a[p] = dld.wu_a[p].copy()
            ld.wu_b[p] = dld.wu_b[p].copy()
            ld.wd_a[p] = dld.wd_a[p].copy()
            ld.wd_b[p] = dld.wd_b[p].copy()
            ld.pillar_scale[p] = float(dld.pillar_scale[p])
            ld.gate_weight[p] = dld.gate_weight[p].copy()
    return out


# ---------------------------------------------------------------------------
# 3. Fitness Scoring & Immutable Elite Archive
# ---------------------------------------------------------------------------

def compute_candidate_fitness(
    pillar_scores: dict[int, float],
    format_compliance: float,
    cfg: EvoDistillConfig,
) -> float:
    """Compute scalar fitness rewarding per-pillar targets while penalizing protection regressions."""
    num_p = len(cfg.pillar_fitness_weights)
    w_sum = 0.0
    weighted_score = 0.0
    protection_penalty = 0.0
    for p in range(num_p):
        sc = float(pillar_scores.get(p, 0.0))
        pw = float(cfg.pillar_fitness_weights[p])
        weighted_score += pw * sc
        w_sum += pw
        if p < len(cfg.pillar_min_protection):
            floor = float(cfg.pillar_min_protection[p])
            if sc < floor:
                # Penalize dropping below minimum protection floor
                protection_penalty += 0.35 * pw * (floor - sc)
    base = weighted_score / max(w_sum, 1e-8)
    return float(max(0.0, base * (0.85 + 0.15 * float(format_compliance)) - protection_penalty))


def quick_validation_regressed(
    reference: dict[str, float],
    observed: dict[str, float],
    case_ids: Sequence[str],
    max_drop: float,
) -> tuple[bool, float, float]:
    """Compare a quick DeepEval subset with the protected elite's scores on the same cases.

    Returns `(severe_regression, reference_mean, observed_mean)`. Cases the reference never scored are ignored.
    """
    cases = [c for c in case_ids if c in reference]
    if not cases:
        return False, 0.0, 0.0
    ref = sum(float(reference[c]) for c in cases) / len(cases)
    got = sum(float(observed.get(c, 0.0)) for c in cases) / len(cases)
    return (ref - got) > float(max_drop) + 1e-9, ref, got


def elite_replacement_block_reason(
    candidate: CandidateEval,
    incumbent: CandidateEval | None,
    locked_pillars: set[int] | frozenset[int],
    cfg: EvoDistillConfig,
) -> str | None:
    """Why a higher-fitness candidate may NOT replace the incumbent elite, or None if it may."""
    if incumbent is None:
        return None
    if cfg.protect_locked_on_replace:
        for p in sorted(locked_pillars):
            want = float(incumbent.pillar_scores.get(p, 0.0))
            got = float(candidate.pillar_scores.get(p, 0.0))
            if got < want - 1e-6:
                return f"locked P{p} regressed {want:.3f} -> {got:.3f}"
    drop = cfg.max_heldout_drop_on_replace
    if drop is not None and candidate.heldout_p1 is not None and incumbent.heldout_p1 is not None:
        if float(candidate.heldout_p1) < float(incumbent.heldout_p1) - float(drop) - 1e-6:
            return f"held-out P1 regressed {incumbent.heldout_p1:.3f} -> {candidate.heldout_p1:.3f}"
    return None


class ImmutableEliteArchive:
    """Manages immutable disk-backed elite checkpoints, per-pillar champions, and pillar locks."""

    def __init__(self, archive_dir: str | Path, cfg: EvoDistillConfig):
        self.archive_dir = Path(archive_dir)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.locked_pillars: set[int] = set(int(p) for p in cfg.initial_locked_pillars)
        self.best_global: CandidateGenome | None = None
        self.best_global_path: Path | None = None
        self.best_by_pillar: dict[int, CandidateGenome] = {}
        self.best_by_pillar_paths: dict[int, Path] = {}
        self.best_pillar_scores: dict[int, float] = {}
        self.saved_records: list[dict[str, Any]] = []
        self.best_heldout_p1: float | None = None  # best held-out P1 ever measured (any candidate)
        self.best_heldout_path: Path | None = None  # snapshot of the candidate that holds the held-out record
        self.exported: dict[str, Any] | None = None  # set once an elite was folded into a checkpoint
        self.last_block_reason: str | None = None

    def note_heldout(self, score: float | None) -> bool:
        """Remember a held-out P1 record that has no weights here (e.g. `heldout_p1_record` from a lost run).

        Returns True (and persists it) when it is a new record. Candidates go through `register()`, which
        snapshots their weights; a record noted here has none, so `best_heldout_path` is cleared.
        """
        if score is None or (self.best_heldout_p1 is not None and float(score) <= self.best_heldout_p1 + 1e-6):
            return False
        self.best_heldout_p1 = float(score)
        self.best_heldout_path = None
        self._write_manifest()
        return True

    def mark_exported(self, genome_path: Path | None, checkpoint: Path) -> None:
        """Record that `genome_path` was folded into `checkpoint`: its base weights now include the delta."""
        self.exported = {"genome_path": str(genome_path) if genome_path else None, "checkpoint": str(Path(checkpoint).resolve())}
        self._write_manifest()

    def load_existing(self) -> int:
        """Restore elites, per-pillar champions & locks from `archive_manifest.json`. Returns last completed gen."""
        mpath = self.archive_dir / "archive_manifest.json"
        if not mpath.exists():
            return 0
        data = json.loads(mpath.read_text())
        self.saved_records = list(data.get("saved_elites") or [])
        for p in data.get("locked_pillars") or []:
            self.locked_pillars.add(int(p))
        for k, v in (data.get("best_pillar_scores") or {}).items():
            self.best_pillar_scores[int(k)] = float(v)
        if data.get("best_heldout_p1") is not None:
            self.best_heldout_p1 = float(data["best_heldout_p1"])
        ho_path = data.get("best_heldout_path")
        if ho_path and Path(ho_path).exists():
            self.best_heldout_path = Path(ho_path)
        self.exported = data.get("exported") or None

        bg_path = data.get("best_global_path")
        if bg_path and Path(bg_path).exists():
            self.best_global_path = Path(bg_path)
            self.best_global = load_genome_npz(self.best_global_path)

        for k, p_str in (data.get("best_by_pillar_paths") or {}).items():
            if p_str and Path(p_str).exists():
                p_idx = int(k)
                self.best_by_pillar_paths[p_idx] = Path(p_str)
                self.best_by_pillar[p_idx] = load_genome_npz(p_str)

        # Backfill per-pillar champions from saved_elites if manifest predates best_by_pillar_paths
        for rec in self.saved_records:
            rp = rec.get("path")
            ev = rec.get("eval") or {}
            if not rp or not Path(rp).exists():
                continue
            for k, sc in (ev.get("pillar_scores") or {}).items():
                p_idx = int(k)
                if p_idx not in self.best_by_pillar and float(sc) >= self.best_pillar_scores.get(p_idx, -1.0) - 1e-6:
                    self.best_by_pillar_paths[p_idx] = Path(rp)
                    self.best_by_pillar[p_idx] = load_genome_npz(rp)

        max_gen = 0
        for rec in self.saved_records:
            g = int((rec.get("eval") or {}).get("generation", 0))
            if g > max_gen:
                max_gen = g
        return max_gen

    def all_targets_met(self) -> bool:
        if self.best_global is None or self.best_global.eval_result is None:
            return False
        ps = self.best_global.eval_result.pillar_scores
        return all(
            float(ps.get(p, 0.0)) >= float(t) - 1e-6
            for p, t in enumerate(self.cfg.pillar_targets)
        )

    def register(self, genome: CandidateGenome) -> tuple[bool, list[int]]:
        """Register an evaluated candidate; save an immutable `.npz` snapshot if it achieves a threshold or new best.

        Returns `(improved_global, newly_locked_pillars)`.
        """
        assert genome.eval_result is not None
        ev = genome.eval_result
        newly_locked: list[int] = []
        improved_any_pillar = False

        improved_pillars: list[int] = []
        for p, sc in ev.pillar_scores.items():
            prev = self.best_pillar_scores.get(p, -1.0)
            if sc > prev + 1e-6:
                self.best_pillar_scores[p] = float(sc)
                self.best_by_pillar[p] = genome.clone(f"elite_p{p}_g{ev.generation}", ev.generation)
                self.best_by_pillar[p].eval_result = ev
                improved_pillars.append(p)
            if self.cfg.auto_lock_at_target and p < len(self.cfg.pillar_targets):
                if sc >= float(self.cfg.pillar_targets[p]) - 1e-6 and p not in self.locked_pillars:
                    self.locked_pillars.add(p)
                    newly_locked.append(p)

        incumbent = self.best_global.eval_result if self.best_global else None
        prev_fit = incumbent.fitness if incumbent else -1.0
        improved_global = ev.fitness > prev_fit + 1e-6
        # Locks held before this candidate count: a pillar it newly locks is not yet protected against it.
        blocked = (
            elite_replacement_block_reason(ev, incumbent, self.locked_pillars - set(newly_locked), self.cfg)
            if improved_global
            else None
        )
        if blocked:
            improved_global = False
            print(f"  [EliteGuard] {ev.candidate_id} has higher fitness but does not replace the elite: {blocked}", flush=True)
        self.last_block_reason = blocked
        # A held-out record is decided here, before any save, and its weights are snapshotted below: the
        # in-memory record must never get ahead of what is on disk (g5_s2's 0.302 was lost this way).
        improved_heldout = ev.heldout_p1 is not None and (
            self.best_heldout_p1 is None or float(ev.heldout_p1) > self.best_heldout_p1 + 1e-6
        )

        # Unconditionally persist any new global elite, newly locked pillar, per-pillar or held-out P1 champion!
        should_save = improved_global or bool(newly_locked) or bool(improved_pillars) or improved_heldout
        if should_save:
            snap_name = f"elite_g{ev.generation:02d}_{ev.candidate_id}_{int(time.time() * 1000) % 100000}.npz"
            snap_path = save_genome_npz(genome, self.archive_dir / snap_name)
            rec = {
                "path": str(snap_path),
                "improved_global": improved_global,
                "improved_pillars": improved_pillars,
                "newly_locked_pillars": newly_locked,
                "improved_heldout": improved_heldout,
                "eval": ev.to_dict(),
            }
            if blocked:
                rec["replacement_blocked"] = blocked
            self.saved_records.append(rec)
            for p in improved_pillars:
                self.best_by_pillar_paths[p] = snap_path
            if improved_global:
                self.best_global = genome.clone(f"best_global_g{ev.generation}", ev.generation)
                self.best_global.eval_result = ev
                self.best_global_path = snap_path
            if improved_heldout:
                self.best_heldout_p1 = float(ev.heldout_p1)
                self.best_heldout_path = snap_path
            self._write_manifest()

        return improved_global, newly_locked

    def _write_manifest(self) -> None:
        manifest = {
            "best_global_path": str(self.best_global_path) if self.best_global_path else None,
            "best_global_eval": (
                self.best_global.eval_result.to_dict()
                if (self.best_global and self.best_global.eval_result)
                else None
            ),
            "best_pillar_scores": {str(k): round(float(v), 4) for k, v in sorted(self.best_pillar_scores.items())},
            "best_by_pillar_paths": {str(k): str(v) for k, v in sorted(self.best_by_pillar_paths.items())},
            "locked_pillars": sorted(self.locked_pillars),
            "best_heldout_p1": round(self.best_heldout_p1, 4) if self.best_heldout_p1 is not None else None,
            "best_heldout_path": str(self.best_heldout_path) if self.best_heldout_path else None,
            "exported": self.exported,
            "saved_elites": self.saved_records,
        }
        (self.archive_dir / "archive_manifest.json").write_text(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
# 4. Four-Source Knowledge-Sharing Loss (Teacher + Peers + Elite + Ground-Truth)
# ---------------------------------------------------------------------------

def compute_ground_truth_highway_nll(
    y_hat: mx.array,         # (B, D) float32
    y_teacher: mx.array,     # (B, D) float32
    h_final: mx.array,       # (B, D) float32
    top_ids: mx.array,       # (B, K) int32
    gt_ids: mx.array,        # (B,)   int32  — ground-truth next token
    gt_mask: mx.array,       # (B,)   float32 — 1.0 on assistant answer tokens, 0.0 elsewhere
    lm_head_w: mx.array,     # (V, D) float32
    norm_w: mx.array,        # (D,)   float32
    norm_eps: float,
    *,
    apply_final_norm: bool = True,
    sample_weights: mx.array | None = None,
) -> mx.array:
    """Exact Residual-Highway next-token NLL over `top_k U {gt_id}` on assistant ground-truth tokens.

    Deduplicates `gt_id` if it already appears in `top_ids`, and normalizes by `log(K + 1)` so the
    loss sits naturally in `O(0.1 .. 1.0)` matching relative MSE scale.
    """
    h_shifted = h_final + (y_hat - y_teacher)
    h_proj = _rms_norm_f32(h_shifted, norm_w, norm_eps) if apply_final_norm else h_shifted

    cand_ids = mx.concatenate([top_ids, gt_ids[:, None]], axis=-1)  # (B, K+1)
    w_cand = lm_head_w[cand_ids]                                    # (B, K+1, D)
    z_cand = mx.sum(h_proj[:, None, :] * w_cand, axis=-1)           # (B, K+1)

    z_top = z_cand[:, :-1]                                          # (B, K)
    z_gt = z_cand[:, -1]                                            # (B,)
    dup_mask = (top_ids == gt_ids[:, None])                         # (B, K)
    z_top_masked = mx.where(dup_mask, mx.array(-1e9, dtype=mx.float32), z_top)
    z_all = mx.concatenate([z_top_masked, z_gt[:, None]], axis=-1)  # (B, K+1)
    nll_tok = mx.logsumexp(z_all, axis=-1) - z_gt                   # (B,)

    eff_mask = gt_mask.astype(mx.float32)
    if sample_weights is not None:
        eff_mask = eff_mask * (sample_weights / (mx.mean(sample_weights) + 1e-8))
    denom = mx.sum(eff_mask) + 1e-8
    norm_factor = max(math.log(float(top_ids.shape[1] + 1)), 1.0)
    return (mx.sum(eff_mask * nll_tok) / denom) / norm_factor


def compute_four_source_loss(
    y_hat: mx.array,             # (B, D) float32
    y_teacher: mx.array,         # (B, D) float32
    h_final: mx.array,           # (B, D) float32
    top_ids: mx.array,           # (B, K) int32
    top_logits: mx.array,        # (B, K) float32
    gt_ids: mx.array,            # (B,)   int32
    gt_mask: mx.array,           # (B,)   float32
    lm_head_w: mx.array,         # (V, D) float32
    norm_w: mx.array,            # (D,)   float32
    norm_eps: float,
    *,
    cfg: EvoDistillConfig,
    apply_final_norm: bool = True,
    sample_weights: mx.array | None = None,
    peer_y: mx.array | None = None,
    peer_logits: mx.array | None = None,
    elite_y: mx.array | None = None,
    elite_logits: mx.array | None = None,
    temperature: float | None = None,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Scale-balanced 4-source evolutionary mutual learning objective:

        L = alpha * L_teacher + beta * L_peers + gamma * L_elite + delta * L_ground_truth

    Re-normalizes active weights to sum to `1.0` whenever `peer_y` or `elite_y` is unavailable
    (e.g. Generation 1 cold start).
    """
    temp = float(temperature if temperature is not None else cfg.temperature)
    w_norm = (
        sample_weights / (mx.mean(sample_weights) + 1e-8)
        if sample_weights is not None
        else None
    )

    def _distill_against(target_y: mx.array, target_logits: mx.array | None) -> mx.array:
        diff = y_hat - target_y
        if w_norm is not None:
            rel_mse = mx.sum(w_norm[:, None] * (diff * diff)) / (mx.sum(w_norm[:, None] * (target_y * target_y)) + 1e-8)
        else:
            rel_mse = mx.sum(diff * diff) / (mx.sum(target_y * target_y) + 1e-8)
        dot = mx.sum(y_hat * target_y, axis=-1)
        denom = mx.sqrt(mx.sum(y_hat * y_hat, axis=-1) + 1e-6) * mx.sqrt(mx.sum(target_y * target_y, axis=-1) + 1e-6)
        cos_tok = 1.0 - dot / denom
        cos_l = mx.mean(cos_tok * w_norm) if w_norm is not None else mx.mean(cos_tok)
        out = rel_mse + 0.25 * cos_l
        if target_logits is not None:
            kl = compute_residual_highway_kl(
                y_hat, y_teacher, h_final, top_ids, target_logits,
                lm_head_w, norm_w, norm_eps,
                temperature=temp, apply_final_norm=apply_final_norm, sample_weights=sample_weights,
            )
            out = out + float(cfg.kl_scale) * kl
        return out

    l_teacher = _distill_against(y_teacher, top_logits)
    l_gt = compute_ground_truth_highway_nll(
        y_hat, y_teacher, h_final, top_ids, gt_ids, gt_mask,
        lm_head_w, norm_w, norm_eps,
        apply_final_norm=apply_final_norm, sample_weights=sample_weights,
    )

    w = normalized_source_weights(cfg, has_peers=peer_y is not None, has_elite=elite_y is not None)

    total = w["teacher"] * l_teacher + w["gt"] * l_gt
    parts: dict[str, mx.array] = {"teacher": l_teacher, "gt": l_gt}

    if peer_y is not None and w["peers"] > 0.0:
        l_peers = _distill_against(peer_y, peer_logits)
        total = total + w["peers"] * l_peers
        parts["peers"] = l_peers
    if elite_y is not None and w["elite"] > 0.0:
        l_elite = _distill_against(elite_y, elite_logits)
        total = total + w["elite"] * l_elite
        parts["elite"] = l_elite

    return total, parts


def normalized_source_weights(cfg: EvoDistillConfig, *, has_peers: bool, has_elite: bool) -> dict[str, float]:
    """Active `(teacher, peers, elite, gt)` loss coefficients re-normalized to sum to 1."""
    a = float(cfg.alpha_teacher)
    b = float(cfg.beta_peers) if has_peers else 0.0
    g = float(cfg.gamma_elite) if has_elite else 0.0
    d = float(cfg.delta_ground_truth)
    w_tot = max(a + b + g + d, 1e-8)
    return {"teacher": a / w_tot, "peers": b / w_tot, "elite": g / w_tot, "gt": d / w_tot}


def source_targets(cfg: EvoDistillConfig, *, has_peers: bool, has_elite: bool, anchor_weight: float = 0.0) -> dict[str, float]:
    """Target gradient share of every active source (sums to 1).

    The closed-loop teacher anchor (weight `anchor_weight` = 1 - closed_loop_weight) is teacher
    matching too, so its share is carved out of the teacher budget rather than diluting the others.
    """
    w = normalized_source_weights(cfg, has_peers=has_peers, has_elite=has_elite)
    t = {k: v for k, v in w.items() if v > 0.0}
    a = min(max(float(anchor_weight), 0.0), 1.0)
    if a > 0.0 and "teacher" in t:
        t["anchor"] = t["teacher"] * a
        t["teacher"] = t["teacher"] * (1.0 - a)
    return t


def balanced_source_coefs(
    targets: dict[str, float], raw_norms: dict[str, float], *, max_boost: float = 50.0
) -> dict[str, float]:
    """Loss coefficients that give each source a gradient-norm share equal to its target.

    With raw (unweighted) gradient norms `n_s` and targets `t_s`, `coef_s = t_s * G / n_s` where
    `G = sum_s t_s n_s` (the plain weighted sum's magnitude, so the overall step size is kept).
    Each boost `G / n_s` is clamped to `[1/max_boost, max_boost]`; a source with no gradient
    (e.g. no answer tokens on the probe slice) keeps its plain target weight.
    """
    cap = max(float(max_boost), 1.0)
    g_ref = sum(t * raw_norms.get(s, 0.0) for s, t in targets.items())
    coefs: dict[str, float] = {}
    for s, t in targets.items():
        n = float(raw_norms.get(s, 0.0))
        if n <= 1e-12 or g_ref <= 1e-12:
            coefs[s] = t
        else:
            coefs[s] = t * min(max(g_ref / n, 1.0 / cap), cap)
    return coefs


def stage_config(cfg: EvoDistillConfig, stage: str) -> EvoDistillConfig:
    """Return `cfg` with the knowledge-source weights of `stage` ("foundation" | "advanced" | "static")."""
    if not cfg.staged_sources or stage == "static":
        return cfg
    a, b, g, d = cfg.foundation_sources if stage == "foundation" else cfg.advanced_sources
    return replace(cfg, alpha_teacher=float(a), beta_peers=float(b), gamma_elite=float(g), delta_ground_truth=float(d))


def compute_confidence_peer_weights(
    peer_fitnesses: Sequence[float],
    self_fitness: float,
    *,
    temperature: float = 0.15,
) -> np.ndarray:
    """Compute normalized confidence weights favoring stronger peers (zero weight for weaker peers)."""
    if not peer_fitnesses:
        return np.zeros((0,), dtype=np.float32)
    arr = np.asarray(peer_fitnesses, dtype=np.float64)
    better_mask = arr >= float(self_fitness) - 1e-6
    if not np.any(better_mask):
        # All peers are weaker: return zeros so this student learns from teacher/elite/GT instead
        return np.zeros((len(peer_fitnesses),), dtype=np.float32)
    tau = max(float(temperature), 1e-3)
    logits = np.where(better_mask, arr / tau, -1e9)
    logits -= np.max(logits)
    ex = np.where(better_mask, np.exp(logits), 0.0)
    s = float(np.sum(ex))
    if s <= 1e-12:
        return np.zeros((len(peer_fitnesses),), dtype=np.float32)
    return (ex / s).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Live Model Hot-Swapping & In-Memory DeepEval Evaluation (Zero Reload!)
# ---------------------------------------------------------------------------

def _load_deepeval_specs_module():
    """Import `EVAL_SPECS`, `TaskExactnessMetric`, `FormatComplianceMetric` from `scripts/eval_deepeval.py`."""
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "eval_deepeval.py"
    spec = importlib.util.spec_from_file_location("_nplus1_eval_deepeval", script_path)
    assert spec is not None and spec.loader is not None, f"Could not load {script_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_nplus1_eval_deepeval"] = mod
    spec.loader.exec_module(mod)
    return mod


def _merged_pillar_weights_from_delta(
    base_pillars: tuple[np.ndarray, np.ndarray, np.ndarray],
    ld: LayerDelta,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute FP32 `(wg, wu, wd)` of shape `(P, ...)` with LoRA delta + `pillar_scale` folded in."""
    wg0, wu0, wd0 = base_pillars
    sc = float(ld.lora_scale)
    wg = wg0.astype(np.float32) + sc * np.matmul(ld.wg_b.astype(np.float32), ld.wg_a.astype(np.float32))
    wu = wu0.astype(np.float32) + sc * np.matmul(ld.wu_b.astype(np.float32), ld.wu_a.astype(np.float32))
    wd = wd0.astype(np.float32) + sc * np.matmul(ld.wd_b.astype(np.float32), ld.wd_a.astype(np.float32))
    wd = wd * ld.pillar_scale.astype(np.float32)[:, None, None]
    return wg, wu, wd


def apply_genome_to_live_model(
    comp_moes: Sequence[Any],
    base_pillars_by_layer: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    genome: CandidateGenome,
    encoder: Any,
    layout: Any,
) -> None:
    """Hot-swap a `CandidateGenome` directly into the resident `FastSlab*MoE` layers (< 1.5s, zero reload!)."""
    for m in comp_moes:
        lid = int(m.layer_idx)
        ld = genome.layers[lid]
        wg, wu, wd = _merged_pillar_weights_from_delta(base_pillars_by_layer[lid], ld)
        P = int(wg.shape[0])

        packed_tuples: list[tuple[np.ndarray, ...]] = []
        for p in range(P):
            pkt = encoder.encode_packet(layout, wg[p], wu[p], wd[p])
            mv = memoryview(pkt)
            tup = tuple(np.frombuffer(mv[s:e], dtype=dt).reshape(sh).copy() for _n, s, e, sh, dt in layout.slices)
            packed_tuples.append(tup)

        m.eid_to_slot.clear()
        m._pending.clear()
        m._slabs = None
        m._count = 0
        m._capacity = 0
        m._gpu_lut_np.fill(-1)
        m._gpu_lut = mx.array(m._gpu_lut_np, dtype=mx.int32)
        m._insert_np_batch_into_slab(list(range(P)), packed_tuples)

        m.gate.weight = mx.array(ld.gate_weight, dtype=m.gate.weight.dtype)
        if ld.shared_expert_gate_weight is not None and getattr(m, "shared_expert_gate", None) is not None:
            m.shared_expert_gate.weight = mx.array(ld.shared_expert_gate_weight, dtype=m.shared_expert_gate.weight.dtype)
        if getattr(m, "interlinked", False) and ld.pillar_link is not None:
            m.pillar_link = mx.array(ld.pillar_link, dtype=mx.float32)
            m._link_mat = _build_pillar_link_matrix(m.pillar_link)
            m._static_link_off = _build_pillar_link_offdiag(m.pillar_link)
            if ld.loop_scales is not None:
                m.loop_scales = mx.array(ld.loop_scales, dtype=mx.float32)
                m._loop_scales_py = [float(v) for v in m.loop_scales.tolist()]
            if ld.loop_feedback is not None:
                m.loop_feedback = mx.array(ld.loop_feedback, dtype=mx.float32)
                m._loop_feedback_val = float(np.clip(float(m.loop_feedback.item()), 0.0, 0.5))
            mx.eval(m.pillar_link, m._link_mat, m._static_link_off, m.loop_scales, m.loop_feedback)
        if getattr(m, "factorial_routing", False) and ld.perm_gate_weight is not None and m.perm_gate is not None:
            m.perm_gate.weight = mx.array(ld.perm_gate_weight, dtype=mx.float32)
            if ld.link_mix_gate_weight is not None and m.link_mix_gate is not None:
                m.link_mix_gate.weight = mx.array(ld.link_mix_gate_weight, dtype=mx.float32)
            if ld.perm_rank_logits is not None:
                m.perm_rank_logits = mx.array(ld.perm_rank_logits, dtype=mx.float32)
                perm_pos_oh, _ = build_factorial_basis(P)
                m._perm_prios = perm_pos_oh @ mx.softmax(m.perm_rank_logits, axis=-1)
            if ld.indep_gate_logits is not None:
                m.indep_gate_logits = mx.array(ld.indep_gate_logits, dtype=mx.float32)
                m._indep_gain = 2.0 * mx.sigmoid(m.indep_gate_logits)
            if ld.factorial_strength is not None:
                m.factorial_strength = mx.array(ld.factorial_strength, dtype=mx.float32)
                m._fact_beta = 0.5 * mx.sigmoid(m.factorial_strength[0])
            mx.eval(
                m.perm_gate.weight, m.link_mix_gate.weight,
                m.perm_rank_logits, m.indep_gate_logits, m.factorial_strength,
                m._perm_prios, m._indep_gain, m._fact_beta,
            )
    mx.clear_cache()


def _generate_guarded_answer(
    model: nn.Module,
    tok: Any,
    moes: Sequence[Any],
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    cfg: EvoDistillConfig,
) -> tuple[str, str, bool]:
    """Fresh-context guarded generation; returns `(raw_reply, final_answer, unclosed_think)`."""
    from mlx_lm.generate import stream_generate
    from .inference_guard import make_reasoning_guard_processors

    for m in moes:
        m.reset_stats()
        m.reset_context_warmth()
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok.encode(prompt_str)

    think_cap = int(max_tokens * cfg.eval_max_think_ratio) if cfg.eval_max_think_ratio > 0.0 else 0
    guard_procs = (
        make_reasoning_guard_processors(
            tok,
            prompt_text=prompt_str,
            repetition_penalty=cfg.eval_repetition_penalty,
            max_think_tokens=think_cap,
        )
        if (cfg.eval_repetition_penalty > 1.0 or think_cap > 0)
        else []
    )
    sg_kwargs: dict[str, Any] = {"prompt": prompt_ids, "max_tokens": max_tokens}
    if guard_procs:
        sg_kwargs["logits_processors"] = guard_procs
    raw_reply = "".join(r.text for r in stream_generate(model, tok, **sg_kwargs))

    expects_think_end = prompt_str.rfind("<think>") > prompt_str.rfind("</think>") or "<think>" in raw_reply
    unclosed_think = expects_think_end and ("</think>" not in raw_reply)
    answer = (
        "[UNCLOSED_THINK_TRUNCATED]"
        if unclosed_think
        else (raw_reply.rsplit("</think>", 1)[-1].strip() if "</think>" in raw_reply else raw_reply.strip())
    )
    return raw_reply, (answer or "[EMPTY_OUTPUT]"), unclosed_think


def evaluate_heldout_p1(
    model: nn.Module,
    tok: Any,
    moes: Sequence[Any],
    items: Sequence[HeldoutItem],
    cfg: EvoDistillConfig,
) -> HeldoutResult:
    """Score the live model on the independent held-out P1 set (exact math / sandboxed code tests)."""
    answers = [
        _generate_guarded_answer(model, tok, moes, it.system, it.user, it.max_tokens, cfg)[1]
        for it in items
    ]
    return score_heldout(items, answers)


def evaluate_live_model_deepeval(
    model: nn.Module,
    tok: Any,
    moes: Sequence[Any],
    *,
    candidate_id: str,
    generation: int,
    cfg: EvoDistillConfig,
    mean_train_loss: float = 0.0,
    case_ids: Sequence[str] | None = None,
) -> CandidateEval:
    """Evaluate the currently loaded live `1+4` model on the 16-case DeepEval 4-pillar suite.

    `case_ids` restricts the run to a subset (quick validation); its fitness is then not comparable to a full run.
    """
    from deepeval.test_case import LLMTestCase

    ev_mod = _load_deepeval_specs_module()
    pillar_to_idx = {name: i for i, name in enumerate(PILLAR_NAMES)}
    exact_metric = ev_mod.TaskExactnessMetric(threshold=0.8)
    fmt_metric = ev_mod.FormatComplianceMetric(threshold=0.8)

    pillar_buckets: dict[int, list[float]] = {i: [] for i in range(len(PILLAR_NAMES))}
    all_exact: list[float] = []
    all_fmt: list[float] = []
    passed = 0
    per_case: dict[str, float] = {}

    wanted = set(case_ids) if case_ids is not None else None
    for spec in ev_mod.EVAL_SPECS:
        if wanted is not None and spec.case_id not in wanted:
            continue
        raw_reply, answer, unclosed_think = _generate_guarded_answer(
            model, tok, moes, spec.system_prompt, spec.user_prompt, spec.max_tokens, cfg
        )

        tc = LLMTestCase(
            input=spec.user_prompt,
            actual_output=answer,
            expected_output=spec.expected_output,
            metadata={
                "case_id": spec.case_id,
                "pillar": spec.pillar,
                "check_kind": spec.check_kind,
                "check_arg": spec.check_arg,
                "raw_reply": raw_reply,
                "unclosed_think": unclosed_think,
            },
        )
        ex_s = float(exact_metric.measure(tc))
        fm_s = float(fmt_metric.measure(tc))
        all_exact.append(ex_s)
        all_fmt.append(fm_s)
        per_case[spec.case_id] = ex_s
        p_idx = pillar_to_idx.get(spec.pillar, 0)
        pillar_buckets[p_idx].append(ex_s)
        if exact_metric.is_successful() and fmt_metric.is_successful():
            passed += 1

    pillar_scores = {
        p: (sum(vals) / len(vals) if vals else 0.0)
        for p, vals in pillar_buckets.items()
    }
    mean_fmt = sum(all_fmt) / max(len(all_fmt), 1)
    fitness = compute_candidate_fitness(pillar_scores, mean_fmt, cfg)
    return CandidateEval(
        candidate_id=candidate_id,
        generation=generation,
        pillar_scores=pillar_scores,
        overall_pass_rate=passed / max(len(all_exact), 1),
        mean_exactness=sum(all_exact) / max(len(all_exact), 1),
        format_compliance=mean_fmt,
        fitness=fitness,
        mean_train_loss=mean_train_loss,
        per_case=per_case,
    )


# ---------------------------------------------------------------------------
# 6. Teacher Cache Capture & Closed-Loop Evolutionary Distillation Orchestrator
# ---------------------------------------------------------------------------

def _tokenize_corpus_with_gt_mask(
    tok: Any,
    corpus: Sequence[tuple[str, str, str]],
    *,
    max_tokens_per_sample: int,
    target_total_tokens: int,
    kept_indices: list[int] | None = None,
) -> tuple[list[list[int]], list[np.ndarray], list[np.ndarray]]:
    """Tokenize `(system, user, assistant)` corpus and build shifted `(gt_next_ids, gt_answer_mask)` per sequence.

    When `kept_indices` is given it receives the corpus index of every example that was kept, so callers
    can align per-example metadata (pillar, curriculum level) with the returned sequences.
    """
    seqs: list[list[int]] = []
    gt_ids_list: list[np.ndarray] = []
    gt_masks_list: list[np.ndarray] = []
    tot = 0

    for ex_idx, (sp, up, ap) in enumerate(corpus):
        if getattr(tok, "chat_template", None):
            prompt_only = tok.apply_chat_template(
                [{"role": "system", "content": sp}, {"role": "user", "content": up}],
                tokenize=False,
                add_generation_prompt=True,
            )
            full_str = tok.apply_chat_template(
                [{"role": "system", "content": sp}, {"role": "user", "content": up}, {"role": "assistant", "content": ap}],
                tokenize=False,
                add_generation_prompt=False,
            )
            prompt_len = len(tok.encode(prompt_only))
            ids = list(tok.encode(full_str))[:max_tokens_per_sample]
        else:
            prefix_s = f"{sp}\nUser: {up}\nAssistant: "
            prompt_len = len(tok.encode(prefix_s))
            ids = list(tok.encode(prefix_s + ap))[:max_tokens_per_sample]

        if len(ids) < 8:
            continue
        L = len(ids)
        # Position t predicts token ids[t + 1]; last token masked out (0.0)
        gt_next = np.zeros((L,), dtype=np.int32)
        gt_next[:-1] = np.asarray(ids[1:], dtype=np.int32)
        gt_next[-1] = ids[-1]
        mask = np.zeros((L,), dtype=np.float32)
        ans_start = max(0, min(prompt_len - 1, L - 2))
        mask[ans_start : L - 1] = 1.0

        seqs.append(ids)
        gt_ids_list.append(gt_next)
        gt_masks_list.append(mask)
        if kept_indices is not None:
            kept_indices.append(ex_idx)
        tot += L
        if tot >= target_total_tokens:
            break
    return seqs, gt_ids_list, gt_masks_list


def _make_initial_genome_from_moes(
    comp_moes: Sequence[Any],
    *,
    lora_rank: int,
    d_ff: int | None = None,
    candidate_id: str = "init",
) -> CandidateGenome:
    """Build a zero-delta `CandidateGenome` initialized from the current checkpoint's routers & scales."""
    layers: dict[int, LayerDelta] = {}
    for m in comp_moes:
        lid = int(m.layer_idx)
        P = int(m.num_experts)
        D = int(m.gate.weight.shape[1])
        F = int(d_ff if d_ff is not None else getattr(m, "d_ff", D))
        r = max(4, int(lora_rank))
        # Must equal `_Differentiable4P1MoE.pillar_lora_scale` (rsLoRA 1/sqrt(max(r/16, 1))): the trainer
        # adopts the genome's scale, and eval/export fold `lora_scale * B @ A`. The previous `1/sqrt(r)`
        # applied every learned delta at ~25% (r=24) of the strength it was trained at.
        scale = standard_lora_scale(r, F, D)
        rng = np.random.default_rng(1000 + lid)

        def _opt(attr: str) -> np.ndarray | None:
            v = getattr(m, attr, None)
            if v is None:
                return None
            if hasattr(v, "weight"):
                v = v.weight
            mx.eval(v)
            return np.asarray(v.astype(mx.float32), dtype=np.float32)

        mx.eval(m.gate.weight)
        layers[lid] = LayerDelta(
            layer_idx=lid,
            wg_a=(rng.standard_normal((P, r, D)) * (0.02 / math.sqrt(D))).astype(np.float16),
            wg_b=np.zeros((P, F, r), dtype=np.float16),
            wu_a=(rng.standard_normal((P, r, D)) * (0.02 / math.sqrt(D))).astype(np.float16),
            wu_b=np.zeros((P, F, r), dtype=np.float16),
            wd_a=(rng.standard_normal((P, r, F)) * (0.02 / math.sqrt(F))).astype(np.float16),
            wd_b=np.zeros((P, D, r), dtype=np.float16),
            lora_scale=scale,
            pillar_scale=np.ones((P,), dtype=np.float32),
            gate_weight=np.asarray(m.gate.weight.astype(mx.float32), dtype=np.float32),
            shared_expert_gate_weight=_opt("shared_expert_gate"),
            pillar_link=_opt("pillar_link") if getattr(m, "interlinked", False) else None,
            loop_scales=_opt("loop_scales") if getattr(m, "interlinked", False) else None,
            loop_feedback=_opt("loop_feedback") if getattr(m, "interlinked", False) else None,
            perm_gate_weight=_opt("perm_gate") if getattr(m, "factorial_routing", False) else None,
            perm_rank_logits=_opt("perm_rank_logits") if getattr(m, "factorial_routing", False) else None,
            indep_gate_logits=_opt("indep_gate_logits") if getattr(m, "factorial_routing", False) else None,
            link_mix_gate_weight=_opt("link_mix_gate") if getattr(m, "factorial_routing", False) else None,
            factorial_strength=_opt("factorial_strength") if getattr(m, "factorial_routing", False) else None,
        )
    return CandidateGenome(candidate_id=candidate_id, generation=0, layers=layers)


def _compute_layer_prediction_cache(
    dm: _Differentiable4P1MoE,
    x_train: np.ndarray,       # (N, D)
    y_teacher: np.ndarray,     # (N, D)
    h_final: np.ndarray,       # (N, D)
    top_ids: np.ndarray,       # (N, K)
    lm_head_w: mx.array,
    norm_w: mx.array,
    norm_eps: float,
    *,
    apply_final_norm: bool = True,
    out_y: np.ndarray | None = None,   # optional (N, D) float16 destination (e.g. disk memmap)
    out_z: np.ndarray | None = None,   # optional (N, K) float16 destination
    chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """FP16 layer predictions + top-K Residual-Highway logits for peer/elite mutual learning."""
    N = int(x_train.shape[0])
    K = int(top_ids.shape[1])
    D = int(y_teacher.shape[1])
    y_out = out_y if out_y is not None else np.empty((N, D), dtype=np.float16)
    z_out = out_z if out_z is not None else np.empty((N, K), dtype=np.float16)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        xb = mx.array(np.asarray(x_train[s0:s1]), dtype=mx.float32)
        yb = mx.array(np.asarray(y_teacher[s0:s1]), dtype=mx.float32)
        hb = mx.array(np.asarray(h_final[s0:s1]), dtype=mx.float32)
        tidb = mx.array(np.asarray(top_ids[s0:s1]), dtype=mx.int32)
        yh = dm(xb[None])[0].astype(mx.float32)
        h_sh = hb + (yh - yb)
        h_pr = _rms_norm_f32(h_sh, norm_w, norm_eps) if apply_final_norm else h_sh
        z_s = mx.sum(h_pr[:, None, :] * lm_head_w[tidb], axis=-1).astype(mx.float16)
        yh16 = yh.astype(mx.float16)
        mx.eval(yh16, z_s)
        y_out[s0:s1] = np.asarray(yh16)
        z_out[s0:s1] = np.asarray(z_s)
    return y_out, z_out


def _grad_global_norm(grads: Any) -> float:
    sq = [mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for _k, g in tree_flatten(grads) if isinstance(g, mx.array)]
    if not sq:
        return 0.0
    tot = mx.sqrt(sum(sq[1:], sq[0]))
    mx.eval(tot)
    return float(tot.item())


def _train_single_layer_evo(
    dm: _Differentiable4P1MoE,
    x_train: np.ndarray,       # (N, D)
    y_teacher: np.ndarray,     # (N, D)
    h_final: np.ndarray,       # (N, D)
    top_ids: np.ndarray,       # (N, K)
    top_logits: np.ndarray,    # (N, K)
    gt_ids: np.ndarray,        # (N,)
    gt_mask: np.ndarray,       # (N,)
    lm_head_w: mx.array,
    norm_w: mx.array,
    norm_eps: float,
    *,
    cfg: EvoDistillConfig,
    lr: float,
    steps: int,
    temperature: float,
    locked_pillars: frozenset[int],
    pillar_loss_weights: Sequence[float],
    apply_final_norm: bool = True,
    x_teacher_anchor: np.ndarray | None = None,
    peer_y: np.ndarray | None = None,
    peer_logits: np.ndarray | None = None,
    elite_y: np.ndarray | None = None,
    elite_logits: np.ndarray | None = None,
    router_only: bool = False,
    seed: int = 42,
    batch_plan: Sequence[np.ndarray] | None = None,
    return_cache: bool = True,
    cache_out: tuple[np.ndarray, np.ndarray] | None = None,
    grad_contrib_out: dict[str, float] | None = None,
) -> tuple[float, float, np.ndarray | None, np.ndarray | None]:
    """Train one compressed layer for one candidate with the 4-source objective and per-pillar locking.

    `batch_plan` (from `PillarMixSampler.batch_plan`) fixes the exact token indices of every step and
    overrides `steps`; without it the legacy uniform sampler runs `steps` steps. Returns
    `(init_loss, final_loss, cached_y_hat_fp16, cached_top_logits_fp16)` (caches are `None` when
    `return_cache=False`) so this candidate can share its outputs with peers without re-running the model.
    `grad_contrib_out`, when given, receives the gradient norm of every weighted loss source on the
    validation slice before training.
    """
    dm.freeze()
    dm.gate.unfreeze()
    if dm.knowledge_first and dm.shared_expert_gate is not None:
        dm.shared_expert_gate.unfreeze()
    unfreeze_keys = ["pillar_scale"]
    if dm.interlinked:
        unfreeze_keys.extend(["pillar_link", "loop_scales", "loop_feedback"])
    if dm.factorial_routing:
        if dm.perm_gate is not None:
            dm.perm_gate.unfreeze()
        if dm.link_mix_gate is not None:
            dm.link_mix_gate.unfreeze()
        unfreeze_keys.extend(["perm_rank_logits", "indep_gate_logits", "factorial_strength"])
    if dm.has_pillar_lora and not router_only:
        unfreeze_keys.extend(["wg_lora_a", "wg_lora_b", "wu_lora_a", "wu_lora_b", "wd_lora_a", "wd_lora_b"])
    dm.unfreeze(keys=unfreeze_keys, recurse=False)

    P = int(dm.num_experts)
    unlock_vec = mx.array([0.0 if p in locked_pillars else 1.0 for p in range(P)], dtype=mx.float32)
    lock_bool = mx.array([p in locked_pillars for p in range(P)], dtype=mx.bool_)
    locked_snap: dict[str, mx.array] = {}
    locked_gate_snap: mx.array | None = None
    if locked_pillars:
        for k in ("wg_lora_a", "wg_lora_b", "wu_lora_a", "wu_lora_b", "wd_lora_a", "wd_lora_b", "pillar_scale"):
            if hasattr(dm, k):
                locked_snap[k] = mx.array(getattr(dm, k))
                mx.eval(locked_snap[k])
        locked_gate_snap = mx.array(dm.gate.weight)
        mx.eval(locked_gate_snap)
    pw_vec = mx.array(
        [float(pillar_loss_weights[p]) if p < len(pillar_loss_weights) else 1.0 for p in range(P)],
        dtype=mx.float32,
    )
    use_anchor = x_teacher_anchor is not None and x_teacher_anchor.shape == x_train.shape
    cl_w = float(cfg.closed_loop_weight) if use_anchor else 1.0

    def _forward_terms(mod, xb, yb, hb, tidb, tlogb, gtib, gtmb, pyb, plb, eyb, elb):
        y_hat_raw, _yp, probs_r0, _k0 = mod(xb[None], return_aux=True)  # type: ignore[misc]
        y_hat = y_hat_raw[0].astype(mx.float32)
        tok_w = mx.stop_gradient(mx.sum(probs_r0[0].astype(mx.float32) * pw_vec[None, :], axis=-1))
        return compute_four_source_loss(
            y_hat, yb, hb, tidb, tlogb, gtib, gtmb,
            lm_head_w, norm_w, norm_eps,
            cfg=cfg, apply_final_norm=apply_final_norm, sample_weights=tok_w,
            peer_y=pyb, peer_logits=plb, elite_y=eyb, elite_logits=elb,
            temperature=temperature,
        )

    def _anchor_mse(mod, xab, yb):
        y_anc = mod(xab[None])[0].astype(mx.float32)
        diff_a = y_anc - yb
        return mx.sum(diff_a * diff_a) / (mx.sum(yb * yb) + 1e-8)

    def _all_parts(mod, xb, yb, hb, tidb, tlogb, gtib, gtmb, xab, pyb, plb, eyb, elb) -> dict[str, mx.array]:
        _tot, parts = _forward_terms(mod, xb, yb, hb, tidb, tlogb, gtib, gtmb, pyb, plb, eyb, elb)
        parts = dict(parts)
        if xab is not None and cl_w < 1.0:
            parts["anchor"] = _anchor_mse(mod, xab, yb)
        return parts

    # Gradient-balanced coefficients per source (None -> legacy fixed loss weighting).
    coefs: dict[str, float] | None = None

    def _loss_fn(mod, xb, yb, hb, tidb, tlogb, gtib, gtmb, xab, pyb, plb, eyb, elb):
        if coefs is not None:
            parts = _all_parts(mod, xb, yb, hb, tidb, tlogb, gtib, gtmb, xab, pyb, plb, eyb, elb)
            tot = mx.array(0.0, dtype=mx.float32)
            for src, c in coefs.items():
                if src in parts:
                    tot = tot + c * parts[src]
            return tot
        tot, _ = _forward_terms(mod, xb, yb, hb, tidb, tlogb, gtib, gtmb, pyb, plb, eyb, elb)
        if xab is not None and cl_w < 1.0:
            tot = cl_w * tot + (1.0 - cl_w) * _anchor_mse(mod, xab, yb)
        return tot

    def _mask_locked(grads):
        """Zero the gradient of locked pillars (LoRA MLPs, pillar scales and their router rows)."""
        if not locked_pillars:
            return grads
        for k in ("wg_lora_a", "wg_lora_b", "wu_lora_a", "wu_lora_b", "wd_lora_a", "wd_lora_b"):
            if k in grads and isinstance(grads[k], mx.array):
                grads[k] = grads[k] * unlock_vec[:, None, None]
        if "pillar_scale" in grads and isinstance(grads["pillar_scale"], mx.array):
            grads["pillar_scale"] = grads["pillar_scale"] * unlock_vec
        if "gate" in grads and isinstance(grads["gate"], dict) and isinstance(grads["gate"].get("weight"), mx.array):
            grads["gate"]["weight"] = grads["gate"]["weight"] * unlock_vec[:, None]
        return grads

    def _probe_raw_norms(batch, sources) -> dict[str, float]:
        """Unweighted gradient norm of each source's loss on `batch` (locked pillars excluded)."""
        out: dict[str, float] = {}
        for src in sources:
            def _src_loss(mod, _src=src):
                parts = _all_parts(mod, *batch)
                return parts[_src] if _src in parts else mx.array(0.0)

            _v, g = nn.value_and_grad(dm, _src_loss)(dm)
            out[src] = _grad_global_norm(_mask_locked(g))
        return out

    N = int(x_train.shape[0])
    B = min(int(cfg.batch_size), N)
    eval_idx = np.linspace(0, N - 1, min(512, N), dtype=np.int64)

    def _slice(idx: np.ndarray):
        idx = np.sort(np.asarray(idx, dtype=np.int64))  # sorted gathers are far cheaper on disk memmaps
        return (
            mx.array(np.asarray(x_train[idx]), dtype=mx.float32),
            mx.array(np.asarray(y_teacher[idx]), dtype=mx.float32),
            mx.array(np.asarray(h_final[idx]), dtype=mx.float32),
            mx.array(np.asarray(top_ids[idx]), dtype=mx.int32),
            mx.array(np.asarray(top_logits[idx]), dtype=mx.float32),
            mx.array(np.asarray(gt_ids[idx]), dtype=mx.int32),
            mx.array(np.asarray(gt_mask[idx]), dtype=mx.float32),
            mx.array(np.asarray(x_teacher_anchor[idx]), dtype=mx.float32) if use_anchor else None,
            mx.array(np.asarray(peer_y[idx]), dtype=mx.float32) if peer_y is not None else None,
            mx.array(np.asarray(peer_logits[idx]), dtype=mx.float32) if peer_logits is not None else None,
            mx.array(np.asarray(elite_y[idx]), dtype=mx.float32) if elite_y is not None else None,
            mx.array(np.asarray(elite_logits[idx]), dtype=mx.float32) if elite_logits is not None else None,
        )

    eval_batch = _slice(eval_idx)
    targets = source_targets(
        cfg, has_peers=eval_batch[8] is not None, has_elite=eval_batch[10] is not None,
        anchor_weight=(1.0 - cl_w) if use_anchor else 0.0,
    )
    balance = bool(cfg.grad_balance_sources)
    if balance or grad_contrib_out is not None:
        raw0 = _probe_raw_norms(eval_batch, list(targets))
        if balance:
            coefs = balanced_source_coefs(targets, raw0, max_boost=cfg.grad_balance_max_boost)
            eff = {k: coefs[k] * raw0[k] for k in targets}
        else:
            # Legacy weighting: the fixed source weights, all scaled by the closed-loop weight except the anchor.
            w_fix = normalized_source_weights(cfg, has_peers=eval_batch[8] is not None, has_elite=eval_batch[10] is not None)
            leg = {k: (1.0 - cl_w) if k == "anchor" else w_fix[k] * cl_w for k in targets}
            eff = {k: leg[k] * raw0[k] for k in targets}
        if grad_contrib_out is not None:
            grad_contrib_out.update(eff)
            if balance:
                for k, t in targets.items():
                    grad_contrib_out["boost:" + k] = coefs[k] / t if t > 0 else 1.0

    init_loss_mx = _loss_fn(dm, *eval_batch)
    mx.eval(init_loss_mx)
    init_loss = float(init_loss_mx.item())

    if batch_plan is None:
        rng = np.random.default_rng(seed + dm.layer_idx)
        plan: list[np.ndarray] = []
        perm = rng.permutation(N)
        cursor = 0
        for _ in range(steps):
            if cursor + B > N:
                perm = rng.permutation(N)
                cursor = 0
            plan.append(perm[cursor : cursor + B])
            cursor += B
    else:
        plan = list(batch_plan)
    n_steps = len(plan)

    lr_sched = optim.cosine_decay(lr, max(n_steps, 1), end=lr * 0.1)
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-2)
    loss_and_grad = nn.value_and_grad(dm, _loss_fn)

    rebalance_every = int(cfg.grad_balance_every) if balance else 0
    for step_i, b_idx in enumerate(plan):
        if len(b_idx) == 0:
            continue
        if rebalance_every > 0 and step_i > 0 and step_i % rebalance_every == 0:
            # Loss scales drift as each source is fitted: re-measure so the shares stay on target.
            coefs = balanced_source_coefs(
                targets, _probe_raw_norms(eval_batch, list(targets)), max_boost=cfg.grad_balance_max_boost
            )
        loss, grads = loss_and_grad(dm, *_slice(b_idx))
        # Enforce zero-gradient pillar lock on preserved pillars (MLPs + router rows!)
        grads = _mask_locked(grads)
        grads = _clip_grads(grads, max_norm=1.0)
        optimizer.update(dm, grads)
        # Restore locked pillars bit-exactly (prevents AdamW weight_decay drift on frozen pillars & gate rows!)
        if locked_pillars and locked_snap:
            for k, orig_val in locked_snap.items():
                cur_val = getattr(dm, k)
                mask = lock_bool[:, None, None] if cur_val.ndim == 3 else lock_bool
                setattr(dm, k, mx.where(mask, orig_val, cur_val))
            if locked_gate_snap is not None:
                dm.gate.weight = mx.where(lock_bool[:, None], locked_gate_snap, dm.gate.weight)
        mx.eval(loss, dm.parameters(), optimizer.state)

    fin_loss_mx = _loss_fn(dm, *eval_batch)
    mx.eval(fin_loss_mx)
    fin_loss = float(fin_loss_mx.item())

    if not return_cache:
        return init_loss, fin_loss, None, None
    y_c, z_c = _compute_layer_prediction_cache(
        dm, x_train, y_teacher, h_final, top_ids, lm_head_w, norm_w, norm_eps,
        apply_final_norm=apply_final_norm,
        out_y=cache_out[0] if cache_out is not None else None,
        out_z=cache_out[1] if cache_out is not None else None,
    )
    return init_loss, fin_loss, y_c, z_c


def _export_genome_to_checkpoint(
    tgt_path: Path,
    comp_moes: Sequence[Any],
    base_pillars_by_layer: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    genome: CandidateGenome,
    *,
    target_bits: str,
    d_model: int,
    d_ff: int,
) -> None:
    """Fold the winning elite `CandidateGenome` permanently into the `1+4` checkpoint (zero runtime overhead)."""
    encoder = EncoderRegistry.get(target_bits)
    num_pillars = int(comp_moes[0].num_experts)
    out_layout, pack_path, out_header = encoder.build_layout_and_header(
        len(comp_moes) * num_pillars, d_model, d_ff, tgt_path
    )
    staging_pack = pack_path.with_suffix(".evo.tmp")
    fd_out = os.open(str(staging_pack), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    dense_updates: dict[str, mx.array] = {}
    prefix = inspect_shared_experts(tgt_path)["layer_prefix"]

    try:
        os.pwrite(fd_out, out_header, 0)
        for comp_idx, m in enumerate(comp_moes):
            lid = int(m.layer_idx)
            ld = genome.layers[lid]
            wg, wu, wd = _merged_pillar_weights_from_delta(base_pillars_by_layer[lid], ld)
            for p in range(num_pillars):
                pkt = encoder.encode_packet(out_layout, wg[p], wu[p], wd[p])
                os.pwrite(fd_out, pkt, len(out_header) + (comp_idx * num_pillars + p) * out_layout.aligned_bytes)

            dense_updates[f"{prefix}{lid}.mlp.gate.weight"] = mx.array(ld.gate_weight, dtype=mx.float32)
            if ld.shared_expert_gate_weight is not None:
                dense_updates[f"{prefix}{lid}.mlp.shared_expert_gate.weight"] = mx.array(ld.shared_expert_gate_weight, dtype=mx.float32)
            if ld.pillar_link is not None:
                dense_updates[f"{prefix}{lid}.mlp.pillar_link"] = mx.array(ld.pillar_link, dtype=mx.float32)
            if ld.loop_scales is not None:
                dense_updates[f"{prefix}{lid}.mlp.loop_scales"] = mx.array(ld.loop_scales, dtype=mx.float32)
            if ld.loop_feedback is not None:
                dense_updates[f"{prefix}{lid}.mlp.loop_feedback"] = mx.array(ld.loop_feedback, dtype=mx.float32)
            if ld.perm_gate_weight is not None:
                dense_updates[f"{prefix}{lid}.mlp.perm_gate.weight"] = mx.array(ld.perm_gate_weight, dtype=mx.float32)
            if ld.perm_rank_logits is not None:
                dense_updates[f"{prefix}{lid}.mlp.perm_rank_logits"] = mx.array(ld.perm_rank_logits, dtype=mx.float32)
            if ld.indep_gate_logits is not None:
                dense_updates[f"{prefix}{lid}.mlp.indep_gate_logits"] = mx.array(ld.indep_gate_logits, dtype=mx.float32)
            if ld.link_mix_gate_weight is not None:
                dense_updates[f"{prefix}{lid}.mlp.link_mix_gate.weight"] = mx.array(ld.link_mix_gate_weight, dtype=mx.float32)
            if ld.factorial_strength is not None:
                dense_updates[f"{prefix}{lid}.mlp.factorial_strength"] = mx.array(ld.factorial_strength, dtype=mx.float32)
        os.fsync(fd_out)
    finally:
        os.close(fd_out)

    os.replace(str(staging_pack), str(pack_path))
    dense_path = tgt_path / "dense_weights.safetensors"
    _patch_safetensors_streaming(dense_path, dense_path, dense_updates)


# ---------------------------------------------------------------------------
# 7. Disk-backed (memory-mapped) teacher cache
# ---------------------------------------------------------------------------

_TEACHER_CACHE_VERSION = 2


def _teacher_cache_bytes(n_tokens: int, n_layers: int, d_model: int, top_k: int) -> int:
    per_tok = n_layers * 2 * d_model * 2 + d_model * 2 + top_k * (4 + 2) + 4 + 4 + 5
    return int(n_tokens) * per_tok


def _load_teacher_cache_dir(cache_dir: Path, expected_fp: dict[str, Any], comp_layer_ids: Sequence[int]) -> dict[str, Any] | None:
    """Open a completed teacher cache as read-only memmaps (no RAM copy); `None` if absent or stale."""
    meta_p = cache_dir / "meta.json"
    if not meta_p.exists():
        return None
    meta = json.loads(meta_p.read_text())
    if meta.get("fingerprint") != expected_fp:
        return None

    def mm(name: str) -> np.ndarray:
        return np.load(str(cache_dir / f"{name}.npy"), mmap_mode="r")

    labels = TokenLabels(
        pillar=np.load(str(cache_dir / "tok_pillar.npy")),
        level=np.load(str(cache_dir / "tok_level.npy")),
        category=np.load(str(cache_dir / "tok_category.npy")),
        reserve=np.load(str(cache_dir / "tok_reserve.npy")),
        categories=list(meta["categories"]),
    )
    return {
        "x": {lid: mm(f"x_{lid}") for lid in comp_layer_ids},
        "y": {lid: mm(f"y_{lid}") for lid in comp_layer_ids},
        "h_final": mm("h_final"),
        "top_ids": mm("top_ids"),
        "top_logits": mm("top_logits"),
        "gt_ids": np.load(str(cache_dir / "gt_ids.npy")),
        "gt_mask": np.load(str(cache_dir / "gt_mask.npy")),
        "lm_head_w": np.load(str(cache_dir / "lm_head_w.npy")),
        "norm_w": np.load(str(cache_dir / "norm_w.npy")),
        "labels": labels,
        "norm_eps": float(meta["norm_eps"]),
        "has_final_norm": bool(meta["has_final_norm"]),
        "token_seqs": [list(s) for s in meta["token_seqs"]],
        "corpus_stats": meta.get("corpus_stats") or {},
    }


def _write_dm_into_layer_delta(dm: _Differentiable4P1MoE, ld: LayerDelta) -> None:
    mx.eval(dm.wg_lora_a, dm.wg_lora_b, dm.wu_lora_a, dm.wu_lora_b, dm.wd_lora_a, dm.wd_lora_b, dm.pillar_scale, dm.gate.weight)
    ld.wg_a = np.asarray(dm.wg_lora_a.astype(mx.float16))
    ld.wg_b = np.asarray(dm.wg_lora_b.astype(mx.float16))
    ld.wu_a = np.asarray(dm.wu_lora_a.astype(mx.float16))
    ld.wu_b = np.asarray(dm.wu_lora_b.astype(mx.float16))
    ld.wd_a = np.asarray(dm.wd_lora_a.astype(mx.float16))
    ld.wd_b = np.asarray(dm.wd_lora_b.astype(mx.float16))
    ld.pillar_scale = np.asarray(dm.pillar_scale.astype(mx.float32))
    ld.gate_weight = np.asarray(dm.gate.weight.astype(mx.float32))
    if dm.knowledge_first and dm.shared_expert_gate is not None:
        mx.eval(dm.shared_expert_gate.weight)
        ld.shared_expert_gate_weight = np.asarray(dm.shared_expert_gate.weight.astype(mx.float32))
    if dm.interlinked:
        mx.eval(dm.pillar_link, dm.loop_scales, dm.loop_feedback)
        ld.pillar_link = np.asarray(dm.pillar_link.astype(mx.float32))
        ld.loop_scales = np.asarray(dm.loop_scales.astype(mx.float32))
        ld.loop_feedback = np.asarray(dm.loop_feedback.astype(mx.float32))
    if dm.factorial_routing and dm.perm_gate is not None and dm.link_mix_gate is not None:
        mx.eval(dm.perm_gate.weight, dm.link_mix_gate.weight, dm.perm_rank_logits, dm.indep_gate_logits, dm.factorial_strength)
        ld.perm_gate_weight = np.asarray(dm.perm_gate.weight.astype(mx.float32))
        ld.link_mix_gate_weight = np.asarray(dm.link_mix_gate.weight.astype(mx.float32))
        ld.perm_rank_logits = np.asarray(dm.perm_rank_logits.astype(mx.float32))
        ld.indep_gate_logits = np.asarray(dm.indep_gate_logits.astype(mx.float32))
        ld.factorial_strength = np.asarray(dm.factorial_strength.astype(mx.float32))


def run_evolutionary_1plus4_distillation(
    base_model_dir: str | Path,
    target_model_dir: str | Path,
    *,
    target_bits: str = "16p1",
    base_bits: str | None = None,
    elite_dir: str | Path | None = None,
    cfg: EvoDistillConfig | None = None,
    gen3_capture_dir: Path | None = None,
) -> dict[str, Any]:
    """Run closed-loop Evolutionary Knowledge Distillation + Deep Mutual Learning + Elitism on a `1+4` checkpoint."""
    from .moe_runtime import configure_dynamic_slab, load_nplus1_model

    cfg = cfg or EvoDistillConfig()
    base_path = Path(base_model_dir)
    tgt_path = Path(target_model_dir)
    archive = ImmutableEliteArchive(elite_dir or (tgt_path / "evo_elites"), cfg)
    t0 = time.perf_counter()
    if cfg.export_policy not in ("never", "if_improved", "always"):
        raise ValueError(f"export_policy must be never|if_improved|always, got {cfg.export_policy!r}")
    cfg = replace(cfg, layer_lr_scales=validate_layer_lr_scales(cfg.layer_lr_scales))
    _mpath = archive.archive_dir / "archive_manifest.json"
    if cfg.resume and _mpath.exists():
        _exp = json.loads(_mpath.read_text()).get("exported") or {}
        if _exp.get("checkpoint") == str(tgt_path.resolve()):
            # Genomes are LoRA deltas on the checkpoint's expert weights. Once one was folded in, resuming
            # this archive on the same checkpoint would apply that delta twice.
            raise RuntimeError(
                f"Elite {_exp.get('genome_path')} was already exported into {tgt_path}; resuming archive "
                f"{archive.archive_dir} on it would double-apply its delta. Start a new --elite-dir instead."
            )

    tgt_cfg = json.loads((tgt_path / "config.json").read_text())
    tc = tgt_cfg.get("text_config", tgt_cfg)
    d_model = int(tc["hidden_size"])
    d_ff = int(tc["moe_intermediate_size"])
    num_pillars = int(tc["num_experts"])
    esc_set = {int(x) for x in (tgt_cfg.get("nplus1_escape_layers") or {}).get("layers", [])}
    kf_cfg = tgt_cfg.get("nplus1_knowledge_first") or {}
    comp_layer_ids = sorted(i for i in range(int(tc["num_hidden_layers"])) if i not in esc_set)
    if cfg.layer_lr_scales:
        by_scale: dict[float, list[int]] = {}
        for lid in comp_layer_ids:
            by_scale.setdefault(layer_lr_scale(lid, cfg.layer_lr_scales), []).append(lid)
        print(
            "[Evo-Distill] Per-layer LR: "
            + " | ".join(
                f"{'frozen (elite)' if sc <= 0.0 else f'x{sc:g}'}: {lids}" for sc, lids in sorted(by_scale.items(), reverse=True)
            ),
            flush=True,
        )
        if all(layer_lr_scale(lid, cfg.layer_lr_scales) <= 0.0 for lid in comp_layer_ids):
            raise ValueError("layer_lr_scales freezes every compressed layer: nothing would train")

    if base_bits is None:
        for cand in ("4p1", "16p1", "2p1"):
            if list(base_path.glob(f"*{cand}bit*.bin")):
                base_bits = cand
                break
    assert base_bits is not None, f"No expert packfile found in {base_path}"

    # --- Phase 0: Training data = decontaminated P0–P3 base corpus + verified P1 curriculum ---
    ev_mod = _load_deepeval_specs_module()
    eval_holdout = EvalHoldout.from_prompts(spec.user_prompt for spec in ev_mod.EVAL_SPECS)
    heldout_items = build_heldout_p1_set(cfg.heldout_p1_size, seed=cfg.seed + 7777, holdout=eval_holdout)
    never_train = eval_holdout.merge(heldout_as_holdout(heldout_items))
    if gen3_capture_dir is not None:
        # Capture only. Never pass the Gen 3 split through the legacy optimizer.
        def read_split(name):
            return json.loads((gen3_capture_dir / f"{name}.json").read_text())
        heldout_items = [HeldoutItem(**row) for row in read_split("validation")]
        test_prompts = [row["user"] for row in read_split("test")]
        if len(heldout_items) != 100 or len(test_prompts) != 100:
            raise ValueError("Expected 100 validation and 100 test prompts")
        never_train = eval_holdout.merge(heldout_as_holdout(heldout_items)).merge(
            EvalHoldout.from_prompts(test_prompts))
    base_examples = tag_base_corpus(build_symbolic_distillation_corpus())
    n_base_raw = len(base_examples)
    base_examples, n_decontam = decontaminate(
        base_examples, never_train if cfg.exclude_eval_from_training or gen3_capture_dir is not None else heldout_as_holdout(heldout_items)
    )
    cur_examples: list[TaggedExample] = (
        build_p1_curriculum(
            cfg.curriculum_examples,
            seed=cfg.seed,
            holdout=never_train,
            remediation_per_category=cfg.remediation_per_category,
            code_fraction=cfg.curriculum_code_fraction,
        )
        if cfg.curriculum
        else []
    )
    if gen3_capture_dir is not None:
        cur_examples = [TaggedExample(**row) for row in read_split("train")]
        if any(never_train.blocks(e.user) or never_train.blocks(e.assistant) for e in cur_examples):
            raise ValueError("Gen 3 training data overlaps evaluation")
        base_examples = [e for e in base_examples if not never_train.blocks(e.assistant)]
    print(
        f"[Evo-Distill] Corpus: base {len(base_examples)}/{n_base_raw} examples "
        f"({n_decontam} removed: overlap with DeepEval / held-out questions) + P1 curriculum "
        f"{sum(not e.reserve for e in cur_examples)} examples + {sum(e.reserve for e in cur_examples)} remediation reserve | "
        f"held-out P1 validation: {len(heldout_items)} unseen questions",
        flush=True,
    )

    # --- Phase 1: One-Time Frozen 256-Expert Teacher Capture (disk-backed memmap shards) ---
    tcache_dir = (gen3_capture_dir if gen3_capture_dir is not None else archive.archive_dir) / "teacher_cache"
    legacy_npz = archive.archive_dir / "teacher_cache.npz"
    if legacy_npz.exists():
        print(
            f"[Evo-Distill] Note: legacy {legacy_npz.name} ({legacy_npz.stat().st_size / 1e9:.2f} GB) is no longer read; "
            "it can be deleted once this run has written teacher_cache/.",
            flush=True,
        )
    expected_fp = {
        "version": _TEACHER_CACHE_VERSION,
        "base_model_name": base_path.name,
        "base_bits": str(base_bits),
        "target_total_tokens": int(cfg.target_total_tokens),
        "curriculum_max_tokens": int(cfg.curriculum_max_tokens),
        "max_tokens_per_sample": int(cfg.max_tokens_per_sample),
        "top_k_logits": int(cfg.top_k_logits),
        "comp_layer_ids": list(comp_layer_ids),
        "corpus_sha": corpus_fingerprint(base_examples) + ":" + corpus_fingerprint(cur_examples),
    }

    tcache = _load_teacher_cache_dir(tcache_dir, expected_fp, comp_layer_ids) if cfg.cache_teacher else None
    if tcache is not None:
        print(
            f"[Evo-Distill] Loaded disk teacher cache ({tcache['h_final'].shape[0]:,} tokens, memory-mapped) in "
            f"{time.perf_counter() - t0:.1f}s (skipped teacher pass!)",
            flush=True,
        )
    else:
        t_model, tok, t_store, t_moes, _ = load_nplus1_model(
            base_path, mode=base_bits, dense_bits=8, top_p=1.0, min_k=1, entropy_pruning=False, warmth_boost=0.0, zero_sync=False
        )
        tmp_dir = tcache_dir.with_name(tcache_dir.name + ".tmp")
        try:
            configure_dynamic_slab(t_moes, t_store, max_um_gb=cfg.max_um_gb, model=t_model)
            container = t_model.model if (hasattr(t_model, "model") and hasattr(t_model.model, "layers")) else t_model
            lm_w, norm_w, norm_eps, has_final_norm = _extract_lm_head_and_norm(t_model)
            lm_head_w_np = np.asarray(lm_w.astype(mx.float16))
            norm_w_np = np.asarray(norm_w.astype(mx.float32))
            del lm_w, norm_w

            kept_base: list[int] = []
            kept_cur: list[int] = []
            b_seqs, b_gt, b_mask = _tokenize_corpus_with_gt_mask(
                tok, [e.as_triple() for e in base_examples],
                max_tokens_per_sample=cfg.max_tokens_per_sample, target_total_tokens=cfg.target_total_tokens,
                kept_indices=kept_base,
            )
            c_seqs, c_gt, c_mask = _tokenize_corpus_with_gt_mask(
                tok, [e.as_triple() for e in cur_examples],
                max_tokens_per_sample=cfg.max_tokens_per_sample, target_total_tokens=cfg.curriculum_max_tokens,
                kept_indices=kept_cur,
            )
            token_seqs = b_seqs + c_seqs  # base first: closed-loop uses the first (pillar-interleaved) sequences
            gt_ids_list = b_gt + c_gt
            gt_masks_list = b_mask + c_mask
            kept_examples = [base_examples[i] for i in kept_base] + [cur_examples[i] for i in kept_cur]
            seq_lens = [len(s) for s in token_seqs]
            labels_new = TokenLabels.from_sequences(kept_examples, seq_lens)
            T = int(sum(seq_lens))
            K = int(cfg.top_k_logits)

            need = _teacher_cache_bytes(T, len(comp_layer_ids), d_model, K) + lm_head_w_np.nbytes
            free = shutil.disk_usage(archive.archive_dir).free
            print(
                f"[Evo-Distill] Frozen teacher capturing {len(token_seqs)} examples ({T:,} tokens: {labels_new.counts()}) "
                f"-> ~{need / 1e9:.1f} GB disk cache ({free / 1e9:.0f} GB free)",
                flush=True,
            )
            if need * 1.05 > free:
                raise RuntimeError(
                    f"Not enough free disk for the teacher cache: need ~{need / 1e9:.1f} GB, {free / 1e9:.1f} GB free at "
                    f"{archive.archive_dir}. Lower --curriculum-examples / --target-tokens or free space."
                )

            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True)

            def _om(name: str, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
                return np.lib.format.open_memmap(str(tmp_dir / f"{name}.npy"), mode="w+", dtype=dtype, shape=shape)

            mm_x = {lid: _om(f"x_{lid}", (T, d_model), np.float16) for lid in comp_layer_ids}
            mm_y = {lid: _om(f"y_{lid}", (T, d_model), np.float16) for lid in comp_layer_ids}
            mm_h = _om("h_final", (T, d_model), np.float16)
            mm_ti = _om("top_ids", (T, K), np.int32)
            mm_tl = _om("top_logits", (T, K), np.float16)
            cur_x = {lid: 0 for lid in comp_layer_ids}
            cur_y = {lid: 0 for lid in comp_layer_ids}
            cur_h = [0]

            class _CapMLP:
                def __init__(self, orig, lid):
                    self._o = orig; self._lid = lid
                def __call__(self, x):
                    y = self._o(x)
                    xf = x.reshape(-1, d_model).astype(mx.float16)
                    yf = y.reshape(-1, d_model).astype(mx.float16)
                    mx.eval(xf, yf)
                    n = int(xf.shape[0]); c = cur_x[self._lid]
                    mm_x[self._lid][c : c + n] = np.asarray(xf)
                    mm_y[self._lid][c : c + n] = np.asarray(yf)
                    cur_x[self._lid] = c + n
                    cur_y[self._lid] = c + n
                    return y
                def __getattr__(self, k):
                    return getattr(self._o, k)

            orig_mlps = {}
            for lid in comp_layer_ids:
                lyr = getattr(container.layers[lid], "inner", container.layers[lid])
                orig_mlps[lid] = lyr.mlp
                lyr.mlp = _CapMLP(lyr.mlp, lid)

            orig_norm = getattr(container, "norm", None)
            orig_mixer = getattr(container, "hyper_connection_mixer", None)

            class _CapFinalH:
                def __init__(self, orig, cap_out: bool):
                    self._o = orig; self._cap_out = cap_out
                def _store(self, h):
                    hf = h.reshape(-1, d_model).astype(mx.float16); mx.eval(hf)
                    n = int(hf.shape[0]); c = cur_h[0]
                    mm_h[c : c + n] = np.asarray(hf)
                    cur_h[0] = c + n
                def __call__(self, h):
                    if not self._cap_out:
                        self._store(h)
                        return self._o(h)
                    out = self._o(h)
                    self._store(out)
                    return out
                def __getattr__(self, k):
                    return getattr(self._o, k)

            if orig_norm is not None:
                container.norm = _CapFinalH(orig_norm, cap_out=False)
            elif orig_mixer is not None:
                container.hyper_connection_mixer = _CapFinalH(orig_mixer, cap_out=True)

            off = 0
            t_cap = time.perf_counter()
            try:
                for s_idx, ids in enumerate(token_seqs):
                    L = len(ids)
                    logits = t_model(mx.array([ids], dtype=mx.int32))[0].astype(mx.float32)
                    top_i = mx.argpartition(-logits, K - 1, axis=-1)[:, :K]
                    top_v = mx.take_along_axis(logits, top_i, axis=-1).astype(mx.float16)
                    mx.eval(top_i, top_v)
                    mm_ti[off : off + L] = np.asarray(top_i, dtype=np.int32)
                    mm_tl[off : off + L] = np.asarray(top_v, dtype=np.float16)
                    off += L
                    bad = [lid for lid in comp_layer_ids if cur_x[lid] != off]
                    if bad or cur_h[0] != off:
                        raise RuntimeError(
                            f"Teacher capture misaligned at sequence {s_idx}: expected {off} tokens, "
                            f"h_final={cur_h[0]}, layers={[(lid, cur_x[lid]) for lid in bad[:3]]}"
                        )
                    if (s_idx + 1) % 25 == 0:
                        mx.clear_cache()
                    if (s_idx + 1) % 200 == 0:
                        print(f"  ... teacher {s_idx + 1}/{len(token_seqs)} sequences ({time.perf_counter() - t_cap:.0f}s)", flush=True)
            finally:
                for lid, om in orig_mlps.items():
                    getattr(container.layers[lid], "inner", container.layers[lid]).mlp = om
                if orig_norm is not None:
                    container.norm = orig_norm
                elif orig_mixer is not None:
                    container.hyper_connection_mixer = orig_mixer

            for arr in (*mm_x.values(), *mm_y.values(), mm_h, mm_ti, mm_tl):
                arr.flush()
            del mm_x, mm_y, mm_h, mm_ti, mm_tl
            np.save(str(tmp_dir / "gt_ids.npy"), np.concatenate(gt_ids_list, axis=0).astype(np.int32))
            np.save(str(tmp_dir / "gt_mask.npy"), np.concatenate(gt_masks_list, axis=0).astype(np.float32))
            np.save(str(tmp_dir / "lm_head_w.npy"), lm_head_w_np)
            np.save(str(tmp_dir / "norm_w.npy"), norm_w_np)
            np.save(str(tmp_dir / "tok_pillar.npy"), labels_new.pillar)
            np.save(str(tmp_dir / "tok_level.npy"), labels_new.level)
            np.save(str(tmp_dir / "tok_category.npy"), labels_new.category)
            np.save(str(tmp_dir / "tok_reserve.npy"), labels_new.reserve)
            (tmp_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "fingerprint": expected_fp,
                        "norm_eps": float(norm_eps),
                        "has_final_norm": bool(has_final_norm),
                        "categories": labels_new.categories,
                        "token_seqs": token_seqs,
                        "corpus_stats": {"sequences": len(token_seqs), "tokens": T, **labels_new.counts()},
                    }
                )
            )
            if tcache_dir.exists():
                shutil.rmtree(tcache_dir)
            os.replace(str(tmp_dir), str(tcache_dir))
            del lm_head_w_np, norm_w_np, gt_ids_list, gt_masks_list
        finally:
            t_store.close()
            del t_model, t_moes, tok
            gc.collect()
            mx.clear_cache()
        tcache = _load_teacher_cache_dir(tcache_dir, expected_fp, comp_layer_ids)
        assert tcache is not None, f"Teacher cache at {tcache_dir} failed to reload"
        print(f"[Evo-Distill] Teacher cached ({tcache['h_final'].shape[0]:,} tokens) & unloaded in {time.perf_counter() - t0:.1f}s", flush=True)

    if gen3_capture_dir is not None:
        return {"cache": str(tcache_dir), "tokens": len(tcache["gt_ids"])}
    x_teacher_by_layer: dict[int, np.ndarray] = tcache["x"]
    y_teacher_by_layer: dict[int, np.ndarray] = tcache["y"]
    h_final_all = tcache["h_final"]
    top_ids_all = tcache["top_ids"]
    top_logits_all = tcache["top_logits"]
    gt_ids_all = tcache["gt_ids"]
    gt_mask_all = tcache["gt_mask"]
    labels: TokenLabels = tcache["labels"]
    norm_eps = tcache["norm_eps"]
    has_final_norm = tcache["has_final_norm"]
    token_seqs = tcache["token_seqs"]

    # Steps: full epochs (incl. final partial batch) over non-reserve tokens, split across curriculum phases
    phases = build_phase_plan(
        curriculum=cfg.curriculum,
        pillar_mix=cfg.pillar_mix,
        mixed_phase_mix=cfg.mixed_phase_mix,
        phase_fracs=cfg.curriculum_phase_fracs,
    )
    reconcile_phases = [CurriculumPhase("reconcile", 5, cfg.pillar_mix, True, 1.0)]
    epoch_tokens = int(np.sum(~labels.reserve))
    steps_per_layer = (
        int(cfg.steps_per_layer) if cfg.steps_per_layer > 0
        else auto_steps_per_layer(epoch_tokens, cfg.batch_size, cfg.epochs_per_layer)
    )
    realized = PillarMixSampler(labels, max_pillar_repeat=cfg.max_pillar_repeat).realized_shares(phases[-1])
    print(
        f"[Evo-Distill] Training tokens: {labels.counts()} | epoch={epoch_tokens:,} tokens | "
        f"{steps_per_layer} steps/layer x batch {cfg.batch_size} = {steps_per_layer * cfg.batch_size / max(epoch_tokens, 1):.2f} epochs | "
        f"pillar mix target={cfg.pillar_mix} realized={np.round(realized, 3).tolist()} (repeat cap {cfg.max_pillar_repeat:g}x) | "
        f"phases={[f'{p.name}:{p.frac:.2f}' for p in phases]}",
        flush=True,
    )

    # --- Phase 2: Load Single Resident 1+4 Student Model ---
    s_model, s_tok, s_store, s_moes, _ = load_nplus1_model(
        tgt_path, mode=target_bits, dense_bits=8, top_p=1.0, min_k=1, entropy_pruning=False, warmth_boost=0.0, zero_sync=False
    )
    try:
        configure_dynamic_slab(s_moes, s_store, max_um_gb=cfg.max_um_gb, model=s_model)
        s_container = s_model.model if (hasattr(s_model, "model") and hasattr(s_model.model, "layers")) else s_model
        comp_moes = [m for m in s_moes if m.layer_idx not in esc_set]
        comp_by_layer = {int(m.layer_idx): (idx, m) for idx, m in enumerate(comp_moes)}
        last_comp_lid = max(comp_by_layer.keys(), default=-1)
        encoder = EncoderRegistry.get(target_bits)
        eval_layout, _, _ = encoder.build_layout_and_header(len(comp_moes) * num_pillars, d_model, d_ff, tgt_path)

        base_pillars_by_layer: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for comp_idx, m in enumerate(comp_moes):
            slot_base = getattr(m, "slot_base", comp_idx * m.num_experts)
            lp = [dequantize_expert_slot(s_store, slot_base + p) for p in range(m.num_experts)]
            base_pillars_by_layer[int(m.layer_idx)] = (
                np.stack([t[0] for t in lp], axis=0).astype(np.float32),
                np.stack([t[1] for t in lp], axis=0).astype(np.float32),
                np.stack([t[2] for t in lp], axis=0).astype(np.float32),
            )

        lm_head_mx = mx.array(tcache["lm_head_w"], dtype=mx.float32)
        norm_w_mx = mx.array(tcache["norm_w"], dtype=mx.float32)
        tcache.pop("lm_head_w", None)
        tcache.pop("norm_w", None)

        # Capture closed-loop entry activations once on a concise balanced slice (first 32 sequences)
        cl_seqs = token_seqs[: min(32, len(token_seqs))]
        cl_entry_h: list[mx.array] = []
        cl_meta: list[list[tuple[tuple, dict]]] = []
        if cfg.closed_loop and cl_seqs:
            cl_entry_h, cl_meta = _capture_student_layer_entry(s_model, s_container, tuple(tuple(s) for s in cl_seqs))

        def _evaluate(genome_id: str, generation: int, mean_train_loss: float = 0.0) -> CandidateEval:
            """DeepEval 16-case suite + independent held-out P1 set on the currently loaded live model."""
            ev = evaluate_live_model_deepeval(
                s_model, s_tok, s_moes, candidate_id=genome_id, generation=generation, cfg=cfg, mean_train_loss=mean_train_loss
            )
            failing = set(failing_categories_from_eval(ev.per_case))
            if heldout_items:
                ho = evaluate_heldout_p1(s_model, s_tok, s_moes, heldout_items, cfg)
                ev.heldout_p1 = ho.score
                failing |= set(ho.failing_categories)
            ev.failing_categories = sorted(failing)
            return ev

        # Resume from existing ImmutableEliteArchive OR evaluate Generation 0 baseline
        start_gen = 1
        resumed = False
        if cfg.resume and (archive.archive_dir / "archive_manifest.json").exists():
            last_gen = archive.load_existing()
            if archive.best_global is not None and archive.best_global.eval_result is not None:
                resumed = True
                # Grow to the configured rank and re-express at the standard LoRA scale; both are lossless.
                init_genome = rescale_genome_lora(
                    resize_genome_lora_rank(archive.best_global.clone("resumed_elite", last_gen), cfg.lora_rank, seed=cfg.seed)
                )
                base_eval = archive.best_global.eval_result
                init_genome.eval_result = base_eval
                start_gen = max(1, last_gen + 1)
                if heldout_items and base_eval.heldout_p1 is None:
                    apply_genome_to_live_model(comp_moes, base_pillars_by_layer, init_genome, encoder, eval_layout)
                    ho = evaluate_heldout_p1(s_model, s_tok, s_moes, heldout_items, cfg)
                    base_eval.heldout_p1 = ho.score
                    base_eval.failing_categories = sorted(set(failing_categories_from_eval(base_eval.per_case)) | set(ho.failing_categories))
                print(
                    f"[Evo-Distill] Resumed from {archive.best_global_path} (last_gen={last_gen} -> starting Gen {start_gen}): "
                    f"fitness={base_eval.fitness:.3f} | pass={base_eval.overall_pass_rate:.1%} | heldout_P1={base_eval.heldout_p1} | "
                    f"best_pillars={archive.best_pillar_scores} | locked={sorted(archive.locked_pillars)}",
                    flush=True,
                )
        if not resumed:
            init_genome = _make_initial_genome_from_moes(comp_moes, lora_rank=cfg.lora_rank, d_ff=d_ff, candidate_id="baseline")
            base_eval = _evaluate("baseline", 0)
            init_genome.eval_result = base_eval
            archive.register(init_genome)
            print(
                f"[Evo-Distill] Gen 0 Baseline: fitness={base_eval.fitness:.3f} | pass={base_eval.overall_pass_rate:.1%} | "
                f"pillars={base_eval.pillar_scores} | heldout_P1={base_eval.heldout_p1} | failing={base_eval.failing_categories} | "
                f"locked={sorted(archive.locked_pillars)} | genome={init_genome.total_mb():.1f} MB",
                flush=True,
            )

        best_heldout = float(base_eval.heldout_p1) if base_eval.heldout_p1 is not None else -1.0
        # Keep the best held-out P1 ever measured (it may belong to a candidate that was not saved as an elite),
        # so only a genuinely better candidate counts as held-out progress.
        for rec_score in (archive.best_heldout_p1, cfg.heldout_p1_record):
            if rec_score is not None and float(rec_score) > best_heldout:
                best_heldout = float(rec_score)
        if best_heldout >= 0.0:
            archive.note_heldout(best_heldout)
            print(f"[Evo-Distill] Held-out P1 record to beat: {best_heldout:.3f}", flush=True)
        start_elite_path = archive.best_global_path
        failing_cats: list[str] = list(base_eval.failing_categories)

        def _quick_check(genome: CandidateGenome, n_done: int, n_total: int) -> bool:
            """Hot-swap the partially trained candidate in and score the quick subset. True = severe regression."""
            ref_ev = archive.best_global.eval_result if (archive.best_global and archive.best_global.eval_result) else base_eval
            cases = [c for c in cfg.quick_val_cases if c in ref_ev.per_case]
            if not cases:
                return False
            t_q = time.perf_counter()
            apply_genome_to_live_model(comp_moes, base_pillars_by_layer, genome, encoder, eval_layout)
            q = evaluate_live_model_deepeval(
                s_model, s_tok, s_moes, candidate_id=genome.candidate_id, generation=genome.generation, cfg=cfg, case_ids=cases
            )
            bad, ref_m, got_m = quick_validation_regressed(ref_ev.per_case, q.per_case, cases, cfg.quick_val_max_drop)
            lost = [c for c in cases if float(q.per_case.get(c, 0.0)) < float(ref_ev.per_case[c]) - 1e-6]
            print(
                f"    [{genome.candidate_id}] quick check after {n_done}/{n_total} layers: {got_m:.2f} vs elite {ref_m:.2f} "
                f"on {len(cases)} cases (max drop {cfg.quick_val_max_drop:.2f}) | lost={lost or '-'} | "
                f"{time.perf_counter() - t_q:.0f}s" + (" -> SEVERE REGRESSION, rolling back" if bad else " -> ok"),
                flush=True,
            )
            return bad

        def _p1_signal() -> float:
            if heldout_items:
                return best_heldout
            return float(archive.best_pillar_scores.get(1, 0.0))

        def _build_dm(m: Any, ld: LayerDelta, bp_mx: tuple[mx.array, mx.array, mx.array]) -> _Differentiable4P1MoE:
            dm = _Differentiable4P1MoE(
                m, bp_mx[0], bp_mx[1], bp_mx[2],
                lora_rank=cfg.lora_rank,
                shared_lora_rank=0,
                knowledge_first=bool(kf_cfg.get("enabled", True)),
                knowledge_first_token=bool(kf_cfg.get("first_token_only", False)),
                quant_bits=target_bits,
                adaptive_k=bool(kf_cfg.get("adaptive_k", True)),
                coord_top_p=float(kf_cfg.get("coord_top_p", 0.85)),
                coord_min_k=int(kf_cfg.get("coord_min_k", 1)),
                coord_max_k=int(kf_cfg.get("coord_max_k", num_pillars)),
                interlinked=bool(kf_cfg.get("interlinked", True)),
                factorial_routing=bool(kf_cfg.get("factorial_routing", True)),
                independent_pillars=bool(kf_cfg.get("independent_pillars", True)),
                max_loops=int(kf_cfg.get("max_loops", 3)),
                loop_threshold=float(kf_cfg.get("loop_threshold", 0.75)),
                loop_tol=float(kf_cfg.get("loop_tol", 0.05)),
            )
            # The genome's LoRA scale is the single source of truth, so training, live eval and export
            # all apply exactly the same `lora_scale * B @ A` delta.
            dm.pillar_lora_scale = float(ld.lora_scale)
            dm.wg_lora_a = mx.array(ld.wg_a, dtype=mx.float32)
            dm.wg_lora_b = mx.array(ld.wg_b, dtype=mx.float32)
            dm.wu_lora_a = mx.array(ld.wu_a, dtype=mx.float32)
            dm.wu_lora_b = mx.array(ld.wu_b, dtype=mx.float32)
            dm.wd_lora_a = mx.array(ld.wd_a, dtype=mx.float32)
            dm.wd_lora_b = mx.array(ld.wd_b, dtype=mx.float32)
            dm.pillar_scale = mx.array(ld.pillar_scale, dtype=mx.float32)
            dm.gate.weight = mx.array(ld.gate_weight, dtype=mx.float32)
            if ld.shared_expert_gate_weight is not None and dm.shared_expert_gate is not None:
                dm.shared_expert_gate.weight = mx.array(ld.shared_expert_gate_weight, dtype=mx.float32)
            if dm.interlinked and ld.pillar_link is not None:
                dm.pillar_link = mx.array(ld.pillar_link, dtype=mx.float32)
                if ld.loop_scales is not None:
                    dm.loop_scales = mx.array(ld.loop_scales, dtype=mx.float32)
                if ld.loop_feedback is not None:
                    dm.loop_feedback = mx.array(ld.loop_feedback, dtype=mx.float32)
            if dm.factorial_routing and ld.perm_gate_weight is not None and dm.perm_gate is not None:
                dm.perm_gate.weight = mx.array(ld.perm_gate_weight, dtype=mx.float32)
                if ld.link_mix_gate_weight is not None and dm.link_mix_gate is not None:
                    dm.link_mix_gate.weight = mx.array(ld.link_mix_gate_weight, dtype=mx.float32)
                if ld.perm_rank_logits is not None:
                    dm.perm_rank_logits = mx.array(ld.perm_rank_logits, dtype=mx.float32)
                if ld.indep_gate_logits is not None:
                    dm.indep_gate_logits = mx.array(ld.indep_gate_logits, dtype=mx.float32)
                if ld.factorial_strength is not None:
                    dm.factorial_strength = mx.array(ld.factorial_strength, dtype=mx.float32)
            return dm

        def _genome_layer_predictions(
            genome: CandidateGenome, m: Any, lid: int, x_in: np.ndarray, bp_mx: tuple[mx.array, mx.array, mx.array]
        ) -> tuple[np.ndarray, np.ndarray]:
            """Forward-only `(y_hat, top-K highway logits)` of another genome's layer (peer / elite target)."""
            pdm = _build_dm(m, genome.layers[lid], bp_mx)
            out = _compute_layer_prediction_cache(
                pdm, x_in, y_teacher_by_layer[lid], h_final_all, top_ids_all, lm_head_mx, norm_w_mx, norm_eps,
                apply_final_norm=has_final_norm,
            )
            del pdm
            return out

        def _train_candidate_closed_loop(
            genome: CandidateGenome,
            *,
            gen_cfg: EvoDistillConfig,
            sampler: PillarMixSampler,
            phase_plan: Sequence[CurriculumPhase],
            n_steps: int,
            peer_pool: Sequence[tuple[str, float, CandidateGenome]],
            elite: CandidateGenome | None,
            router_only: bool = False,
            rng_seed: int = 42,
            quick_check: Callable[[CandidateGenome, int, int], bool] | None = None,
        ) -> tuple[float, dict[str, float], int | None]:
            """Train every compressed layer of `genome` in place. Returns `(mean_loss, grad_shares, rolled_back_at)`.

            `rolled_back_at` is the number of layers trained when a quick check found a severe regression;
            the genome's layers are then restored to their pre-training state. None = trained to completion.
            """
            student_h = [mx.array(h) for h in cl_entry_h] if (cfg.closed_loop and cl_entry_h) else []
            has_seen_comp = False
            # Progressive freezing: frozen layers carry the elite's weights, whatever crossover/mutation did.
            frozen_lids = [lid for lid in comp_layer_ids if layer_lr_scale(lid, cfg.layer_lr_scales) <= 0.0]
            if frozen_lids:
                freeze_layers_from_elite(genome, archive.best_global, frozen_lids, seed=rng_seed)
            n_trainable = len(comp_layer_ids) - len(frozen_lids)
            qv_every = int(cfg.quick_val_every_layers) if quick_check is not None else 0
            pre_train = {lid: genome.layers[lid].clone() for lid in comp_layer_ids} if qv_every > 0 else {}
            n_trained = 0
            fin_losses: list[float] = []
            grad_sums: dict[str, float] = {}
            grad_n = 0

            # Confidence-weighted peers (only stronger peers teach; none at all in the foundation stage)
            peers = [(cid, fit, g) for cid, fit, g in peer_pool if cid != genome.candidate_id]
            self_fit = genome.eval_result.fitness if genome.eval_result else (base_eval.fitness * 0.95)
            pw_peers = (
                compute_confidence_peer_weights([fit for _c, fit, _g in peers], self_fit, temperature=cfg.peer_confidence_temp)
                if gen_cfg.beta_peers > 0.0
                else np.zeros((len(peers),), dtype=np.float32)
            )
            use_peers = pw_peers.size > 0 and float(np.sum(pw_peers)) > 0.5
            use_elite = elite is not None and gen_cfg.gamma_elite > 0.0

            # Focus extra router-weighted emphasis if this candidate specializes on a specific weak pillar
            pw_list = list(cfg.pillar_loss_weights)
            if genome.focus_pillar is not None and 0 <= genome.focus_pillar < len(pw_list):
                pw_list[genome.focus_pillar] = pw_list[genome.focus_pillar] * 1.5

            iter_lids = list(range(len(s_container.layers))) if student_h else comp_layer_ids
            for lid in iter_lids:
                entry = comp_by_layer.get(lid)
                if entry is None:
                    if student_h and lid < last_comp_lid:
                        raw_lyr = getattr(s_container.layers[lid], "inner", s_container.layers[lid])
                        for si in range(len(student_h)):
                            a, kw = cl_meta[si][lid]
                            student_h[si] = raw_lyr(student_h[si], *a, **kw)
                            mx.eval(student_h[si])
                    continue

                _cidx, m = entry
                ld = genome.layers[lid]
                bp = base_pillars_by_layer[lid]
                bp_mx = (mx.array(bp[0], dtype=mx.float32), mx.array(bp[1], dtype=mx.float32), mx.array(bp[2], dtype=mx.float32))
                dm = _build_dm(m, ld, bp_mx)
                t_layer = time.perf_counter()
                lr_scale = layer_lr_scale(lid, cfg.layer_lr_scales)

                if lr_scale <= 0.0:
                    # Frozen: no training, but the closed-loop student state still flows through its (elite) delta.
                    if student_h and lid < last_comp_lid:
                        raw_lyr = getattr(s_container.layers[lid], "inner", s_container.layers[lid])
                        orig_m = raw_lyr.mlp
                        raw_lyr.mlp = dm
                        try:
                            for si in range(len(student_h)):
                                a, kw = cl_meta[si][lid]
                                student_h[si] = raw_lyr(student_h[si], *a, **kw)
                                mx.eval(student_h[si])
                        finally:
                            raw_lyr.mlp = orig_m
                    has_seen_comp = True
                    print(
                        f"    [{genome.candidate_id}] layer {lid} ({comp_layer_ids.index(lid) + 1}/{len(comp_layer_ids)}) "
                        f"frozen (elite weights) | {time.perf_counter() - t_layer:.0f}s",
                        flush=True,
                    )
                    del dm, bp_mx
                    mx.clear_cache()
                    continue

                x_t = x_teacher_by_layer[lid]
                y_t = y_teacher_by_layer[lid]
                x_tr: np.ndarray = x_t
                x_anc: np.ndarray | None = None
                if student_h and has_seen_comp:
                    raw_lyr = getattr(s_container.layers[lid], "inner", s_container.layers[lid])
                    orig_m = raw_lyr.mlp
                    x_sb: list[np.ndarray] = []
                    raw_lyr.mlp = _MLPInputOnlyCapture(x_sb, max_per_prompt=cfg.max_tokens_per_sample)
                    try:
                        for si in range(len(student_h)):
                            a, kw = cl_meta[si][lid]
                            _ = raw_lyr(student_h[si], *a, **kw)
                    finally:
                        raw_lyr.mlp = orig_m
                    if x_sb:
                        x_stud = np.concatenate(x_sb, axis=0)
                        n_s = min(len(x_stud), len(x_t))
                        if n_s >= 64:
                            x_tr = np.array(x_t, copy=True)
                            x_tr[:n_s] = x_stud[:n_s]
                            x_anc = x_t

                peer_y_np: np.ndarray | None = None
                peer_z_np: np.ndarray | None = None
                if use_peers:
                    py_acc = np.zeros(y_t.shape, dtype=np.float32)
                    pz_acc = np.zeros(top_logits_all.shape, dtype=np.float32)
                    for idx_p, (_cid, _fit, pg) in enumerate(peers):
                        w_p = float(pw_peers[idx_p])
                        if w_p > 1e-6 and lid in pg.layers:
                            py_i, pz_i = _genome_layer_predictions(pg, m, lid, x_tr, bp_mx)
                            py_acc += w_p * py_i.astype(np.float32)
                            pz_acc += w_p * pz_i.astype(np.float32)
                    peer_y_np, peer_z_np = py_acc.astype(np.float16), pz_acc.astype(np.float16)
                    del py_acc, pz_acc

                el_y_np: np.ndarray | None = None
                el_z_np: np.ndarray | None = None
                if use_elite and elite is not None and lid in elite.layers:
                    el_y_np, el_z_np = _genome_layer_predictions(elite, m, lid, x_tr, bp_mx)

                plan = sampler.batch_plan(phase_plan, n_steps, cfg.batch_size, np.random.default_rng(rng_seed * 1009 + lid))
                g_out: dict[str, float] | None = {} if cfg.log_grad_contributions else None
                l0, l1, _y, _z = _train_single_layer_evo(
                    dm, x_tr, y_t, h_final_all, top_ids_all, top_logits_all, gt_ids_all, gt_mask_all,
                    lm_head_mx, norm_w_mx, norm_eps,
                    cfg=gen_cfg,
                    lr=cfg.lr * genome.lr_mult * lr_scale,
                    steps=n_steps,
                    temperature=cfg.temperature * genome.temp_mult,
                    locked_pillars=frozenset(archive.locked_pillars),
                    pillar_loss_weights=pw_list,
                    apply_final_norm=has_final_norm,
                    x_teacher_anchor=x_anc,
                    peer_y=peer_y_np,
                    peer_logits=peer_z_np,
                    elite_y=el_y_np,
                    elite_logits=el_z_np,
                    router_only=router_only,
                    seed=rng_seed,
                    batch_plan=plan,
                    return_cache=False,
                    grad_contrib_out=g_out,
                )
                fin_losses.append(l1)
                print(
                    f"    [{genome.candidate_id}] layer {lid} ({comp_layer_ids.index(lid) + 1}/{len(comp_layer_ids)}) "
                    f"loss {l0:.4f} -> {l1:.4f} | {len(plan)} steps in {time.perf_counter() - t_layer:.0f}s"
                    + (f" | lr x{lr_scale:g}" if lr_scale != 1.0 else "")
                    + f"{_fmt_grads(g_out or {})}",
                    flush=True,
                )
                if g_out:
                    for k, v in g_out.items():
                        grad_sums[k] = grad_sums.get(k, 0.0) + v
                    grad_n += 1
                del peer_y_np, peer_z_np, el_y_np, el_z_np

                _write_dm_into_layer_delta(dm, ld)

                if student_h and lid < last_comp_lid:
                    raw_lyr = getattr(s_container.layers[lid], "inner", s_container.layers[lid])
                    orig_m = raw_lyr.mlp
                    raw_lyr.mlp = dm
                    try:
                        for si in range(len(student_h)):
                            a, kw = cl_meta[si][lid]
                            student_h[si] = raw_lyr(student_h[si], *a, **kw)
                            mx.eval(student_h[si])
                    finally:
                        raw_lyr.mlp = orig_m
                has_seen_comp = True
                del dm, bp_mx, x_tr
                mx.clear_cache()

                n_trained += 1
                # The final layer is covered by the full evaluation that follows training. Frozen layers do not
                # count: they cannot change the candidate, so checking after them would only repeat the last check.
                if qv_every > 0 and n_trained % qv_every == 0 and n_trained < n_trainable:
                    assert quick_check is not None
                    if quick_check(genome, n_trained, n_trainable):
                        for r_lid, r_ld in pre_train.items():
                            genome.layers[r_lid] = r_ld
                        mx.clear_cache()
                        grad_mean = {k: v / max(grad_n, 1) for k, v in grad_sums.items()}
                        return (float(np.mean(fin_losses)) if fin_losses else 0.0), grad_mean, n_trained

            grad_mean = {k: v / max(grad_n, 1) for k, v in grad_sums.items()}
            return (float(np.mean(fin_losses)) if fin_losses else 0.0), grad_mean, None

        def _fmt_grads(g: dict[str, float]) -> str:
            if not g:
                return ""
            shares = {k: v for k, v in g.items() if not k.startswith("boost:")}
            boosts = {k[6:]: v for k, v in g.items() if k.startswith("boost:")}
            tot = sum(shares.values()) or 1.0
            out = " | grad%: " + " ".join(f"{k}={100.0 * v / tot:.0f}" for k, v in shares.items())
            if boosts:
                out += " | boost: " + " ".join(f"{k}=x{v:.2g}" for k, v in boosts.items())
            return out

        # --- Phase 3: Multi-Generation Population Evolution ---
        rng = np.random.default_rng(cfg.seed)
        lr_mults = [0.75, 1.0, 1.35, 0.9, 1.2, 0.6, 1.5, 1.0]
        temp_mults = [1.0, 0.85, 1.15, 1.0, 0.9, 1.25, 0.8, 1.1]

        population: list[CandidateGenome] = []
        for idx in range(cfg.population_size):
            g0 = init_genome.clone(f"g{start_gen}_s{idx + 1}", start_gen)
            g0.lr_mult = lr_mults[idx % len(lr_mults)]
            g0.temp_mult = temp_mults[idx % len(temp_mults)]
            # Focus half the population on the weakest unlocked pillar (e.g. P1 code_math)
            weak_unlocked = [p for p in range(num_pillars) if p not in archive.locked_pillars]
            if weak_unlocked:
                weak_unlocked.sort(key=lambda p: archive.best_pillar_scores.get(p, 0.0))
                g0.focus_pillar = weak_unlocked[idx % len(weak_unlocked)]
            if idx > 0:
                g0 = mutate_genome(g0, rng=rng, mutation_scale=cfg.mutation_scale, locked_pillars=frozenset(archive.locked_pillars))
            population.append(g0)

        generations_history: list[dict[str, Any]] = []
        no_improve_gens = 0
        peer_pool: list[tuple[str, float, CandidateGenome]] = []

        for gen in range(start_gen, start_gen + cfg.max_generations):
            if cfg.staged_sources:
                stage = "foundation" if _p1_signal() < cfg.foundation_exit_p1 else "advanced"
            else:
                stage = "static"
            gen_cfg = stage_config(cfg, stage)
            sampler = PillarMixSampler(
                labels, failing_categories=failing_cats, failure_boost=cfg.failure_boost, max_pillar_repeat=cfg.max_pillar_repeat
            )
            # A trained elite (never the untrained Gen-0 baseline) teaches; peers come from the previous generation.
            elite = archive.best_global if (archive.best_global is not None and archive.best_global.generation > 0) else None
            print(
                f"\n=== Generation {gen}/{start_gen + cfg.max_generations - 1} (N={len(population)}, locked={sorted(archive.locked_pillars)}) "
                f"stage={stage} sources(T/P/E/GT)=({gen_cfg.alpha_teacher:.2f}/{gen_cfg.beta_peers:.2f}/{gen_cfg.gamma_elite:.2f}/{gen_cfg.delta_ground_truth:.2f}) "
                f"P1 signal={_p1_signal():.3f} | remediating={failing_cats or '-'} ===",
                flush=True,
            )
            gen_improved = False
            heldout_improved = False
            next_peer_pool: list[tuple[str, float, CandidateGenome]] = []
            gen_grads: dict[str, dict[str, float]] = {}
            rolled_back: dict[str, int] = {}

            for c_idx, cand in enumerate(population):
                t_c = time.perf_counter()
                cand.eval_result = None  # a clone carries its parent's eval until it is re-evaluated
                mean_loss, grads, rb_at = _train_candidate_closed_loop(
                    cand, gen_cfg=gen_cfg, sampler=sampler, phase_plan=phases, n_steps=steps_per_layer,
                    peer_pool=peer_pool, elite=elite, rng_seed=cfg.seed + gen * 100 + c_idx,
                    quick_check=_quick_check if cfg.quick_val_every_layers > 0 else None,
                )
                gen_grads[cand.candidate_id] = grads
                if rb_at is not None:
                    rolled_back[cand.candidate_id] = rb_at
                    print(
                        f"  [{cand.candidate_id}] ROLLED BACK after {rb_at} trained layers "
                        f"(loss={mean_loss:.4f} | {time.perf_counter() - t_c:.1f}s){_fmt_grads(grads)} -- not evaluated, not registered",
                        flush=True,
                    )
                    continue
                apply_genome_to_live_model(comp_moes, base_pillars_by_layer, cand, encoder, eval_layout)
                ev = _evaluate(cand.candidate_id, gen, mean_loss)
                cand.eval_result = ev
                improved_global, newly_locked = archive.register(cand)
                next_peer_pool.append((cand.candidate_id, ev.fitness, cand))
                if improved_global:
                    gen_improved = True
                if ev.heldout_p1 is not None and ev.heldout_p1 > best_heldout + 1e-6:
                    best_heldout = float(ev.heldout_p1)
                    heldout_improved = True
                    archive.note_heldout(best_heldout)
                print(
                    f"  [{cand.candidate_id}] fit={ev.fitness:.3f} | pass={ev.overall_pass_rate:.1%} | "
                    f"P0={ev.pillar_scores.get(0,0):.2f} P1={ev.pillar_scores.get(1,0):.2f} "
                    f"P2={ev.pillar_scores.get(2,0):.2f} P3={ev.pillar_scores.get(3,0):.2f} | "
                    f"heldout_P1={ev.heldout_p1 if ev.heldout_p1 is not None else float('nan'):.3f} | "
                    f"loss={mean_loss:.4f} | {time.perf_counter() - t_c:.1f}s"
                    + _fmt_grads(grads)
                    + (" [NEW ELITE]" if improved_global else "")
                    + (f" [LOCKED {newly_locked}]" if newly_locked else ""),
                    flush=True,
                )

            peer_pool = next_peer_pool

            # Try assembling composite Best P0 + Best P1 + Best P2 + Best P3 if different candidates lead different pillars
            if archive.best_global is not None and len({g.candidate_id for g in archive.best_by_pillar.values()}) > 1:
                comp_genome = compose_best_pillars_genome(
                    archive.best_global, archive.best_by_pillar, child_id=f"g{gen}_composite", generation=gen
                )
                comp_loss, _cg, _rb = _train_candidate_closed_loop(
                    comp_genome, gen_cfg=gen_cfg, sampler=sampler, phase_plan=reconcile_phases,
                    n_steps=cfg.reconcile_composite_steps, peer_pool=(), elite=None,
                    router_only=True, rng_seed=cfg.seed + gen * 999,
                )
                apply_genome_to_live_model(comp_moes, base_pillars_by_layer, comp_genome, encoder, eval_layout)
                comp_ev = _evaluate(comp_genome.candidate_id, gen, comp_loss)
                comp_genome.eval_result = comp_ev
                comp_improved, comp_locked = archive.register(comp_genome)
                if comp_improved:
                    gen_improved = True
                    peer_pool.append((comp_genome.candidate_id, comp_ev.fitness, comp_genome))
                if comp_ev.heldout_p1 is not None and comp_ev.heldout_p1 > best_heldout + 1e-6:
                    best_heldout = float(comp_ev.heldout_p1)
                    heldout_improved = True
                    archive.note_heldout(best_heldout)
                print(
                    f"  [{comp_genome.candidate_id}] fit={comp_ev.fitness:.3f} | pass={comp_ev.overall_pass_rate:.1%} | "
                    f"P0={comp_ev.pillar_scores.get(0,0):.2f} P1={comp_ev.pillar_scores.get(1,0):.2f} "
                    f"P2={comp_ev.pillar_scores.get(2,0):.2f} P3={comp_ev.pillar_scores.get(3,0):.2f} | "
                    f"heldout_P1={comp_ev.heldout_p1 if comp_ev.heldout_p1 is not None else float('nan'):.3f}"
                    + (" [COMPOSITE ELITE!]" if comp_improved else ""),
                    flush=True,
                )

            ranked = sorted(population, key=lambda g: g.eval_result.fitness if g.eval_result else -1.0, reverse=True)
            evaluated = [g for g in ranked if g.eval_result is not None]
            # Failure-based retraining: next generation boosts (and unlocks reserve examples for) what the best student failed
            if evaluated:
                failing_cats = list(evaluated[0].eval_result.failing_categories)
            generations_history.append(
                {
                    "generation": gen,
                    "stage": stage,
                    "best_candidate": ranked[0].eval_result.to_dict() if ranked[0].eval_result else None,
                    "archive_best_fitness": archive.best_global.eval_result.fitness if (archive.best_global and archive.best_global.eval_result) else 0.0,
                    "best_heldout_p1": best_heldout if heldout_items else None,
                    "locked_pillars": sorted(archive.locked_pillars),
                    "next_remediation": failing_cats,
                    "grad_contributions": gen_grads,
                    "rolled_back": rolled_back,
                }
            )

            if archive.all_targets_met():
                print(f"[Evo-Distill] All 4 pillar targets met at Generation {gen}! Stopping early.", flush=True)
                break
            if gen_improved or heldout_improved:
                no_improve_gens = 0
            else:
                no_improve_gens += 1
                if no_improve_gens >= cfg.patience:
                    print(
                        f"[Evo-Distill] Early stopping: no improvement in fitness or held-out P1 for {cfg.patience} generations.",
                        flush=True,
                    )
                    break

            # Seed next generation via Elitism + QR-SVD Crossover + Mutation
            if gen < start_gen + cfg.max_generations - 1:
                # Rolled-back candidates were never evaluated: breed only from the elite and evaluated students.
                p_best1 = archive.best_global or (evaluated[0] if evaluated else ranked[0])
                others = [g for g in evaluated if g.candidate_id != p_best1.candidate_id]
                p_best2 = others[0] if others else p_best1
                next_pop: list[CandidateGenome] = []
                weak_unlocked = [p for p in range(num_pillars) if p not in archive.locked_pillars]
                weak_unlocked.sort(key=lambda p: archive.best_pillar_scores.get(p, 0.0))

                for idx in range(cfg.population_size):
                    cid = f"g{gen + 1}_s{idx + 1}"
                    if idx == 0:
                        # Direct refinement of best elite
                        child = p_best1.clone(cid, gen + 1)
                    elif idx == 1:
                        # QR-SVD crossover of top-2 students
                        child = crossover_genomes(
                            p_best1, p_best2, child_id=cid, generation=gen + 1, lam=0.65,
                            locked_pillars=frozenset(archive.locked_pillars),
                        )
                    else:
                        lam = float(rng.uniform(0.35, 0.70))
                        child = crossover_genomes(
                            p_best1, p_best2, child_id=cid, generation=gen + 1, lam=lam,
                            locked_pillars=frozenset(archive.locked_pillars),
                        )
                        child = mutate_genome(
                            child, rng=rng, mutation_scale=cfg.mutation_scale,
                            locked_pillars=frozenset(archive.locked_pillars),
                        )
                    child.lr_mult = lr_mults[idx % len(lr_mults)] * (0.92 ** gen)
                    child.temp_mult = temp_mults[idx % len(temp_mults)]
                    child.focus_pillar = weak_unlocked[idx % len(weak_unlocked)] if weak_unlocked else None
                    next_pop.append(child)
                population = next_pop

        # --- Phase 4: Export Winning Elite Permanently to 1+4 Checkpoint ---
        winner = archive.best_global or init_genome
        winner_ev = winner.eval_result or base_eval
        s_store.close()
        del s_model, s_tok, lm_head_mx, norm_w_mx
        gc.collect()
        mx.clear_cache()

        new_elite = archive.best_global is not None and archive.best_global_path != start_elite_path
        do_export = cfg.export_policy == "always" or (cfg.export_policy == "if_improved" and new_elite)
        if do_export:
            _export_genome_to_checkpoint(
                tgt_path, comp_moes, base_pillars_by_layer, winner,
                target_bits=target_bits, d_model=d_model, d_ff=d_ff,
            )
            archive.mark_exported(archive.best_global_path, tgt_path)
            print(f"[Evo-Distill] Exported {winner.candidate_id} into {tgt_path} (archive marked as exported)", flush=True)
        else:
            why = "export_policy=never" if cfg.export_policy == "never" else "no new elite qualified this run"
            print(f"[Evo-Distill] Checkpoint left unchanged ({why}); protected elite stays {archive.best_global_path}", flush=True)
    finally:
        s_store.close()
        mx.clear_cache()

    if not cfg.cache_teacher and tcache_dir.exists():
        del tcache, x_teacher_by_layer, y_teacher_by_layer, h_final_all, top_ids_all, top_logits_all
        gc.collect()
        shutil.rmtree(tcache_dir, ignore_errors=True)

    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "winner_id": winner.candidate_id,
        "winner_eval": winner_ev.to_dict(),
        "exported_to_checkpoint": do_export,
        "best_heldout_p1": best_heldout if heldout_items else None,
        "locked_pillars": sorted(archive.locked_pillars),
        "archive_dir": str(archive.archive_dir),
        "steps_per_layer": steps_per_layer,
        "epoch_tokens": epoch_tokens,
        "training_tokens": labels.counts(),
        "decontaminated_base_examples": n_decontam,
        "generations_run": len(generations_history),
        "history": generations_history,
        "elapsed_s": elapsed,
    }
    print(
        f"\n[Evo-Distill Complete] winner={winner.candidate_id} | fit={winner_ev.fitness:.3f} | "
        f"pass={winner_ev.overall_pass_rate:.1%} | pillars={winner_ev.pillar_scores} | "
        f"heldout_P1={winner_ev.heldout_p1} | locked={sorted(archive.locked_pillars)} | elapsed={elapsed:.1f}s",
        flush=True,
    )
    return summary
