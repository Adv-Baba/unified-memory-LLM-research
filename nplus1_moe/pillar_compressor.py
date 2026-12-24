"""Steps 2-4 of 256 -> 4 + 1 MoE Compression for `nplus1-moe`.

End-to-end pipeline turning a 256-expert `nplus1-moe` checkpoint into a runnable 4 + 1
(4 specialized pillar experts + 1 always-active Knowledge Pillar) checkpoint that sits
100% resident in Apple Silicon Unified Memory (zero SSD misses, zero speculative rollbacks):

  Step 1 (`knowledge_pillar.py`):
    Form the always-active +1 Knowledge Pillar (keep existing `shared_expert` or synthesize
    from broadly activated routed experts).
  Step 2 (`CoActivationClusterer`):
    Run domain-split calibration prompts across the 4 target pillars (Reasoning/Logic,
    Code/Math, World/Domain Facts, Language/Synthesis), cluster ACTIVE experts first by
    domain activation + co-activation profile (guaranteeing zero dead/0-mass pillars),
    then assign any cold experts by router-vector cosine similarity.
  Step 3 (`FrequencyWeightedMerger`):
    Merge each cluster's top-M dominant experts into 1 pillar expert using frequency-weighted
    averaging with neuron permutation alignment AND Frobenius norm restoration (preventing
    the SwiGLU variance collapse caused by averaging many uncorrelated experts), plus optional
    wider intermediate dimension (`pillar_intermediate_size`).
  Step 4 (`collapse_router_gate` + `calibrate_4plus1_routers_kl`):
    Collapse each layer's `(256, hidden_dim)` router gate into `(4, hidden_dim)` initialized
    from frequency-weighted cluster centroids, assemble a drop-in `nplus1-moe` checkpoint,
    and optionally run a 100%-differentiable layer-local MLX distillation pass (immune to
    attention/GatedDeltaNet CustomKernel VJP limits) updating each layer's 4-way router,
    per-pillar output scales, and lightweight LoRA adapters on the +1 Knowledge Pillar
    (folded back cleanly into the saved weights).
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import struct
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from .converters.encoders import EncoderRegistry
from .gemma_repair import (
    DEFAULT_GEMMA_TEACHER_MODEL,
    WEAK_POINT_REPAIR_PROMPTS,
    GemmaRepairConfig,
    PillarDonorSpec,
    fetch_gemma_layer_safetensors,
    generate_gemma_weak_point_traces,
    load_gemma_mlp_weights,
    load_pillar_donor_weights,
    project_gemma_mlp_to_pillar_basis,
    splice_gemma_residual_into_dead_neurons,
    splice_per_pillar_donors_into_dead_neurons,
)
from .moe_runtime import build_factorial_basis
from .knowledge_pillar import (
    KnowledgePillarBuilder,
    KnowledgePillarConfig,
    dequantize_expert_slot,
    inspect_shared_experts,
    open_expert_store,
    subtract_pillar_subspace,
)

PILLAR_NAMES: tuple[str, ...] = (
    "reasoning_logic",     # P0: Analytical deduction & structured logic
    "code_math",           # P1: Arithmetic, mathematics, code & algorithms
    "memory_vision",       # P2: Live session memory + subconscious visual memory seed (highly trained)
    "philosophy_emotion",  # P3: Philosophy with emotion, empathy & ethics (highly trained)
)

DEFAULT_PILLAR_CALIBRATION_PROMPTS: dict[str, tuple[str, ...]] = {
    "reasoning_logic": (
        "All bloops are razzies. All razzies are lazzies. Are all bloops definitely lazzies? Explain step by step.",
        "Three boxes are labeled Apples, Oranges, and Mixed, but every label is wrong. How can you relabel all three by picking one fruit?",
        "If it takes 5 machines 5 minutes to make 5 widgets, how long does it take 100 machines to make 100 widgets? Show the reasoning.",
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Explain carefully.",
        "Solve step by step: 2x + 7 = 19, and verify the answer by substituting x back into the equation.",
    ),
    "code_math": (
        "Write a Python function to find the longest increasing subsequence in O(n log n) time and explain its complexity.",
        "Solve the recurrence T(n) = 2T(n/2) + n log n and prove the asymptotic bound.",
        "Implement a thread-safe LRU cache in Python with O(1) get and put operations.",
        "Write a concise 5-line Python function to check if a string is a palindrome, ignoring case and non-alphanumeric characters.",
        "Compute 13 * 27, 17 * 24, and 48 + 37 step by step using place-value decomposition and double-check each product.",
    ),
    # P2 (Highly Trained): Live Session Memory + Subconscious Visual Memory Seed
    "memory_vision": (
        "Recall from this live session that the user prefers concise visual summaries, lives in Bengaluru, and is building a 1+4 unified-memory engine. Synthesize a session memory snapshot with key entities and context anchors.",
        "Imagine a subconscious visual memory seed for a quiet dawn over a misty blue mountain lake with warm golden reflections and a lone cedar cabin. Output scene motifs, color palette, lighting mood, and composition ready for an image block.",
        "Extract order details from this live session into ONLY raw JSON {\"order_id\": string, \"items\": [{\"name\": string, \"qty\": integer}], \"expedited\": boolean, \"notes\": string | null}: 'Cancel half of order #9941-B: send 2 thermal pads and 1 heatsink bracket. No rush on shipping, leave it by the side gate.'",
        "Clean up this raw OCR receipt and extract ONLY raw JSON (vendor, date YYYY-MM-DD, total_amount float): TH3 C0FF3E LABS - BENGALURU // Dt: 14/O2/2O26 // 2x Espres5o @ 180.00 = 360.00 // 1x Cro1ssant @ 145.50 = 145.50 // Tax (5%): 25.28 // T0TAL PAID: 530.78 INR",
        "Turn this fleeting memory into a structured subconscious visual seed: rain tapping on a glass window at dusk, warm amber desk lamp illuminating an open notebook, and a steaming cup of spiced tea.",
        "Connect three earlier session facts — a deadline on Friday, a 4 GB memory constraint, and a preference for calm minimalist visuals — into a concise working-memory recall.",
        "Describe the spatial layout, foreground/background depth, textures, and lighting of an ancient library lit by shafts of dusty afternoon sunlight so an image block can reconstruct the memory faithfully.",
    ),
    # P3 (Highly Trained): Philosophy with Emotion, Empathy & Human Meaning
    "philosophy_emotion": (
        "Reflect with warmth and philosophical depth on why humans feel both grief and gratitude when a meaningful chapter of life comes to an end.",
        "Compare Stoic equanimity and Buddhist compassion when facing personal failure: how can someone honor their genuine emotional pain without being consumed by it?",
        "A friend feels exhausted and invisible after months of quiet effort that nobody noticed. Write a deeply empathetic, grounded response that validates their feeling and restores quiet purpose.",
        "What does it mean to have genuine curiosity and wonder in an age of rapid automation? Explore the emotional and philosophical value of asking questions that have no quick answer.",
        "Explore the paradox of memory and identity: if our memories slowly reshape themselves through emotion over time, what keeps a person the same self across decades?",
        "Explain the ethical difference between kindness rooted in genuine empathy and politeness performed out of obligation, using a vivid human example.",
        "Write a contemplative reflection on solitude versus loneliness, capturing the subtle emotional shift that turns being alone into a space of creative peace.",
    ),
}

# Verified Linear-Attention-Only 21-layer 1+4 layout for 40-layer Qwen4-35B-A3B:
# Compresses the 21 lowest-KL linear_attention layers [4,5,8,9,10,12,13,16,17,20,21,22,25,28,29,30,32,33,34,36,37]
# while keeping ALL 10 full_attention hubs [3,7,11,15,19,23,27,31,35,39] + boundary/PLE [0,1,2] + 6 high-KL linear layers escaped!
QWEN4_35B_21L_ESCAPE_LAYERS: tuple[int, ...] = (
    0, 1, 2, 3, 6, 7, 11, 14, 15, 18, 19, 23, 24, 26, 27, 31, 35, 38, 39
)


def select_safe_compressed_layers(
    layer_errors: dict[int, float],
    target_compressed: int,
    *,
    protect_layers: tuple[int, ...] = (0, 1, -1),
) -> tuple[list[int], list[int]]:
    """Select the `target_compressed` lowest-error layers to compress and return `(compressed, escaped)`."""
    all_layers = sorted(layer_errors.keys())
    if not all_layers:
        return [], []
    protected: set[int] = set()
    for p in protect_layers:
        if p < 0:
            pos = len(all_layers) + p
            if 0 <= pos < len(all_layers):
                protected.add(all_layers[pos])
        elif p in layer_errors:
            protected.add(p)

    candidates = [l for l in all_layers if l not in protected]
    candidates.sort(key=lambda l: (float(layer_errors[l]), l))
    k = max(0, min(int(target_compressed), len(candidates)))
    compressed = sorted(candidates[:k])
    comp_set = set(compressed)
    escaped = [l for l in all_layers if l not in comp_set]
    return compressed, escaped

_COPY_SIDECAR_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "gguf_metadata.json",
)

_PLE_SIDECAR_FILES: tuple[str, ...] = (
    "ple_iq4nl.gguf",
    "ple_table.bin",
)


# ---------------------------------------------------------------------------
# Configuration & Results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PillarCompressionConfig:
    """Configuration for 256 -> 4 + 1 MoE compression."""

    num_pillars: int = 4
    top_k: int = 2  # top-1 or top-2 of the 4 pillars per token (+1 always runs)
    source_bits: str | None = None  # auto-detect if None
    output_bits: str = "4p1"  # "4p1" | "2p1" | "16p1"
    escaped_bits: str | None = None  # None = same as output_bits; e.g. output_bits="16p1", escaped_bits="4p1" for hybrid precision!
    pillar_intermediate_size: int | None = None  # None = keep base moe_intermediate_size (must be % 32 == 0)
    align_neurons: bool = True  # greedy cosine neuron alignment before averaging
    merge_top_m: int = 8  # merge top-M highest-mass experts per cluster (0 = all); prevents tail dilution
    preserve_norm: bool = True  # restore weighted mean Frobenius norm after averaging (prevents SwiGLU collapse)
    use_calibration: bool = True  # False = fast router-weight-only clustering (zero forward pass)
    calibration_prompts: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_PILLAR_CALIBRATION_PROMPTS)
    )
    max_calibration_tokens: int = 192
    max_layer_io_tokens: int = 1024  # max (x_in, y_teacher) tokens retained per layer for layer-local distillation
    max_um_gb: float = 10.0  # Memory Guard cap during teacher calibration
    subtract_synthesized_pillar: bool = False  # subtract +1 subspace from routed experts when +1 was synthesized
    calibrate_kl_steps: int = 0  # > 0 runs layer-local differentiable distillation on routers + scales + LoRA
    calibrate_kl_lr: float = 1e-3
    calibrate_kl_temp: float = 2.0
    calibrate_lora_rank: int = 16  # LoRA rank on the 4 routed pillars during distillation (0 = routers + scales only)
    calibrate_shared_lora_rank: int | None = None  # None = auto (0 when keeping pretrained +1 shared_expert, else calibrate_lora_rank)
    copy_ple: bool = False  # False = symlink large ple_iq4nl.gguf / ple_table.bin to save disk
    escape_layers: tuple[int, ...] = ()  # MoE layer indices kept uncompressed (e.g. (39,) or (-1,))
    knowledge_first: bool = True  # True (default 1+4 route) = +1 Knowledge runs first and drives 4-way pillar router: gate(x + k_out)
    knowledge_first_token: bool = False  # True = token 0 handled by +1 Knowledge alone, token 1+ routed by Knowledge
    adaptive_k: bool = True  # True = +1 Knowledge coordinates 1..4 pillars dynamically per token (1 at a time up to all 4)
    coord_top_p: float = 0.85  # Cumulative probability threshold for dynamic 1..4 pillar activation
    coord_min_k: int = 1  # Minimum active pillars per token in adaptive 1+4 coordination
    coord_max_k: int = 4  # Maximum active pillars per token (up to all 4 pillars at once)
    interlinked: bool = True  # True = all 4 pillars interlinked via learned (4, 4) coupling matrix + feedback
    factorial_routing: bool = True  # True = +1 Knowledge coordinates 4 pillars across all 4! = 24 ordered pathways (threshold-gated early-exit when direct +1 -> 4 meets loop_threshold)
    independent_pillars: bool = True  # True = dual-path independent capability + internal interconnection (with solo + orthogonality distillation losses)
    indep_solo_weight: float = 0.05  # Auxiliary weight training each pillar to reconstruct its top-1 tokens independently
    indep_ortho_weight: float = 0.01  # Auxiliary weight encouraging distinct, non-redundant capabilities across the 4 pillars
    pillar_loss_weights: tuple[float, ...] = (1.0, 1.0, 2.0, 2.0)  # 2.0x high-training emphasis on P2 (memory_vision) & P3 (philosophy_emotion)
    max_loops: int = 3  # Max iterative refinement loops across interlinked pillars until threshold is met
    loop_threshold: float = 0.75  # Coordinator confidence threshold to stop looping early (easy tokens exit in 1 loop)
    loop_tol: float = 0.05  # Relative residual delta tolerance for early loop convergence on r >= 1
    cognitive_chunking: bool = False  # True = 21L Cognitive Chunk Bank + cross-layer working-memory state + per-pillar mini-loops
    num_chunk_slots: int = 64  # Number of reusable cognitive schema chunks M in CognitiveChunkBank
    pillar_mini_loops: int = 1  # Per-pillar iterative mini-loops (set to 3 for Brahma-21L Cognitive Chunking)
    mini_loop_tol: float = 0.05  # Early-exit relative delta tolerance inside each pillar's mini-loop
    energy_blocks: bool = False  # True = place an EnergyBlock at compressed-layer 1 and every `energy_block_stride` layers (7 blocks across 21L)
    energy_block_stride: int = 3  # Stride across the 21 compressed layers (21 // 3 = 7 Energy Blocks)
    closed_loop_distill: bool = True  # True = sequential closed-loop distillation on real student activations from layers 0..i-1
    closed_loop_weight: float = 0.75  # Blend weight on student activations (1 - w on teacher anchor)
    gemma_repair: GemmaRepairConfig | None = None  # Optional google/gemma-3-27b-it weak-point repair
    max_layers: int = 0  # 0 = all MoE layers
    seed: int = 42


@dataclass
class RoutingProfile:
    """Per-layer router statistics collected from the base 256-expert model."""

    domain_mass: np.ndarray  # (num_layers, num_experts, num_domains)
    total_mass: np.ndarray  # (num_layers, num_experts)
    coact_counts: np.ndarray  # (num_layers, num_experts, num_experts)
    domain_names: tuple[str, ...]
    layer_io: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    prompt_starts: tuple[int, ...] = ()
    calibration_samples: tuple[tuple[int, ...], ...] = ()
    max_per_prompt: int = 0
    max_layer_io_tokens: int = 0


@dataclass
class LayerCompressionSummary:
    layer_idx: int
    cluster_sizes: list[int]
    cluster_mass_fractions: list[float]
    d_ff_in: int
    d_ff_out: int


@dataclass
class PillarCompressionResult:
    source_dir: str
    out_dir: str
    num_layers: int
    num_experts_in: int
    num_pillars: int
    top_k: int
    output_bits: str
    packfile_path: str
    packfile_mb: float
    pillar1_strategy: str
    aligned_neurons: bool
    kl_steps: int
    kl_initial_loss: float | None
    kl_final_loss: float | None
    elapsed_s: float
    escaped_layers: list[int] = field(default_factory=list)
    escaped_packfile_mb: float = 0.0
    knowledge_first: bool = False
    knowledge_first_token: bool = False
    adaptive_k: bool = False
    interlinked: bool = False
    factorial_routing: bool = False
    num_factorial_paths: int = 0
    independent_pillars: bool = False
    max_loops: int = 1
    loop_threshold: float = 0.75
    closed_loop_distill: bool = False
    layers: list[LayerCompressionSummary] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Step 2: Calibration Profiling & Co-Activation Expert Clustering
# ---------------------------------------------------------------------------

class _LayerIOCapture:
    """Transparent callable wrapper capturing per-layer `(x_in, y_teacher)` pairs in FP16."""

    def __init__(self, orig_mlp: Any, x_buf: list[np.ndarray], y_buf: list[np.ndarray], max_per_prompt: int):
        self._orig = orig_mlp
        self._x_buf = x_buf
        self._y_buf = y_buf
        self._max_per_prompt = max_per_prompt

    def __call__(self, x: mx.array) -> mx.array:
        y = self._orig(x)
        D = x.shape[-1]
        x_flat = x.reshape(-1, D)
        y_flat = y.reshape(-1, D)
        n = x_flat.shape[0]
        if n > self._max_per_prompt:
            positions = mx.array(np.linspace(0, n - 1, self._max_per_prompt, dtype=np.int32))
            x_flat = x_flat[positions]
            y_flat = y_flat[positions]
        x_f16 = x_flat.astype(mx.float16)
        y_f16 = y_flat.astype(mx.float16)
        mx.eval(x_f16, y_f16)
        self._x_buf.append(np.asarray(x_f16))
        self._y_buf.append(np.asarray(y_f16))
        return y

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


def collect_routing_profiles(
    model_dir: Path,
    cfg: PillarCompressionConfig,
    *,
    capture_layer_io: bool = False,
) -> RoutingProfile:
    """Run domain-split calibration prompts through the base model and collect co-activation profiles."""
    from mlx_lm.generate import generate_step
    from .moe_runtime import configure_dynamic_slab, load_nplus1_model

    bits = cfg.source_bits
    if bits is None:
        for cand in ("4p1", "2p1", "16p1"):
            if list(model_dir.glob(f"*{cand}bit*.bin")):
                bits = cand
                break
    if bits is None:
        raise FileNotFoundError(f"No expert packfile found in {model_dir}")

    domain_names = tuple(cfg.calibration_prompts.keys())
    num_domains = len(domain_names)
    total_prompts = max(1, sum(len(v) for v in cfg.calibration_prompts.values()))
    max_per_prompt = max(8, math.ceil(cfg.max_layer_io_tokens / total_prompts))

    model, tokenizer, store, moes, _ = load_nplus1_model(
        model_dir,
        mode=bits,
        top_p=1.0,
        min_k=1,
        entropy_pruning=False,
        warmth_boost=0.0,
        zero_sync=False,
    )
    try:
        configure_dynamic_slab(moes, store, max_um_gb=cfg.max_um_gb, model=model)
        samples = []
        for dom_idx, dom_name in enumerate(domain_names):
            for prompt in cfg.calibration_prompts[dom_name]:
                if capture_layer_io and getattr(tokenizer, "chat_template", None):
                    messages = [
                        {"role": "system", "content": "You are a helpful, concise AI assistant."},
                        {"role": "user", "content": prompt},
                    ]
                    ids = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
                    ids = ids[:cfg.max_calibration_tokens]
                    budget = min(32, cfg.max_calibration_tokens - len(ids))
                    if budget > 0:
                        for tok, _ in generate_step(mx.array(ids), model, max_tokens=budget):
                            ids.append(tok)
                            if tok in tokenizer.eos_token_ids:
                                break
                else:
                    ids = tokenizer.encode(prompt)[:cfg.max_calibration_tokens]
                if len(ids) >= 2:
                    samples.append((dom_idx, ids))
        container = model.model if (hasattr(model, "model") and hasattr(model.model, "layers")) else model
        num_layers = len(moes)
        num_experts = moes[0].num_experts if moes else 0
        domain_mass = np.zeros((num_layers, num_experts, num_domains), dtype=np.float64)
        total_mass = np.zeros((num_layers, num_experts), dtype=np.float64)
        coact_counts = np.zeros((num_layers, num_experts, num_experts), dtype=np.float64)
        active_domain = [0]

        io_x_bufs: list[list[np.ndarray]] = [[] for _ in range(num_layers)]
        io_y_bufs: list[list[np.ndarray]] = [[] for _ in range(num_layers)]

        orig_calls = []
        orig_mlps = []
        for idx, m in enumerate(moes):
            orig_fn = m.forward_routed

            def _make_hook(layer_pos: int, fn):
                def _hooked(x_flat: mx.array, inds: mx.array, weights: mx.array) -> mx.array:
                    mx.eval(inds, weights)
                    idx_np = np.asarray(inds, dtype=np.int32)
                    w_np = np.asarray(weights.astype(mx.float32), dtype=np.float64)
                    dom = active_domain[0]
                    flat_i = idx_np.ravel()
                    flat_w = w_np.ravel()
                    np.add.at(domain_mass[layer_pos, :, dom], flat_i, flat_w)
                    np.add.at(total_mass[layer_pos], flat_i, flat_w)
                    if idx_np.ndim == 2 and idx_np.shape[1] > 1:
                        T_tok, K_tok = idx_np.shape
                        for t in range(T_tok):
                            row_e = idx_np[t]
                            for a in range(K_tok):
                                ea = int(row_e[a])
                                for b in range(a + 1, K_tok):
                                    eb = int(row_e[b])
                                    coact_counts[layer_pos, ea, eb] += 1.0
                                    coact_counts[layer_pos, eb, ea] += 1.0
                    return fn(x_flat, inds, weights)

                return _hooked

            orig_calls.append((m, orig_fn))
            m.forward_routed = _make_hook(idx, orig_fn)  # type: ignore[method-assign]
            if capture_layer_io:
                orig_mlps.append((m.layer_idx, container.layers[m.layer_idx].mlp))
                container.layers[m.layer_idx].mlp = _LayerIOCapture(
                    m, io_x_bufs[idx], io_y_bufs[idx], max_per_prompt=max_per_prompt
                )

        for dom_idx, token_ids in samples:
            active_domain[0] = dom_idx
            inp = mx.array([token_ids], dtype=mx.int32)
            logits = model(inp)
            mx.eval(logits)
            mx.clear_cache()

        for m, orig_fn in orig_calls:
            m.forward_routed = orig_fn  # type: ignore[method-assign]
        for l_idx, orig_m in orig_mlps:
            container.layers[l_idx].mlp = orig_m

        layer_io: list[tuple[np.ndarray, np.ndarray]] = []
        if capture_layer_io:
            for idx in range(num_layers):
                if io_x_bufs[idx]:
                    x_cat = np.concatenate(io_x_bufs[idx], axis=0)[: cfg.max_layer_io_tokens]
                    y_cat = np.concatenate(io_y_bufs[idx], axis=0)[: cfg.max_layer_io_tokens]
                    layer_io.append((x_cat, y_cat))
                else:
                    layer_io.append((np.zeros((0, 0), dtype=np.float16), np.zeros((0, 0), dtype=np.float16)))

        starts = []
        offset = 0
        for prompt_rows in io_x_bufs[0] if io_x_bufs else ():
            if offset >= cfg.max_layer_io_tokens:
                break
            starts.append(offset)
            offset += len(prompt_rows)
        return RoutingProfile(
            domain_mass=domain_mass,
            total_mass=total_mass,
            coact_counts=coact_counts,
            domain_names=domain_names,
            layer_io=layer_io,
            prompt_starts=tuple(starts),
            calibration_samples=tuple(tuple(int(t) for t in ids) for _dom, ids in samples),
            max_per_prompt=int(max_per_prompt),
            max_layer_io_tokens=int(cfg.max_layer_io_tokens),
        )
    finally:
        store.close()
        mx.clear_cache()


class ExpertClusterer(ABC):
    """Strategy interface for grouping `N` routed experts into `P` pillar clusters."""

    @abstractmethod
    def cluster_layer(
        self,
        domain_mass: np.ndarray | None,
        coact_counts: np.ndarray | None,
        router_weight: np.ndarray,
        num_pillars: int = 4,
        seed: int = 42,
    ) -> np.ndarray:
        """Return integer cluster assignments of shape `(num_experts,)` in `0..num_pillars-1`."""


def _l2_normalize_rows(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


class CoActivationClusterer(ExpertClusterer):
    """Active-first mass-balanced spherical k-means (zero dead/0-mass pillars and no 75% mega-pillar)."""

    def __init__(
        self,
        coact_rank: int = 16,
        router_weight_blend: float = 0.25,
        max_iters: int = 40,
        mass_balance: float = 0.65,
    ):
        self.coact_rank = int(coact_rank)
        self.router_weight_blend = float(router_weight_blend)
        self.max_iters = int(max_iters)
        self.mass_balance = float(mass_balance)

    def _run_spherical_kmeans(
        self,
        feats: np.ndarray,
        num_pillars: int,
        seeds: list[int],
        rng: np.random.Generator,
        sample_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        n = feats.shape[0]
        if not seeds:
            seeds = [int(rng.integers(0, n))]
        while len(seeds) < num_pillars:
            sim = feats @ feats[seeds].T
            min_dist = 1.0 - np.max(sim, axis=1)
            min_dist[seeds] = -1.0
            seeds.append(int(np.argmax(min_dist)))

        centroids = feats[seeds].copy()
        labels = np.zeros((n,), dtype=np.int32)

        w_norm: np.ndarray | None = None
        if sample_weights is not None:
            w_arr = np.maximum(np.asarray(sample_weights, dtype=np.float64), 0.0)
            w_sum = float(w_arr.sum())
            if w_sum > 0.0:
                w_norm = w_arr / w_sum
        target_mass = 1.0 / max(num_pillars, 1)
        assign_order = np.argsort(-w_norm) if w_norm is not None else None

        for _ in range(self.max_iters):
            sims = feats @ centroids.T
            if w_norm is not None and self.mass_balance > 0.0 and assign_order is not None:
                new_labels = np.empty((n,), dtype=np.int32)
                pillar_mass = np.zeros((num_pillars,), dtype=np.float64)
                for idx in assign_order:
                    overload = np.maximum(0.0, pillar_mass - target_mass) / target_mass
                    adj = sims[idx] - self.mass_balance * overload
                    p_best = int(np.argmax(adj))
                    new_labels[idx] = p_best
                    pillar_mass[p_best] += float(w_norm[idx])
            else:
                new_labels = np.argmax(sims, axis=1).astype(np.int32)
            for p in range(num_pillars):
                if not np.any(new_labels == p):
                    new_labels[int(np.argmax(sims[:, p]))] = p
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for p in range(num_pillars):
                mask = labels == p
                if w_norm is not None and float(w_norm[mask].sum()) > 0.0:
                    pw = w_norm[mask]
                    c = (feats[mask] * (pw / float(pw.sum()))[:, None]).sum(axis=0)
                else:
                    c = feats[mask].mean(axis=0)
                nrm = float(np.linalg.norm(c))
                centroids[p] = c / nrm if nrm > 1e-8 else feats[seeds[p]]
        return labels

    def cluster_layer(
        self,
        domain_mass: np.ndarray | None,
        coact_counts: np.ndarray | None,
        router_weight: np.ndarray,
        num_pillars: int = 4,
        seed: int = 42,
    ) -> np.ndarray:
        E = router_weight.shape[0]
        if num_pillars >= E:
            return np.arange(E, dtype=np.int32) % num_pillars

        rng = np.random.default_rng(seed)
        r_feat = _l2_normalize_rows(np.asarray(router_weight, dtype=np.float32))

        active_mask = np.zeros((E,), dtype=bool)
        if domain_mass is not None and float(domain_mass.sum()) > 0.0:
            active_mask |= np.asarray(domain_mass, dtype=np.float64).sum(axis=1) > 0.0
        if coact_counts is not None and float(coact_counts.sum()) > 0.0:
            active_mask |= np.asarray(coact_counts, dtype=np.float64).sum(axis=1) > 0.0

        active_idx = np.where(active_mask)[0]

        # If we have enough active experts, cluster ONLY active experts first so NO pillar is ever 0-mass!
        if len(active_idx) >= num_pillars:
            parts: list[np.ndarray] = []
            seeds: list[int] = []

            if domain_mass is not None and float(domain_mass.sum()) > 0.0:
                dm_a = np.asarray(domain_mass[active_idx], dtype=np.float32)
                dom_totals = np.maximum(dm_a.sum(axis=0, keepdims=True), 1e-8)
                dm_rel = dm_a / dom_totals
                parts.append(_l2_normalize_rows(dm_rel) * 1.5)
                if dm_rel.shape[1] >= num_pillars:
                    for p in range(num_pillars):
                        order = np.argsort(-dm_rel[:, p])
                        for cand in order:
                            if int(cand) not in seeds:
                                seeds.append(int(cand))
                                break

            if coact_counts is not None and float(coact_counts.sum()) > 0.0:
                C_a = np.asarray(coact_counts[np.ix_(active_idx, active_idx)], dtype=np.float32)
                if float(C_a.sum()) > 0.0:
                    deg = np.sqrt(np.maximum(C_a.sum(axis=1, keepdims=True), 1e-8))
                    C_norm = C_a / (deg * deg.T)
                    u, s, _vt = np.linalg.svd(C_norm, full_matrices=False)
                    k = min(self.coact_rank, len(s))
                    parts.append(_l2_normalize_rows(u[:, :k] * np.sqrt(np.maximum(s[:k], 0.0))) * 1.0)

            parts.append(r_feat[active_idx] * self.router_weight_blend)
            active_feats = _l2_normalize_rows(np.concatenate(parts, axis=1))
            active_mass = (
                np.asarray(domain_mass[active_idx], dtype=np.float64).sum(axis=1)
                if (domain_mass is not None and float(domain_mass.sum()) > 0.0)
                else None
            )
            active_labels = self._run_spherical_kmeans(
                active_feats, num_pillars, seeds, rng, sample_weights=active_mass
            )

            labels = np.full((E,), -1, dtype=np.int32)
            labels[active_idx] = active_labels

            # Assign any cold experts to the nearest active pillar's router centroid
            cold_idx = np.where(~active_mask)[0]
            if len(cold_idx) > 0:
                r_centroids = np.zeros((num_pillars, r_feat.shape[1]), dtype=np.float32)
                for p in range(num_pillars):
                    members = active_idx[active_labels == p]
                    c = r_feat[members].mean(axis=0)
                    nrm = float(np.linalg.norm(c))
                    r_centroids[p] = c / nrm if nrm > 1e-8 else r_feat[members[0]]
                cold_sims = r_feat[cold_idx] @ r_centroids.T
                labels[cold_idx] = np.argmax(cold_sims, axis=1).astype(np.int32)
            return labels

        # Fallback: router-weight-only clustering
        return self._run_spherical_kmeans(r_feat, num_pillars, [], rng)


# ---------------------------------------------------------------------------
# Step 3: Neuron Permutation Alignment & Norm-Preserving Cluster Merging
# ---------------------------------------------------------------------------

def align_expert_neurons(
    wg_ref: np.ndarray,
    wu_ref: np.ndarray,
    wd_ref: np.ndarray,
    wg: np.ndarray,
    wu: np.ndarray,
    wd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align intermediate neurons of `(wg, wu, wd)` to reference `(wg_ref, wu_ref, wd_ref)`."""
    d_ff = wg_ref.shape[0]
    ref_sig = _l2_normalize_rows(np.concatenate([wg_ref, wu_ref, wd_ref.T], axis=1))
    cur_sig = _l2_normalize_rows(np.concatenate([wg, wu, wd.T], axis=1))
    sim = ref_sig @ cur_sig.T

    row_order = np.argsort(-np.max(sim, axis=1))
    used = np.zeros((d_ff,), dtype=bool)
    perm = np.empty((d_ff,), dtype=np.int32)
    for r in row_order:
        row_scores = sim[r].copy()
        row_scores[used] = -2.0
        best_c = int(np.argmax(row_scores))
        perm[r] = best_c
        used[best_c] = True

    return wg[perm], wu[perm], wd[:, perm]


def _restore_frobenius_norm(merged: np.ndarray, target_norm: float) -> np.ndarray:
    cur_norm = float(np.linalg.norm(merged))
    if cur_norm > 1e-8 and target_norm > 1e-8:
        return (merged * (target_norm / cur_norm)).astype(np.float32)
    return merged.astype(np.float32)


class ClusterMerger(ABC):
    """Strategy interface for merging a cluster of experts into a single pillar expert."""

    @abstractmethod
    def merge_cluster(
        self,
        experts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        weights: np.ndarray,
        *,
        target_d_ff: int | None = None,
        align_neurons: bool = True,
        merge_top_m: int = 8,
        preserve_norm: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Merge a list of `(gate, up, down)` FP32 tuples into one `(gate, up, down)` pillar."""


class FrequencyWeightedMerger(ClusterMerger):
    """Top-M dominant frequency-weighted merger with neuron alignment & Frobenius norm restoration."""

    def _merge_single_width(
        self,
        experts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        weights: np.ndarray,
        *,
        align_neurons: bool,
        merge_top_m: int,
        preserve_norm: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        if float(w.sum()) <= 0.0:
            w = np.ones((len(experts),), dtype=np.float64)

        # Restrict to top-M dominant experts so dozens of cold tail experts don't wash out signal
        if merge_top_m > 0 and len(experts) > merge_top_m:
            top_idx = np.argsort(-w)[:merge_top_m]
            experts = [experts[int(i)] for i in top_idx]
            w = w[top_idx]

        w = w + 1e-4 * float(w.mean())
        w = w / float(w.sum())

        anchor_idx = int(np.argmax(w))
        wg_ref, wu_ref, wd_ref = experts[anchor_idx]

        wg_acc = np.zeros_like(wg_ref, dtype=np.float64)
        wu_acc = np.zeros_like(wu_ref, dtype=np.float64)
        wd_acc = np.zeros_like(wd_ref, dtype=np.float64)
        target_g_norm = 0.0
        target_u_norm = 0.0
        target_d_norm = 0.0

        for idx, (wg, wu, wd) in enumerate(experts):
            if align_neurons and idx != anchor_idx:
                wg, wu, wd = align_expert_neurons(wg_ref, wu_ref, wd_ref, wg, wu, wd)
            alpha = float(w[idx])
            wg_acc += alpha * wg
            wu_acc += alpha * wu
            wd_acc += alpha * wd
            if preserve_norm:
                target_g_norm += alpha * float(np.linalg.norm(wg))
                target_u_norm += alpha * float(np.linalg.norm(wu))
                target_d_norm += alpha * float(np.linalg.norm(wd))

        if preserve_norm:
            return (
                _restore_frobenius_norm(wg_acc, target_g_norm),
                _restore_frobenius_norm(wu_acc, target_u_norm),
                _restore_frobenius_norm(wd_acc, target_d_norm),
            )
        return wg_acc.astype(np.float32), wu_acc.astype(np.float32), wd_acc.astype(np.float32)

    def merge_cluster(
        self,
        experts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        weights: np.ndarray,
        *,
        target_d_ff: int | None = None,
        align_neurons: bool = True,
        merge_top_m: int = 8,
        preserve_norm: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not experts:
            raise ValueError("Cannot merge an empty expert cluster")
        base_d_ff = experts[0][0].shape[0]
        out_d_ff = base_d_ff if (target_d_ff is None or target_d_ff == base_d_ff) else int(target_d_ff)

        if out_d_ff == base_d_ff:
            return self._merge_single_width(
                experts,
                weights,
                align_neurons=align_neurons,
                merge_top_m=merge_top_m,
                preserve_norm=preserve_norm,
            )

        if out_d_ff % base_d_ff != 0:
            raise ValueError(
                f"pillar_intermediate_size ({out_d_ff}) must be a multiple of base moe_intermediate_size ({base_d_ff})"
            )

        k_sub = out_d_ff // base_d_ff
        w_all = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        order = np.argsort(-w_all)
        g_blocks, u_blocks, d_blocks_raw = [], [], []
        sub_masses: list[float] = []
        d_model = experts[0][0].shape[1]
        for s in range(k_sub):
            sub_indices = order[s::k_sub]
            if len(sub_indices) == 0:
                # Avoid duplicating an expert (100% correlated copies would amplify output by sqrt(k_sub))
                g_blocks.append(np.zeros((base_d_ff, d_model), dtype=np.float32))
                u_blocks.append(np.zeros((base_d_ff, d_model), dtype=np.float32))
                d_blocks_raw.append(np.zeros((d_model, base_d_ff), dtype=np.float32))
                sub_masses.append(0.0)
                continue
            sub_experts = [experts[int(i)] for i in sub_indices]
            sub_weights = np.asarray([w_all[int(i)] for i in sub_indices], dtype=np.float64)
            wg_b, wu_b, wd_b = self._merge_single_width(
                sub_experts,
                sub_weights,
                align_neurons=align_neurons,
                merge_top_m=merge_top_m,
                preserve_norm=preserve_norm,
            )
            g_blocks.append(wg_b)
            u_blocks.append(wu_b)
            d_blocks_raw.append(wd_b)
            kept_w = sub_weights[:merge_top_m] if (merge_top_m > 0 and len(sub_weights) > merge_top_m) else sub_weights
            sub_masses.append(float(kept_w.sum()) if float(kept_w.sum()) > 0.0 else 1.0)

        # L2-normalized mass weights: sum(alpha_s^2) == 1 preserves output RMS across uncorrelated sub-blocks
        # while keeping dominant experts at full strength instead of crushing them to 1/sqrt(k_sub).
        m_arr = np.asarray(sub_masses, dtype=np.float64)
        pos_mask = m_arr > 0.0
        if np.any(pos_mask):
            mean_pos = float(m_arr[pos_mask].mean())
            m_eff = np.where(pos_mask, m_arr + 0.1 * mean_pos, 0.0)
            l2 = float(np.linalg.norm(m_eff))
            alphas = (m_eff / l2) if l2 > 1e-12 else np.where(pos_mask, 1.0 / math.sqrt(float(pos_mask.sum())), 0.0)
        else:
            alphas = np.zeros((k_sub,), dtype=np.float64)
        d_blocks = [(wd_b * float(alphas[s])).astype(np.float32) for s, wd_b in enumerate(d_blocks_raw)]

        return (
            np.concatenate(g_blocks, axis=0).astype(np.float32),
            np.concatenate(u_blocks, axis=0).astype(np.float32),
            np.concatenate(d_blocks, axis=1).astype(np.float32),
        )


# ---------------------------------------------------------------------------
# Step 4: Router Collapse (256 -> 4) & Differentiable KL Calibration
# ---------------------------------------------------------------------------

def collapse_router_gate(
    gate_weight: np.ndarray,
    cluster_ids: np.ndarray,
    expert_weights: np.ndarray | None = None,
    num_pillars: int = 4,
) -> np.ndarray:
    """Collapse a `(num_experts, hidden_dim)` router gate into `(num_pillars, hidden_dim)`."""
    W = np.asarray(gate_weight, dtype=np.float32)
    E, D = W.shape
    if expert_weights is None:
        ew = np.ones((E,), dtype=np.float64)
    else:
        ew = np.maximum(np.asarray(expert_weights, dtype=np.float64), 0.0)
        ew = ew + 1e-4 * max(float(ew.mean()), 1e-6)

    orig_mean_norm = float(np.mean(np.linalg.norm(W, axis=1)))
    out = np.zeros((num_pillars, D), dtype=np.float32)
    for p in range(num_pillars):
        mask = cluster_ids == p
        if not np.any(mask):
            out[p] = W.mean(axis=0)
            continue
        mw = ew[mask]
        mw = mw / float(mw.sum())
        centroid = (W[mask] * mw[:, None]).sum(axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-8 and orig_mean_norm > 1e-8:
            centroid = centroid * (orig_mean_norm / c_norm)
        out[p] = centroid.astype(np.float32)
    return out


def _ste_q16p1(W: mx.array) -> mx.array:
    """Straight-through 16+1-bit (16:32 sorted sparse + exact FP16 kept weights) fake quantization."""
    orig_shape = W.shape
    if orig_shape[-1] % 32 != 0:
        return W
    W_blk = W.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    abs_w = mx.abs(W_blk)
    kth = mx.sort(abs_w, axis=-1)[..., 16:17]
    mask = abs_w >= kth
    w_f16 = W_blk.astype(mx.float16).astype(W.dtype)
    w_q = mx.where(mask, w_f16, mx.array(0.0, dtype=W.dtype)).reshape(orig_shape)
    return W + mx.stop_gradient(w_q - W)


def _ste_q4p1(W: mx.array) -> mx.array:
    """Straight-through 4+1-bit (16:32 sorted sparse + 4-bit row-scaled) fake quantization."""
    orig_shape = W.shape
    if orig_shape[-1] % 32 != 0:
        return W
    W_blk = W.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    abs_w = mx.abs(W_blk)
    # 16th largest magnitude per 32-weight block (index 16 in ascending order)
    kth = mx.sort(abs_w, axis=-1)[..., 16:17]
    mask = abs_w >= kth
    active = mx.where(mask, W_blk, mx.array(0.0, dtype=W.dtype))
    row_max = mx.max(mx.abs(active), axis=(-2, -1), keepdims=True) + 1e-8
    scale = row_max / 7.5
    q = mx.clip(mx.round(active / scale + 7.5), 0.0, 15.0)
    w_q = mx.where(mask, (q - 7.5) * scale, mx.array(0.0, dtype=W.dtype)).reshape(orig_shape)
    return W + mx.stop_gradient(w_q - W)


def _dequantize_linear_module_weight(mod: nn.Module) -> tuple[mx.array, mx.Dtype]:
    """Return dense FP32 weight and target save dtype for a Linear or QuantizedLinear module."""
    if hasattr(mod, "scales"):
        w_fp = mx.dequantize(
            mod.weight,
            mod.scales,
            getattr(mod, "biases", None),
            group_size=getattr(mod, "group_size", 64),
            bits=getattr(mod, "bits", 4),
        ).astype(mx.float32)
        return w_fp, mx.bfloat16
    return mod.weight.astype(mx.float32), mod.weight.dtype


class _LoRALinear(nn.Module):
    """Lightweight trainable LoRA wrapper around a frozen Linear/QuantizedLinear projection."""

    def __init__(self, base: nn.Module, rank: int = 16, alpha: float | None = None):
        super().__init__()
        self.base = base
        self.base.freeze()
        w_fp, target_dtype = _dequantize_linear_module_weight(base)
        self._target_dtype = target_dtype
        out_dim, in_dim = w_fp.shape
        self.scale = (float(alpha) / max(rank, 1)) if alpha is not None else 1.0
        self.lora_a = mx.random.normal((rank, in_dim), dtype=mx.float32) * (1.0 / math.sqrt(in_dim))
        self.lora_b = mx.zeros((out_dim, rank), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        dx = ((x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T) * self.scale
        return y + dx.astype(y.dtype)

    def merged_weight(self) -> mx.array:
        w_fp, _ = _dequantize_linear_module_weight(self.base)
        delta = (self.lora_b @ self.lora_a) * self.scale
        return (w_fp + delta).astype(self._target_dtype)


def adaptive_coord_probs(
    logits: mx.array,
    *,
    coord_top_p: float = 0.85,
    coord_min_k: int = 1,
    coord_max_k: int | None = None,
) -> tuple[mx.array, mx.array]:
    """Coordinated 1..P adaptive pillar selection driven by +1 Knowledge.

    Activates the minimal subset of 1..P pillars (1 at a time up to all P) whose cumulative
    router probability reaches `coord_top_p`, returning `(renormalized_probs, top1_confidence)`.
    """
    P = logits.shape[-1]
    min_k = max(1, min(int(coord_min_k), P))
    max_k = P if coord_max_k is None else max(min_k, min(int(coord_max_k), P))
    p_full = mx.softmax(logits.astype(mx.float32), axis=-1)
    conf = mx.max(p_full, axis=-1)
    if min_k == P and max_k == P:
        return p_full, conf

    order = mx.stop_gradient(mx.argsort(-p_full, axis=-1))
    p_sorted = mx.take_along_axis(p_full, order, axis=-1)
    cum_prev = mx.cumsum(p_sorted, axis=-1) - p_sorted
    ranks = mx.arange(P, dtype=mx.int32)
    keep_sorted = (ranks < min_k) | ((cum_prev < float(coord_top_p)) & (ranks < max_k))

    inv_one_hot = mx.arange(P, dtype=order.dtype) == order[..., None]
    keep_orig = mx.any(keep_sorted[..., None] & inv_one_hot, axis=-2)
    p_masked = mx.where(keep_orig, p_full, mx.array(0.0, dtype=mx.float32))
    p_norm = p_masked / (mx.sum(p_masked, axis=-1, keepdims=True) + 1e-9)
    return p_norm, conf


def build_pillar_link_matrix(pillar_link: mx.array) -> mx.array:
    """Build bounded `(P, P)` inter-pillar coupling matrix `I + 0.5 * tanh(off_diag(pillar_link))`."""
    P = pillar_link.shape[0]
    eye = mx.eye(P, dtype=mx.float32)
    return eye + mx.tanh(pillar_link.astype(mx.float32)) * 0.5 * (1.0 - eye)


class CognitiveChunkBank(nn.Module):
    """Reusable Cognitive Chunk Bank shared across the 21 compressed layers.

    Models human cognitive chunking: recurring code/reasoning patterns bind to sparse reusable
    schema slots in `chunk_memory` (M in R^{N_c x D}), and a working-memory chunk state `z^(l)`
    is carried across compressed layers:
        q = W_q(x + k_out)
        alpha = softmax(cosine_sim(q, M) / tau)
        c_chunk = alpha @ M
        z^(l) = (1 - gamma_l) * z^(l-1) + gamma_l * c_chunk
    """

    def __init__(self, d_model: int, num_chunks: int = 64, init_temp: float = 0.15):
        super().__init__()
        self.d_model = int(d_model)
        self.num_chunks = max(4, int(num_chunks))
        scale = 1.0 / math.sqrt(max(self.d_model, 1))
        self.query_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.query_proj.weight = mx.eye(self.d_model, dtype=mx.float32) * 0.5
        self.chunk_memory = mx.random.normal((self.num_chunks, self.d_model), dtype=mx.float32) * scale
        self.log_temp = mx.array([math.log(max(float(init_temp), 0.05))], dtype=mx.float32)

    def __call__(
        self,
        query_in: mx.array,
        prev_state: mx.array | None = None,
        blend_logit: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        q = self.query_proj(query_in.astype(mx.float32))
        q_norm = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-8))
        m_f32 = self.chunk_memory.astype(mx.float32)
        m_norm = m_f32 / (mx.sqrt(mx.sum(m_f32 * m_f32, axis=-1, keepdims=True) + 1e-8))
        tau = mx.clip(mx.exp(self.log_temp[0]), 0.05, 1.0)
        sim = (q_norm @ m_norm.T) / tau
        alpha = mx.softmax(sim, axis=-1)
        c_chunk = alpha @ m_f32
        if prev_state is None:
            z_out = c_chunk
        else:
            gamma = mx.sigmoid(blend_logit[0]) if blend_logit is not None else mx.array(0.5, dtype=mx.float32)
            z_out = (1.0 - gamma) * prev_state.astype(mx.float32) + gamma * c_chunk
        return z_out, alpha, c_chunk


class EnergyBlock(nn.Module):
    """Hopfield-style Energy Block for stabilizing representations every 3 compressed layers (7 blocks across 21L).

    Computes a bounded scalar energy `E(h, z)` against the Cognitive Chunk Bank `M` and applies a
    differentiable energy-minimization (attractor relaxation) step:
        E(h, z) = -tau * logsumexp(<q(h, z), m_j> / tau) + 0.5 * ||h - z||^2 / D
        h_next  = h + eta * (attractor_chunk - h)
    This pulls drifting hidden states back into low-energy cognitive basins every 3 layers.
    """

    def __init__(self, d_model: int, init_step: float = 0.2, init_temp: float = 0.2):
        super().__init__()
        self.d_model = int(d_model)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.proj.weight = mx.eye(self.d_model, dtype=mx.float32) * 0.5
        self.step_logit = mx.array([math.log(init_step / max(1.0 - init_step, 1e-4))], dtype=mx.float32)
        self.log_temp = mx.array([math.log(max(float(init_temp), 0.05))], dtype=mx.float32)
        self.last_energy: mx.array | None = None

    def __call__(
        self,
        h: mx.array,
        chunk_bank: CognitiveChunkBank,
        z_chunk: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        h_f32 = h.astype(mx.float32)
        q_in = (h_f32 + z_chunk.astype(mx.float32)) if z_chunk is not None else h_f32
        q = self.proj(q_in)
        q_norm = q / mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-8)
        m_f32 = chunk_bank.chunk_memory.astype(mx.float32)
        m_norm = m_f32 / mx.sqrt(mx.sum(m_f32 * m_f32, axis=-1, keepdims=True) + 1e-8)

        tau = mx.clip(mx.exp(self.log_temp[0]), 0.05, 1.0)
        scores = (q_norm @ m_norm.T) / tau
        # Hopfield log-sum-exp energy term + quadratic anchor to working-memory chunk
        max_s = mx.max(scores, axis=-1, keepdims=True)
        lse = max_s[..., 0] + mx.log(mx.sum(mx.exp(scores - max_s), axis=-1) + 1e-12)
        hopfield_e = -tau * lse
        if z_chunk is not None:
            diff = h_f32 - z_chunk.astype(mx.float32)
            anchor_e = 0.5 * mx.mean(diff * diff, axis=-1)
            energy = hopfield_e + anchor_e
        else:
            energy = hopfield_e

        # Modern Hopfield attractor update: pull h smoothly toward low-energy chunk attractor
        attn = mx.softmax(scores, axis=-1)
        attractor = attn @ m_f32
        eta = 0.5 * mx.sigmoid(self.step_logit[0])  # bounded in (0, 0.5) for numerical stability
        h_relaxed = h_f32 + eta * (attractor - h_f32)
        self.last_energy = energy
        return h_relaxed.astype(h.dtype), energy


def is_energy_block_position(compressed_pos: int, stride: int = 3) -> bool:
    """Return True for compressed-layer positions 0, 3, 6, 9, 12, 15, 18 (7 blocks across 21L)."""
    return int(compressed_pos) >= 0 and int(stride) > 0 and (int(compressed_pos) % int(stride) == 0)


ENERGY_CENTER_NAMES: tuple[str, ...] = (
    "Sahastrar",    # E1 (pos 0, L1)  - First layer / Crown integration (feeds Sushumna into E2..E7 loop)
    "Agnya",        # E2 (pos 3, L4)  - Forgiveness / Ida (E6->E2) & Pingala (E2->E7) crossover gate
    "Vishuddhi",    # E3 (pos 6, L7)  - Collectivity
    "Anahat",       # E4 (pos 9, L10) - Security / core coherence
    "Nabhi",        # E5 (pos 12, L13) - Evolution
    "Swadisthan",   # E6 (pos 15, L16) - Creativity / receives E7->E6 handoff & emits upward Ida (E6->E2)
    "Mooladhara",   # E7 (pos 18, L19) - Foundation / receives downward Pingala (E2->E7) & hands off E7->E6
)


class _NadiSubNetwork(nn.Module):
    """Lightweight closed-loop internal sub-network for one Nadi channel (Ida, Pingala, or Sushumna)."""

    def __init__(self, d_model: int, bottleneck: int | None = None):
        super().__init__()
        d_b = bottleneck if bottleneck is not None else max(16, d_model // 4)
        self.down = nn.Linear(d_model, d_b, bias=False)
        self.up = nn.Linear(d_b, d_model, bias=False)
        self.gate = nn.Linear(d_model, 1, bias=False)
        self.gate.weight = mx.zeros((1, d_model), dtype=mx.float32)

    def __call__(self, h: mx.array, prev_channel: mx.array | None = None) -> mx.array:
        x = h.astype(mx.float32)
        if prev_channel is not None:
            x = x + 0.5 * prev_channel.astype(mx.float32)
        delta = self.up(nn.silu(self.down(x)))
        g = 0.5 * mx.sigmoid(self.gate(x))
        return (x + g * delta).astype(h.dtype)


class SubtleSystemController(nn.Module):
    """100% Closed-Loop Internal Controller governing the 7-part Knowledge Block across 21 compressed layers.

    Strictly internal (zero external/network hooks). Vertical top-down layer ordering (E1 first -> E7 last):
      - 7 named Energy/Knowledge Blocks:
          E1 Sahastrar (L1) -> E2 Agnya (L4, Crossover) -> E3 Vishuddhi (L7)
          -> E4 Anahat (L10) -> E5 Nabhi (L13) -> E6 Swadisthan (L16) -> E7 Mooladhara (L19-21)
      - 3 parallel Nadi sub-networks:
          * Sushumna Nadi (Center / Present): runs downward E1 -> E2 -> E3 -> E4 -> E5 -> E6 -> E7
          * Ida Nadi (Left / Past / Memory): normal load E6 (Swadisthan) -> E2 (Agnya); high load DIRECTLY E7 (Mooladhara) -> E2 (Agnya), bypassing E6
          * Pingala Nadi (Right / Future / Action): runs downward E2 (Agnya) -> E7 (Mooladhara)
      - Crossover gate at E2 (Agnya, 2nd block): balances upward Ida & downward Pingala with Sushumna
      - Automatic internal high-load bypass: when information load at E7 exceeds threshold, routes directly E7 -> Ida -> E2 (skipping E6)
    """

    def __init__(self, d_model: int, num_chunks: int = 64, overload_threshold: float = 1.5):
        super().__init__()
        self.d_model = int(d_model)
        self.num_blocks = 7
        self.external_connected = False  # Strictly closed-loop internal controller
        self.overload_threshold = float(overload_threshold)
        self.chunk_bank = CognitiveChunkBank(d_model=self.d_model, num_chunks=num_chunks)
        self.energy_blocks = [EnergyBlock(self.d_model) for _ in range(self.num_blocks)]
        # 7 Knowledge-Block segment projections (one per Energy Center, E1..E7)
        self.knowledge_gates = [nn.Linear(self.d_model, 1, bias=False) for _ in range(self.num_blocks)]
        for kg in self.knowledge_gates:
            kg.weight = mx.zeros((1, self.d_model), dtype=mx.float32)
        # 3 internal Nadi sub-networks + E2->E1 high-load sub-network + E2<->E3 (L5) Internet Bridge sub-network
        self.ida_net = _NadiSubNetwork(self.d_model)
        self.pingala_net = _NadiSubNetwork(self.d_model)
        self.sushumna_net = _NadiSubNetwork(self.d_model)
        self.e2_to_e1_net = _NadiSubNetwork(self.d_model)
        self.internet_bridge_net = _NadiSubNetwork(self.d_model)
        self.internet_bridge_between = ("E2", "E3")  # L6 between E2 (L4) and E3 (L7)
        self.internet_bridge_layer = 6
        # Agnya (E2) crossover mixing logits + E7->Ida->E2 & E2->E1 high-load escalation gains
        self.agnya_cross_logits = mx.zeros((3,), dtype=mx.float32)
        self.e7_overload_bypass_logit = mx.array([0.0], dtype=mx.float32)
        self.e2_overload_logit = mx.array([0.0], dtype=mx.float32)

    def bridge_internet(self, h_mid: mx.array, external_context: mx.array | None = None) -> mx.array:
        """Internet-connected Sub-Network at L6 between E2 (Agnya, L4) and E3 (Vishuddhi, L7)."""
        return self.internet_bridge_net(h_mid, prev_channel=external_context)

    def step(
        self,
        block_idx: int,
        h: mx.array,
        state: dict[str, Any] | None = None,
    ) -> tuple[mx.array, dict[str, Any]]:
        """Process one Energy Center (block_idx 0=E1 Sahastrar .. 6=E7 Mooladhara) and return `(h_regulated, next_state)`.

        - Normal load: Ida runs E6 -> E2; Pingala runs E2 -> E7; Sushumna runs E1 -> E7.
        - High load at E7 (RMS > overload_threshold): bypasses E6 -> routes directly E7 -> Ida -> E2.
        - High load at E2 (RMS > overload_threshold): routes E2 -> E1 via dedicated `e2_to_e1_net` sub-network.
        """
        b = int(block_idx)
        assert 0 <= b < self.num_blocks
        st = dict(state) if state is not None else {}

        h_in = h.astype(mx.float32)
        # E1 (Sahastrar, L1): absorb E2 -> E1 high-load escalation sub-network output if E2 was overloaded
        if b == 0 and bool(st.get("e2_overload_active", False)) and st.get("e2_to_e1_overflow") is not None:
            e2_gain = 0.5 * mx.sigmoid(self.e2_overload_logit[0])
            h_in = h_in + e2_gain * st["e2_to_e1_overflow"].astype(mx.float32)

        # Retrieve Cognitive Chunk for this Knowledge segment
        z_chunk, alpha, _ = self.chunk_bank(h_in, prev_state=st.get("z_chunk"))

        # Update 3 Nadi sub-networks + E2 -> E1 high-load sub-network
        ida = st.get("ida")
        pingala = st.get("pingala")
        ida_e6_feedback = st.get("ida_e6_feedback")
        ida_e7_direct = st.get("ida_e7_direct")
        overload_active = bool(st.get("overload_active", False))
        e2_overload_active = bool(st.get("e2_overload_active", False))
        e2_to_e1_overflow = st.get("e2_to_e1_overflow")
        sushumna = self.sushumna_net(h_in, prev_channel=st.get("sushumna"))

        if b == 0:
            # E1 (Sahastrar, L1): Crown entry; seeds Sushumna with cognitive chunk context
            sushumna = self.sushumna_net(h_in + 0.25 * z_chunk, prev_channel=st.get("sushumna"))
        elif b == 1:
            # E2 (Agnya, L4): Crossover gate — high load uses DIRECT E7->Ida->E2 (bypassing E6); normal load uses E6->Ida->E2
            if overload_active and ida_e7_direct is not None:
                bypass_gain = mx.sigmoid(self.e7_overload_bypass_logit[0])
                ida_in = bypass_gain * ida_e7_direct.astype(mx.float32)
            elif ida_e6_feedback is not None:
                ida_in = ida_e6_feedback
            else:
                ida_in = h_in
            ida_c = self.ida_net(h_in, prev_channel=ida_in)
            ping_c = self.pingala_net(h_in + 0.25 * z_chunk, prev_channel=pingala)
            w_cross = mx.softmax(self.agnya_cross_logits, axis=-1)
            ida, pingala = ida_c, ping_c
            sushumna = (
                w_cross[0] * sushumna.astype(mx.float32)
                + w_cross[1] * ida.astype(mx.float32)
                + w_cross[2] * pingala.astype(mx.float32)
            )
            # High load at E2 -> escalate upward to E1 (Sahastrar) via dedicated e2_to_e1_net sub-network
            e2_load_rms = float(mx.mean(mx.sqrt(mx.mean(sushumna * sushumna, axis=-1) + 1e-6)).item())
            e2_overload_active = e2_load_rms > self.overload_threshold
            if e2_overload_active:
                e2_to_e1_overflow = self.e2_to_e1_net(sushumna, prev_channel=ida)
            else:
                e2_to_e1_overflow = None
        elif b < 5:
            # E3 (Vishuddhi), E4 (Anahat), E5 (Nabhi): Pingala flows downward alongside Sushumna
            pingala = self.pingala_net(h_in, prev_channel=pingala)
        elif b == 5:
            # E6 (Swadisthan, L16): normal-load Ida origin (E6 -> E2); Pingala continues to E7
            ida = self.ida_net(h_in, prev_channel=ida)
            ida_e6_feedback = ida
            pingala = self.pingala_net(h_in, prev_channel=pingala)
            sushumna = (sushumna.astype(mx.float32) + 0.25 * ida.astype(mx.float32)) / 1.25
        else:
            # E7 (Mooladhara, L19): Pingala anchor (E2 -> E7); on high info load, bypass E6 -> direct E7 -> Ida -> E2
            pingala = self.pingala_net(h_in, prev_channel=pingala)
            load_rms = float(mx.mean(mx.sqrt(mx.mean(h_in * h_in, axis=-1) + 1e-6)).item())
            overload_active = load_rms > self.overload_threshold
            if overload_active:
                ida_e7_direct = self.ida_net(h_in, prev_channel=pingala)
            else:
                ida_e7_direct = None
            sushumna = (sushumna.astype(mx.float32) + 0.25 * pingala.astype(mx.float32)) / 1.25

        # Knowledge-segment gating + Hopfield EnergyBlock stabilization
        k_gate = mx.sigmoid(self.knowledge_gates[b](sushumna.astype(mx.float32)))
        h_mixed = h_in + k_gate * (sushumna.astype(mx.float32) - h_in)
        h_reg, energy = self.energy_blocks[b](h_mixed, self.chunk_bank, z_chunk=z_chunk)

        energies = list(st.get("energies", []))
        energies.append(energy)
        next_state: dict[str, Any] = {
            "z_chunk": z_chunk,
            "chunk_alpha": alpha,
            "ida": ida,
            "pingala": pingala,
            "sushumna": sushumna,
            "energies": energies,
            "ida_e6_feedback": ida_e6_feedback,
            "ida_e7_direct": ida_e7_direct,
            "overload_active": overload_active,
            "e2_overload_active": e2_overload_active,
            "e2_to_e1_overflow": e2_to_e1_overflow,
        }
        return h_reg.astype(h.dtype), next_state


class _Differentiable4P1MoE(nn.Module):
    """100% differentiable dense-MLX 1+4 / 4+1 MoE with threshold-gated 4! coordination, cognitive chunking & loops."""

    def __init__(
        self,
        orig_moe: Any,
        wg_stack: mx.array,  # (P, d_ff, D) float16/float32
        wu_stack: mx.array,  # (P, d_ff, D) float16/float32
        wd_stack: mx.array,  # (P, D, d_ff) float16/float32
        lora_rank: int = 16,
        shared_lora_rank: int | None = None,
        knowledge_first: bool = True,
        knowledge_first_token: bool = False,
        quant_bits: str = "4p1",
        adaptive_k: bool = False,
        coord_top_p: float = 0.85,
        coord_min_k: int = 1,
        coord_max_k: int | None = None,
        interlinked: bool = False,
        factorial_routing: bool = False,
        independent_pillars: bool = False,
        max_loops: int = 1,
        loop_threshold: float = 0.75,
        loop_tol: float = 0.05,
        cognitive_chunking: bool = False,
        chunk_bank: CognitiveChunkBank | None = None,
        num_chunk_slots: int = 64,
        pillar_mini_loops: int = 1,
        mini_loop_tol: float = 0.05,
        energy_block: bool = False,
    ):
        super().__init__()
        self.layer_idx = orig_moe.layer_idx
        self.num_experts = orig_moe.num_experts
        self.top_k = orig_moe.top_k
        self.gate = orig_moe.gate
        if hasattr(self.gate, "scales"):
            w_g, _ = _dequantize_linear_module_weight(self.gate)
            has_b = getattr(self.gate, "bias", None) is not None
            new_gate = nn.Linear(w_g.shape[1], w_g.shape[0], bias=has_b)
            new_gate.weight = w_g
            if has_b:
                new_gate.bias = self.gate.bias.astype(mx.float32)
            self.gate = new_gate
        else:
            if hasattr(self.gate, "weight") and self.gate.weight.dtype != mx.float32:
                self.gate.weight = self.gate.weight.astype(mx.float32)
            if hasattr(self.gate, "bias") and self.gate.bias is not None and self.gate.bias.dtype != mx.float32:
                self.gate.bias = self.gate.bias.astype(mx.float32)
        self.shared_expert = orig_moe.shared_expert
        self.shared_expert_gate = orig_moe.shared_expert_gate
        if self.shared_expert_gate is not None:
            if hasattr(self.shared_expert_gate, "scales"):
                w_sg, _ = _dequantize_linear_module_weight(self.shared_expert_gate)
                has_sb = getattr(self.shared_expert_gate, "bias", None) is not None
                new_sg = nn.Linear(w_sg.shape[1], w_sg.shape[0], bias=has_sb)
                new_sg.weight = w_sg
                if has_sb:
                    new_sg.bias = self.shared_expert_gate.bias.astype(mx.float32)
                self.shared_expert_gate = new_sg
            else:
                if hasattr(self.shared_expert_gate, "weight") and self.shared_expert_gate.weight.dtype != mx.float32:
                    self.shared_expert_gate.weight = self.shared_expert_gate.weight.astype(mx.float32)
                if (
                    hasattr(self.shared_expert_gate, "bias")
                    and self.shared_expert_gate.bias is not None
                    and self.shared_expert_gate.bias.dtype != mx.float32
                ):
                    self.shared_expert_gate.bias = self.shared_expert_gate.bias.astype(mx.float32)
        self.knowledge_first = bool(knowledge_first or knowledge_first_token)
        self.knowledge_first_token = bool(knowledge_first_token)
        self.quant_bits = str(quant_bits)
        self.adaptive_k = bool(adaptive_k)
        self.coord_top_p = float(coord_top_p)
        self.coord_min_k = max(1, min(int(coord_min_k), self.num_experts))
        self.coord_max_k = (
            self.num_experts
            if coord_max_k is None
            else max(self.coord_min_k, min(int(coord_max_k), self.num_experts))
        )
        self.interlinked = bool(interlinked)
        self.num_factorial_paths = math.factorial(self.num_experts) if 2 <= self.num_experts <= 5 else 0
        self.factorial_routing = bool(
            factorial_routing and self.interlinked and self.num_factorial_paths > 0
        )
        self.independent_pillars = bool(independent_pillars)
        self.max_loops = max(1, int(max_loops)) if self.interlinked else 1
        self.loop_threshold = float(loop_threshold)
        self.loop_tol = float(loop_tol)
        self.cognitive_chunking = bool(cognitive_chunking)
        self.pillar_mini_loops = max(1, int(pillar_mini_loops)) if self.cognitive_chunking else 1
        self.mini_loop_tol = float(mini_loop_tol)
        self.chunk_bank: CognitiveChunkBank | None = None
        self.energy_block: EnergyBlock | None = None
        self.last_chunk_state: mx.array | None = None
        self.last_chunk_weights: mx.array | None = None
        self.last_energy: mx.array | None = None
        if self.cognitive_chunking:
            d_model = int(wg_stack.shape[-1])
            self.chunk_bank = chunk_bank if chunk_bank is not None else CognitiveChunkBank(d_model, num_chunks=num_chunk_slots)
            self.chunk_blend_logit = mx.array([0.0], dtype=mx.float32)
            self.chunk_route_scale = mx.array([0.25], dtype=mx.float32)
            self.pillar_chunk_beta = mx.full((self.num_experts,), 0.25, dtype=mx.float32)
            self.pillar_mini_scales = mx.array(
                [
                    [1.0] + [0.25 / (2 ** (mr - 1)) for mr in range(1, self.pillar_mini_loops)]
                    for _ in range(self.num_experts)
                ],
                dtype=mx.float32,
            )
            if energy_block:
                self.energy_block = EnergyBlock(d_model)

        # Keep base merged pillar matrices FROZEN in FP32 so pretrained features are never overwritten
        self.wg_stack = wg_stack.astype(mx.float32)
        self.wu_stack = wu_stack.astype(mx.float32)
        self.wd_stack = wd_stack.astype(mx.float32)
        # Trainable per-pillar output gain (corrects any residual SwiGLU amplitude shift)
        self.pillar_scale = mx.ones((self.num_experts,), dtype=mx.float32)
        # Learned (P, P) inter-pillar coupling matrix + iterative refinement loop gains
        init_link = getattr(orig_moe, "pillar_link", None)
        if init_link is not None and init_link.shape == (self.num_experts, self.num_experts):
            self.pillar_link = init_link.astype(mx.float32)
        else:
            self.pillar_link = mx.zeros((self.num_experts, self.num_experts), dtype=mx.float32)
        init_ls = getattr(orig_moe, "loop_scales", None)
        if init_ls is not None and init_ls.shape == (self.max_loops,):
            self.loop_scales = init_ls.astype(mx.float32)
        else:
            self.loop_scales = mx.array(
                [1.0] + [0.25 / (2 ** (r - 1)) for r in range(1, self.max_loops)], dtype=mx.float32
            )
        init_fb = getattr(orig_moe, "loop_feedback", None)
        if init_fb is not None and init_fb.size == 1:
            self.loop_feedback = init_fb.reshape(1).astype(mx.float32)
        else:
            self.loop_feedback = mx.array([0.25], dtype=mx.float32)

        # 4! (24-way) threshold-gated Knowledge-to-Pillar factorial coordinator + independent/interconnected dual path
        self.perm_gate: nn.Linear | None = None
        self.link_mix_gate: nn.Linear | None = None
        self._perm_pos_oh: mx.array | None = None
        self._perm_adj_flat: mx.array | None = None
        if self.factorial_routing:
            d_in = int(self.gate.weight.shape[-1])
            n_perm = self.num_factorial_paths
            self.perm_gate = nn.Linear(d_in, n_perm, bias=False)
            orig_pg = getattr(orig_moe, "perm_gate", None)
            if orig_pg is not None and hasattr(orig_pg, "weight") and orig_pg.weight.shape == (n_perm, d_in):
                self.perm_gate.weight = orig_pg.weight.astype(mx.float32)
            else:
                self.perm_gate.weight = mx.zeros((n_perm, d_in), dtype=mx.float32)

            self.link_mix_gate = nn.Linear(d_in, 1, bias=False)
            orig_lm = getattr(orig_moe, "link_mix_gate", None)
            if orig_lm is not None and hasattr(orig_lm, "weight") and orig_lm.weight.shape == (1, d_in):
                self.link_mix_gate.weight = orig_lm.weight.astype(mx.float32)
            else:
                self.link_mix_gate.weight = mx.zeros((1, d_in), dtype=mx.float32)

            init_pr = getattr(orig_moe, "perm_rank_logits", None)
            if init_pr is not None and init_pr.shape == (self.num_experts,):
                self.perm_rank_logits = init_pr.astype(mx.float32)
            else:
                self.perm_rank_logits = mx.linspace(1.0, -1.0, self.num_experts, dtype=mx.float32)

            init_ig = getattr(orig_moe, "indep_gate_logits", None)
            if init_ig is not None and init_ig.shape == (self.num_experts,):
                self.indep_gate_logits = init_ig.astype(mx.float32)
            else:
                self.indep_gate_logits = mx.zeros((self.num_experts,), dtype=mx.float32)

            init_fs = getattr(orig_moe, "factorial_strength", None)
            if init_fs is not None and init_fs.size == 1:
                self.factorial_strength = init_fs.reshape(1).astype(mx.float32)
            else:
                self.factorial_strength = mx.array([0.0], dtype=mx.float32)

            self._perm_pos_oh, perm_adj = build_factorial_basis(self.num_experts)
            self._perm_adj_flat = perm_adj.reshape(n_perm, self.num_experts * self.num_experts)

        # Lightweight LoRA adapters on all P routed pillars (folded back into base weights before packing)
        # Use rsLoRA scaling (1 / sqrt(r)) so higher ranks never amplify SwiGLU norms into FP16 overflow.
        self.has_pillar_lora = False
        self.pillar_lora_scale = 1.0
        if lora_rank > 0:
            P, d_ff, D = self.wg_stack.shape
            r = min(int(lora_rank), d_ff, D)
            self.pillar_lora_scale = 1.0 / math.sqrt(max(r / 16.0, 1.0))
            self.wg_lora_a = mx.random.normal((P, r, D), dtype=mx.float32) * (1.0 / math.sqrt(D))
            self.wg_lora_b = mx.zeros((P, d_ff, r), dtype=mx.float32)
            self.wu_lora_a = mx.random.normal((P, r, D), dtype=mx.float32) * (1.0 / math.sqrt(D))
            self.wu_lora_b = mx.zeros((P, d_ff, r), dtype=mx.float32)
            self.wd_lora_a = mx.random.normal((P, r, d_ff), dtype=mx.float32) * (1.0 / math.sqrt(d_ff))
            self.wd_lora_b = mx.zeros((P, D, r), dtype=mx.float32)
            self.has_pillar_lora = True

        self.has_lora = False
        eff_shared_rank = lora_rank if shared_lora_rank is None else int(shared_lora_rank)
        if self.shared_expert is not None and eff_shared_rank > 0:
            self.shared_expert.gate_proj = _LoRALinear(self.shared_expert.gate_proj, rank=eff_shared_rank)
            self.shared_expert.up_proj = _LoRALinear(self.shared_expert.up_proj, rank=eff_shared_rank)
            self.shared_expert.down_proj = _LoRALinear(self.shared_expert.down_proj, rank=eff_shared_rank)
            self.has_lora = True

    def merged_pillar_weights(self) -> tuple[mx.array, mx.array, mx.array]:
        """Fold pillar LoRA deltas back into the frozen base `(wg_stack, wu_stack, wd_stack)`."""
        if not self.has_pillar_lora:
            return self.wg_stack, self.wu_stack, self.wd_stack
        s = self.pillar_lora_scale
        wg = self.wg_stack + (self.wg_lora_b @ self.wg_lora_a) * s
        wu = self.wu_stack + (self.wu_lora_b @ self.wu_lora_a) * s
        wd = self.wd_stack + (self.wd_lora_b @ self.wd_lora_a) * s
        return wg, wu, wd

    def _compute_shared(self, x: mx.array) -> mx.array:
        sh = self.shared_expert(x)
        if self.shared_expert_gate is not None:
            sh = mx.sigmoid(self.shared_expert_gate(x.astype(mx.float32))).astype(sh.dtype) * sh
        return sh

    def _route_probs(self, logits: mx.array) -> tuple[mx.array, mx.array]:
        if self.adaptive_k:
            return adaptive_coord_probs(
                logits,
                coord_top_p=self.coord_top_p,
                coord_min_k=self.coord_min_k,
                coord_max_k=self.coord_max_k,
            )
        p_full = mx.softmax(logits.astype(mx.float32), axis=-1)
        conf = mx.max(p_full, axis=-1)
        if self.top_k < self.num_experts:
            top_idx = mx.stop_gradient(mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k])
            top_logits = mx.take_along_axis(logits, top_idx, axis=-1)
            top_probs = mx.softmax(top_logits, axis=-1)
            one_hot = mx.arange(self.num_experts, dtype=top_idx.dtype) == top_idx[..., None]
            probs = mx.sum(top_probs[..., None] * one_hot.astype(mx.float32), axis=-2)
        else:
            probs = p_full
        return probs, conf

    def _eval_all_pillars(
        self,
        x_step: mx.array,
        wg_eff: mx.array,
        wu_eff: mx.array,
        wd_eff: mx.array,
        z_chunk: mx.array | None = None,
    ) -> list[mx.array]:
        if not (self.cognitive_chunking and (self.pillar_mini_loops > 1 or z_chunk is not None)):
            x_w = x_step.astype(wg_eff.dtype)
            outs: list[mx.array] = []
            for p in range(self.num_experts):
                g = x_w @ wg_eff[p].T
                u = x_w @ wu_eff[p].T
                h = nn.silu(g) * u
                outs.append((h @ wd_eff[p].T).astype(mx.float32) * self.pillar_scale[p])
            return outs

        outs = []
        x_f32 = x_step.astype(mx.float32)
        for p in range(self.num_experts):
            h_p = x_f32
            y_p_acc = mx.zeros_like(x_f32)
            beta_p = mx.clip(self.pillar_chunk_beta[p], -1.0, 1.0)
            active_p: mx.array | None = None
            for mr in range(self.pillar_mini_loops):
                inp_p = (h_p + beta_p * z_chunk) if z_chunk is not None else h_p
                inp_w = inp_p.astype(wg_eff.dtype)
                g = inp_w @ wg_eff[p].T
                u = inp_w @ wu_eff[p].T
                delta_p = ((nn.silu(g) * u) @ wd_eff[p].T).astype(mx.float32) * self.pillar_scale[p]
                step_p = self.pillar_mini_scales[p, mr] * delta_p
                if mr == 0:
                    y_p_acc = step_p
                    active_p = mx.ones(x_f32.shape[:-1], dtype=mx.bool_)
                else:
                    assert active_p is not None
                    y_p_acc = y_p_acc + mx.where(active_p[..., None], step_p, mx.array(0.0, dtype=mx.float32))
                    step_norm = mx.sqrt(mx.sum(step_p * step_p, axis=-1) + 1e-12)
                    tot_norm = mx.sqrt(mx.sum(y_p_acc * y_p_acc, axis=-1) + 1e-12)
                    converged_p = (step_norm / tot_norm) < self.mini_loop_tol
                    active_p = active_p & (~converged_p)
                if mr + 1 < self.pillar_mini_loops:
                    h_p = x_f32 + 0.25 * y_p_acc
            outs.append(y_p_acc)
        return outs

    def _compute_coord_weights(
        self, route_in: mx.array, link_mat: mx.array | None
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Threshold-gated 4! (24-way) Knowledge-to-Pillar weights + independent/interconnected dual path.

        If direct +1 Knowledge -> 4 Pillars already meets `conf_d >= loop_threshold`, the 4! expansion
        is bypassed (exact mathematical parity with runtime early-exit).
        """
        if self.factorial_routing and self.perm_gate is not None and self.link_mix_gate is not None:
            P = self.num_experts
            base_logits = self.gate(route_in).astype(mx.float32)
            probs_d, conf_d = self._route_probs(base_logits)
            eye = mx.eye(P, dtype=mx.float32)
            static_link_off = mx.tanh(self.pillar_link.astype(mx.float32)) * 0.5 * (1.0 - eye)
            indep_gain = 2.0 * mx.sigmoid(self.indep_gate_logits)
            link_mix = mx.sigmoid(self.link_mix_gate(route_in).astype(mx.float32))
            w_direct = probs_d * indep_gain + link_mix * (probs_d @ static_link_off)
            need_fact = conf_d < self.loop_threshold

            q_perm = mx.softmax(self.perm_gate(route_in).astype(mx.float32), axis=-1)
            rank_w = mx.softmax(self.perm_rank_logits, axis=-1)
            perm_prios = self._perm_pos_oh @ rank_w  # type: ignore[operator]
            logits_f = base_logits + 0.5 * (q_perm @ perm_prios)
            probs_f, conf_f = self._route_probs(logits_f)
            dyn_adj = (q_perm @ self._perm_adj_flat).reshape(*q_perm.shape[:-1], P, P)  # type: ignore[operator]
            fact_beta = 0.5 * mx.sigmoid(self.factorial_strength[0])
            link_off_f = static_link_off + fact_beta * dyn_adj
            w_fact = probs_f * indep_gain + link_mix * mx.sum(probs_f[..., :, None] * link_off_f, axis=-2)

            probs = mx.where(need_fact[..., None], probs_f, probs_d)
            w_eff = mx.where(need_fact[..., None], w_fact, w_direct)
            conf = mx.where(need_fact, conf_f, conf_d)
            return probs, w_eff, conf

        logits = self.gate(route_in)
        probs, conf = self._route_probs(logits)
        w_eff = (probs @ link_mat) if link_mat is not None else probs
        return probs, w_eff, conf

    def forward_independent_pillar(
        self, pillar_idx: int, x: mx.array, *, include_knowledge: bool = True
    ) -> mx.array:
        """Execute a single pillar independently (matches `FastSlab*.run_independent_pillar`)."""
        p = int(pillar_idx)
        orig_dtype = x.dtype
        wg_eff, wu_eff, wd_eff = self.merged_pillar_weights()
        if self.quant_bits == "4p1":
            wg_eff, wu_eff, wd_eff = _ste_q4p1(wg_eff), _ste_q4p1(wu_eff), _ste_q4p1(wd_eff)
        elif self.quant_bits == "16p1":
            wg_eff, wu_eff, wd_eff = _ste_q16p1(wg_eff), _ste_q16p1(wu_eff), _ste_q16p1(wd_eff)
        x_w = x.astype(wg_eff.dtype)
        y_p = ((nn.silu(x_w @ wg_eff[p].T) * (x_w @ wu_eff[p].T)) @ wd_eff[p].T).astype(mx.float32) * self.pillar_scale[p]
        if self.factorial_routing:
            y_p = y_p * (2.0 * mx.sigmoid(self.indep_gate_logits[p]))
        if include_knowledge and self.shared_expert is not None:
            y_p = y_p + self._compute_shared(x).astype(mx.float32)
        return y_p.astype(orig_dtype)

    def __call__(
        self,
        x: mx.array,
        first_token_mask: mx.array | None = None,
        *,
        return_aux: bool = False,
        chunk_state: mx.array | None = None,
    ) -> mx.array | tuple[mx.array, list[mx.array], mx.array, mx.array | None]:
        orig_dtype = x.dtype
        k_out: mx.array | None = None
        if self.knowledge_first and self.shared_expert is not None:
            k_out = self._compute_shared(x)

        z_chunk: mx.array | None = None
        if self.cognitive_chunking and self.chunk_bank is not None:
            chunk_q_in = (x.astype(mx.float32) + k_out.astype(mx.float32)) if k_out is not None else x.astype(mx.float32)
            z_chunk, chunk_alpha, _ = self.chunk_bank(
                chunk_q_in, prev_state=chunk_state, blend_logit=self.chunk_blend_logit
            )
            self.last_chunk_state = z_chunk
            self.last_chunk_weights = chunk_alpha

        wg_eff, wu_eff, wd_eff = self.merged_pillar_weights()
        if self.quant_bits == "4p1":
            wg_eff = _ste_q4p1(wg_eff)
            wu_eff = _ste_q4p1(wu_eff)
            wd_eff = _ste_q4p1(wd_eff)
        elif self.quant_bits == "16p1":
            wg_eff = _ste_q16p1(wg_eff)
            wu_eff = _ste_q16p1(wu_eff)
            wd_eff = _ste_q16p1(wd_eff)

        link_mat = build_pillar_link_matrix(self.pillar_link) if (self.interlinked and not self.factorial_routing) else None
        fb_gain = mx.clip(self.loop_feedback[0], 0.0, 0.5) if self.interlinked else mx.array(0.0, dtype=mx.float32)

        x_cur = x.astype(mx.float32)
        y_routed = mx.zeros_like(x, dtype=mx.float32)
        active_mask: mx.array | None = None
        y_pillars_r0: list[mx.array] = []
        probs_r0: mx.array | None = None

        for r in range(self.max_loops):
            route_in = (x_cur + k_out.astype(mx.float32)) if k_out is not None else x_cur
            if z_chunk is not None:
                route_in = route_in + mx.clip(self.chunk_route_scale[0], 0.0, 1.0) * z_chunk
            probs, w_eff, conf = self._compute_coord_weights(route_in, link_mat)
            pillar_outs = self._eval_all_pillars(x_cur, wg_eff, wu_eff, wd_eff, z_chunk=z_chunk)
            y_step = mx.zeros_like(x_cur, dtype=mx.float32)
            for p in range(self.num_experts):
                y_step = y_step + pillar_outs[p] * w_eff[..., p : p + 1]
            step_gain = self.loop_scales[r] if self.interlinked else mx.array(1.0, dtype=mx.float32)
            if r == 0:
                y_routed = step_gain * y_step
                active_mask = conf < self.loop_threshold
                if return_aux:
                    y_pillars_r0 = pillar_outs
                    probs_r0 = probs
            else:
                assert active_mask is not None
                y_routed = y_routed + mx.where(active_mask[..., None], step_gain * y_step, mx.array(0.0, dtype=mx.float32))
                # Stop refining tokens that hit coordinator confidence OR state convergence tolerance
                step_norm = mx.sqrt(mx.sum((step_gain * y_step) ** 2, axis=-1) + 1e-12)
                tot_norm = mx.sqrt(mx.sum(y_routed ** 2, axis=-1) + 1e-12)
                converged = (step_norm / tot_norm) < self.loop_tol
                active_mask = active_mask & (conf < self.loop_threshold) & (~converged)

            if r + 1 < self.max_loops:
                x_cur = x.astype(mx.float32) + fb_gain * y_routed

        if self.knowledge_first_token and k_out is not None and x.ndim == 3:
            if first_token_mask is None:
                first_token_mask = mx.arange(x.shape[1]) == 0
            y_routed = mx.where(first_token_mask[:, None], 0, y_routed)

        if k_out is not None:
            y_routed = y_routed + k_out.astype(mx.float32)
        elif self.shared_expert is not None:
            k_out = self._compute_shared(x)
            y_routed = y_routed + k_out.astype(mx.float32)

        if self.energy_block is not None and self.chunk_bank is not None:
            y_routed, energy_val = self.energy_block(y_routed, self.chunk_bank, z_chunk=z_chunk)
            self.last_energy = energy_val
        else:
            self.last_energy = None

        y_final = y_routed.astype(orig_dtype)
        if return_aux:
            assert probs_r0 is not None
            return y_final, y_pillars_r0, probs_r0, k_out
        return y_final


def _clip_grads(grads: Any, max_norm: float = 1.0) -> Any:
    flat = [g for _, g in tree_flatten(grads) if isinstance(g, mx.array)]
    if not flat:
        return grads
    total_sq = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in flat)
    norm = mx.sqrt(total_sq + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / norm)
    return tree_map(lambda g: (g * scale).astype(g.dtype) if isinstance(g, mx.array) else g, grads)


def distill_single_layer_moe(
    dm: _Differentiable4P1MoE,
    x_in: mx.array,
    y_teacher: mx.array,
    *,
    steps: int = 32,
    lr: float = 1e-3,
    train_pillars: bool = True,
    prompt_starts: tuple[int, ...] = (0,),
    x_teacher_in: mx.array | None = None,
    closed_loop_weight: float = 0.75,
    indep_solo_weight: float = 0.05,
    indep_ortho_weight: float = 0.01,
    pillar_loss_weights: tuple[float, ...] = (1.0, 1.0, 2.0, 2.0),
) -> tuple[float, float]:
    """Distill a single `_Differentiable4P1MoE` layer locally against teacher `(x_in, y_teacher)`.

    When `x_teacher_in` is provided (closed-loop sequential distillation), optimizes a weighted blend
    of student-input correction (`x_in` from already-compressed layers `0..i-1`) and clean teacher
    anchor (`x_teacher_in`) against `y_teacher`.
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
    if train_pillars and dm.has_pillar_lora:
        unfreeze_keys.extend(
            ["wg_lora_a", "wg_lora_b", "wu_lora_a", "wu_lora_b", "wd_lora_a", "wd_lora_b"]
        )
    dm.unfreeze(keys=unfreeze_keys, recurse=False)
    if dm.has_lora and dm.shared_expert is not None:
        for proj in (dm.shared_expert.gate_proj, dm.shared_expert.up_proj, dm.shared_expert.down_proj):
            proj.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    y_tgt = y_teacher.astype(mx.float32)
    y_norm_sq = mx.sum(y_tgt * y_tgt) + 1e-8
    starts = mx.array(prompt_starts, dtype=mx.int32)
    first_mask = mx.zeros((x_in.shape[1],), dtype=mx.bool_)
    first_mask[starts] = True
    use_blend = x_teacher_in is not None and x_teacher_in.shape == x_in.shape
    w_cl = float(np.clip(closed_loop_weight, 0.0, 1.0))
    use_indep_aux = bool(dm.independent_pillars and (indep_solo_weight > 0.0 or indep_ortho_weight > 0.0))
    base_wg_sq = float(mx.sum(dm.wg_stack * dm.wg_stack).item()) + 1e-6
    base_wu_sq = float(mx.sum(dm.wu_stack * dm.wu_stack).item()) + 1e-6
    base_wd_sq = float(mx.sum(dm.wd_stack * dm.wd_stack).item()) + 1e-6

    def _single_loss(mod: _Differentiable4P1MoE, x_b: mx.array) -> mx.array:
        if use_indep_aux:
            y_hat_raw, y_pillars_r0, probs_r0, k_out_r0 = mod(x_b, first_mask, return_aux=True)  # type: ignore[misc]
            y_hat = y_hat_raw.astype(mx.float32)
        else:
            y_hat = mod(x_b, first_mask).astype(mx.float32)  # type: ignore[union-attr]
            y_pillars_r0 = []
            probs_r0 = None
            k_out_r0 = None

        diff = y_hat - y_tgt
        rel_mse = mx.sum(diff * diff) / y_norm_sq
        dot = mx.sum(y_hat * y_tgt, axis=-1)
        denom = mx.sqrt(mx.sum(y_hat * y_hat, axis=-1) + 1e-6) * mx.sqrt(mx.sum(y_tgt * y_tgt, axis=-1) + 1e-6)
        cos_loss = mx.mean(1.0 - dot / denom)
        total = rel_mse + 0.25 * cos_loss
        if mod.knowledge_first_token and mod.shared_expert is not None and prompt_starts:
            k_only = y_hat[:, starts, :]
            t_sub = y_tgt[:, starts, :]
            k_diff = k_only - t_sub
            k_rel = mx.sum(k_diff * k_diff) / (mx.sum(t_sub * t_sub) + 1e-8)
            total = total + 0.15 * k_rel

        # Relative LoRA norm anchor prevents SwiGLU cubic weight blowup (FP16 overflow on unseen prompts)
        if mod.has_pillar_lora:
            s2 = float(mod.pillar_lora_scale) ** 2
            dg = mod.wg_lora_b @ mod.wg_lora_a
            du = mod.wu_lora_b @ mod.wu_lora_a
            dd = mod.wd_lora_b @ mod.wd_lora_a
            rel_delta = (
                mx.sum(dg * dg) / base_wg_sq
                + mx.sum(du * du) / base_wu_sq
                + mx.sum(dd * dd) / base_wd_sq
            ) * s2
            total = total + 0.005 * rel_delta

        if use_indep_aux and y_pillars_r0 and probs_r0 is not None:
            P = mod.num_experts
            indep_gain = (
                2.0 * mx.sigmoid(mod.indep_gate_logits)
                if mod.factorial_routing
                else mx.ones((P,), dtype=mx.float32)
            )
            r0_gain = mod.loop_scales[0] if mod.interlinked else mx.array(1.0, dtype=mx.float32)
            # 1) Independent solo capability (with 2.0x high-training emphasis on P2 memory_vision & P3 philosophy_emotion)
            if indep_solo_weight > 0.0:
                top1 = mx.stop_gradient(mx.argmax(probs_r0, axis=-1))
                p_weights = [
                    float(pillar_loss_weights[p]) if p < len(pillar_loss_weights) else 1.0
                    for p in range(P)
                ]
                tok_w = mx.ones(top1.shape, dtype=mx.float32)
                y_solo = mx.zeros_like(y_tgt, dtype=mx.float32)
                for p in range(P):
                    m_p = (top1 == p).astype(mx.float32)
                    tok_w = tok_w + m_p * (p_weights[p] - 1.0)
                    y_solo = y_solo + m_p[..., None] * (r0_gain * y_pillars_r0[p] * indep_gain[p])
                if k_out_r0 is not None:
                    y_solo = y_solo + k_out_r0.astype(mx.float32)
                solo_diff = y_solo - y_tgt
                solo_loss = mx.sum(tok_w[..., None] * (solo_diff * solo_diff)) / (
                    mx.sum(tok_w[..., None] * (y_tgt * y_tgt)) + 1e-8
                )
                total = total + float(indep_solo_weight) * solo_loss

            # 2) Pillar diversity / orthogonality: penalize pairwise squared cosine similarity across the 4 pillars
            if indep_ortho_weight > 0.0 and P > 1:
                unit_outs = [
                    yp / mx.sqrt(mx.sum(yp * yp, axis=-1, keepdims=True) + 1e-6)
                    for yp in y_pillars_r0
                ]
                pair_sq = mx.array(0.0, dtype=mx.float32)
                n_pairs = 0
                for i in range(P):
                    for j in range(i + 1, P):
                        c_ij = mx.sum(unit_outs[i] * unit_outs[j], axis=-1)
                        pair_sq = pair_sq + mx.mean(c_ij * c_ij)
                        n_pairs += 1
                if n_pairs > 0:
                    total = total + float(indep_ortho_weight) * (pair_sq / n_pairs)
        return total

    def _loss_fn(mod: _Differentiable4P1MoE, x_b: mx.array) -> mx.array:
        loss_s = _single_loss(mod, x_b)
        if use_blend and w_cl < 1.0:
            assert x_teacher_in is not None
            return w_cl * loss_s + (1.0 - w_cl) * _single_loss(mod, x_teacher_in)
        return loss_s

    init_val = _loss_fn(dm, x_in)
    mx.eval(init_val)
    init_loss = float(init_val.item())

    lr_schedule = optim.cosine_decay(lr, max(steps, 1), end=lr * 0.1)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=1e-2)
    loss_and_grad = nn.value_and_grad(dm, _loss_fn)

    for _ in range(steps):
        loss, grads = loss_and_grad(dm, x_in)
        grads = _clip_grads(grads, max_norm=1.0)
        optimizer.update(dm, grads)
        mx.eval(loss, dm.parameters(), optimizer.state)

    final_val = _loss_fn(dm, x_in)
    mx.eval(final_val)
    return init_loss, float(final_val.item())


class _MLPInputOnlyCapture:
    """Zero-compute MLP hook capturing exact student activations entering `layer.mlp`."""

    def __init__(self, x_buf: list[np.ndarray], max_per_prompt: int):
        self._x_buf = x_buf
        self._max_per_prompt = max_per_prompt

    def __call__(self, x: mx.array) -> mx.array:
        D = x.shape[-1]
        x_flat = x.reshape(-1, D)
        n = x_flat.shape[0]
        if self._max_per_prompt > 0 and n > self._max_per_prompt:
            positions = mx.array(np.linspace(0, n - 1, self._max_per_prompt, dtype=np.int32))
            x_flat = x_flat[positions]
        x_f16 = x_flat.astype(mx.float16)
        mx.eval(x_f16)
        self._x_buf.append(np.asarray(x_f16))
        return mx.zeros_like(x)


def _capture_student_layer_entry(
    model: nn.Module,
    container: Any,
    samples: tuple[tuple[int, ...], ...],
) -> tuple[list[mx.array], list[list[tuple[tuple, dict]]]]:
    """Capture initial hidden states entering layer 0 and exact per-layer `(args, kwargs)` for every prompt."""
    orig_layers = list(container.layers)
    n_layers = len(orig_layers)
    student_h: list[mx.array] = []
    call_meta: list[list[tuple[tuple, dict]]] = []

    for token_ids in samples:
        per_layer_args: list[tuple[tuple, dict]] = [((), {}) for _ in range(n_layers)]
        h0_holder: list[mx.array] = []

        class _PassthroughLayer(nn.Module):
            def __init__(self, idx: int):
                super().__init__()
                self._idx = idx

            def __call__(self, h: mx.array, *args, **kwargs) -> mx.array:
                if self._idx == 0:
                    h0_holder.append(h)
                per_layer_args[self._idx] = (args, kwargs)
                return h

        container.layers = [_PassthroughLayer(j) for j in range(n_layers)]
        try:
            inp = mx.array([list(token_ids)], dtype=mx.int32)
            _ = model(inp)
            if h0_holder:
                mx.eval(h0_holder[0])
        finally:
            container.layers = orig_layers

        if h0_holder:
            student_h.append(h0_holder[0])
            call_meta.append(per_layer_args)
    return student_h, call_meta


_SAFETENSORS_DTYPE_TO_MX = {
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
    "I32": mx.int32,
    "U32": mx.uint32,
    "I64": mx.int64,
    "U64": mx.uint64,
    "I16": mx.int16,
    "U16": mx.uint16,
    "I8": mx.int8,
    "U8": mx.uint8,
    "BOOL": mx.bool_,
}


def _patch_safetensors_streaming(
    src_path: Path,
    dst_path: Path,
    updates: dict[str, mx.array],
    chunk_bytes: int = 64 * 1024 * 1024,
) -> None:
    """Patch a safetensors file in-place using <=64 MB RAM (never loads 40+ GB BF16 PLE tables into RAM)."""
    if not updates:
        if src_path.resolve() != dst_path.resolve():
            shutil.copy2(src_path, dst_path)
        return

    with open(src_path, "rb") as f_src:
        hdr_len = struct.unpack("<Q", f_src.read(8))[0]
        src_hdr = json.loads(f_src.read(hdr_len).decode("utf-8"))
    src_data_start = 8 + hdr_len

    typed_updates: dict[str, mx.array] = {}
    drop_keys: set[str] = set()
    for k, v in updates.items():
        if k.endswith(
            (
                ".mlp.pillar_link",
                ".mlp.loop_scales",
                ".mlp.loop_feedback",
                ".mlp.perm_gate.weight",
                ".mlp.perm_rank_logits",
                ".mlp.indep_gate_logits",
                ".mlp.link_mix_gate.weight",
                ".mlp.factorial_strength",
            )
        ):
            typed_updates[k] = v.astype(mx.float32)
        elif k in src_hdr:
            stem = k.removesuffix(".weight")
            if k.endswith(".weight") and f"{stem}.scales" in src_hdr:
                typed_updates[k] = v.astype(mx.bfloat16)
                drop_keys.add(f"{stem}.scales")
                drop_keys.add(f"{stem}.biases")
            else:
                target_dt = _SAFETENSORS_DTYPE_TO_MX.get(str(src_hdr[k].get("dtype", "")), v.dtype)
                typed_updates[k] = v.astype(target_dt)
        else:
            typed_updates[k] = v

    mx.eval(*typed_updates.values())
    # Must end with .safetensors so mx.save_safetensors does not append an extra suffix!
    upd_tmp = dst_path.with_name(dst_path.stem + ".upd.tmp.safetensors")
    out_tmp = dst_path.with_name(dst_path.stem + ".patch.tmp.safetensors")
    try:
        mx.save_safetensors(str(upd_tmp), typed_updates)
        with open(upd_tmp, "rb") as f_upd:
            upd_hdr_len = struct.unpack("<Q", f_upd.read(8))[0]
            upd_hdr = json.loads(f_upd.read(upd_hdr_len).decode("utf-8"))
        upd_data_start = 8 + upd_hdr_len

        out_hdr: dict[str, Any] = {}
        if "__metadata__" in src_hdr:
            out_hdr["__metadata__"] = src_hdr["__metadata__"]

        copy_plan: list[tuple[str, int, int]] = []  # ("src" | "upd", abs_start, nbytes)
        cursor = 0
        for k, meta in src_hdr.items():
            if k == "__metadata__" or k in drop_keys or k in upd_hdr:
                continue
            s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            nb = s1 - s0
            out_hdr[k] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [cursor, cursor + nb]}
            copy_plan.append(("src", src_data_start + s0, nb))
            cursor += nb
        for k, meta in upd_hdr.items():
            if k == "__metadata__":
                continue
            s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            nb = s1 - s0
            out_hdr[k] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [cursor, cursor + nb]}
            copy_plan.append(("upd", upd_data_start + s0, nb))
            cursor += nb

        hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
        with open(src_path, "rb") as f_src, open(upd_tmp, "rb") as f_upd, open(out_tmp, "wb") as f_out:
            f_out.write(struct.pack("<Q", len(hdr_bytes)))
            f_out.write(hdr_bytes)
            for origin, abs_off, nb in copy_plan:
                f_in = f_src if origin == "src" else f_upd
                f_in.seek(abs_off)
                rem = nb
                while rem > 0:
                    buf = f_in.read(min(chunk_bytes, rem))
                    if not buf:
                        raise EOFError(f"Unexpected EOF while streaming safetensors from {origin}")
                    f_out.write(buf)
                    rem -= len(buf)
            f_out.flush()
            os.fsync(f_out.fileno())
        os.replace(str(out_tmp), str(dst_path))
    finally:
        for tmp in (upd_tmp, out_tmp):
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass


def calibrate_4plus1_routers_kl(
    out_dir: Path,
    layer_io: list[tuple[np.ndarray, np.ndarray]],
    *,
    bits: str = "4p1",
    steps: int = 32,
    lr: float = 2e-3,
    temperature: float = 2.0,
    lora_rank: int = 16,
    shared_lora_rank: int | None = None,
    max_um_gb: float = 8.0,
    prompt_starts: tuple[int, ...] = (0,),
    closed_loop: bool = True,
    closed_loop_weight: float = 0.75,
    calibration_samples: tuple[tuple[int, ...], ...] = (),
    max_per_prompt: int = 0,
    max_layer_io_tokens: int = 0,
    indep_solo_weight: float = 0.05,
    indep_ortho_weight: float = 0.01,
    pillar_loss_weights: tuple[float, ...] = (1.0, 1.0, 2.0, 2.0),
    gemma_repair: GemmaRepairConfig | None = None,
) -> tuple[float, float]:
    """Sequential closed-loop (or open-loop) differentiable distillation for 1+4 / 4+1 checkpoints.

    When `closed_loop=True` and `calibration_samples` are provided, propagates the actual student
    hidden states sequentially through layers `0..N-1` (using post-quantization 4+1 STE weights on
    distilled layers and full 256-expert weights on escaped layers) so each downstream layer corrects
    upstream compression drift rather than compounding open-loop error.
    """
    del temperature  # kept for signature compatibility
    if not layer_io or steps <= 0:
        return 0.0, 0.0

    from .moe_runtime import configure_dynamic_slab, load_nplus1_model

    _model, _tok, store, moes, _ = load_nplus1_model(
        out_dir,
        mode=bits,
        top_p=1.0,
        min_k=1,
        entropy_pruning=False,
        warmth_boost=0.0,
        zero_sync=False,
    )
    try:
        configure_dynamic_slab(moes, store, max_um_gb=max_um_gb, model=_model)
        cfg_json = json.loads((out_dir / "config.json").read_text())
        tc = cfg_json.get("text_config", cfg_json)
        d_model = int(tc["hidden_size"])
        d_ff = int(tc["moe_intermediate_size"])
        num_pillars = int(tc["num_experts"])
        esc_set = {int(x) for x in (cfg_json.get("nplus1_escape_layers") or {}).get("layers", [])}
        kf_cfg = cfg_json.get("nplus1_knowledge_first") or {}
        kf_enabled = bool(kf_cfg.get("enabled", True))
        kf_first_token = bool(kf_cfg.get("first_token_only", False))
        kf_adaptive_k = bool(kf_cfg.get("adaptive_k", False))
        kf_coord_top_p = float(kf_cfg.get("coord_top_p", 0.85))
        kf_coord_min_k = int(kf_cfg.get("coord_min_k", 1))
        kf_coord_max_k = int(kf_cfg.get("coord_max_k", num_pillars))
        kf_interlinked = bool(kf_cfg.get("interlinked", False))
        kf_factorial = bool(kf_cfg.get("factorial_routing", False))
        kf_independent = bool(kf_cfg.get("independent_pillars", kf_factorial))
        kf_max_loops = int(kf_cfg.get("max_loops", 1))
        kf_loop_threshold = float(kf_cfg.get("loop_threshold", 0.75))
        kf_loop_tol = float(kf_cfg.get("loop_tol", 0.05))
        kf_cognitive_chunking = bool(kf_cfg.get("cognitive_chunking", False))
        kf_num_chunk_slots = int(kf_cfg.get("num_chunk_slots", 64))
        kf_pillar_mini_loops = int(kf_cfg.get("pillar_mini_loops", 1))
        kf_mini_loop_tol = float(kf_cfg.get("mini_loop_tol", 0.05))
        kf_energy_blocks = bool(kf_cfg.get("energy_blocks", False))
        kf_energy_block_stride = int(kf_cfg.get("energy_block_stride", 3))
        subtle_controller = (
            SubtleSystemController(d_model=d_model, num_chunks=kf_num_chunk_slots)
            if (kf_cognitive_chunking and kf_energy_blocks)
            else None
        )
        shared_chunk_bank = (
            subtle_controller.chunk_bank
            if subtle_controller is not None
            else (CognitiveChunkBank(d_model=d_model, num_chunks=kf_num_chunk_slots) if kf_cognitive_chunking else None)
        )
        comp_moes = [(pos, m) for pos, m in enumerate(moes) if m.layer_idx not in esc_set]
        n_comp_layers = len(comp_moes)

        container = _model.model if (hasattr(_model, "model") and hasattr(_model.model, "layers")) else _model
        use_closed_loop = bool(closed_loop and calibration_samples and n_comp_layers > 0)
        student_h: list[mx.array] = []
        call_meta: list[list[tuple[tuple, dict]]] = []
        if use_closed_loop:
            student_h, call_meta = _capture_student_layer_entry(_model, container, calibration_samples)
            if not student_h:
                use_closed_loop = False

        encoder = EncoderRegistry.get(bits)
        out_layout, pack_path, out_header = encoder.build_layout_and_header(
            n_comp_layers * num_pillars, d_model, d_ff, out_dir
        )
        staging_pack = pack_path.with_suffix(".distill.tmp")
        fd_out = os.open(str(staging_pack), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)

        dense_updates: dict[str, mx.array] = {}
        prefix = inspect_shared_experts(out_dir)["layer_prefix"]
        init_losses: list[float] = []
        final_losses: list[float] = []
        comp_by_layer = {m.layer_idx: (comp_idx, pos, m) for comp_idx, (pos, m) in enumerate(comp_moes)}
        last_comp_layer_idx = max(comp_by_layer.keys(), default=-1)
        has_seen_compressed = False
        gemma_mlp: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        pillar_donors_loaded: dict[int, tuple[tuple[np.ndarray, np.ndarray, np.ndarray], PillarDonorSpec | None]] = {}
        if gemma_repair is not None:
            if gemma_repair.pillar_donors:
                pillar_donors_loaded = load_pillar_donor_weights(
                    gemma_repair,
                    pillar_names=PILLAR_NAMES,
                    num_pillars=num_pillars,
                )
            elif gemma_repair.gemma_model_dir:
                gemma_mlp = load_gemma_mlp_weights(gemma_repair.gemma_model_dir, layer_idx=gemma_repair.gemma_layer_idx)

        try:
            os.pwrite(fd_out, out_header, 0)
            n_all_layers = len(container.layers) if use_closed_loop else 0
            iter_layer_ids = list(range(n_all_layers)) if use_closed_loop else [m.layer_idx for _, m in comp_moes]

            for layer_idx in iter_layer_ids:
                entry = comp_by_layer.get(layer_idx)
                if entry is None:
                    # Escaped or dense layer: propagate student_h cleanly when downstream compressed layers exist
                    if use_closed_loop and layer_idx < last_comp_layer_idx:
                        raw_lyr = getattr(container.layers[layer_idx], "inner", container.layers[layer_idx])
                        for s_idx in range(len(student_h)):
                            a, kw = call_meta[s_idx][layer_idx]
                            student_h[s_idx] = raw_lyr(student_h[s_idx], *a, **kw)
                            mx.eval(student_h[s_idx])
                        mx.clear_cache()
                    continue

                comp_idx, pos, m = entry
                slot_base = getattr(m, "slot_base", comp_idx * m.num_experts)
                layer_pillars = [
                    dequantize_expert_slot(store, slot_base + p)
                    for p in range(m.num_experts)
                ]
                wg_s = mx.array(np.stack([t[0] for t in layer_pillars], axis=0), dtype=mx.float32)
                wu_s = mx.array(np.stack([t[1] for t in layer_pillars], axis=0), dtype=mx.float32)
                wd_s = mx.array(np.stack([t[2] for t in layer_pillars], axis=0), dtype=mx.float32)
                dm = _Differentiable4P1MoE(
                    m,
                    wg_s,
                    wu_s,
                    wd_s,
                    lora_rank=lora_rank,
                    shared_lora_rank=shared_lora_rank,
                    knowledge_first=kf_enabled,
                    knowledge_first_token=kf_first_token,
                    quant_bits=bits,
                    adaptive_k=kf_adaptive_k,
                    coord_top_p=kf_coord_top_p,
                    coord_min_k=kf_coord_min_k,
                    coord_max_k=kf_coord_max_k,
                    interlinked=kf_interlinked,
                    factorial_routing=kf_factorial,
                    independent_pillars=kf_independent,
                    max_loops=kf_max_loops,
                    loop_threshold=kf_loop_threshold,
                    loop_tol=kf_loop_tol,
                    cognitive_chunking=kf_cognitive_chunking,
                    chunk_bank=shared_chunk_bank,
                    num_chunk_slots=kf_num_chunk_slots,
                    pillar_mini_loops=kf_pillar_mini_loops,
                    mini_loop_tol=kf_mini_loop_tol,
                    energy_block=bool(
                        kf_cognitive_chunking
                        and kf_energy_blocks
                        and is_energy_block_position(comp_idx, stride=kf_energy_block_stride)
                    ),
                )

                if pos < len(layer_io) and layer_io[pos][0].size > 0:
                    x_np, y_np = layer_io[pos]
                    x_teacher_arr = mx.array(x_np, dtype=mx.float32)[None, :, :]
                    y_arr = mx.array(y_np, dtype=mx.float32)[None, :, :]

                    x_train_arr = x_teacher_arr
                    x_anchor_arr: mx.array | None = None
                    if use_closed_loop and has_seen_compressed:
                        raw_lyr = getattr(container.layers[layer_idx], "inner", container.layers[layer_idx])
                        orig_mlp = raw_lyr.mlp
                        x_stud_buf: list[np.ndarray] = []
                        raw_lyr.mlp = _MLPInputOnlyCapture(x_stud_buf, max_per_prompt=max_per_prompt)
                        try:
                            for s_idx in range(len(student_h)):
                                a, kw = call_meta[s_idx][layer_idx]
                                _ = raw_lyr(student_h[s_idx], *a, **kw)
                        finally:
                            raw_lyr.mlp = orig_mlp
                        if x_stud_buf:
                            cap = max_layer_io_tokens if max_layer_io_tokens > 0 else len(x_np)
                            x_stud_np = np.concatenate(x_stud_buf, axis=0)[:cap]
                            if x_stud_np.shape == x_np.shape:
                                x_train_arr = mx.array(x_stud_np, dtype=mx.float32)[None, :, :]
                                x_anchor_arr = x_teacher_arr

                    l_init, l_final = distill_single_layer_moe(
                        dm,
                        x_train_arr,
                        y_arr,
                        steps=steps,
                        lr=lr,
                        prompt_starts=prompt_starts,
                        x_teacher_in=x_anchor_arr,
                        closed_loop_weight=closed_loop_weight,
                        indep_solo_weight=indep_solo_weight,
                        indep_ortho_weight=indep_ortho_weight,
                        pillar_loss_weights=pillar_loss_weights,
                    )
                    # Optional per-pillar pre-trained donor (or single Gemma donor) surgical dead-neuron residual repair
                    # Strictly monotonic: keeps spliced weights ONLY if layer loss drops!
                    if gemma_repair is not None and (pillar_donors_loaded or gemma_mlp is not None):
                        wg_m0, wu_m0, wd_m0 = dm.merged_pillar_weights()
                        mx.eval(wg_m0, wu_m0, wd_m0)
                        gate_w0 = mx.array(dm.gate.weight)
                        ps0 = mx.array(dm.pillar_scale)
                        mx.eval(gate_w0, ps0)

                        if pillar_donors_loaded:
                            y_cur_raw, _yp, probs_r0, _k0 = dm(x_train_arr, return_aux=True)  # type: ignore[misc]
                            y_cur = y_cur_raw.astype(mx.float32)
                            mx.eval(y_cur, probs_r0)
                            res_np = np.asarray(y_arr[0] - y_cur[0], dtype=np.float32)
                            x_tr_np = np.asarray(x_train_arr[0], dtype=np.float32)
                            probs_np = np.asarray(probs_r0[0].astype(mx.float32), dtype=np.float32)
                            wg_spliced, wu_spliced, wd_spliced = splice_per_pillar_donors_into_dead_neurons(
                                np.asarray(wg_m0, dtype=np.float32),
                                np.asarray(wu_m0, dtype=np.float32),
                                np.asarray(wd_m0, dtype=np.float32),
                                x_tr_np,
                                res_np,
                                probs_np,
                                pillar_donors_loaded,
                                projection_rank=gemma_repair.projection_rank,
                                blend=gemma_repair.residual_blend,
                                ridge_lambda=gemma_repair.ridge_lambda,
                                pillar_loss_weights=pillar_loss_weights,
                            )
                        else:
                            assert gemma_mlp is not None
                            y_cur = dm(x_train_arr).astype(mx.float32)
                            mx.eval(y_cur)
                            res_np = np.asarray(y_arr[0] - y_cur[0], dtype=np.float32)
                            x_tr_np = np.asarray(x_train_arr[0], dtype=np.float32)
                            dwg, dwu, dwd = project_gemma_mlp_to_pillar_basis(
                                gemma_mlp[0],
                                gemma_mlp[1],
                                gemma_mlp[2],
                                x_tr_np,
                                res_np,
                                target_d_ff=d_ff,
                                projection_rank=gemma_repair.projection_rank,
                                ridge_lambda=gemma_repair.ridge_lambda,
                            )
                            wg_spliced, wu_spliced, wd_spliced = splice_gemma_residual_into_dead_neurons(
                                np.asarray(wg_m0, dtype=np.float32),
                                np.asarray(wu_m0, dtype=np.float32),
                                np.asarray(wd_m0, dtype=np.float32),
                                dwg,
                                dwu,
                                dwd,
                                blend=gemma_repair.residual_blend,
                            )
                        dm.wg_stack = mx.array(wg_spliced, dtype=mx.float32)
                        dm.wu_stack = mx.array(wu_spliced, dtype=mx.float32)
                        dm.wd_stack = mx.array(wd_spliced, dtype=mx.float32)
                        if dm.has_pillar_lora:
                            dm.wg_lora_b = mx.zeros_like(dm.wg_lora_b)
                            dm.wu_lora_b = mx.zeros_like(dm.wu_lora_b)
                            dm.wd_lora_b = mx.zeros_like(dm.wd_lora_b)
                        _, l_rep = distill_single_layer_moe(
                            dm,
                            x_train_arr,
                            y_arr,
                            steps=max(16, steps // 2),
                            lr=lr * 0.5,
                            prompt_starts=prompt_starts,
                            x_teacher_in=x_anchor_arr,
                            closed_loop_weight=closed_loop_weight,
                            indep_solo_weight=0.0,
                            indep_ortho_weight=0.0,
                            pillar_loss_weights=pillar_loss_weights,
                        )
                        if l_rep < l_final:
                            l_final = l_rep
                        else:
                            dm.wg_stack, dm.wu_stack, dm.wd_stack = wg_m0, wu_m0, wd_m0
                            dm.gate.weight = gate_w0
                            dm.pillar_scale = ps0
                            if dm.has_pillar_lora:
                                dm.wg_lora_b = mx.zeros_like(dm.wg_lora_b)
                                dm.wu_lora_b = mx.zeros_like(dm.wu_lora_b)
                                dm.wd_lora_b = mx.zeros_like(dm.wd_lora_b)
                    init_losses.append(l_init)
                    final_losses.append(l_final)

                # Advance closed-loop student hidden states through the just-distilled 4+1 STE layer
                if use_closed_loop and layer_idx < last_comp_layer_idx:
                    raw_lyr = getattr(container.layers[layer_idx], "inner", container.layers[layer_idx])
                    orig_mlp = raw_lyr.mlp
                    raw_lyr.mlp = dm
                    try:
                        for s_idx in range(len(student_h)):
                            a, kw = call_meta[s_idx][layer_idx]
                            student_h[s_idx] = raw_lyr(student_h[s_idx], *a, **kw)
                            mx.eval(student_h[s_idx])
                    finally:
                        raw_lyr.mlp = orig_mlp
                has_seen_compressed = True

                wg_m, wu_m, wd_m = dm.merged_pillar_weights()
                mx.eval(wg_m, wu_m, wd_m, dm.pillar_scale)
                wg_trained = np.asarray(wg_m.astype(mx.float32))
                wu_trained = np.asarray(wu_m.astype(mx.float32))
                wd_trained = np.asarray(wd_m.astype(mx.float32))
                scales_np = np.asarray(dm.pillar_scale.astype(mx.float32))
                for p in range(num_pillars):
                    wd_scaled = (wd_trained[p] * float(scales_np[p])).astype(np.float32)
                    pkt = encoder.encode_packet(out_layout, wg_trained[p], wu_trained[p], wd_scaled)
                    out_slot = comp_idx * num_pillars + p
                    os.pwrite(fd_out, pkt, len(out_header) + out_slot * out_layout.aligned_bytes)

                dense_updates[f"{prefix}{dm.layer_idx}.mlp.gate.weight"] = dm.gate.weight
                if getattr(dm.gate, "bias", None) is not None:
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.gate.bias"] = dm.gate.bias
                if dm.knowledge_first and dm.shared_expert_gate is not None:
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.shared_expert_gate.weight"] = (
                        dm.shared_expert_gate.weight
                    )
                    if getattr(dm.shared_expert_gate, "bias", None) is not None:
                        dense_updates[f"{prefix}{dm.layer_idx}.mlp.shared_expert_gate.bias"] = (
                            dm.shared_expert_gate.bias
                        )
                if dm.interlinked:
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.pillar_link"] = dm.pillar_link.astype(mx.float32)
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.loop_scales"] = dm.loop_scales.astype(mx.float32)
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.loop_feedback"] = dm.loop_feedback.astype(mx.float32)
                if dm.factorial_routing and dm.perm_gate is not None and dm.link_mix_gate is not None:
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.perm_gate.weight"] = dm.perm_gate.weight.astype(mx.float32)
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.perm_rank_logits"] = dm.perm_rank_logits.astype(mx.float32)
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.indep_gate_logits"] = dm.indep_gate_logits.astype(mx.float32)
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.link_mix_gate.weight"] = dm.link_mix_gate.weight.astype(mx.float32)
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.factorial_strength"] = dm.factorial_strength.astype(mx.float32)
                if dm.cognitive_chunking:
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.pillar_mini_scales"] = dm.pillar_mini_scales.astype(mx.float32)
                    dense_updates[f"{prefix}{dm.layer_idx}.mlp.pillar_chunk_beta"] = dm.pillar_chunk_beta.astype(mx.float32)
                if dm.has_lora and dm.shared_expert is not None:
                    for pname in ("gate_proj", "up_proj", "down_proj"):
                        dense_updates[f"{prefix}{dm.layer_idx}.mlp.shared_expert.{pname}.weight"] = (
                            getattr(dm.shared_expert, pname).merged_weight()
                        )
                del dm, wg_s, wu_s, wd_s, wg_trained, wu_trained, wd_trained
                mx.clear_cache()
            # Persist shared CognitiveChunkBank & SubtleSystemController weights into dense_weights.safetensors
            if subtle_controller is not None:
                from mlx.utils import tree_flatten
                for k, v in tree_flatten(subtle_controller.parameters()):
                    if isinstance(v, mx.array):
                        dense_updates[f"brahma.subtle_controller.{k}"] = v.astype(mx.float32)
            elif shared_chunk_bank is not None:
                from mlx.utils import tree_flatten
                for k, v in tree_flatten(shared_chunk_bank.parameters()):
                    if isinstance(v, mx.array):
                        dense_updates[f"brahma.chunk_bank.{k}"] = v.astype(mx.float32)
            os.fsync(fd_out)
        finally:
            os.close(fd_out)

        store.close()
        os.replace(str(staging_pack), str(pack_path))

        # Free live student model, MoE slabs, and captured states BEFORE patching dense_weights!
        del _model, moes, comp_moes, container, student_h, call_meta
        gc.collect()
        mx.clear_cache()

        dense_path = out_dir / "dense_weights.safetensors"
        _patch_safetensors_streaming(dense_path, dense_path, dense_updates)

        mean_init = float(np.mean(init_losses)) if init_losses else 0.0
        mean_final = float(np.mean(final_losses)) if final_losses else 0.0
        return round(mean_init, 6), round(mean_final, 6)
    finally:
        store.close()
        mx.clear_cache()


# ---------------------------------------------------------------------------
# End-to-End 256 -> 4 + 1 Orchestrator
# ---------------------------------------------------------------------------

def _link_or_copy_sidecars(src_dir: Path, out_dir: Path, *, copy_ple: bool = False) -> None:
    for fname in _COPY_SIDECAR_FILES:
        src = src_dir / fname
        dst = out_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    for fname in _PLE_SIDECAR_FILES:
        src = src_dir / fname
        dst = out_dir / fname
        if src.exists() and not dst.exists():
            if copy_ple:
                shutil.copy2(src, dst)
            else:
                os.symlink(src.resolve(), dst)


class FourPlusOneCompressor:
    """End-to-end 256 -> 4 + 1 MoE compressor producing a drop-in `nplus1-moe` checkpoint."""

    def __init__(
        self,
        pillar1_builder: KnowledgePillarBuilder | None = None,
        clusterer: ExpertClusterer | None = None,
        merger: ClusterMerger | None = None,
    ):
        self.pillar1_builder = pillar1_builder or KnowledgePillarBuilder()
        self.clusterer = clusterer or CoActivationClusterer()
        self.merger = merger or FrequencyWeightedMerger()

    def compress(
        self,
        model_dir: str | Path,
        out_dir: str | Path,
        cfg: PillarCompressionConfig | None = None,
        *,
        pillar1_dir: str | Path | None = None,
        pillar1_cfg: KnowledgePillarConfig | None = None,
        routing_profile: RoutingProfile | None = None,
    ) -> PillarCompressionResult:
        cfg = cfg or PillarCompressionConfig()
        src_path = Path(model_dir)
        dst_path = Path(out_dir)
        dst_path.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        raw_cfg = json.loads((src_path / "config.json").read_text())
        tc = raw_cfg.get("text_config", raw_cfg)
        info = inspect_shared_experts(src_path)
        num_layers = int(tc["num_hidden_layers"])
        num_experts = int(tc["num_experts"])
        d_model = int(tc["hidden_size"])
        d_ff_in = int(tc["moe_intermediate_size"])
        d_ff_out = cfg.pillar_intermediate_size or d_ff_in
        prefix = info["layer_prefix"]

        if d_ff_out % 32 != 0:
            raise ValueError(f"pillar_intermediate_size ({d_ff_out}) must be divisible by 32")

        n_target_layers = min(num_layers, cfg.max_layers) if cfg.max_layers > 0 else num_layers

        # Step 1: Form or Reuse the +1 Knowledge Pillar (Always Active)
        pillar1_weights: dict[str, mx.array]
        pillar1_strategy: str
        if pillar1_dir is not None and (Path(pillar1_dir) / "knowledge_pillar_weights.safetensors").exists():
            p1_path = Path(pillar1_dir)
            pillar1_weights = mx.load(str(p1_path / "knowledge_pillar_weights.safetensors"))
            manifest_file = p1_path / "knowledge_pillar_manifest.json"
            pillar1_strategy = (
                json.loads(manifest_file.read_text()).get("strategy", "precomputed_pillar1")
                if manifest_file.exists()
                else "precomputed_pillar1"
            )
        else:
            p1_out = dst_path / "_pillar1_staging"
            p1_res = self.pillar1_builder.build(
                src_path,
                p1_out,
                pillar1_cfg or KnowledgePillarConfig(mode="auto", max_layers=cfg.max_layers),
                calibration_scores=(routing_profile.total_mass if routing_profile is not None else None),
            )
            pillar1_weights = mx.load(p1_res.weights_path)
            pillar1_strategy = p1_res.strategy
            shutil.rmtree(p1_out, ignore_errors=True)

        # Step 2: Collect Routing / Co-Activation Profiles (+ per-layer teacher I/O if distilling)
        if cfg.calibrate_kl_steps > 0 and routing_profile is None and not cfg.use_calibration:
            raise ValueError(
                "calibrate_kl_steps > 0 requires use_calibration=True (or a routing_profile with layer_io) "
                "so teacher activations can be captured for 1+4 / 4+1 distillation."
            )
        if routing_profile is None and cfg.use_calibration:
            eff_cfg = cfg
            if cfg.gemma_repair is not None and cfg.gemma_repair.teacher_api_url:
                gemma_prompts = generate_gemma_weak_point_traces(
                    cfg.gemma_repair.teacher_api_url,
                    WEAK_POINT_REPAIR_PROMPTS,
                    model=cfg.gemma_repair.teacher_model or DEFAULT_GEMMA_TEACHER_MODEL,
                    api_key=cfg.gemma_repair.teacher_api_key,
                )
                merged_prompts = {
                    dom: tuple(cfg.calibration_prompts.get(dom, ())) + tuple(gemma_prompts.get(dom, ()))
                    for dom in set(cfg.calibration_prompts) | set(gemma_prompts)
                }
                eff_cfg = PillarCompressionConfig(
                    **{**asdict(cfg), "calibration_prompts": merged_prompts, "gemma_repair": cfg.gemma_repair}
                )
            routing_profile = collect_routing_profiles(
                src_path,
                eff_cfg,
                capture_layer_io=cfg.calibrate_kl_steps > 0,
            )

        dense_weights = mx.load(str(src_path / "dense_weights.safetensors"))
        for k, v in pillar1_weights.items():
            dense_weights[k] = v

        # Step 3 & Step 4a: Cluster -> Merge -> Pack 4 Pillars + Collapse Routers (preserving escaped layers losslessly)
        moe_layer_ids = [
            layer_idx
            for layer_idx in range(n_target_layers)
            if f"{prefix}{layer_idx}.mlp.gate.weight" in dense_weights
        ]
        moe_layer_set = set(moe_layer_ids)
        escaped_resolved: set[int] = set()
        for idx in cfg.escape_layers:
            if idx < 0:
                pos = idx + len(moe_layer_ids)
                if 0 <= pos < len(moe_layer_ids):
                    escaped_resolved.add(moe_layer_ids[pos])
            elif idx in moe_layer_set:
                escaped_resolved.add(idx)
        escaped_layers_sorted = sorted(escaped_resolved)
        escaped_set = set(escaped_layers_sorted)

        q_cfg = raw_cfg.get("quantization", tc.get("quantization", {"bits": 4, "group_size": 64}))
        src_bits, src_store = open_expert_store(src_path, bits=cfg.source_bits)
        encoder = EncoderRegistry.get(cfg.output_bits)
        eff_esc_bits = cfg.escaped_bits or cfg.output_bits
        esc_encoder = EncoderRegistry.get(eff_esc_bits)
        n_comp_layers = len(moe_layer_ids) - len(escaped_set)
        total_out_slots = max(n_comp_layers, 0) * cfg.num_pillars
        out_layout, pack_path, out_header = encoder.build_layout_and_header(
            total_out_slots, d_model, d_ff_out, dst_path
        )

        esc_pack_path: Path | None = None
        esc_layout = None
        esc_header = b""
        fd_esc: int | None = None
        if escaped_layers_sorted:
            esc_layout, esc_default_path, esc_header = esc_encoder.build_layout_and_header(
                len(escaped_layers_sorted) * num_experts, d_model, d_ff_in, dst_path
            )
            esc_pack_path = dst_path / f"experts_escaped_{esc_default_path.name.removeprefix('experts_')}"
            fd_esc = os.open(str(esc_pack_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)

        fd_out = os.open(str(pack_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        layer_summaries: list[LayerCompressionSummary] = []
        comp_pos = 0
        esc_pos = 0
        src_fd = getattr(src_store, "fd", getattr(src_store, "_fd", -1))
        can_raw_copy_esc = (
            esc_layout is not None
            and src_bits == eff_esc_bits
            and getattr(src_store.layout, "aligned_bytes", -1) == esc_layout.aligned_bytes
            and isinstance(src_fd, int)
            and src_fd >= 0
        )
        try:
            os.pwrite(fd_out, out_header, 0)
            if fd_esc is not None:
                os.pwrite(fd_esc, esc_header, 0)
            for src_moe_pos, layer_idx in enumerate(moe_layer_ids):
                gate_key = f"{prefix}{layer_idx}.mlp.gate.weight"

                # Escaped layer: preserve original N experts & (N, D) router gate losslessly!
                if layer_idx in escaped_set and fd_esc is not None and esc_layout is not None:
                    src_hdr_len = len(esc_header)
                    for eid in range(num_experts):
                        src_slot = src_moe_pos * num_experts + eid
                        esc_slot = esc_pos * num_experts + eid
                        if can_raw_copy_esc:
                            raw_pkt = os.pread(
                                src_fd,
                                esc_layout.aligned_bytes,
                                src_hdr_len + src_slot * esc_layout.aligned_bytes,
                            )
                            os.pwrite(fd_esc, raw_pkt, len(esc_header) + esc_slot * esc_layout.aligned_bytes)
                        else:
                            wg_e, wu_e, wd_e = dequantize_expert_slot(src_store, src_slot)
                            pkt_e = esc_encoder.encode_packet(esc_layout, wg_e, wu_e, wd_e)
                            os.pwrite(fd_esc, pkt_e, len(esc_header) + esc_slot * esc_layout.aligned_bytes)
                    esc_pos += 1
                    continue

                gate_stem = gate_key.removesuffix(".weight")
                orig_gate_mx = dense_weights[gate_key]
                gate_was_quantized = f"{gate_stem}.scales" in dense_weights
                if gate_was_quantized:
                    gate_q = q_cfg.get(gate_stem) if isinstance(q_cfg, dict) else None
                    g_bits = int(gate_q.get("bits", 8)) if isinstance(gate_q, dict) else 8
                    g_gs = int(gate_q.get("group_size", 64)) if isinstance(gate_q, dict) else 64
                    orig_gate_fp = mx.dequantize(
                        orig_gate_mx,
                        dense_weights[f"{gate_stem}.scales"],
                        dense_weights.get(f"{gate_stem}.biases"),
                        group_size=g_gs,
                        bits=g_bits,
                    ).astype(mx.float32)
                    orig_gate_np = np.asarray(orig_gate_fp)
                else:
                    orig_gate_np = np.asarray(orig_gate_mx.astype(mx.float32))

                dom_m = (
                    routing_profile.domain_mass[src_moe_pos]
                    if routing_profile is not None and src_moe_pos < routing_profile.domain_mass.shape[0]
                    else None
                )
                tot_m = (
                    routing_profile.total_mass[src_moe_pos]
                    if routing_profile is not None and src_moe_pos < routing_profile.total_mass.shape[0]
                    else None
                )
                coact_m = (
                    routing_profile.coact_counts[src_moe_pos]
                    if routing_profile is not None and src_moe_pos < routing_profile.coact_counts.shape[0]
                    else None
                )

                cluster_ids = self.clusterer.cluster_layer(
                    dom_m,
                    coact_m,
                    orig_gate_np,
                    num_pillars=cfg.num_pillars,
                    seed=cfg.seed + layer_idx,
                )

                p1_g = p1_u = p1_d = None
                if cfg.subtract_synthesized_pillar and pillar1_strategy != "keep_shared_expert":
                    gk = f"{prefix}{layer_idx}.mlp.shared_expert.gate_proj.weight"
                    uk = f"{prefix}{layer_idx}.mlp.shared_expert.up_proj.weight"
                    dk = f"{prefix}{layer_idx}.mlp.shared_expert.down_proj.weight"
                    if gk in pillar1_weights and uk in pillar1_weights and dk in pillar1_weights:
                        p1_g = np.asarray(pillar1_weights[gk].astype(mx.float32))
                        p1_u = np.asarray(pillar1_weights[uk].astype(mx.float32))
                        p1_d = np.asarray(pillar1_weights[dk].astype(mx.float32))

                cluster_sizes: list[int] = []
                cluster_mass_fracs: list[float] = []
                layer_total_mass = float(tot_m.sum()) if (tot_m is not None and float(tot_m.sum()) > 0.0) else 0.0
                k_sub_out = max(1, d_ff_out // d_ff_in)

                for p in range(cfg.num_pillars):
                    member_eids = np.where(cluster_ids == p)[0]
                    cluster_sizes.append(int(len(member_eids)))
                    if tot_m is not None and layer_total_mass > 0.0:
                        c_weights = tot_m[member_eids]
                        cluster_mass_fracs.append(round(float(c_weights.sum() / layer_total_mass), 4))
                    else:
                        c_weights = np.ones((len(member_eids),), dtype=np.float64)
                        cluster_mass_fracs.append(round(len(member_eids) / max(num_experts, 1), 4))

                    # Only dequantize the experts that will actually be merged (huge speedup when merge_top_m > 0!)
                    max_load = cfg.merge_top_m * k_sub_out if cfg.merge_top_m > 0 else 0
                    if max_load > 0 and len(member_eids) > max_load:
                        keep_order = np.argsort(-c_weights)[:max_load]
                        load_eids = member_eids[keep_order]
                        load_weights = c_weights[keep_order]
                    else:
                        load_eids = member_eids
                        load_weights = c_weights

                    loaded_experts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                    for eid in load_eids:
                        wg, wu, wd = dequantize_expert_slot(src_store, src_moe_pos * num_experts + int(eid))
                        if p1_g is not None and p1_u is not None and p1_d is not None:
                            wg = subtract_pillar_subspace(wg, p1_g)
                            wu = subtract_pillar_subspace(wu, p1_u)
                            wd = subtract_pillar_subspace(wd, p1_d)
                        loaded_experts.append((wg, wu, wd))

                    wg_m, wu_m, wd_m = self.merger.merge_cluster(
                        loaded_experts,
                        load_weights,
                        target_d_ff=d_ff_out,
                        align_neurons=cfg.align_neurons,
                        merge_top_m=cfg.merge_top_m,
                        preserve_norm=cfg.preserve_norm,
                    )
                    pkt = encoder.encode_packet(out_layout, wg_m, wu_m, wd_m)
                    out_slot = comp_pos * cfg.num_pillars + p
                    os.pwrite(fd_out, pkt, len(out_header) + out_slot * out_layout.aligned_bytes)

                new_gate_np = collapse_router_gate(
                    orig_gate_np,
                    cluster_ids,
                    expert_weights=tot_m,
                    num_pillars=cfg.num_pillars,
                )
                if gate_was_quantized:
                    dense_weights[gate_key] = mx.array(new_gate_np).astype(mx.bfloat16)
                    dense_weights.pop(f"{gate_stem}.scales", None)
                    dense_weights.pop(f"{gate_stem}.biases", None)
                else:
                    dense_weights[gate_key] = mx.array(new_gate_np).astype(orig_gate_mx.dtype)
                if cfg.interlinked:
                    eff_loops = max(1, int(cfg.max_loops))
                    dense_weights[f"{prefix}{layer_idx}.mlp.pillar_link"] = mx.zeros(
                        (cfg.num_pillars, cfg.num_pillars), dtype=mx.float32
                    )
                    dense_weights[f"{prefix}{layer_idx}.mlp.loop_scales"] = mx.array(
                        [1.0] + [0.25 / (2 ** (r - 1)) for r in range(1, eff_loops)], dtype=mx.float32
                    )
                    dense_weights[f"{prefix}{layer_idx}.mlp.loop_feedback"] = mx.array([0.25], dtype=mx.float32)
                    if cfg.factorial_routing and 2 <= cfg.num_pillars <= 5:
                        n_perm = math.factorial(cfg.num_pillars)
                        dense_weights[f"{prefix}{layer_idx}.mlp.perm_gate.weight"] = mx.zeros(
                            (n_perm, d_model), dtype=mx.float32
                        )
                        dense_weights[f"{prefix}{layer_idx}.mlp.perm_rank_logits"] = mx.linspace(
                            1.0, -1.0, cfg.num_pillars, dtype=mx.float32
                        )
                        dense_weights[f"{prefix}{layer_idx}.mlp.indep_gate_logits"] = mx.zeros(
                            (cfg.num_pillars,), dtype=mx.float32
                        )
                        dense_weights[f"{prefix}{layer_idx}.mlp.link_mix_gate.weight"] = mx.zeros(
                            (1, d_model), dtype=mx.float32
                        )
                        dense_weights[f"{prefix}{layer_idx}.mlp.factorial_strength"] = mx.array(
                            [0.0], dtype=mx.float32
                        )
                comp_pos += 1

                layer_summaries.append(
                    LayerCompressionSummary(
                        layer_idx=layer_idx,
                        cluster_sizes=cluster_sizes,
                        cluster_mass_fractions=cluster_mass_fracs,
                        d_ff_in=d_ff_in,
                        d_ff_out=d_ff_out,
                    )
                )

            os.fsync(fd_out)
            if fd_esc is not None:
                os.fsync(fd_esc)
        finally:
            os.close(fd_out)
            if fd_esc is not None:
                os.close(fd_esc)
            src_store.close()

        new_cfg = json.loads(json.dumps(raw_cfg))
        new_tc = new_cfg.get("text_config", new_cfg)
        new_tc["num_experts"] = int(cfg.num_pillars)
        new_tc["num_experts_per_tok"] = min(int(cfg.top_k), int(cfg.num_pillars))
        new_tc["moe_intermediate_size"] = int(d_ff_out)
        if "shared_expert_intermediate_size" not in new_tc or new_tc["shared_expert_intermediate_size"] is None:
            new_tc["shared_expert_intermediate_size"] = int(d_ff_in)
        if cfg.max_layers > 0:
            new_tc["num_hidden_layers"] = int(n_target_layers)
            if isinstance(new_tc.get("layer_types"), list):
                new_tc["layer_types"] = new_tc["layer_types"][: int(n_target_layers)]
            if isinstance(new_tc.get("ple_layer_ids"), list):
                new_tc["ple_layer_ids"] = [
                    lid for lid in new_tc["ple_layer_ids"] if int(lid) <= int(n_target_layers)
                ]
        if escaped_layers_sorted and esc_pack_path is not None:
            new_cfg["nplus1_escape_layers"] = {
                "layers": escaped_layers_sorted,
                "num_experts": int(num_experts),
                "top_k": int(tc.get("num_experts_per_tok", 8)),
                "moe_intermediate_size": int(d_ff_in),
                "bits": eff_esc_bits,
                "packfile": esc_pack_path.name,
            }
        kf_active = bool(cfg.knowledge_first or cfg.knowledge_first_token)
        eff_max_loops = max(1, int(cfg.max_loops)) if cfg.interlinked else 1
        eff_factorial = bool(cfg.interlinked and cfg.factorial_routing and 2 <= cfg.num_pillars <= 5)
        n_fact_paths = math.factorial(cfg.num_pillars) if eff_factorial else 0
        new_cfg["nplus1_knowledge_first"] = {
            "enabled": kf_active,
            "first_token_only": bool(cfg.knowledge_first_token),
            "adaptive_k": bool(cfg.adaptive_k),
            "coord_top_p": float(cfg.coord_top_p),
            "coord_min_k": max(1, min(int(cfg.coord_min_k), int(cfg.num_pillars))),
            "coord_max_k": max(1, min(int(cfg.coord_max_k), int(cfg.num_pillars))),
            "interlinked": bool(cfg.interlinked),
            "factorial_routing": eff_factorial,
            "num_factorial_paths": n_fact_paths,
            "factorial_early_exit": eff_factorial,
            "independent_pillars": bool(cfg.independent_pillars),
            "pillar_names": list(PILLAR_NAMES[: int(cfg.num_pillars)]),
            "pillar_loss_weights": [float(w) for w in cfg.pillar_loss_weights[: int(cfg.num_pillars)]],
            "knowledge_live_search": "duckduckgo",
            "p2_live_session_memory": True,
            "p2_visual_memory_seed": True,
            "max_loops": eff_max_loops,
            "loop_threshold": float(cfg.loop_threshold),
            "loop_tol": float(cfg.loop_tol),
            "cognitive_chunking": bool(cfg.cognitive_chunking),
            "num_chunk_slots": int(cfg.num_chunk_slots),
            "pillar_mini_loops": int(cfg.pillar_mini_loops) if cfg.cognitive_chunking else 1,
            "mini_loop_tol": float(cfg.mini_loop_tol),
            "energy_blocks": bool(cfg.cognitive_chunking and cfg.energy_blocks),
            "energy_block_stride": int(cfg.energy_block_stride),
            "energy_center_names": list(ENERGY_CENTER_NAMES) if (cfg.cognitive_chunking and cfg.energy_blocks) else [],
            "subtle_system_closed_loop": bool(cfg.cognitive_chunking and cfg.energy_blocks),
            "subtle_system_external_connected": False,
        }
        (dst_path / "config.json").write_text(json.dumps(new_cfg, indent=2))

        mx.save_safetensors(str(dst_path / "dense_weights.safetensors"), dense_weights)
        del dense_weights
        mx.clear_cache()
        _link_or_copy_sidecars(src_path, dst_path, copy_ple=cfg.copy_ple)

        # Step 4b: Layer-Local Differentiable Distillation (1+4 Routers + Pillar Scales + Pillar LoRA)
        # Keep pretrained +1 shared_expert frozen by default so small-set calibration never perturbs general arithmetic.
        kl_init: float | None = None
        kl_final: float | None = None
        eff_shared_lora = (
            cfg.calibrate_shared_lora_rank
            if cfg.calibrate_shared_lora_rank is not None
            else (0 if pillar1_strategy == "keep_shared_expert" else cfg.calibrate_lora_rank)
        )
        if cfg.calibrate_kl_steps > 0 and routing_profile is not None and routing_profile.layer_io:
            kl_init, kl_final = calibrate_4plus1_routers_kl(
                dst_path,
                routing_profile.layer_io,
                bits=cfg.output_bits,
                steps=cfg.calibrate_kl_steps,
                lr=cfg.calibrate_kl_lr,
                temperature=cfg.calibrate_kl_temp,
                lora_rank=cfg.calibrate_lora_rank,
                shared_lora_rank=eff_shared_lora,
                max_um_gb=cfg.max_um_gb,
                prompt_starts=routing_profile.prompt_starts or (0,),
                closed_loop=cfg.closed_loop_distill,
                closed_loop_weight=cfg.closed_loop_weight,
                calibration_samples=routing_profile.calibration_samples,
                max_per_prompt=routing_profile.max_per_prompt,
                max_layer_io_tokens=routing_profile.max_layer_io_tokens,
                indep_solo_weight=cfg.indep_solo_weight,
                indep_ortho_weight=cfg.indep_ortho_weight,
                pillar_loss_weights=cfg.pillar_loss_weights,
                gemma_repair=cfg.gemma_repair,
            )

        elapsed_s = round(time.perf_counter() - t0, 3)
        packfile_mb = round(pack_path.stat().st_size / (1024 * 1024), 2)
        esc_packfile_mb = (
            round(esc_pack_path.stat().st_size / (1024 * 1024), 2)
            if (esc_pack_path is not None and esc_pack_path.exists())
            else 0.0
        )
        result = PillarCompressionResult(
            source_dir=str(src_path),
            out_dir=str(dst_path),
            num_layers=len(layer_summaries),
            num_experts_in=num_experts,
            num_pillars=cfg.num_pillars,
            top_k=min(cfg.top_k, cfg.num_pillars),
            output_bits=cfg.output_bits,
            packfile_path=str(pack_path),
            packfile_mb=packfile_mb,
            pillar1_strategy=pillar1_strategy,
            aligned_neurons=cfg.align_neurons,
            kl_steps=cfg.calibrate_kl_steps if kl_init is not None else 0,
            kl_initial_loss=kl_init,
            kl_final_loss=kl_final,
            elapsed_s=elapsed_s,
            escaped_layers=escaped_layers_sorted,
            escaped_packfile_mb=esc_packfile_mb,
            knowledge_first=kf_active,
            knowledge_first_token=bool(cfg.knowledge_first_token),
            adaptive_k=bool(cfg.adaptive_k),
            interlinked=bool(cfg.interlinked),
            factorial_routing=eff_factorial,
            num_factorial_paths=n_fact_paths,
            independent_pillars=bool(cfg.independent_pillars),
            max_loops=eff_max_loops,
            loop_threshold=float(cfg.loop_threshold),
            closed_loop_distill=bool(
                cfg.closed_loop_distill
                and kl_init is not None
                and routing_profile is not None
                and bool(routing_profile.calibration_samples)
            ),
            layers=layer_summaries,
        )
        (dst_path / "compression_manifest.json").write_text(json.dumps(asdict(result), indent=2))
        return result
