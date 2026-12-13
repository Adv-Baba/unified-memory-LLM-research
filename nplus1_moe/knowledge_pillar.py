"""Form the +1 Knowledge Pillar (Always Active) for 4 + 1 MoE Architectures in `nplus1-moe`.

Implements Step 1 of compressing a 256-expert MoE model into a 4 + 1 (4 specialized pillars +
1 always-active Knowledge Pillar) architecture:

1. `SharedExpertAnchorStrategy`:
   If the base model already has a `shared_expert` (as in Qwen4 / DeepSeek MoE), keep it directly
   as the always-active +1 anchor (preserving its exact weights and optional `shared_expert_gate`).
2. `CalibrationCentroidStrategy`:
   Otherwise, run a general calibration prompt set through the routed experts, collect per-layer
   router activation frequencies / probability mass, select the most broadly activated experts,
   and compute either:
     - `freq_mean`: frequency-weighted mean of the broadly activated experts, or
     - `low_rank_centroid`: top-r truncated-SVD common subspace of the frequency-weighted mean,
   absorbing general language & factual knowledge into the +1 expert so the 4 specialized pillars
   don't waste capacity duplicating shared features.
"""

from __future__ import annotations

import json
import re
import struct
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from .q2p1 import Q2P1SSDStore
from .q4p1 import Q4P1SSDStore
from .q16p1 import Q16P1SSDStore

DEFAULT_GENERAL_CALIBRATION_PROMPTS: tuple[str, ...] = (
    "Explain the difference between kinetic energy and potential energy with everyday examples.",
    "Summarize the main causes and consequences of the Industrial Revolution in Europe.",
    "Write a clear, concise explanation of how HTTP and DNS work together when loading a webpage.",
    "Describe the water cycle, including evaporation, condensation, precipitation, and collection.",
    "Compare photosynthesis and cellular respiration in terms of inputs, outputs, and energy transfer.",
    "Explain how compound interest works and calculate the value of $1,000 invested at 5% for 3 years.",
    "Write a short, well-structured paragraph explaining why version control is essential in software teams.",
    "List the key differences between relational databases and document-oriented NoSQL databases.",
)

_SHARED_EXPERT_RE = re.compile(
    r"^(?P<prefix>.*?layers\.(?P<layer>\d+)\.mlp\.)shared_expert(?:_gate)?\..*$"
)
_GATE_WEIGHT_RE = re.compile(
    r"^(?P<prefix>.*?layers\.(?P<layer>\d+)\.mlp\.)gate\.weight$"
)


# ---------------------------------------------------------------------------
# Configuration & Result Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KnowledgePillarConfig:
    """Configuration for forming the always-active +1 Knowledge Pillar."""

    mode: str = "auto"  # "auto" | "keep_shared" | "synthesize"
    aggregation: str = "freq_mean"  # "freq_mean" | "low_rank_centroid"
    svd_rank: int = 128  # used when aggregation == "low_rank_centroid"
    top_broad_experts: int = 32  # max broadly activated experts per layer (0 = use all active)
    broad_mass_threshold: float = 0.60  # stop once cumulative frequency/mass reaches threshold (if > 0)
    use_probability_mass: bool = True  # weight by router probability mass (else raw top-k activation counts)
    max_calibration_tokens: int = 256  # max tokens per calibration prompt
    calibration_prompts: tuple[str, ...] = DEFAULT_GENERAL_CALIBRATION_PROMPTS
    bits: str | None = None  # "2p1" | "4p1" | "16p1" | None (auto-detect)
    output_dtype: str = "bfloat16"  # "bfloat16" | "float16" | "float32"
    max_layers: int = 0  # 0 = all MoE layers


@dataclass
class LayerPillarMetadata:
    layer_idx: int
    source: str  # "existing_shared_expert" | "freq_mean" | "low_rank_centroid"
    has_shared_gate: bool
    gate_shape: tuple[int, int]
    up_shape: tuple[int, int]
    down_shape: tuple[int, int]
    selected_experts: list[int] = field(default_factory=list)
    selected_mass_fraction: float = 0.0
    svd_rank: int | None = None
    svd_energy_retained: float | None = None


@dataclass
class KnowledgePillarResult:
    strategy: str
    model_dir: str
    out_dir: str
    weights_path: str
    manifest_path: str
    num_layers: int
    has_existing_shared_expert: bool
    elapsed_s: float
    layers: list[LayerPillarMetadata] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Fast Vectorized Dequantization for nplus1-moe Packfiles (2p1 / 4p1 / 16p1)
# ---------------------------------------------------------------------------

_BIT_POS_32 = np.arange(32, dtype=np.uint32)


def dequantize_2p1_matrix(
    masks: np.ndarray,
    vals: np.ndarray,
    scales: np.ndarray,
    lut: np.ndarray,
    k_active: int = 16,
) -> np.ndarray:
    """Vectorized FP32 dequantization of a 2+1-bit (16:32 or 8:32) weight matrix."""
    M, n_blk = masks.shape
    active = ((masks[..., None] >> _BIT_POS_32) & np.uint32(1)).astype(bool)
    shifts = (np.arange(k_active, dtype=np.uint32) * 2)[None, None, :]
    codes = (vals.astype(np.uint32)[..., None] >> shifts) & np.uint32(3)
    lut_f = np.asarray(lut, dtype=np.float32)
    sc_f = np.asarray(scales, dtype=np.float32)[:, None, None]
    active_w = lut_f[codes] * sc_f
    W = np.zeros((M, n_blk, 32), dtype=np.float32)
    W[active] = active_w.ravel()
    return W.reshape(M, n_blk * 32)


def dequantize_4p1_matrix(
    masks: np.ndarray,
    vals: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    """Vectorized FP32 dequantization of a 4+1-bit (16:32) weight matrix."""
    M, n_blk = masks.shape
    active = ((masks[..., None] >> _BIT_POS_32) & np.uint32(1)).astype(bool)
    shifts = (np.arange(16, dtype=np.uint64) * 4)[None, None, :]
    q = ((vals.astype(np.uint64)[..., None] >> shifts) & np.uint64(15)).astype(np.float32)
    sc_f = np.asarray(scales, dtype=np.float32)[:, None, None]
    active_w = (q - 7.5) * sc_f
    W = np.zeros((M, n_blk, 32), dtype=np.float32)
    W[active] = active_w.ravel()
    return W.reshape(M, n_blk * 32)


def dequantize_16p1_matrix(
    masks: np.ndarray,
    vals: np.ndarray,
) -> np.ndarray:
    """Vectorized FP32 dequantization of a 16+1-bit (16:32) sparse FP16 weight matrix."""
    M, n_blk = masks.shape
    active = ((masks[..., None] >> _BIT_POS_32) & np.uint32(1)).astype(bool)
    W = np.zeros((M, n_blk, 32), dtype=np.float32)
    W[active] = np.asarray(vals, dtype=np.float32).ravel()
    return W.reshape(M, n_blk * 32)


def dequantize_expert_slot(
    store: Q2P1SSDStore | Q4P1SSDStore | Q16P1SSDStore,
    slot: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read and dequantize one SSD expert slot into FP32 `(gate_proj, up_proj, down_proj)`."""
    tensors = store._read_slot(slot)
    if isinstance(store, Q16P1SSDStore):
        gm, gv, um, uv, dm, dv = tensors
        return (
            dequantize_16p1_matrix(gm, gv),
            dequantize_16p1_matrix(um, uv),
            dequantize_16p1_matrix(dm, dv),
        )
    if isinstance(store, Q4P1SSDStore):
        gm, gv, gs, um, uv, us, dm, dv, ds = tensors
        return (
            dequantize_4p1_matrix(gm, gv, gs),
            dequantize_4p1_matrix(um, uv, us),
            dequantize_4p1_matrix(dm, dv, ds),
        )
    if isinstance(store, Q2P1SSDStore):
        gm, gv, gs, um, uv, us, dm, dv, ds = tensors
        lut = np.asarray(store.lut, dtype=np.float32)
        k_act = int(store.k_active)
        return (
            dequantize_2p1_matrix(gm, gv, gs, lut, k_active=k_act),
            dequantize_2p1_matrix(um, uv, us, lut, k_active=k_act),
            dequantize_2p1_matrix(dm, dv, ds, lut, k_active=k_act),
        )
    raise TypeError(f"Unsupported expert store type: {type(store).__name__}")


def open_expert_store(
    model_dir: Path,
    bits: str | None = None,
    io_threads: int = 8,
) -> tuple[str, Q2P1SSDStore | Q4P1SSDStore | Q16P1SSDStore]:
    """Auto-detect or open the requested nplus1-moe expert packfile in `model_dir`."""
    candidates = [bits] if bits else ["16p1", "4p1", "2p1"]
    for mode in candidates:
        if mode == "16p1":
            matches = sorted(model_dir.glob("*16p1bit*.bin"))
            if matches:
                return "16p1", Q16P1SSDStore(matches[0], nocache=True, io_threads=io_threads)
        elif mode == "4p1":
            matches = sorted(model_dir.glob("*4p1bit*.bin"))
            if matches:
                return "4p1", Q4P1SSDStore(matches[0], nocache=True, io_threads=io_threads)
        elif mode == "2p1":
            matches = sorted(model_dir.glob("*2p1bit*.bin"))
            if matches:
                return "2p1", Q2P1SSDStore(matches[0], nocache=True, io_threads=io_threads)
    raise FileNotFoundError(f"No 16p1/4p1/2p1 expert packfile found in {model_dir}")


# ---------------------------------------------------------------------------
# Zero-RAM Safetensors Header Inspection
# ---------------------------------------------------------------------------

def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the JSON header of a local `.safetensors` file without loading tensor data."""
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return hdr


def inspect_shared_experts(model_dir: str | Path) -> dict[str, Any]:
    """Inspect a converted `nplus1-moe` directory for existing `shared_expert` tensors."""
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    dense_path = model_dir / "dense_weights.safetensors"
    if not dense_path.exists():
        raise FileNotFoundError(f"Missing dense_weights.safetensors in {model_dir}")

    hdr = read_safetensors_header(dense_path)
    shared_keys: dict[int, list[str]] = {}
    moe_layers: set[int] = set()
    prefix = "model.layers."
    prefix_found = False
    for key in hdr:
        m = _SHARED_EXPERT_RE.match(key)
        if m:
            layer_idx = int(m.group("layer"))
            shared_keys.setdefault(layer_idx, []).append(key)
            idx = key.find("layers.")
            if idx >= 0:
                prefix = key[: idx + len("layers.")]
                prefix_found = True
        gm = _GATE_WEIGHT_RE.match(key)
        if gm:
            moe_layers.add(int(gm.group("layer")))
            if not prefix_found:
                idx = key.find("layers.")
                if idx >= 0:
                    prefix = key[: idx + len("layers.")]
                    prefix_found = True

    has_shared = bool(shared_keys) and all(
        any("shared_expert.gate_proj" in k for k in ks)
        and any("shared_expert.up_proj" in k for k in ks)
        and any("shared_expert.down_proj" in k for k in ks)
        for ks in shared_keys.values()
    )
    return {
        "model_dir": str(model_dir),
        "model_type": cfg.get("model_type"),
        "num_hidden_layers": int(tc.get("num_hidden_layers", 0)),
        "num_experts": int(tc.get("num_experts", 0)),
        "num_experts_per_tok": int(tc.get("num_experts_per_tok", 0)),
        "hidden_size": int(tc.get("hidden_size", 0)),
        "moe_intermediate_size": int(tc.get("moe_intermediate_size", 0)),
        "shared_expert_intermediate_size": tc.get("shared_expert_intermediate_size"),
        "has_shared_expert": has_shared,
        "shared_expert_layers": sorted(shared_keys.keys()),
        "moe_layers": sorted(moe_layers),
        "layer_prefix": prefix,
        "shared_keys_by_layer": {k: sorted(v) for k, v in sorted(shared_keys.items())},
        "header": hdr,
    }


# ---------------------------------------------------------------------------
# Pure Math Helpers (Frequency Selection, Centroid, Low-Rank SVD, Residual)
# ---------------------------------------------------------------------------

def select_broad_experts(
    scores: np.ndarray,
    *,
    top_broad_experts: int = 32,
    broad_mass_threshold: float = 0.60,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Select the most broadly activated experts and normalize their weights to sum to 1.

    Args:
        scores: 1D non-negative array of shape `(num_experts,)` (activation frequency or router mass).
        top_broad_experts: Hard upper cap on how many experts to include (`0` = no cap).
        broad_mass_threshold: Cumulative fraction of total score to reach before stopping (`0` = ignore).

    Returns:
        `(expert_ids, normalized_weights, mass_fraction_covered)`
    """
    scores = np.asarray(scores, dtype=np.float64)
    total = float(scores.sum())
    if total <= 0.0:
        # Uniform fallback if no calibration activations were observed for this layer
        n = len(scores)
        cap = min(n, top_broad_experts) if top_broad_experts > 0 else n
        ids = np.arange(cap, dtype=np.int32)
        w = np.full((cap,), 1.0 / cap, dtype=np.float64)
        return ids, w, float(cap) / max(n, 1)

    order = np.argsort(-scores)
    positive = order[scores[order] > 0.0]
    if len(positive) == 0:
        positive = order[:1]

    if top_broad_experts > 0:
        positive = positive[: min(len(positive), top_broad_experts)]

    if 0.0 < broad_mass_threshold < 1.0:
        cum = np.cumsum(scores[positive]) / total
        cutoff = int(np.searchsorted(cum, broad_mass_threshold, side="left")) + 1
        cutoff = max(1, min(cutoff, len(positive)))
        selected = positive[:cutoff]
    else:
        selected = positive

    sel_scores = scores[selected]
    mass_frac = float(sel_scores.sum() / total)
    norm_w = sel_scores / (float(sel_scores.sum()) + 1e-12)
    return selected.astype(np.int32), norm_w.astype(np.float64), mass_frac


def compute_low_rank_projection(W: np.ndarray, rank: int) -> tuple[np.ndarray, int, float]:
    r"""Project `W` onto its top-`rank` singular subspace via truncated SVD.

    Returns `(W_lowrank, effective_rank, energy_retained)` where `energy_retained` is the
    Frobenius energy fraction $\sum_{i \le r} \sigma_i^2 / \sum_i \sigma_i^2$.
    """
    W_f32 = np.asarray(W, dtype=np.float32)
    u, s, vt = np.linalg.svd(W_f32, full_matrices=False)
    r = max(1, min(int(rank), len(s)))
    total_energy = float(np.sum(s * s))
    kept_energy = float(np.sum(s[:r] * s[:r]))
    energy_ratio = kept_energy / total_energy if total_energy > 0.0 else 1.0
    W_lr = (u[:, :r] * s[:r]) @ vt[:r, :]
    return W_lr.astype(np.float32), r, energy_ratio


def subtract_pillar_subspace(
    W_expert: np.ndarray,
    W_pillar: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Remove the absorbed +1 common subspace from a routed expert before 4-pillar clustering/merging."""
    return np.asarray(W_expert, dtype=np.float32) - float(alpha) * np.asarray(W_pillar, dtype=np.float32)


def _to_mlx_dtype(arr: np.ndarray, dtype_name: str) -> mx.array:
    dtype_map = {
        "bfloat16": mx.bfloat16,
        "float16": mx.float16,
        "float32": mx.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported output_dtype: {dtype_name!r}")
    return mx.array(np.asarray(arr, dtype=np.float32)).astype(dtype_map[dtype_name])


def _load_selected_safetensors(path: Path, keys: Sequence[str]) -> dict[str, mx.array]:
    """Load only a subset of keys from a local `.safetensors` file (memory-safe)."""
    key_set = set(keys)
    hdr = read_safetensors_header(path)
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        data_offset = 8 + hdr_len
        out: dict[str, mx.array] = {}
        dtype_map = {
            "F32": (np.float32, mx.float32),
            "F16": (np.float16, mx.float16),
            "BF16": (np.uint16, mx.bfloat16),
            "I32": (np.int32, mx.int32),
            "U32": (np.uint32, mx.uint32),
            "I8": (np.int8, mx.int8),
            "U8": (np.uint8, mx.uint8),
        }
        for k in keys:
            if k not in hdr or k not in key_set:
                continue
            meta = hdr[k]
            start, end = meta["data_offsets"]
            f.seek(data_offset + start)
            raw = f.read(end - start)
            np_dt, mx_dt = dtype_map[meta["dtype"]]
            arr_np = np.frombuffer(raw, dtype=np_dt).reshape(meta["shape"]).copy()
            if meta["dtype"] == "BF16":
                out[k] = mx.array(arr_np).view(mx.bfloat16)
            else:
                out[k] = mx.array(arr_np, dtype=mx_dt)
    return out


# ---------------------------------------------------------------------------
# Strategy Interface & Concrete Implementations (OCP / DIP)
# ---------------------------------------------------------------------------

class KnowledgePillarStrategy(ABC):
    """Strategy interface for forming the always-active +1 Knowledge Pillar."""

    name: str

    @abstractmethod
    def build(
        self,
        model_dir: Path,
        cfg: KnowledgePillarConfig,
        *,
        calibration_scores: np.ndarray | None = None,
    ) -> tuple[dict[str, mx.array], list[LayerPillarMetadata]]:
        """Return `(pillar_weights_dict, per_layer_metadata)`."""


class SharedExpertAnchorStrategy(KnowledgePillarStrategy):
    """Preserve the base model's existing `shared_expert` directly as the always-active +1 anchor."""

    name = "keep_shared_expert"

    def build(
        self,
        model_dir: Path,
        cfg: KnowledgePillarConfig,
        *,
        calibration_scores: np.ndarray | None = None,
    ) -> tuple[dict[str, mx.array], list[LayerPillarMetadata]]:
        info = inspect_shared_experts(model_dir)
        if not info["has_shared_expert"]:
            raise ValueError(
                f"Model in {model_dir} does not contain existing shared_expert weights. "
                "Use mode='auto' or mode='synthesize' to build the +1 pillar via calibration."
            )

        layer_ids = info["shared_expert_layers"]
        if cfg.max_layers > 0:
            layer_ids = layer_ids[: cfg.max_layers]

        keys_to_load: list[str] = []
        for lid in layer_ids:
            keys_to_load.extend(info["shared_keys_by_layer"][lid])

        dense_path = model_dir / "dense_weights.safetensors"
        loaded = _load_selected_safetensors(dense_path, keys_to_load)

        hdr = info["header"]
        metadata: list[LayerPillarMetadata] = []
        for lid in layer_ids:
            lkeys = info["shared_keys_by_layer"][lid]
            g_key = next(k for k in lkeys if "shared_expert.gate_proj.weight" in k)
            u_key = next(k for k in lkeys if "shared_expert.up_proj.weight" in k)
            d_key = next(k for k in lkeys if "shared_expert.down_proj.weight" in k)
            has_gate = any("shared_expert_gate" in k for k in lkeys)
            metadata.append(
                LayerPillarMetadata(
                    layer_idx=lid,
                    source="existing_shared_expert",
                    has_shared_gate=has_gate,
                    gate_shape=tuple(hdr[g_key]["shape"]),
                    up_shape=tuple(hdr[u_key]["shape"]),
                    down_shape=tuple(hdr[d_key]["shape"]),
                )
            )
        return loaded, metadata


class CalibrationCentroidStrategy(KnowledgePillarStrategy):
    """Synthesize the +1 Knowledge Pillar from broadly activated routed experts via calibration."""

    name = "calibration_centroid"

    def collect_calibration_scores(
        self,
        model_dir: Path,
        cfg: KnowledgePillarConfig,
    ) -> np.ndarray:
        """Run general calibration prompts through the model and collect `(num_layers, num_experts)` scores."""
        from .moe_runtime import configure_dynamic_slab, load_nplus1_model

        bits = cfg.bits
        if bits is None:
            for cand in ("4p1", "2p1", "16p1"):
                if list(model_dir.glob(f"*{cand}bit*.bin")):
                    bits = cand
                    break
        if bits is None:
            raise FileNotFoundError(f"No expert packfile found in {model_dir}")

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
            configure_dynamic_slab(moes, store, max_um_gb=8.0, model=model)
            num_layers = len(moes)
            num_experts = moes[0].num_experts if moes else 0
            scores = np.zeros((num_layers, num_experts), dtype=np.float64)

            # Hook each MoE layer's router during prefill to record exact top-k activation scores
            orig_calls = []
            for idx, m in enumerate(moes):
                orig_fn = m.forward_routed

                def _make_hook(layer_pos: int, fn):
                    def _hooked(x_flat: mx.array, inds: mx.array, weights: mx.array) -> mx.array:
                        mx.eval(inds, weights)
                        idx_np = np.asarray(inds).ravel()
                        if cfg.use_probability_mass:
                            w_np = np.asarray(weights.astype(mx.float32)).ravel()
                            np.add.at(scores[layer_pos], idx_np, w_np)
                        else:
                            np.add.at(scores[layer_pos], idx_np, 1.0)
                        return fn(x_flat, inds, weights)

                    return _hooked

                orig_calls.append((m, orig_fn))
                m.forward_routed = _make_hook(idx, orig_fn)  # type: ignore[method-assign]

            for prompt in cfg.calibration_prompts:
                token_ids = tokenizer.encode(prompt)[: cfg.max_calibration_tokens]
                if not token_ids:
                    continue
                inp = mx.array([token_ids], dtype=mx.int32)
                logits = model(inp)
                mx.eval(logits)
                mx.clear_cache()

            for m, orig_fn in orig_calls:
                m.forward_routed = orig_fn  # type: ignore[method-assign]
            return scores
        finally:
            store.close()
            mx.clear_cache()

    def build(
        self,
        model_dir: Path,
        cfg: KnowledgePillarConfig,
        *,
        calibration_scores: np.ndarray | None = None,
    ) -> tuple[dict[str, mx.array], list[LayerPillarMetadata]]:
        info = inspect_shared_experts(model_dir)
        num_layers = info["num_hidden_layers"]
        num_experts = info["num_experts"]
        prefix = info["layer_prefix"]

        if calibration_scores is None:
            calibration_scores = self.collect_calibration_scores(model_dir, cfg)
        calibration_scores = np.asarray(calibration_scores, dtype=np.float64)
        if calibration_scores.shape[1] != num_experts:
            raise ValueError(
                f"calibration_scores second dim {calibration_scores.shape[1]} != num_experts {num_experts}"
            )

        moe_layers = info.get("moe_layers") or list(range(num_layers))
        if len(moe_layers) < calibration_scores.shape[0] and len(moe_layers) < num_layers:
            # Fallback for minimal synthetic checkpoints that only wrote a subset of gate keys
            moe_layers = list(range(num_layers))
        n_target_layers = min(len(moe_layers), calibration_scores.shape[0])
        if cfg.max_layers > 0:
            n_target_layers = min(n_target_layers, cfg.max_layers)

        _bits, store = open_expert_store(model_dir, bits=cfg.bits)
        weights_out: dict[str, mx.array] = {}
        metadata: list[LayerPillarMetadata] = []
        try:
            for moe_pos, layer_idx in enumerate(moe_layers[:n_target_layers]):
                sel_ids, norm_w, mass_frac = select_broad_experts(
                    calibration_scores[moe_pos],
                    top_broad_experts=cfg.top_broad_experts,
                    broad_mass_threshold=cfg.broad_mass_threshold,
                )

                wg_acc: np.ndarray | None = None
                wu_acc: np.ndarray | None = None
                wd_acc: np.ndarray | None = None

                for eid, alpha in zip(sel_ids, norm_w):
                    slot = moe_pos * num_experts + int(eid)
                    wg, wu, wd = dequantize_expert_slot(store, slot)
                    a = float(alpha)
                    if wg_acc is None:
                        wg_acc = a * wg
                        wu_acc = a * wu
                        wd_acc = a * wd
                    else:
                        wg_acc += a * wg
                        wu_acc += a * wu
                        wd_acc += a * wd

                assert wg_acc is not None and wu_acc is not None and wd_acc is not None

                svd_rank_used: int | None = None
                svd_energy: float | None = None
                if cfg.aggregation == "low_rank_centroid":
                    wg_acc, r_g, e_g = compute_low_rank_projection(wg_acc, cfg.svd_rank)
                    wu_acc, r_u, e_u = compute_low_rank_projection(wu_acc, cfg.svd_rank)
                    wd_acc, r_d, e_d = compute_low_rank_projection(wd_acc, cfg.svd_rank)
                    svd_rank_used = min(r_g, r_u, r_d)
                    svd_energy = float((e_g + e_u + e_d) / 3.0)
                elif cfg.aggregation != "freq_mean":
                    raise ValueError(f"Unsupported aggregation: {cfg.aggregation!r}")

                base_key = f"{prefix}{layer_idx}.mlp.shared_expert"
                weights_out[f"{base_key}.gate_proj.weight"] = _to_mlx_dtype(wg_acc, cfg.output_dtype)
                weights_out[f"{base_key}.up_proj.weight"] = _to_mlx_dtype(wu_acc, cfg.output_dtype)
                weights_out[f"{base_key}.down_proj.weight"] = _to_mlx_dtype(wd_acc, cfg.output_dtype)

                metadata.append(
                    LayerPillarMetadata(
                        layer_idx=layer_idx,
                        source=cfg.aggregation,
                        has_shared_gate=False,
                        gate_shape=(int(wg_acc.shape[0]), int(wg_acc.shape[1])),
                        up_shape=(int(wu_acc.shape[0]), int(wu_acc.shape[1])),
                        down_shape=(int(wd_acc.shape[0]), int(wd_acc.shape[1])),
                        selected_experts=[int(e) for e in sel_ids.tolist()],
                        selected_mass_fraction=round(mass_frac, 6),
                        svd_rank=svd_rank_used,
                        svd_energy_retained=round(svd_energy, 6) if svd_energy is not None else None,
                    )
                )
        finally:
            store.close()

        return weights_out, metadata


# ---------------------------------------------------------------------------
# High-Level Orchestrator
# ---------------------------------------------------------------------------

class KnowledgePillarBuilder:
    """Builds and saves the always-active +1 Knowledge Pillar artifact for an `nplus1-moe` model."""

    def __init__(
        self,
        keep_strategy: KnowledgePillarStrategy | None = None,
        synth_strategy: KnowledgePillarStrategy | None = None,
    ):
        self.keep_strategy = keep_strategy or SharedExpertAnchorStrategy()
        self.synth_strategy = synth_strategy or CalibrationCentroidStrategy()

    def build(
        self,
        model_dir: str | Path,
        out_dir: str | Path,
        cfg: KnowledgePillarConfig | None = None,
        *,
        calibration_scores: np.ndarray | None = None,
    ) -> KnowledgePillarResult:
        cfg = cfg or KnowledgePillarConfig()
        model_path = Path(model_dir)
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        info = inspect_shared_experts(model_path)
        has_shared = bool(info["has_shared_expert"])

        if cfg.mode == "auto":
            strategy = self.keep_strategy if has_shared else self.synth_strategy
        elif cfg.mode == "keep_shared":
            strategy = self.keep_strategy
        elif cfg.mode == "synthesize":
            strategy = self.synth_strategy
        else:
            raise ValueError(f"Unknown mode {cfg.mode!r}; expected 'auto', 'keep_shared', or 'synthesize'")

        weights, layer_meta = strategy.build(
            model_path,
            cfg,
            calibration_scores=calibration_scores,
        )

        weights_path = out_path / "knowledge_pillar_weights.safetensors"
        mx.save_safetensors(str(weights_path), weights)

        elapsed_s = round(time.perf_counter() - t0, 3)
        manifest_path = out_path / "knowledge_pillar_manifest.json"
        result = KnowledgePillarResult(
            strategy=strategy.name,
            model_dir=str(model_path),
            out_dir=str(out_path),
            weights_path=str(weights_path),
            manifest_path=str(manifest_path),
            num_layers=len(layer_meta),
            has_existing_shared_expert=has_shared,
            elapsed_s=elapsed_s,
            layers=layer_meta,
        )
        manifest_path.write_text(json.dumps(asdict(result), indent=2))
        return result
