"""Vision-Language (Text + Image -> Text) MoE Runtime for nplus1-moe (2+1, 3+1 Dynamic-LSB, 4+1).

Supports Apple Silicon Vision-Language MoE models such as:
  - mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit
  - mlx-community/Qwen3-VL-235B-A22B-Instruct-4bit

Requires `pip install mlx-vlm` for image preprocessing & vision encoder.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .moe_runtime import (
    DEFAULT_MAX_UM_GB,
    FastSlab2P1MoE,
    FastSlab4P1MoE,
    _attach_synthesized_shared_experts,
    _extract_layer_loop_params,
    configure_dynamic_slab,
    install_chunked_zero_sync,
)
from .q2p1 import Q2P1SSDStore
from .q3p1 import FastSlab3P1MoE, Q3P1SSDStore
from .q4p1 import Q4P1SSDStore


def load_nplus1_vlm(
    model_dir: str | Path,
    mode: str = "3p1",
    max_um_gb: float = DEFAULT_MAX_UM_GB,
    top_p: float = 0.85,
    min_k: int = 4,
    skip_threshold: float = 0.0,
    io_threads: int = 8,
):
    """Load a converted Vision-Language MoE model (dense vision+text core + SSD MoE experts)."""
    try:
        from mlx_vlm.utils import load_config, load_model, load_processor
    except ImportError as e:
        raise ImportError(
            "Vision-Language support requires `mlx-vlm`. Install it with:\n  pip install -U mlx-vlm"
        ) from e

    model_dir = Path(model_dir)
    pattern = {"4p1": "*4p1bit*.bin", "3p1": "*3p1bit*.bin", "2p1": "*2p1bit*.bin"}[mode]
    matches = sorted(p for p in model_dir.glob(pattern) if "escaped" not in p.name)
    if not matches:
        raise FileNotFoundError(
            f"No {mode} packfile found in {model_dir}. Run `python3 scripts/convert.py --bits {mode}` first."
        )
    pack_path = matches[0]

    cfg = load_config(model_dir)
    tc = cfg.get("text_config", cfg)
    num_experts = tc.get("num_experts", tc.get("n_routed_experts"))
    esc_cfg = cfg.get("nplus1_escape_layers") or {}
    esc_layers = [int(x) for x in esc_cfg.get("layers", [])]
    esc_set = set(esc_layers)
    esc_num_experts = int(esc_cfg.get("num_experts", num_experts))
    esc_top_k = int(esc_cfg.get("top_k", tc.get("num_experts_per_tok", 8)))
    kf_cfg = cfg.get("nplus1_knowledge_first") or {}
    kf_enabled = bool(kf_cfg.get("enabled", False))
    kf_first_token = bool(kf_cfg.get("first_token_only", False))
    kf_adaptive_k = bool(kf_cfg.get("adaptive_k", False))
    kf_coord_top_p = float(kf_cfg.get("coord_top_p", 0.85))
    kf_coord_min_k = int(kf_cfg.get("coord_min_k", 1))
    kf_coord_max_k = int(kf_cfg.get("coord_max_k", num_experts))
    kf_interlinked = bool(kf_cfg.get("interlinked", False))
    kf_max_loops = int(kf_cfg.get("max_loops", 1))
    kf_loop_threshold = float(kf_cfg.get("loop_threshold", 0.75))
    kf_loop_tol = float(kf_cfg.get("loop_tol", 0.05))

    # Load model skeleton + dense weights (vision_tower + text dense core) without requiring SSD MoE experts
    model = load_model(model_dir, lazy=True, strict=False)
    lm = getattr(model, "language_model", model)
    dense_path = model_dir / "dense_weights.safetensors"
    dense_w: dict[str, mx.array] = mx.load(str(dense_path)) if dense_path.exists() else {}
    if dense_w and _attach_synthesized_shared_experts(lm, dense_w) > 0:
        model.load_weights(list(dense_w.items()), strict=False)

    if mode == "4p1":
        store_cls = Q4P1SSDStore
    elif mode == "3p1":
        store_cls = Q3P1SSDStore
    else:
        store_cls = Q2P1SSDStore
    store = store_cls(pack_path, nocache=True, io_threads=io_threads)
    esc_store = None
    if esc_set:
        esc_pack_name = esc_cfg.get("packfile")
        esc_pack_path = (model_dir / esc_pack_name) if esc_pack_name else None
        if esc_pack_path is None or not esc_pack_path.exists():
            raise FileNotFoundError(
                f"Escaped layer packfile missing in {model_dir}: expected {esc_pack_name}"
            )
        esc_store = store_cls(esc_pack_path, nocache=True, io_threads=io_threads)
        orig_close = store.close

        def _close_all():
            esc_store.close()
            orig_close()

        store.close = _close_all

    layers = lm.layers if hasattr(lm, "layers") else lm.model.layers
    if esc_set:
        hidden = int(tc["hidden_size"])
        for i in esc_layers:
            if 0 <= i < len(layers) and hasattr(layers[i], "mlp") and hasattr(layers[i].mlp, "gate"):
                layers[i].mlp.gate = nn.Linear(hidden, esc_num_experts, bias=False)
                layers[i].mlp.top_k = esc_top_k
        if dense_w:
            model.load_weights(list(dense_w.items()), strict=False)

    moes = []
    comp_pos = 0
    esc_pos = 0
    is_compact_pillars = int(num_experts) <= 8
    for i, layer in enumerate(layers):
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "switch_mlp"):
            if mode == "3p1":
                m = FastSlab3P1MoE(layer.mlp, i, num_experts, store, top_p=top_p, min_k=min_k, skip_threshold=skip_threshold)
            else:
                cls = FastSlab4P1MoE if mode == "4p1" else FastSlab2P1MoE
                if i in esc_set and esc_store is not None:
                    m = cls(
                        layer.mlp,
                        i,
                        esc_num_experts,
                        esc_store,
                        top_p=top_p,
                        min_k=min_k,
                        slot_base=esc_pos * esc_num_experts,
                    )
                    esc_pos += 1
                else:
                    lp = _extract_layer_loop_params(dense_w, i)
                    m = cls(
                        layer.mlp,
                        i,
                        num_experts,
                        store,
                        top_p=top_p,
                        min_k=min_k,
                        slot_base=comp_pos * num_experts,
                        knowledge_first=kf_enabled,
                        knowledge_first_token=kf_first_token,
                        min_load_k=(max(1, min(int(min_k), int(layer.mlp.top_k))) if is_compact_pillars else None),
                        adaptive_k=kf_adaptive_k,
                        coord_top_p=kf_coord_top_p,
                        coord_min_k=kf_coord_min_k,
                        coord_max_k=kf_coord_max_k,
                        interlinked=kf_interlinked,
                        max_loops=kf_max_loops,
                        loop_threshold=kf_loop_threshold,
                        loop_tol=kf_loop_tol,
                        pillar_link=lp["pillar_link"],
                        loop_scales=lp["loop_scales"],
                        loop_feedback=lp["loop_feedback"],
                        factorial_routing=bool(kf_cfg.get("factorial_routing", lp["perm_gate_weight"] is not None)),
                        perm_gate_weight=lp["perm_gate_weight"],
                        perm_rank_logits=lp["perm_rank_logits"],
                        indep_gate_logits=lp["indep_gate_logits"],
                        link_mix_gate_weight=lp["link_mix_gate_weight"],
                        factorial_strength=lp["factorial_strength"],
                    )
                    comp_pos += 1
            layer.mlp = m
            moes.append(m)
    del dense_w

    mx.eval(model.parameters())
    model.eval()
    configure_dynamic_slab(moes, store, max_um_gb, model=model)
    if moes and kf_first_token and mode != "3p1":
        ctrl = install_chunked_zero_sync(lm, moes)
        ctrl.enabled = False
    processor = load_processor(model_dir)
    return model, processor, cfg, store, moes, sum(m.num_experts for m in moes)
