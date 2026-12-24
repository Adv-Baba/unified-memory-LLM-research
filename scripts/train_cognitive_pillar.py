#!/usr/bin/env python3
"""Minimal-Data Cognitive Training per Pillar (P0 -> P1 -> P2 -> P3) for Brahma-21L.

Runs on Apple Silicon (Metal kernels) or an NVIDIA GPU via `mlx[cuda]` (e.g. Google Colab; 16p1 experts use
portable MLX GPU ops there). Designed for minimal data & tiny memory footprint:
  1. Loads the rebuilt `Brahma-21L` checkpoint (with `brahma.subtle_controller.*` + `CognitiveChunkBank`).
  2. Runs a fast forward capture on a compact, curated cognitive prompt set for the selected pillar
     (default: `P0` Logic + Reasoning), collecting real hidden states across the 21 compressed layers
     while keeping the heavy 16p1 expert slabs frozen.
  3. Trains the 100% differentiable `SubtleSystemController` (`CognitiveChunkBank` 64 slots, 7 Energy
     Blocks E1..E7, Sushumna/Pingala/Ida Nadis, E2->E1 high-load SubNet, L6 Internet Bridge) plus a
     lightweight pillar-specialization router update (e.g. strengthening P0 routing on P0 prompts).
  4. Streams ONLY the updated Brahma controller + router tensors back into `dense_weights.safetensors`.

Example (Step 1 — P0 Logic + Reasoning, minimal data):
    python3 -u scripts/train_cognitive_pillar.py \
        --model-dir ../models/convert/qwen4-35b-16p1-Brahma21L-CogChunk-7E \
        --pillar P0 --steps 40 --lr 5e-4
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

faulthandler.enable()

import hashlib
import os
import struct
import numpy as np


def read_training_slice(path, pillar, start, count, seed):
    # Shuffle offsets, keeping long solutions on disk until needed.
    with path.open("rb") as f:
        offsets = []
        while True:
            pos = f.tell()
            if not f.readline():
                break
            offsets.append(pos)
        np.random.default_rng(seed).shuffle(offsets)
        for pos in offsets[start:start + count]:
            f.seek(pos)
            row = json.loads(f.readline())
            if row["pillar"] != pillar or row["split"] != "train":
                raise ValueError("Wrong pillar or validation file supplied for training")
            yield f"Question: {row['question']}\nReasoning: {row['reasoning']}\nSolution: {row['solution']}"


def fit_tokens(ids, limit):
    if not limit or len(ids) <= limit:
        return ids
    # Keep both question and final solution in a bounded capture.
    head = limit // 2
    return ids[:head] + ids[-(limit - head):]


def token_windows(ids, width=512):
    # Working set only. The caller reuses the prompt cache across all windows.
    for offset in range(0, len(ids), width):
        yield ids[offset:offset + width]


def step_indices(count, steps, step):
    if steps > count:
        return [(step - 1) % count]
    return range((step - 1) * count // steps, step * count // steps)


def _read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def apply_pending_update(dense_path):
    """Write `<dense>.pending.safetensors` into the checkpoint in place, then delete it.

    Safe to repeat: an interrupted write is finished from the pending file on the next start.
    """
    pending = dense_path.with_name(dense_path.stem + ".pending.safetensors")
    if not pending.is_file():
        return False
    hdr, base = _read_header(dense_path)
    upd, upd_base = _read_header(pending)
    with open(pending, "rb") as src, open(dense_path, "r+b") as dst:
        for k, meta in upd.items():
            if k == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            src.seek(upd_base + s)
            dst.seek(base + hdr[k]["data_offsets"][0])
            dst.write(src.read(e - s))
        dst.flush()
        os.fsync(dst.fileno())
    pending.unlink()
    return True


def patch_in_place(mx, dense_path, updates):
    """Overwrite same-shape tensors without rewriting the 45 GB file. False if any tensor does not fit."""
    kinds = {"F32": mx.float32, "F16": mx.float16, "BF16": mx.bfloat16}
    hdr, _ = _read_header(dense_path)
    typed = {}
    for k, v in updates.items():
        meta = hdr.get(k)
        if (meta is None or meta["dtype"] not in kinds or list(v.shape) != meta["shape"]
                or k.removesuffix(".weight") + ".scales" in hdr):
            return False
        typed[k] = v.astype(kinds[meta["dtype"]])
    pending = dense_path.with_name(dense_path.stem + ".pending.safetensors")
    tmp = dense_path.with_name(dense_path.stem + ".pending.tmp.safetensors")
    mx.save_safetensors(str(tmp), typed)
    tmp.replace(pending)
    return apply_pending_update(dense_path)


def last_capture_layer(comp_layer_indices, positions):
    """Decoder layer of the deepest captured position. Later layers cannot affect the captures."""
    return max(comp_layer_indices[pos] for pos in positions)


def unpack_window(buffers, positions, n):
    arrays = []
    for pos in positions:
        rows = buffers[pos]
        if len(rows) != 1 or rows[0].shape[0] != n:
            raise RuntimeError(f"Incomplete capture at position {pos}, expected {n} tokens")
        arrays.append(rows[0])
    return arrays


def cached_capture(path, positions, buffers, size, capture):
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            blocks = {i: archive[str(i)] for i in positions}
        if any(a.ndim != 2 or a.dtype != np.float16 or not np.isfinite(a).all()
               for a in blocks.values()) or len({a.shape for a in blocks.values()}) != 1:
            raise ValueError(f"Invalid capture {path}")
        for i, a in blocks.items():
            buffers.setdefault(i, []).append(a)
        print(f"  resumed {size} prompts from {path.name}", flush=True)
        return
    before = {i: len(buffers.get(i, [])) for i in positions}
    capture()
    arrays = {str(i): np.concatenate(buffers[i][before[i]:]) for i in positions}
    if any(len(buffers[i]) - before[i] != size for i in positions):
        raise RuntimeError("Unexpected number of captures per layer")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


PILLAR_INDEX = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}

PILLAR_DESCRIPTIONS = {
    "P0": "Logic + Reasoning (deduction, syllogisms, trap-escape, self-correction)",
    "P1": "Mathematics + Coding (step-by-step arithmetic, algebra, Python algorithms)",
    "P2": "Saved Memory + Vision (multi-turn recall, episodic updates, spatial cues)",
    "P3": "Philosophy + Emotion (ethics, empathy, nuance, conceptual synthesis)",
}

# Minimal, high-signal built-in cognitive datasets per pillar (zero giant downloads required)
MINIMAL_PILLAR_PROMPTS: dict[str, tuple[str, ...]] = {
    "P0": (
        "If all blloops are razzies and no razzies are lazzies, can any blloop be a lazzie? Explain step by step and check for hidden traps.",
        "Three boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. You draw one fruit from the box labeled Mixed and get an apple. Deduce the exact contents of all three boxes.",
        "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. Verify your intuition by solving the equation carefully and catching the common trap.",
        "Premise 1: If the server is overloaded, latency spikes. Premise 2: Latency did not spike. What follows logically? What would be a fallacy to conclude?",
        "Alice says Bob is lying. Bob says Charlie is lying. Charlie says both Alice and Bob are lying. Exactly how many of them are telling the truth? Prove every case.",
        "You notice a contradiction in your own draft proof where step 3 assumes the conclusion of step 5. Explain how to detect and repair circular reasoning.",
        "If P implies Q, and Q implies R, and we observe not-R, walk through the modus tollens chain to determine P and Q.",
        "A doctor says there is a 99% accurate test for a disease affecting 1 in 1000 people. Explain calmly why a positive test does not mean a 99% chance of having the disease.",
    ),
    "P1": (
        "Solve step by step: 3x + 7 = 2x + 19. Verify by substituting back into the original equation.",
        "Write a clean Python function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumeric characters, and trace it on 'A man, a plan, a canal: Panama'.",
        "Compute the sum of the first 25 odd positive integers using both a direct formula and a quick sanity check on n=1, 2, 3.",
        "Write a Python function to find the second largest distinct integer in a list, handling edge cases like duplicates and short lists.",
    ),
    "P2": (
        "Session 1: My favorite language is Bengali and my laptop has 48 GB unified memory. Session 2: I switched my primary branch to develop/unified-memory-brahma. Recall all three facts accurately.",
        "Earlier I set E7 as the first layer, then later updated E1 (Sahastrar) to be the top layer L1 and E7 (Mooladhara) to be the bottom layer. Which layout is current and what changed?",
        "Visualize a vertical stack of 7 nodes where E2 connects downward to E7 on the right, and E6 (normal) or E7 (high load) connects upward to E2 on the left. Trace both paths.",
        "Track this state update: A=10, B=5. Step 1: swap A and B. Step 2: double the smaller value. Step 3: add 3 to the larger value. Report final A and B.",
    ),
    "P3": (
        "A friend feels overwhelmed because a complex project keeps stalling. Respond with calm empathy first, then offer one grounded next step.",
        "Compare stoic acceptance with active curiosity when facing an uncertain scientific experiment.",
        "Why does balancing intuition (memory/past) with analytical action (future/execution) lead to wiser decisions than relying on only one?",
        "Explain the ethical difference between explaining a risk honestly versus hiding uncertainty to sound confident.",
    ),
}


def _build_capture_wrapper(
    orig_mlp: Any,
    comp_pos: int,
    buffers: dict[int, list[Any]],
    max_tokens_per_prompt: int,
    keep_on_gpu: bool = False,
):
    class _Cap:
        def __call__(self, x: mx.array) -> mx.array:
            y = orig_mlp(x)
            D = x.shape[-1]
            xf = x.reshape(-1, D)
            n = xf.shape[0]
            if max_tokens_per_prompt and n > max_tokens_per_prompt:
                pos = mx.array(np.linspace(0, n - 1, max_tokens_per_prompt, dtype=np.int32))
                xf = xf[pos]
            arr = xf.astype(mx.float16)
            mx.eval(arr)
            if keep_on_gpu:
                buffers.setdefault(comp_pos, []).append(arr)
            else:
                buffers.setdefault(comp_pos, []).append(np.asarray(arr))
            return y

    return _Cap()


def _apply_pillar_router_nudge(
    layer_idx: int,
    gate_weight: mx.array,
    h_mean: mx.array,
    pillar_idx: int,
    strength: float = 0.02,
) -> tuple[mx.array, float]:
    """Small, norm-preserving nudge strengthening target pillar logit on this pillar's cognitive states."""
    gw = gate_weight.astype(mx.float32)
    h_n = h_mean.astype(mx.float32)
    h_n = h_n / (mx.sqrt(mx.sum(h_n * h_n)) + 1e-6)
    logits_before = gw @ h_n
    probs_before = mx.softmax(logits_before, axis=-1)
    p_before = float(probs_before[pillar_idx].item())

    delta = mx.zeros_like(gw)
    delta_row = (strength * h_n)[None, :]
    # Build (P, D) update safely for pillar_idx
    rows = []
    for p in range(gw.shape[0]):
        rows.append(delta_row if p == pillar_idx else mx.zeros((1, gw.shape[1]), dtype=mx.float32))
    delta = mx.concatenate(rows, axis=0)
    gw_new = gw + delta
    # Preserve row norm so overall routing temperature stays well-behaved
    orig_norm = mx.sqrt(mx.sum(gw[pillar_idx] * gw[pillar_idx]) + 1e-8)
    new_norm = mx.sqrt(mx.sum(gw_new[pillar_idx] * gw_new[pillar_idx]) + 1e-8)
    scaled_rows = []
    for p in range(gw.shape[0]):
        if p == pillar_idx:
            scaled_rows.append((gw_new[p] * (orig_norm / new_norm))[None, :])
        else:
            scaled_rows.append(gw_new[p : p + 1])
    gw_final = mx.concatenate(scaled_rows, axis=0)
    mx.eval(gw_final)
    return gw_final, p_before


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="Path to Brahma-21L checkpoint")
    ap.add_argument("--pillar", default="P0", choices=("P0", "P1", "P2", "P3"))
    ap.add_argument("--prompts-file", default=None, help="Optional JSON file with {\"patterns\": {name: [prompts...]}} or {\"prompts\": [...]}")
    ap.add_argument("--bits", default="16p1", choices=("2p1", "4p1", "16p1"))
    ap.add_argument("--steps", type=int, default=40, help="Cognitive training steps for SubtleSystemController + ChunkBank")
    ap.add_argument("--lr", type=float, default=5e-4, help="Learning rate for AdamW")
    ap.add_argument("--max-tokens-per-prompt", type=int, default=24, help="Capture positions per prompt (0 = all, streamed)")
    ap.add_argument("--max-seq-len", type=int, default=256, help="Max input sequence length per prompt before truncation (0 = full prompt)")
    ap.add_argument("--window", type=int, default=512, help="Tokens per forward/backward pass when streaming all positions")
    ap.add_argument("--router-nudge", type=float, default=0.015, help="Gentle norm-preserving router nudge for target pillar (0 to disable)")
    ap.add_argument("--max-um-gb", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", type=int, default=0, help="Offset in shuffled JSONL training data")
    ap.add_argument("--count", type=int, default=1000, help="JSONL examples per run")
    ap.add_argument("--capture-dir", type=Path, help="Resume matching captures in blocks of 32 prompts")
    args = ap.parse_args()
    if min(args.steps, args.count, args.window) < 1 or min(args.start, args.max_seq_len, args.max_tokens_per_prompt) < 0:
        ap.error("Invalid size or offset")
    if args.count > 2048 and args.prompts_file and args.prompts_file.endswith(".jsonl"):
        ap.error("Use --start and --count to train up to 2048 JSONL examples at a time")
    if sys.platform == "darwin":
        import ctypes
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        if not metal.MTLCreateSystemDefaultDevice():
            ap.error("No Metal device available to this process. Training cancelled before loading weights.")
    global mx
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from nplus1_moe.moe_runtime import configure_dynamic_slab, load_nplus1_model
    from nplus1_moe.pillar_compressor import SubtleSystemController, _patch_safetensors_streaming
    from nplus1_moe.q16p1 import cuda_available, q16p1_backend
    if sys.platform == "darwin":
        if not mx.metal.is_available():
            ap.error("MLX Metal unavailable")
    elif not cuda_available():
        ap.error("No GPU: needs Apple Metal or an NVIDIA GPU with mlx[cuda] (e.g. pip install 'mlx[cuda13]')")
    mx.set_default_device(mx.gpu)
    if sys.platform != "darwin":
        # CUDA: return freed buffers instead of caching them up to the whole GPU (long prompts OOM'd).
        mx.set_cache_limit(2 * 1024**3)
    if args.bits == "16p1" and q16p1_backend() == "cpu":
        ap.error("16p1 experts would run on the CPU. Install mlx[cuda] or set NPLUS1_Q16P1_BACKEND=mlx_gpu.")
    print(f"Training device: {mx.default_device()} | 16p1 experts: {q16p1_backend()}", flush=True)

    t0 = time.perf_counter()
    mx.random.seed(args.seed)
    model_dir = Path(args.model_dir).expanduser().resolve()
    pillar_idx = PILLAR_INDEX[args.pillar]
    if args.prompts_file and args.prompts_file.endswith(".jsonl"):
        prompts = tuple(read_training_slice(Path(args.prompts_file).expanduser(), args.pillar,
                                            args.start, args.count, args.seed))
        if not prompts:
            ap.error("No training rows at requested offset")
    elif args.prompts_file:
        pf_data = json.loads(Path(args.prompts_file).expanduser().resolve().read_text())
        if isinstance(pf_data, dict) and "patterns" in pf_data:
            loaded_p: list[str] = []
            for plist in pf_data["patterns"].values():
                loaded_p.extend(str(p) for p in plist)
            prompts = tuple(loaded_p)
        elif isinstance(pf_data, dict) and "prompts" in pf_data:
            prompts = tuple(str(p) for p in pf_data["prompts"])
        else:
            prompts = tuple(str(p) for p in pf_data)
    else:
        prompts = MINIMAL_PILLAR_PROMPTS[args.pillar]

    print(f"=== Brahma-21L Minimal Cognitive Training | {args.pillar}: {PILLAR_DESCRIPTIONS[args.pillar]} ===", flush=True)
    print(f"  model_dir : {model_dir}", flush=True)
    print(f"  prompts   : {len(prompts)} minimal curated examples | max_tok/prompt={args.max_tokens_per_prompt}", flush=True)
    print(f"  steps     : {args.steps} | lr={args.lr} | router_nudge={args.router_nudge}", flush=True)

    dense_path = model_dir / "dense_weights.safetensors"
    if apply_pending_update(dense_path):
        print("  finished an interrupted weight save", flush=True)
    version = dense_path.stat().st_mtime_ns
    # 1. Load live Brahma-21L model (with CognitiveChunkBank + SubtleSystemController)
    model, tok, store, moes, _ = load_nplus1_model(
        model_dir,
        mode=args.bits,
        dense_bits=8,
        top_p=1.0,
        min_k=1,
        entropy_pruning=False,
        warmth_boost=0.0,
        zero_sync=False,
    )
    ctrl: SubtleSystemController | None = getattr(model, "brahma_controller", None)
    if ctrl is None:
        store.close()
        raise RuntimeError("Loaded model has no `brahma_controller` (SubtleSystemController).")

    # Identify the 21 compressed MoE layers (4 pillars each)
    comp_moes = [m for m in moes if int(m.num_experts) <= 8]
    # 2. Capture real hidden states entering the 7 Energy Block positions (0,3,6,9,12,15,18) + L6 (5)
    eb_positions = [0, 3, 6, 9, 12, 15, 18]
    layers = model.layers if hasattr(model, "layers") else model.model.layers
    # Nothing after the deepest captured layer is used, so do not run those layers or give them slab memory.
    last_layer = last_capture_layer([m.layer_idx for m in comp_moes], eb_positions + [5])
    configure_dynamic_slab([m for m in moes if m.layer_idx <= last_layer], store,
                           max_um_gb=args.max_um_gb, model=model)
    print(f"  loaded    : {len(comp_moes)} compressed 1+4 layers | running layers 0-{last_layer} of {len(layers)} | capture starting...", flush=True)
    buffers: dict[int, list[Any]] = {}
    saved_mlps: dict[int, Any] = {}
    keep_on_gpu = args.max_tokens_per_prompt == 0
    for comp_pos, m in enumerate(comp_moes):
        if comp_pos in eb_positions or comp_pos == 5:
            lyr = layers[m.layer_idx]
            saved_mlps[m.layer_idx] = lyr.mlp
            lyr.mlp = _build_capture_wrapper(lyr.mlp, comp_pos, buffers, args.max_tokens_per_prompt, keep_on_gpu=keep_on_gpu)

    backbone = model.model if hasattr(model, "model") and callable(model.model) else model
    # `layers` still holds every layer; make_prompt_cache() sizes itself from this shorter list.
    backbone.layers = list(layers[: last_layer + 1])

    ctrl_weights_init = [(k, mx.array(v)) for k, v in tree_flatten(ctrl.parameters()) if isinstance(v, mx.array)]
    mx.eval(*[v for _, v in ctrl_weights_init])
    # Instantiate fresh FP32 SubtleSystemController for clean gradient updates
    d_model = int(ctrl.d_model)
    cfg_json = json.loads((model_dir / "config.json").read_text())
    num_chunks = int((cfg_json.get("nplus1_knowledge_first") or {}).get("num_chunk_slots", 64))
    train_ctrl = SubtleSystemController(d_model=d_model, num_chunks=num_chunks)
    train_ctrl.load_weights(ctrl_weights_init, strict=False)

    # 4. Cognitive Training Objective on SubtleSystemController + CognitiveChunkBank:
    #    - Preservation/coherence loss: regulated state stays anchored to real model representations
    #    - Working-memory chunk sharpness: low-entropy confident cognitive schema retrieval
    #    - Energy stabilization: penalizes energy explosion across E1..E7
    #    - High-load cycle consistency: runs a 2nd cycle with amplified load so E7->Ida->E2 & E2->E1 also train
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    def loss_fn(c, x_by_block, x_l6) -> mx.array:
        st: dict[str, Any] | None = None
        mse_acc = mx.array(0.0, dtype=mx.float32)
        ent_acc = mx.array(0.0, dtype=mx.float32)
        eng_acc = mx.array(0.0, dtype=mx.float32)

        # Cycle 1: Normal-load pass through E1..E7 + L6 Internet Bridge
        for b in range(7):
            h_in = x_by_block[b]
            if b == 2:
                h_in = c.bridge_internet(h_in, external_context=x_l6)
            h_reg, st = c.step(b, h_in, state=st)
            mse_acc = mse_acc + mx.mean((h_reg - h_in) ** 2)
            alpha = st["chunk_alpha"]
            ent = -mx.sum(alpha * mx.log(alpha + 1e-8), axis=-1)
            ent_acc = ent_acc + mx.mean(ent)
            eng_acc = eng_acc + mx.mean(st["energies"][-1] ** 2)

        # Cycle 2: Stress/high-load pass so E7->Ida->E2 bypass & E2->E1 escalation SubNet receive gradients
        h_stress_0 = x_by_block[0] * 1.8
        h_stress_6 = x_by_block[6] * 1.8
        _, st = c.step(0, h_stress_0, state=st)
        _, st = c.step(1, x_by_block[1] * 1.8, state=st)
        _, st = c.step(6, h_stress_6, state=st)

        return (mse_acc / 7.0) + 0.02 * (ent_acc / 7.0) + 0.01 * (eng_acc / 7.0)

    if args.max_tokens_per_prompt == 0:
        from mlx_lm.models.cache import make_prompt_cache
        from mlx.utils import tree_map, tree_unflatten

        # Keep the capture model frozen. Accumulate token-weighted gradients
        # on a separate controller, releasing each window before moving on.
        progress = None
        first_step = captured_tokens = 0
        sums = mx.zeros((7, d_model), dtype=mx.float32)
        init_loss = final_loss = None
        if args.capture_dir:
            args.capture_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(json.dumps(["stream-v2", args.window, str(model_dir), version,
                args.bits, args.pillar, args.max_seq_len, args.steps, args.lr,
                args.seed, prompts]).encode()).hexdigest()
            progress = args.capture_dir / (key + ".safetensors")
            if progress.exists():
                state, meta = mx.load(str(progress), return_metadata=True)
                first_step = int(meta["step"])
                captured_tokens = int(meta["tokens"])
                init_loss, final_loss = float(meta["initial"]), float(meta["final"])
                sums = state.pop("sums")
                restored = tree_unflatten(list(state.items()))
                train_ctrl.update(restored["controller"])
                optimizer.state = restored["optimizer"]
                print(f"  resumed after step {first_step}, {captured_tokens} tokens", flush=True)
        loss_and_grad = nn.value_and_grad(train_ctrl, loss_fn)
        try:
            for step in range(first_step + 1, args.steps + 1):
                accum = None
                weight = 0
                total_loss = 0.0
                for idx in step_indices(len(prompts), args.steps, step):
                    ids = fit_tokens(tok.encode(prompts[idx]), args.max_seq_len)
                    if not ids:
                        raise ValueError(f"Empty prompt {idx}")
                    kv = make_prompt_cache(model)
                    if getattr(model, "brahma_state", None) is not None:
                        model.brahma_state.reset()
                    for part in token_windows(ids, args.window):
                        buffers.clear()
                        h_out = backbone(mx.array([part], dtype=mx.int32), cache=kv)
                        mx.eval(h_out, [entry.state for entry in kv])
                        del h_out
                        n = len(part)
                        blocks = unpack_window(buffers, eb_positions + [5], n)
                        x = [a[None].astype(mx.float32) for a in blocks]
                        sums = sums + mx.stack([mx.sum(h[0], axis=0) for h in x[:7]])
                        value, grads = loss_and_grad(train_ctrl, x[:7], x[7])
                        for eb in train_ctrl.energy_blocks:
                            if hasattr(eb, "last_energy"):
                                delattr(eb, "last_energy")
                        if accum is None:
                            accum = tree_map(lambda g: g * n, grads)
                        else:
                            accum = tree_map(lambda a, g: a + g * n, accum, grads)
                        mx.eval(value, sums, accum)
                        total_loss += float(value.item()) * n
                        weight += n
                        del x, blocks, grads
                    del kv
                    print(f"  [capture {idx+1}/{len(prompts)}] tokens={len(ids)} (all positions)", flush=True)
                final_loss = total_loss / weight
                if not np.isfinite(final_loss):
                    raise FloatingPointError("Nonfinite cognitive loss")
                if init_loss is None:
                    init_loss = final_loss
                optimizer.update(train_ctrl, tree_map(lambda g: g / weight, accum))
                mx.eval(train_ctrl.parameters(), optimizer.state)
                captured_tokens += weight
                print(f"  [step {step}/{args.steps}] cognitive_loss={final_loss:.5f} tokens={weight}", flush=True)
                if progress:
                    tmp = progress.with_suffix(".tmp.safetensors")
                    state = dict(tree_flatten(dict(controller=train_ctrl.parameters(),
                                                   optimizer=optimizer.state, sums=sums)))
                    mx.save_safetensors(str(tmp), state, metadata=dict(step=str(step),
                        tokens=str(captured_tokens), initial=str(init_loss), final=str(final_loss)))
                    tmp.replace(progress)
        finally:
            for l_idx, orig in saved_mlps.items():
                layers[l_idx].mlp = orig
        means = sums / captured_tokens
    else:
        def capture(start, stop):
            for idx in range(start, stop):
                p_i, prompt = idx + 1, prompts[idx]
                ids = tok.encode(prompt)
                ids = fit_tokens(ids, args.max_seq_len)
                if getattr(model, "brahma_state", None) is not None:
                    model.brahma_state.reset()
                logits = model(mx.array([ids], dtype=mx.int32))
                mx.eval(logits)
                print(f"  [capture {p_i:2d}/{len(prompts)}] tokens={len(ids)}", flush=True)

        try:
            if args.capture_dir:
                key = hashlib.sha256(json.dumps([str(model_dir), version, args.bits, args.pillar,
                    args.max_seq_len, args.max_tokens_per_prompt, args.seed, prompts]).encode()).hexdigest()
                cache = args.capture_dir / key
                cache.mkdir(parents=True, exist_ok=True)
                for start in range(0, len(prompts), 32):
                    stop = min(start + 32, len(prompts))
                    cached_capture(cache / f"{start:07d}.npz", eb_positions + [5], buffers,
                                   stop - start, lambda: capture(start, stop))
            else:
                capture(0, len(prompts))
        finally:
            for l_idx, orig in saved_mlps.items():
                layers[l_idx].mlp = orig

        # Stack captured real hidden states per Energy Center (shape: (1, T, D))
        x_by_block: dict[int, mx.array] = {}
        for b_idx, comp_pos in enumerate(eb_positions):
            arr = np.concatenate(buffers[comp_pos], axis=0).astype(np.float32)
            x_by_block[b_idx] = mx.array(arr[None, :, :], dtype=mx.float32)
        x_l6 = mx.array(np.concatenate(buffers[5], axis=0).astype(np.float32)[None, :, :], dtype=mx.float32)
        print(f"  captured  : T={x_by_block[0].shape[1]} real tokens x D={x_by_block[0].shape[2]} across E1..E7 + L6", flush=True)

        captured_tokens = int(x_by_block[0].shape[1])
        means = [mx.mean(x_by_block[b][0], axis=0) for b in range(7)]
        loss_and_grad = nn.value_and_grad(train_ctrl, loss_fn)
        init_loss = None
        final_loss = None
        for step in range(1, args.steps + 1):
            loss_val, grads = loss_and_grad(train_ctrl, x_by_block, x_l6)
            # Clear diagnostic `last_energy` attributes recorded inside EnergyBlock.__call__ so AdamW state keys match
            for eb in train_ctrl.energy_blocks:
                if hasattr(eb, "last_energy"):
                    delattr(eb, "last_energy")
            optimizer.update(train_ctrl, grads)
            mx.eval(loss_val, train_ctrl.parameters(), optimizer.state)
            lv = float(loss_val.item())
            if init_loss is None:
                init_loss = lv
            final_loss = lv
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(f"  [step {step:3d}/{args.steps}] cognitive_loss={lv:.5f}", flush=True)

    # 3. Gentle norm-preserving router nudge for target pillar across the 21 compressed layers
    dense_updates: dict[str, mx.array] = {}
    if args.router_nudge > 0.0:
        p_probs = []
        # Compute mean state from the closest Energy Center for each compressed layer
        for comp_pos, m in enumerate(comp_moes):
            b_idx = min(6, comp_pos // 3)
            h_mean = means[b_idx]
            gw_new, p_before = _apply_pillar_router_nudge(
                m.layer_idx, m.gate.weight, h_mean, pillar_idx, strength=args.router_nudge
            )
            p_probs.append(p_before)
            dense_updates[f"model.layers.{m.layer_idx}.mlp.gate.weight"] = gw_new
            # Also handle nested language_model prefix if present in dense_weights
        print(f"  router    : {args.pillar} avg prob before nudge = {float(np.mean(p_probs)):.4f}", flush=True)

    store.close()
    del model, backbone, moes, comp_moes, layers
    gc.collect()
    mx.clear_cache()

    # 5. Collect updated SubtleSystemController + router keys and patch dense_weights.safetensors
    dense_path = model_dir / "dense_weights.safetensors"
    with open(dense_path, "rb") as f_hdr:
        hlen = struct.unpack("<Q", f_hdr.read(8))[0]
        hdr = json.loads(f_hdr.read(hlen).decode("utf-8"))

    # Match exact key prefix used in dense_weights.safetensors for mlp.gate.weight
    resolved_updates: dict[str, mx.array] = {}
    sample_gate_keys = [k for k in hdr if k.endswith(".mlp.gate.weight")]
    gate_prefix = sample_gate_keys[0].split("layers.")[0] + "layers." if sample_gate_keys else "model.layers."
    for k, v in dense_updates.items():
        l_part = k.split("layers.")[1]
        resolved_updates[f"{gate_prefix}{l_part}"] = v.astype(mx.float32)

    for k, v in tree_flatten(train_ctrl.parameters()):
        if isinstance(v, mx.array):
            resolved_updates[f"brahma.subtle_controller.{k}"] = v.astype(mx.float32)

    print(f"  saving    : patching {len(resolved_updates)} trained tensors into dense_weights.safetensors...", flush=True)
    if dense_path.stat().st_mtime_ns != version:
        raise RuntimeError("Checkpoint changed during training. Refusing stale update.")
    if not all(bool(mx.all(mx.isfinite(v)).item()) for v in resolved_updates.values()):
        raise FloatingPointError("Nonfinite weights. Checkpoint untouched.")
    # Colab: write the ~160 MB of trained tensors in place. The Mac keeps the full atomic rewrite.
    if sys.platform == "darwin" or not patch_in_place(mx, dense_path, resolved_updates):
        _patch_safetensors_streaming(dense_path, dense_path, resolved_updates)

    # Record training summary inside checkpoint metadata
    meta_path = model_dir / f"cognitive_train_{args.pillar}.json"
    summary = {
        "pillar": args.pillar,
        "description": PILLAR_DESCRIPTIONS[args.pillar],
        "num_prompts": len(prompts),
        "device": str(mx.default_device()),
        "prompts_file": args.prompts_file,
        "start": args.start,
        "max_seq_len": args.max_seq_len,
        "window": args.window,
        "seed": args.seed,
        "captured_tokens": captured_tokens,
        "max_tokens_per_prompt": args.max_tokens_per_prompt,
        "steps": args.steps,
        "lr": args.lr,
        "router_nudge": args.router_nudge,
        "initial_loss": round(float(init_loss or 0.0), 6),
        "final_loss": round(float(final_loss or 0.0), 6),
        "patched_tensors": len(resolved_updates),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(summary, indent=2))
    print(f"[DONE] {args.pillar} cognitive training complete | loss {summary['initial_loss']:.5f} -> {summary['final_loss']:.5f} | {summary['elapsed_s']}s", flush=True)
    print(f"  summary   : {meta_path}", flush=True)


if __name__ == "__main__":
    main()
