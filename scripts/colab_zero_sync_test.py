#!/usr/bin/env python3
"""Compare Brahma-21L answer speed and text with zero-sync off and on, on the same Colab GPU.

Loads the model once, warms it up on one question, then answers the same questions in each mode.
Never touches the 110-question answer cache.

Usage (Colab):  python3 /content/nplus1-moe/scripts/colab_zero_sync_test.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import colab_brahma_eval as ce  # noqa: E402

WARMUP, QUESTIONS = 0, (3, 25, 60, 95)  # 0-based positions: two GSM8K, one HumanEval, one MBPP
MODES = (("off", None), ("on, 5 layers", 5), ("on, 10 layers", 10), ("on, 20 layers", 20))


def set_mode(model, ctrl, chunk: int | None) -> None:
    ctrl.reset_transient()
    ctrl._chunk_cooldown.clear()
    ctrl.chunk_hits = ctrl.chunk_rollbacks = ctrl.chunk_attempts = 0
    ctrl.enabled = chunk is not None
    if chunk is None:
        return
    ctrl.chunk_size = chunk
    layers = (model.model if hasattr(model, "model") and hasattr(model.model, "layers") else model).layers
    for i, lyr in enumerate(layers):
        object.__setattr__(lyr, "_is_chunk_start", i % chunk == 0)
        object.__setattr__(lyr, "_is_chunk_end", i % chunk == chunk - 1 or i == len(layers) - 1)


def same_prefix(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def main() -> None:
    if ce._running():
        sys.exit("The 110-question test is still running; try again when it has finished.")
    from nplus1_moe import evo_distill as ed
    from nplus1_moe.moe_runtime import configure_dynamic_slab, load_nplus1_model

    items = json.loads(ce.ITEMS.read_text())
    cfg = ed.EvoDistillConfig(heldout_p1_size=100, max_um_gb=24.0, seed=42)
    model, tok, store, moes, _ = load_nplus1_model(
        ce.MODEL_DIR, mode="16p1", dense_bits=8, top_p=1.0, min_k=1,
        entropy_pruning=False, warmth_boost=0.0, zero_sync=True)
    ctrl = model._zero_sync_ctrl
    out, base = [], {}
    try:
        configure_dynamic_slab(moes, store, max_um_gb=24.0, model=model)

        def answer(i: int) -> tuple[list[int], str, float]:
            it, t = items[i], time.perf_counter()
            raw, ans, _ = ed._generate_guarded_answer(model, tok, moes, it["system"], it["user"], it["max_tokens"], cfg)
            return tok.encode(raw), ans, time.perf_counter() - t

        set_mode(model, ctrl, None)
        print(f"warm-up: {answer(WARMUP)[2]:.0f}s", flush=True)
        for name, chunk in MODES:
            set_mode(model, ctrl, chunk)
            n_tok = secs = 0
            for i in QUESTIONS:
                ids, ans, dt = answer(i)
                base.setdefault(i, ids)
                row = {"mode": name, "question": i + 1, "seconds": round(dt, 1), "tokens": len(ids),
                       "ok": ce.score(items[i], ans), "same_as_off": ids == base[i], "same_first_tokens": same_prefix(ids, base[i])}
                out.append(row)
                n_tok, secs = n_tok + len(ids), secs + dt
                print(f"  [{name}] question {i + 1}: {len(ids) / dt:.1f} tok/s | {'OK' if row['ok'] else '--'} | "
                      + ("identical" if row["same_as_off"] else f"same for first {row['same_first_tokens']}/{len(base[i])} tokens"), flush=True)
            hits = f" | groups without a retry {ctrl.chunk_hits}/{ctrl.chunk_attempts}" if chunk else ""
            print(f"[{name}] {n_tok / secs:.2f} tok/s{hits}", flush=True)
    finally:
        store.close()
    (ce.OUT_DIR / "zero_sync_test.json").write_text(json.dumps(out, indent=1))
    print("[ZERO-SYNC TEST DONE]", flush=True)


if __name__ == "__main__":
    main()
