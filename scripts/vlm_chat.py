#!/usr/bin/env python3
"""Vision-Language (Text + Image -> Text) CLI for nplus1-moe (2+1, 3+1 Dynamic-LSB, 4+1).

Supports both one-shot (`--prompt "..."`) and interactive multi-turn chat (omit `--prompt`).
In interactive mode, the GPU expert slab stays warm across turns and you can switch images
anytime with `/image /path/to/photo.jpg`.

Examples:
  # One-shot image Q&A:
  python3 scripts/vlm_chat.py \
    --model-dir ./models/qwen3-vl-30b --bits 3p1 --max-um-gb 12.0 \
    --image ./test_desk.jpg --prompt "Describe this image in detail."

  # Interactive multi-turn Vision + Text chat (warm GPU slab):
  python3 scripts/vlm_chat.py \
    --model-dir ./models/qwen3-vl-30b --bits 3p1 --max-um-gb 12.0 \
    --image ./test_desk.jpg
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from nplus1_moe.moe_runtime import DEFAULT_MAX_UM_GB
from nplus1_moe import load_nplus1_vlm
from scripts.chat import TerminalChatInput


def _run_turn(
    model,
    processor,
    cfg,
    moes,
    prompt_text: str,
    images: list[str],
    max_tokens: int,
    temperature: float,
    repetition_penalty: float,
):
    from mlx_vlm import generate as vlm_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    formatted = apply_chat_template(processor, cfg, prompt_text, num_images=len(images))
    t_gen = time.perf_counter()
    output = vlm_generate(
        model,
        processor,
        formatted,
        image=images if images else None,
        max_tokens=max_tokens,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        verbose=False,
    )
    dt = time.perf_counter() - t_gen
    for m in moes:
        m.flush_pending_to_slab(max_slab_experts=m.max_slab_experts)
    mx.clear_cache()

    text = output.text if hasattr(output, "text") else str(output)
    tps = getattr(output, "generation_tps", 0.0)
    peak_gb = getattr(output, "peak_memory", 0.0)
    skipped = sum(getattr(m, "layers_skipped", 0) for m in moes)
    return text, dt, tps, peak_gb, skipped


def main():
    parser = argparse.ArgumentParser(description="Text + Image -> Text CLI for nplus1-moe Vision-Language MoE models")
    parser.add_argument("--model-dir", required=True, help="Converted VLM directory from scripts/convert.py")
    parser.add_argument("--bits", default="3p1", choices=["2p1", "3p1", "4p1"])
    parser.add_argument("--image", default=None, help="Initial image path or URL (optional)")
    parser.add_argument("--prompt", default=None, help="One-shot prompt (omit for interactive multi-turn chat)")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-um-gb", type=float, default=DEFAULT_MAX_UM_GB, help="Hard Unified Memory cap for expert slab (GB)")
    parser.add_argument("--top-p", type=float, default=0.85)
    parser.add_argument("--min-k", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    parser.add_argument("--repetition-penalty", type=float, default=1.1, help="Penalize repeated phrases (default 1.1)")
    parser.add_argument("--skip-threshold", type=float, default=0.0, help="(3p1) Dynamic layer skip router confidence threshold")
    args = parser.parse_args()

    mx.set_cache_limit(256 * 1024 * 1024)
    t0 = time.perf_counter()
    model, processor, cfg, store, moes, total_experts = load_nplus1_vlm(
        args.model_dir,
        mode=args.bits,
        max_um_gb=args.max_um_gb,
        top_p=args.top_p,
        min_k=args.min_k,
        skip_threshold=args.skip_threshold,
    )
    print(f"Loaded VLM ({args.bits}) in {time.perf_counter() - t0:.2f}s.")

    images = [args.image] if args.image else []

    try:
        # One-shot mode
        if args.prompt is not None:
            text, dt, tps, peak_gb, skipped = _run_turn(
                model, processor, cfg, moes, args.prompt, images,
                args.max_tokens, args.temperature, args.repetition_penalty,
            )
            print("\n" + text)
            print(f"\n[Done in {dt:.1f}s | {tps:.1f} tok/s | peak_mem={peak_gb:.2f} GB | layers_skipped={skipped}]")
            return

        # Interactive multi-turn mode (GPU expert slab stays warm across turns!)
        print(
            f"Interactive VLM Chat ready! Active image: {images[0] if images else '(none)'}\n"
            "Commands: /image <path>, /clear (clear image), /stats, /quit\n"
        )
        term = TerminalChatInput()
        try:
            while True:
                try:
                    user_input = term.read_prompt()
                except KeyboardInterrupt:
                    print()
                    break
                if user_input is None:
                    break
                user_input = user_input.strip()
                if not user_input:
                    continue
                if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
                    break
                if user_input.lower() == "/clear":
                    images = []
                    print("[Image cleared — GPU expert slab stays warm!]\n")
                    continue
                if user_input.lower().startswith("/image "):
                    new_img = user_input[7:].strip().strip('"').strip("'")
                    if not new_img or (not new_img.startswith("http") and not Path(new_img).exists()):
                        print(f"[Image not found: {new_img}]\n")
                        continue
                    images = [new_img]
                    print(f"[Active image set to: {new_img}]\n")
                    continue
                if user_input.lower() == "/stats":
                    loaded = sum(m.num_loaded for m in moes)
                    um_gb = loaded * store.layout.raw_bytes / (1024**3)
                    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
                    print(
                        f"[Stats: {loaded:,}/{total_experts:,} experts in UM ({um_gb:.2f} GB) | "
                        f"Peak RSS: {rss:.2f} GB | Active image: {images[0] if images else '(none)'}]\n"
                    )
                    continue

                for m in moes:
                    m.reset_stats()
                text, dt, tps, peak_gb, skipped = _run_turn(
                    model, processor, cfg, moes, user_input, images,
                    args.max_tokens, args.temperature, args.repetition_penalty,
                )
                print(f"\nModel > {text}")
                print(f"\n[{dt:.1f}s | {tps:.1f} tok/s | peak_mem={peak_gb:.2f} GB | layers_skipped={skipped}]\n")
        finally:
            term.close()
    finally:
        store.close()


if __name__ == "__main__":
    main()
