#!/usr/bin/env python3
"""KV-cache session reuse tests (needs a converted model; default: the 4p1 source checkpoint).

1. Turn-2 logits from a reused cache match a full fresh prefill (within the fresh-vs-fresh noise).
2. A cache saved to SSD and reloaded in a new SessionKVCache gives bit-identical logits.
3. A prompt that does not extend the cached tokens falls back to a fresh cache.
4. A cache saved for a different model fingerprint is ignored.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
from mlx_lm.generate import stream_generate

from nplus1_moe import configure_dynamic_slab, load_nplus1_model
from nplus1_moe.kv_session import SessionKVCache, model_fingerprint

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "convert" / "qwen4-35b-a3b-gguf-4p1"
SYSTEM = "You are a helpful, concise AI assistant."


def first_logprobs(model, tok, prompt, cache=None, cb=None):
    for r in stream_generate(model, tok, prompt=prompt, max_tokens=1, prompt_cache=cache,
                             prefill_step_size=512, prompt_progress_callback=cb):
        lp = r.logprobs.astype(mx.float32)
        mx.eval(lp)
        return np.asarray(lp)


def kl(lp_p, lp_q) -> float:
    """KL(p || q) in nats from two full-vocab log-prob vectors."""
    p = np.exp(lp_p.astype(np.float64))
    return float(np.sum(p * (lp_p.astype(np.float64) - lp_q.astype(np.float64))))


def reply(model, tok, prompt, cache, cb, n=48):
    return "".join(r.text for r in stream_generate(model, tok, prompt=prompt, max_tokens=n, prompt_cache=cache,
                                                   prefill_step_size=512, prompt_progress_callback=cb))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--bits", default="4p1")
    ap.add_argument("--dense-bits", type=int, default=8)
    args = ap.parse_args()

    model, tok, store, moes, _ = load_nplus1_model(args.model_dir, mode=args.bits, dense_bits=args.dense_bits)
    try:
        configure_dynamic_slab(moes, store, 12.0, model=model)
        fp = model_fingerprint(args.model_dir, args.bits, args.dense_bits)
        enc = lambda msgs: tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        hist = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Name three planets in our solar system, briefly."}]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "session.safetensors"
            sess = SessionKVCache(model, fp, path=path)

            # Turn 1
            feed, cache, cb = sess.begin_turn(enc(hist))
            assert sess.last_reused_tokens == 0
            text1 = reply(model, tok, feed, cache, cb)
            sess.end_turn()
            assert path.is_file() and sess.cached_tokens == len(enc(hist)) - 1, sess.cached_tokens
            hist += [{"role": "assistant", "content": text1.rsplit("</think>", 1)[-1].strip()},
                     {"role": "user", "content": "Which of those is the largest? One word."}]
            p2 = enc(hist)

            # 1. reuse vs fresh
            feed, cache, cb = sess.begin_turn(p2)
            reused = sess.last_reused_tokens
            assert reused > 0 and len(feed) == len(p2) - reused, (reused, len(feed), len(p2))
            lp_reuse = first_logprobs(model, tok, feed, cache, cb)
            sess.end_turn(save=False)
            lp_fresh_a = first_logprobs(model, tok, p2)
            lp_fresh_b = first_logprobs(model, tok, p2)
            noise = kl(lp_fresh_a, lp_fresh_b)
            diff = kl(lp_fresh_a, lp_reuse)
            same_top = int(lp_reuse.argmax()) == int(lp_fresh_a.argmax())
            print(f"1. reused {reused}/{len(p2)} tokens | KL(fresh||reuse) {diff:.5f} nats "
                  f"(fresh-vs-fresh {noise:.5f}) | same top token: {same_top}")
            assert same_top and diff < max(0.01, 4 * noise), "reused cache diverges from fresh prefill"

            # 2. save -> reload in a new session object -> identical logits to the in-memory session
            sess.save()
            sess2 = SessionKVCache(model, fp, path=path)
            assert sess2.cached_tokens == sess.cached_tokens == len(p2) - 1, (
                sess2.cached_tokens, sess.cached_tokens, sess2.last_load_error)
            feed_m, cache_m, cb_m = sess.begin_turn(p2)
            feed2, cache2, cb2 = sess2.begin_turn(p2)
            assert sess2.last_reused_tokens == len(p2) - 1 and len(feed2) == 1
            # The stored state must round-trip bit-exactly ...
            a = tree_flatten([c.state for c in cache_m])
            b = tree_flatten([c.state for c in cache2])
            assert [k for k, _ in a] == [k for k, _ in b], "cache structure changed on reload"
            n_arr, max_abs = 0, 0.0
            for (_, x), (_, y) in zip(a, b):
                if isinstance(x, mx.array):
                    n_arr += 1
                    assert x.shape == y.shape and x.dtype == y.dtype, (x.shape, y.shape, x.dtype, y.dtype)
                    max_abs = max(max_abs, float(mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32))).item()))
            assert max_abs == 0.0, f"reloaded cache state differs (max abs {max_abs})"
            # ... and decoding from it agrees with the in-memory session (expert routing adds run-to-run noise).
            lp_mem = first_logprobs(model, tok, feed_m, cache_m, cb_m)
            sess.end_turn(save=False)
            lp_loaded = first_logprobs(model, tok, feed2, cache2, cb2)
            d_load = kl(lp_mem, lp_loaded)
            print(f"2. reloaded from SSD ({path.stat().st_size / 2**20:.1f} MB): {n_arr} state arrays bit-identical | "
                  f"KL(in-memory||reloaded) {d_load:.5f} nats | same top token: {int(lp_mem.argmax()) == int(lp_loaded.argmax())}")
            assert int(lp_mem.argmax()) == int(lp_loaded.argmax()) and d_load < max(0.01, 4 * noise)

            # 3. unrelated prompt -> fresh
            other = enc([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Hello there"}])
            sess2.begin_turn(other)
            assert sess2.last_reused_tokens == 0
            print("3. non-matching prompt falls back to a fresh cache -> PASS")

            # 4. foreign fingerprint ignored
            sess3 = SessionKVCache(model, "0" * 32, path=path)
            assert sess3.cached_tokens == 0 and sess3.last_load_error == "different model or format"
            print("4. cache from a different model fingerprint is ignored -> PASS")
        print("ALL KV SESSION TESTS PASSED!")
    finally:
        store.close()


if __name__ == "__main__":
    main()
