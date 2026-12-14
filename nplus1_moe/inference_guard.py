"""Inference Guard for `nplus1-moe`: Mild Repetition Penalty + `<think>` Hesitation Loop Breaker.

Prevents reasoning models (e.g. Qwen4) from getting trapped in greedy self-correction loops
inside `<think>...</think>` blocks without affecting normal fluent generation:

1. **Mild Repetition Penalty (`repetition_penalty = 1.06–1.10`)** over a sliding context window
   (`context_size = 64`), gently discouraging verbatim argmax cycling.
2. **Adaptive `<think>` Cap + N-gram Loop Detector:** tracks when generation is inside `<think>`
   and cleanly forces `</think>` if either `max_think_tokens` is reached OR a repeated n-gram
   hesitation cycle (`ngram_size=6`, `max_repeats=3`) is detected inside `<think>`.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx


def resolve_think_token_ids(tokenizer: Any) -> tuple[int | None, int | None]:
    """Resolve `<think>` and `</think>` token IDs from a tokenizer (returns `(None, None)` if absent)."""
    open_id: int | None = None
    close_id: int | None = None
    for attr_name in ("encode",):
        if not hasattr(tokenizer, attr_name):
            return None, None
    try:
        o_ids = tokenizer.encode("<think>", add_special_tokens=False)
        c_ids = tokenizer.encode("</think>", add_special_tokens=False)
        if len(o_ids) == 1:
            open_id = int(o_ids[0])
        if len(c_ids) == 1:
            close_id = int(c_ids[0])
    except Exception:
        try:
            vocab = getattr(tokenizer, "vocab", None) or {}
            if "<think>" in vocab:
                open_id = int(vocab["<think>"])
            if "</think>" in vocab:
                close_id = int(vocab["</think>"])
        except Exception:
            pass
    return open_id, close_id


class ReasoningGuardLogitsProcessor:
    """Composable `mlx_lm` logits processor combining mild repetition penalty & `<think>` loop breaking."""

    def __init__(
        self,
        *,
        repetition_penalty: float = 1.08,
        repetition_context_size: int = 64,
        think_open_id: int | None = None,
        think_close_id: int | None = None,
        max_think_tokens: int = 0,
        starts_in_think: bool = False,
        loop_ngram_size: int = 6,
        loop_max_repeats: int = 3,
        boundary_token_ids: set[int] | None = None,
        boundary_grace_tokens: int = 12,
    ):
        self.repetition_penalty = float(repetition_penalty)
        self.repetition_context_size = max(1, int(repetition_context_size))
        self.think_open_id = think_open_id
        self.think_close_id = think_close_id
        self.max_think_tokens = max(0, int(max_think_tokens))
        self.starts_in_think = bool(starts_in_think)
        self.loop_ngram_size = max(3, int(loop_ngram_size))
        self.loop_max_repeats = max(2, int(loop_max_repeats))
        self.boundary_token_ids = boundary_token_ids or set()
        self.boundary_grace_tokens = max(0, int(boundary_grace_tokens))
        self._prompt_len: int | None = None
        self.forced_think_closes: int = 0
        self.loop_breaks: int = 0

    def reset(self) -> None:
        self._prompt_len = None
        self.forced_think_closes = 0
        self.loop_breaks = 0

    def _has_ngram_loop(self, gen_ids: list[int]) -> bool:
        n = self.loop_ngram_size
        need = self.loop_max_repeats
        if len(gen_ids) < n * need:
            return False
        tail = tuple(gen_ids[-n:])
        # Scan recent window (last 128 tokens) for repeated occurrences of the trailing n-gram
        win = gen_ids[-max(128, n * (need + 2)) :]
        count = 0
        for i in range(len(win) - n + 1):
            if tuple(win[i : i + n]) == tail:
                count += 1
                if count >= need:
                    return True
        return False

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        if tokens is None or tokens.size == 0:
            return logits

        # Record initial prompt length on first call so we track ONLY newly generated tokens
        tok_1d = tokens.reshape(-1)
        total_len = int(tok_1d.shape[0])
        if self._prompt_len is None or total_len < self._prompt_len:
            self._prompt_len = total_len

        out_logits = logits

        # 1. Mild sliding-window repetition penalty (standard Keskar et al. sign-aware scaling)
        if self.repetition_penalty > 1.0:
            win_start = max(0, total_len - self.repetition_context_size)
            recent = tok_1d[win_start:]
            selected = out_logits[:, recent]
            penalized = mx.where(
                selected < 0,
                selected * self.repetition_penalty,
                selected / self.repetition_penalty,
            )
            out_logits = out_logits.astype(mx.float32)
            out_logits[:, recent] = penalized.astype(mx.float32)

        # 2. Think-block budget cap + n-gram hesitation loop breaker
        if self.think_close_id is not None and (self.max_think_tokens > 0 or self.loop_max_repeats >= 2):
            gen_len = total_len - self._prompt_len
            if gen_len > 0:
                gen_ids = [int(t) for t in tok_1d[self._prompt_len :].tolist()]
                in_think = self.starts_in_think
                think_start_pos = 0
                for idx, tid in enumerate(gen_ids):
                    if self.think_open_id is not None and tid == self.think_open_id:
                        in_think = True
                        think_start_pos = idx + 1
                    elif tid == self.think_close_id:
                        in_think = False

                if in_think:
                    think_tokens = len(gen_ids) - think_start_pos
                    hit_cap = self.max_think_tokens > 0 and think_tokens >= self.max_think_tokens
                    hit_loop = think_tokens >= (self.loop_ngram_size * self.loop_max_repeats) and self._has_ngram_loop(
                        gen_ids[think_start_pos:]
                    )
                    # Wait briefly for a sentence/newline boundary after hit_cap so we never slice mid-word
                    if hit_cap and not hit_loop and self.boundary_token_ids and self.boundary_grace_tokens > 0:
                        over = think_tokens - self.max_think_tokens
                        if over < self.boundary_grace_tokens and gen_ids[-1] not in self.boundary_token_ids:
                            hit_cap = False
                    if hit_cap or hit_loop:
                        if hit_loop:
                            self.loop_breaks += 1
                        self.forced_think_closes += 1
                        # Force clean `</think>` transition so the model immediately emits its final answer
                        forced = mx.full(out_logits.shape, -1e9, dtype=mx.float32)
                        forced[:, self.think_close_id] = 0.0
                        return forced.astype(logits.dtype)

        return out_logits.astype(logits.dtype)


def make_reasoning_guard_processors(
    tokenizer: Any,
    *,
    prompt_text: str = "",
    repetition_penalty: float = 1.08,
    repetition_context_size: int = 64,
    max_think_tokens: int = 0,
    loop_ngram_size: int = 6,
    loop_max_repeats: int = 3,
) -> list[ReasoningGuardLogitsProcessor]:
    """Convenience builder returning `[ReasoningGuardLogitsProcessor]` for `mlx_lm.generate.stream_generate`."""
    if repetition_penalty <= 1.0 and max_think_tokens <= 0 and loop_max_repeats <= 0:
        return []
    open_id, close_id = resolve_think_token_ids(tokenizer)
    starts_in_think = bool(prompt_text) and (prompt_text.rfind("<think>") > prompt_text.rfind("</think>"))
    boundary_ids: set[int] = set()
    if hasattr(tokenizer, "encode"):
        for sep in ("\n", ".", "!", "?"):
            try:
                e = tokenizer.encode(sep, add_special_tokens=False)
                if len(e) == 1:
                    boundary_ids.add(int(e[0]))
            except Exception:
                pass
    return [
        ReasoningGuardLogitsProcessor(
            repetition_penalty=repetition_penalty,
            repetition_context_size=repetition_context_size,
            think_open_id=open_id,
            think_close_id=close_id,
            max_think_tokens=max_think_tokens,
            starts_in_think=starts_in_think,
            loop_ngram_size=loop_ngram_size,
            loop_max_repeats=loop_max_repeats,
            boundary_token_ids=boundary_ids,
        )
    ]
