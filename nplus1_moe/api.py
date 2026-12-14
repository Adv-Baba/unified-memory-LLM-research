"""High-level Python API for embedding nplus1-moe directly in other projects (no chat CLI required).

Example:
    from nplus1_moe import NPlus1Engine

    with NPlus1Engine("./models/qwen80b-2p1", bits="2p1", max_um_gb=6.0) as engine:
        res = engine.generate("Write a Python function to check if a number is prime.")
        print(res.text)
        print(f"{res.tokens_per_second:.1f} tok/s | {res.um_gb:.2f} GB UM")
"""

from __future__ import annotations

import resource
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal, Sequence

import mlx.core as mx
from mlx_lm.generate import stream_generate

from .inference_guard import make_reasoning_guard_processors
from .kv_session import SessionKVCache, model_fingerprint, session_file
from .moe_runtime import (
    DEFAULT_MAX_UM_GB,
    DEFAULT_PREFILL_STEP_SIZE,
    HardwareProfile,
    configure_dynamic_slab,
    detect_hardware_profile,
    load_nplus1_model,
)


@dataclass
class EngineStats:
    """Live runtime memory and expert-cache statistics."""

    loaded_experts: int
    total_experts: int
    loaded_pct: float
    um_gb: float
    peak_rss_gb: float
    max_um_gb: float
    bits: str


@dataclass
class GenerationResult:
    """Result returned by NPlus1Engine.generate() and complete_messages()."""

    text: str
    tokens_generated: int
    tokens_per_second: float
    elapsed_seconds: float
    reuse_pct: float
    ssd_mb_per_token: float
    um_gb: float
    finish_reason: str = "stop"


def _build_sampler(temperature: float = 0.0, top_p: float = 1.0):
    """Create an mlx-lm sampler when temperature > 0; returns None (greedy) for temperature <= 0."""
    if temperature <= 0.0:
        return None
    try:
        from mlx_lm.sample_utils import make_sampler

        return make_sampler(temp=float(temperature), top_p=float(top_p))
    except Exception:
        return None


def _apply_stop_sequences(text: str, stop: Sequence[str] | None) -> tuple[str, bool]:
    if not stop:
        return text, False
    for s in stop:
        if s and s in text:
            return text.split(s, 1)[0], True
    return text, False


class NPlus1Engine:
    """Direct, thread-safe inference engine for 2+1-bit and 4+1-bit Required-Pattern SSD MoE models.

    Prerequisite:
        Convert your HuggingFace MoE model ONCE using `scripts/convert.py` before initializing.
        Subsequent loads take ~0.4s with 0 experts loaded at startup.
    """

    def __init__(
        self,
        model_dir: str | Path,
        bits: Literal["2p1", "4p1", "16p1"] = "2p1",
        max_um_gb: float = DEFAULT_MAX_UM_GB,
        top_p: float = 0.85,
        min_k: int = 4,
        io_threads: int = 8,
        cache_limit_mb: int = 512,
        dense_bits: int | None = None,
        entropy_pruning: bool = True,
        entropy_scale: float = 1.0,
        warmth_boost: float = 0.08,
        zero_sync: bool = True,
        context_length: int = 32768,
        prefill_step_size: int = DEFAULT_PREFILL_STEP_SIZE,
        kv_bits: int | None = None,
        min_load_k: int | None = None,
        kv_cache_dir: str | Path | None = None,
        max_memory_sessions: int = 1,
        cache_flush_interval: int = 256,
        loop_threshold: float | None = None,
        coord_top_p: float | None = None,
        auto_tune: bool = False,
        repetition_penalty: float = 1.06,
        max_think_tokens: int = 0,
    ):
        self.hw_profile: HardwareProfile = detect_hardware_profile()
        if auto_tune:
            if dense_bits is None:
                dense_bits = self.hw_profile.recommended_dense_bits
            if kv_bits is None:
                kv_bits = self.hw_profile.recommended_kv_bits
            if max_um_gb == DEFAULT_MAX_UM_GB:
                max_um_gb = self.hw_profile.recommended_max_um_gb
            if cache_flush_interval == 256:
                cache_flush_interval = self.hw_profile.recommended_cache_flush_interval
            if loop_threshold is None:
                loop_threshold = self.hw_profile.recommended_loop_threshold
            if coord_top_p is None:
                coord_top_p = self.hw_profile.recommended_coord_top_p
            if not self.hw_profile.recommended_zero_sync:
                zero_sync = False

        self.model_dir = Path(model_dir)
        self.bits = bits
        self.max_um_gb = float(max_um_gb)
        self.context_length = int(context_length)
        self.prefill_step_size = int(prefill_step_size)
        self.kv_bits = int(kv_bits) if kv_bits is not None else None
        self.cache_flush_interval = max(0, int(cache_flush_interval))
        self.repetition_penalty = float(repetition_penalty)
        self.max_think_tokens = max(0, int(max_think_tokens))
        self._lock = threading.Lock()
        self._closed = False
        # Per-conversation KV caches reused across turns. Only the most recent `max_memory_sessions`
        # (default: just the active one) stay in unified memory; with kv_cache_dir set the rest live on
        # SSD and are reloaded when their conversation continues, otherwise they are re-prefilled.
        self.kv_cache_dir = Path(kv_cache_dir).expanduser() if kv_cache_dir is not None else None
        self.max_memory_sessions = max(1, int(max_memory_sessions))
        self._sessions: OrderedDict[str, SessionKVCache] = OrderedDict()
        self._fingerprint = model_fingerprint(self.model_dir, bits, dense_bits)

        # Keep MLX dead Metal buffer cache bounded so macOS memory pressure stays low
        mx.set_cache_limit(int(cache_limit_mb) * 1024 * 1024)

        t0 = time.perf_counter()
        self.model, self.tokenizer, self.store, self.moes, self.total_experts = load_nplus1_model(
            self.model_dir,
            mode=bits,
            top_p=top_p,
            min_k=min_k,
            io_threads=io_threads,
            dense_bits=dense_bits,
            entropy_pruning=entropy_pruning,
            entropy_scale=entropy_scale,
            warmth_boost=warmth_boost,
            zero_sync=zero_sync,
            min_load_k=min_load_k,
            loop_threshold=loop_threshold,
            coord_top_p=coord_top_p,
        )
        self.load_seconds = time.perf_counter() - t0
        self._max_per_layer, self.flush_every_n = configure_dynamic_slab(
            self.moes, self.store, self.max_um_gb, model=self.model
        )

    def __enter__(self) -> "NPlus1Engine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _reset_transient(self) -> None:
        ctrl = getattr(self.model, "_zero_sync_ctrl", None)
        if ctrl is not None and hasattr(ctrl, "reset_transient"):
            ctrl.reset_transient()

    def reset_context_warmth(self) -> None:
        """Reset prompt context warmth across all MoE layers (GPU expert slab stays warm)."""
        with self._lock:
            for m in self.moes:
                if hasattr(m, "reset_context_warmth"):
                    m.reset_context_warmth()
            self._reset_transient()
            mx.clear_cache()

    def _session(self, session_id: str) -> SessionKVCache:
        sess = self._sessions.get(session_id)
        if sess is None:
            path = session_file(self.kv_cache_dir, self._fingerprint, session_id) if self.kv_cache_dir else None
            sess = SessionKVCache(self.model, self._fingerprint, path=path)
            self._sessions[session_id] = sess
            while len(self._sessions) > self.max_memory_sessions:
                self._sessions.popitem(last=False)  # already persisted at its last end_turn (if on SSD)
        self._sessions.move_to_end(session_id)
        return sess

    def reset_session(self, session_id: str) -> None:
        """Forget a conversation's KV cache (in memory and on SSD)."""
        with self._lock:
            sess = self._sessions.pop(session_id, None)
            if sess is None and self.kv_cache_dir is not None:
                sess = SessionKVCache(self.model, self._fingerprint,
                                      path=session_file(self.kv_cache_dir, self._fingerprint, session_id),
                                      enabled=False)
            if sess is not None:
                sess.reset(delete_file=True)

    def _encode_prompt(self, prompt_text: str) -> list[int]:
        # Same tokenization stream_generate applies to a string prompt.
        bos = getattr(self.tokenizer, "bos_token", None)
        add_special = bos is None or not prompt_text.startswith(bos)
        return list(self.tokenizer.encode(prompt_text, add_special_tokens=add_special))

    def _begin_session_turn(self, kwargs: dict, session_id: str | None) -> SessionKVCache | None:
        if not session_id:
            return None
        sess = self._session(session_id)
        feed, cache, cb = sess.begin_turn(self._encode_prompt(kwargs["prompt"]))
        kwargs.update(prompt=feed, prompt_cache=cache, prompt_progress_callback=cb)
        return sess

    def _slab_gb(self, loaded: int) -> float:
        slab_bytes = sum(getattr(m, "slab_nbytes", 0) for m in self.moes)
        if slab_bytes > 0:
            return slab_bytes / (1024**3)
        return loaded * self.store.layout.raw_bytes / (1024**3)

    def close(self) -> None:
        """Close SSD file descriptors and clear MLX Metal buffer cache."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._reset_transient()
                self.store.close()
                mx.clear_cache()

    def stats(self) -> EngineStats:
        """Return live Unified Memory usage and expert cache occupancy."""
        loaded = sum(m.num_loaded for m in self.moes)
        um_gb = self._slab_gb(loaded)
        rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
        return EngineStats(
            loaded_experts=loaded,
            total_experts=self.total_experts,
            loaded_pct=(loaded / max(self.total_experts, 1)) * 100.0,
            um_gb=um_gb,
            peak_rss_gb=rss_gb,
            max_um_gb=self.max_um_gb,
            bits=self.bits,
        )

    def format_messages(self, messages: Sequence[dict[str, str]]) -> str:
        """Format OpenAI-style chat messages using the model's tokenizer template."""
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

    def _prepare_prompt(
        self,
        prompt: str,
        system: str | None = None,
        use_chat_template: bool = True,
    ) -> str:
        if not use_chat_template:
            return prompt
        msgs: list[dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        return self.format_messages(msgs)

    def _flush_slabs(self, only_heavy: bool = False) -> None:
        flushed = False
        for m in self.moes:
            if not only_heavy or len(m._pending) >= 4:
                m.flush_pending_to_slab(max_slab_experts=self._max_per_layer)
                flushed = True
        if flushed:
            mx.clear_cache()

    def _stream_raw(
        self,
        prompt_text: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        sampling_top_p: float = 1.0,
        stop: Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> Iterator[str]:
        if self._closed:
            raise RuntimeError("NPlus1Engine has been closed.")

        sampler = _build_sampler(temperature=temperature, top_p=sampling_top_p)
        kwargs: dict = {
            "prompt": prompt_text,
            "max_tokens": int(max_tokens),
            "prefill_step_size": self.prefill_step_size,
        }
        if self.kv_bits is not None:
            kwargs["kv_bits"] = self.kv_bits
            kwargs["kv_group_size"] = 64
            kwargs["quantized_kv_start"] = 2048
        if sampler is not None:
            kwargs["sampler"] = sampler
        guard_procs = make_reasoning_guard_processors(
            self.tokenizer,
            prompt_text=prompt_text,
            repetition_penalty=self.repetition_penalty,
            max_think_tokens=self.max_think_tokens,
        )
        if guard_procs:
            kwargs["logits_processors"] = guard_procs

        with self._lock:
            self.store.reset_stats()
            for m in self.moes:
                m.reset_stats()

            gen = 0
            acc = ""
            sess = None
            try:
                sess = self._begin_session_turn(kwargs, session_id)
                for resp in stream_generate(self.model, self.tokenizer, **kwargs):
                    chunk = resp.text
                    gen += 1
                    if self.cache_flush_interval > 0 and (gen % self.cache_flush_interval) == 0:
                        mx.clear_cache()
                    if stop:
                        acc += chunk
                        trimmed, hit = _apply_stop_sequences(acc, stop)
                        if hit:
                            delta = trimmed[len(acc) - len(chunk) :]
                            if delta:
                                yield delta
                            break
                    yield chunk
            finally:
                if sess is not None:
                    sess.end_turn()
                self._reset_transient()
                self._flush_slabs(only_heavy=False)
                mx.clear_cache()

    def _generate_raw(
        self,
        prompt_text: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        sampling_top_p: float = 1.0,
        stop: Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> GenerationResult:
        if self._closed:
            raise RuntimeError("NPlus1Engine has been closed.")

        sampler = _build_sampler(temperature=temperature, top_p=sampling_top_p)
        kwargs: dict = {
            "prompt": prompt_text,
            "max_tokens": int(max_tokens),
            "prefill_step_size": self.prefill_step_size,
        }
        if self.kv_bits is not None:
            kwargs["kv_bits"] = self.kv_bits
            kwargs["kv_group_size"] = 64
            kwargs["quantized_kv_start"] = 2048
        if sampler is not None:
            kwargs["sampler"] = sampler
        guard_procs = make_reasoning_guard_processors(
            self.tokenizer,
            prompt_text=prompt_text,
            repetition_penalty=self.repetition_penalty,
            max_think_tokens=self.max_think_tokens,
        )
        if guard_procs:
            kwargs["logits_processors"] = guard_procs

        with self._lock:
            chunks: list[str] = []
            gen = 0
            t_start: float | None = None
            finish_reason = "length"
            hit_stop = False
            sess = None

            try:
                sess = self._begin_session_turn(kwargs, session_id)
                for resp in stream_generate(self.model, self.tokenizer, **kwargs):
                    if t_start is None:
                        t_start = time.perf_counter()
                        self.store.reset_stats()
                        for m in self.moes:
                            m.reset_stats()
                    chunks.append(resp.text)
                    gen += 1
                    if self.cache_flush_interval > 0 and (gen % self.cache_flush_interval) == 0:
                        mx.clear_cache()
                    if stop:
                        joined = "".join(chunks)
                        trimmed, hit = _apply_stop_sequences(joined, stop)
                        if hit:
                            chunks = [trimmed]
                            hit_stop = True
                            finish_reason = "stop"
                            break
                else:
                    if gen < max_tokens:
                        finish_reason = "stop"
            finally:
                if sess is not None:
                    sess.end_turn()
                self._reset_transient()
                self._flush_slabs(only_heavy=False)
                mx.clear_cache()

            elapsed = (time.perf_counter() - t_start) if t_start is not None else 0.0
            n_dec = max(gen - 1, 1)
            tok_s = n_dec / max(elapsed, 1e-6) if gen > 0 else 0.0
            ssd_mb = (self.store.stats.ssd_bytes_read / (1024 * 1024)) / n_dec
            hits = sum(m.decode_hits for m in self.moes)
            misses = sum(m.decode_misses for m in self.moes)
            reuse = hits / max(hits + misses, 1) * 100.0
            loaded = sum(m.num_loaded for m in self.moes)
            um_gb = self._slab_gb(loaded)

            text = "".join(chunks)
            if hit_stop:
                finish_reason = "stop"

            return GenerationResult(
                text=text,
                tokens_generated=gen,
                tokens_per_second=tok_s,
                elapsed_seconds=elapsed,
                reuse_pct=reuse,
                ssd_mb_per_token=ssd_mb,
                um_gb=um_gb,
                finish_reason=finish_reason,
            )

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        sampling_top_p: float = 1.0,
        system: str | None = None,
        use_chat_template: bool = True,
        stop: Sequence[str] | None = None,
    ) -> GenerationResult:
        """Generate a complete response for a single prompt (no interactive chat loop)."""
        prompt_text = self._prepare_prompt(prompt, system=system, use_chat_template=use_chat_template)
        return self._generate_raw(
            prompt_text,
            max_tokens=max_tokens,
            temperature=temperature,
            sampling_top_p=sampling_top_p,
            stop=stop,
        )

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        sampling_top_p: float = 1.0,
        system: str | None = None,
        use_chat_template: bool = True,
        stop: Sequence[str] | None = None,
    ) -> Iterator[str]:
        """Stream generated text chunks for a single prompt."""
        prompt_text = self._prepare_prompt(prompt, system=system, use_chat_template=use_chat_template)
        yield from self._stream_raw(
            prompt_text,
            max_tokens=max_tokens,
            temperature=temperature,
            sampling_top_p=sampling_top_p,
            stop=stop,
        )

    def complete_messages(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        sampling_top_p: float = 1.0,
        stop: Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> GenerationResult:
        """Generate a response from an OpenAI-style messages list.

        Pass the same ``session_id`` on every turn of a conversation to reuse its KV cache: only the
        new part of the prompt is prefilled. With ``kv_cache_dir`` set the cache also survives restarts.
        """
        prompt_text = self.format_messages(messages)
        return self._generate_raw(
            prompt_text,
            max_tokens=max_tokens,
            temperature=temperature,
            sampling_top_p=sampling_top_p,
            stop=stop,
            session_id=session_id,
        )

    def stream_messages(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        sampling_top_p: float = 1.0,
        stop: Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> Iterator[str]:
        """Stream generated text chunks from an OpenAI-style messages list (see ``complete_messages``)."""
        prompt_text = self.format_messages(messages)
        yield from self._stream_raw(
            prompt_text,
            max_tokens=max_tokens,
            temperature=temperature,
            sampling_top_p=sampling_top_p,
            stop=stop,
            session_id=session_id,
        )
