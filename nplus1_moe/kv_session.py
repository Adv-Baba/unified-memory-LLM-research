"""Per-conversation KV-cache reuse across turns, with optional persistence to SSD.

Each turn the prompt is processed with mlx_lm's chunked prefill. Right after the prefill covers every
prompt token but the last (the point where mlx_lm reports ``done == total - 1``), the cache is
snapshotted; that snapshot -- never the post-generation cache -- is what the next turn resumes from.
Resuming from the prompt (not the reply) keeps reuse exact when a chat template rewrites earlier
assistant turns (e.g. strips ``<think>`` blocks), and it never needs to trim the hybrid model's
DeltaNet state, which cannot be rolled back.

A turn reuses the snapshot when the new prompt starts with exactly the tokens the snapshot covers;
anything else (edited history, truncation, a new chat) falls back to a fresh cache.

Persisted sessions are a single ``.safetensors`` file written with ``mlx_lm.models.cache.
save_prompt_cache`` plus metadata: the covered token ids and a model fingerprint, so a cache from a
different model, expert format or dense precision is never loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache

from .moe_runtime import restore_model_cache, snapshot_model_cache

DEFAULT_KV_CACHE_DIR = Path.home() / ".tt-aistudio" / "kv-cache"
_FORMAT_VERSION = "1"


def model_fingerprint(model_dir: str | Path, bits: str, dense_bits: int | None) -> str:
    """Identify everything that changes KV values: weights directory, its config, expert & dense format."""
    model_dir = Path(model_dir).resolve()
    h = hashlib.sha256()
    h.update(str(model_dir).encode())
    cfg = model_dir / "config.json"
    if cfg.is_file():
        h.update(cfg.read_bytes())
    for name in ("dense_weights.safetensors",):
        p = model_dir / name
        if p.exists():
            st = p.stat()
            h.update(f"{name}:{st.st_size}:{int(st.st_mtime)}".encode())
    h.update(f"bits={bits};dense_bits={dense_bits}".encode())
    return h.hexdigest()[:32]


def session_file(kv_cache_dir: str | Path, fingerprint: str, session_id: str) -> Path:
    """Where a session's cache lives. The id is hashed, so it can never escape ``kv_cache_dir``."""
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:24]
    return Path(kv_cache_dir).expanduser() / fingerprint[:16] / f"{digest}.safetensors"


def _cache_types(cache: list[Any]) -> tuple:
    def t(c: Any) -> Any:
        if hasattr(c, "caches"):
            return (type(c).__name__, tuple(t(s) for s in c.caches))
        return type(c).__name__

    return tuple(t(c) for c in cache)


class SessionKVCache:
    """Keeps one conversation's prompt KV cache between turns (and optionally on SSD)."""

    def __init__(self, model: Any, fingerprint: str, path: str | Path | None = None, enabled: bool = True):
        self.model = model
        self.fingerprint = fingerprint
        self.path = Path(path) if path is not None else None
        self.enabled = bool(enabled)
        self._cache: list[Any] | None = None
        self._snap: list[Any] | None = None
        self._types: tuple | None = None
        self._tokens: list[int] = []
        self._turn_prompt: list[int] = []
        self._turn_base = 0
        self.last_reused_tokens = 0
        self.last_fed_tokens = 0
        self.last_load_error: str | None = None
        if self.enabled and self.path is not None and self.path.is_file():
            self._load()

    @property
    def cached_tokens(self) -> int:
        return len(self._tokens)

    # -- per-turn API ------------------------------------------------------------------------------

    def begin_turn(
        self, prompt_ids: list[int], progress_cb: Callable[[int, int], None] | None = None
    ) -> tuple[list[int], list[Any], Callable[[int, int], None]]:
        """Return (tokens to feed, prompt_cache, progress callback) for ``stream_generate``."""
        prompt_ids = [int(t) for t in prompt_ids]
        base = 0
        if (
            self.enabled
            and self._cache is not None
            and self._snap is not None
            and 0 < len(self._tokens) < len(prompt_ids)
            and prompt_ids[: len(self._tokens)] == self._tokens
            and _cache_types(self._cache) == self._types
        ):
            restore_model_cache(self._cache, self._snap)
            base = len(self._tokens)
            cache = self._cache
        else:
            cache = make_prompt_cache(self.model)
            self._cache, self._snap, self._types, self._tokens = cache, None, None, []

        self._turn_prompt = prompt_ids
        self._turn_base = base
        self.last_reused_tokens = base
        self.last_fed_tokens = len(prompt_ids) - base
        user_cb = progress_cb or (lambda *_: None)

        def _cb(done: int, total: int) -> None:
            # mlx_lm prefills all but the last prompt token, then reports done == total - 1.
            if self.enabled and done == total - 1:
                self._snap = snapshot_model_cache(cache)
                self._types = _cache_types(cache)
                self._tokens = self._turn_prompt[: self._turn_base + done]
            user_cb(done, total)

        return prompt_ids[base:], cache, _cb

    def end_turn(self, save: bool = True) -> None:
        """Rewind the live cache to the post-prompt snapshot and persist it if a path is set."""
        if not self.enabled or self._cache is None or self._snap is None:
            return
        restore_model_cache(self._cache, self._snap)
        if save and self.path is not None:
            self.save()

    def reset(self, delete_file: bool = True) -> None:
        """Forget the conversation (New Chat / clear)."""
        self._cache = self._snap = self._types = None
        self._tokens = []
        if delete_file and self.path is not None:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass

    # -- persistence -------------------------------------------------------------------------------

    def save(self) -> None:
        if self.path is None or self._cache is None or not self._tokens:
            return
        mx.eval([c.state for c in self._cache])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + ".tmp.safetensors")
        save_prompt_cache(
            str(tmp),
            self._cache,
            metadata={
                "format": _FORMAT_VERSION,
                "fingerprint": self.fingerprint,
                "tokens": json.dumps(self._tokens),
            },
        )
        os.replace(tmp, self.path)

    def _load(self) -> None:
        try:
            cache, meta = load_prompt_cache(str(self.path), return_metadata=True)
        except Exception as exc:  # corrupt / foreign file: ignore, it is only a cache
            self.last_load_error = f"unreadable: {exc}"
            return
        if meta.get("format") != _FORMAT_VERSION or meta.get("fingerprint") != self.fingerprint:
            self.last_load_error = "different model or format"
            return
        fresh_types = _cache_types(make_prompt_cache(self.model))
        if _cache_types(cache) != fresh_types:
            self.last_load_error = "cache layout does not match model"
            return
        self._cache = cache
        self._tokens = [int(t) for t in json.loads(meta["tokens"])]
        self._snap = snapshot_model_cache(cache)
        self._types = fresh_types
