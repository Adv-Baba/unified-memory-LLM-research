"""InferenceProvider implementations (LSP): MockProvider (tests / no hardware) and NPlus1Provider (real engine).

`mlx` / `nplus1_moe` are imported lazily *inside* NPlus1Provider only, so the rest of the backend never touches
Metal at import time.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

from .interfaces import ChatMessage, GenerationMetrics, GenerationParams, InferenceProvider

log = logging.getLogger("tt.providers")

BITS_BPW = {"2p1": 2.0, "3p1": 2.2, "4p1": 3.0, "16p1": 9.0}
ENGINE_SUPPORTED_BITS = ("2p1", "4p1", "16p1")  # NPlus1Engine/load_nplus1_model have no 3p1 text path
MOCK_MODEL_ID = "mock-moe-4p1"
VISION_PREFIX = "<|vision_start|><|image_pad|><|vision_end|>"


def message_dict(m: Any) -> dict:
    if isinstance(m, dict):
        return dict(m)
    if hasattr(m, "as_template_dict"):
        return m.as_template_dict()
    return {"role": getattr(m, "role", "user"), "content": getattr(m, "content", "")}


# ============================================================================ Mock
class MockProvider(InferenceProvider):
    """Deterministic provider. `script`: each generation pops the first item as its full response."""

    def __init__(self, model_id: str = MOCK_MODEL_ID, bits: str = "4p1", context_length: int = 32768,
                 delay: float | None = None, **_: Any):
        self.model_id = model_id
        self.bits = bits
        self.context_length = int(context_length or 32768)
        self.supports_vision = True
        self.script: list[str] = []
        self.delay = float(os.environ.get("TT_MOCK_DELAY", "0") if delay is None else delay)
        self.calls: list[dict] = []
        self.reset_warmth_calls = 0
        self.flush_calls = 0
        self.closed = False
        self.load_seconds = 0.0
        self.max_um_gb = 0.0
        self._metrics = GenerationMetrics()
        self._lock = threading.Lock()

    def _reply_for(self, messages: Sequence[Any]) -> str:
        if self.script:
            return self.script.pop(0)
        last = ""
        for m in reversed(messages):
            d = message_dict(m)
            if d.get("role") == "user":
                last = d.get("content") or ""
                break
        return f"Mock reply to: {last.strip()[:200]}"

    def stream_chat(self, messages: Sequence[ChatMessage], params: GenerationParams,
                    tools: list[dict] | None = None) -> Iterator[str]:
        with self._lock:
            if self.closed:
                raise RuntimeError("MockProvider has been closed.")
            reply = self._reply_for(messages)
            self.calls.append({"messages": [message_dict(m) for m in messages], "tools": tools,
                               "images": [i for m in messages for i in (getattr(m, "images", None) or [])],
                               "params": params})
            prompt_tokens = sum(self.count_tokens(message_dict(m).get("content") or "") for m in messages)
            t0 = time.perf_counter()
            words = reply.split(" ")
            max_tokens = int(params.max_tokens or 0) or len(words)
            n = 0
            finish = "stop"
            try:
                for i, w in enumerate(words):
                    if n >= max_tokens:
                        finish = "length"
                        break
                    if self.delay:
                        time.sleep(self.delay)
                    chunk = w if i == 0 else " " + w
                    if params.stop and any(s in chunk for s in params.stop):
                        break
                    n += 1
                    yield chunk
            finally:
                el = max(time.perf_counter() - t0, 1e-6)
                self._metrics = GenerationMetrics(
                    tokens_generated=n, prompt_tokens=prompt_tokens, tokens_per_second=n / el if n else 0.0,
                    prefill_tokens_per_second=1000.0, elapsed_seconds=el, reuse_pct=95.0, ssd_mb_per_token=0.5,
                    um_gb=1.0, finish_reason=finish)

    def stream_completion(self, prompt: str, params: GenerationParams) -> Iterator[str]:
        yield from self.stream_chat([ChatMessage(role="user", content=prompt)], params)

    def last_metrics(self) -> GenerationMetrics:
        return self._metrics

    def count_tokens(self, text: str) -> int:
        return (len(text) + 3) // 4 if text else 0

    def reset_context_warmth(self) -> None:
        self.reset_warmth_calls += 1

    def flush_cache(self) -> None:
        self.flush_calls += 1

    def stats(self) -> dict[str, Any]:
        return {"loaded_experts": 128, "total_experts": 10240, "loaded_pct": 1.25, "um_gb": 1.0,
                "slab_gb": 1.0, "peak_rss_gb": 0.5, "max_um_gb": self.max_um_gb, "bits": self.bits}

    def close(self) -> None:
        self.closed = True


# ============================================================================ Metal helpers
def metal_device_info() -> dict[str, float]:
    """Working-set info in GB. Imports mlx lazily; returns {} when unavailable."""
    try:
        import mlx.core as mx  # noqa: PLC0415

        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        ws = float(info.get("max_recommended_working_set_size", 0)) / 1e9
        return {"working_set_gb": ws, "memory_gb": float(info.get("memory_size", 0)) / 1e9}
    except Exception:  # noqa: BLE001
        return {}


def clamp_max_um_gb(requested: float | None, dense_bytes: int, working_set_gb: float | None) -> tuple[float, float]:
    """Memory guard: slab cap <= 0.85 * working set - dense weights. Returns (clamped, limit)."""
    # Default 6 GB: keep a hot expert working set resident and stream the rest from SSD.
    req = float(requested) if requested else 6.0
    if not working_set_gb:
        return req, req
    limit = max(0.5, 0.85 * working_set_gb - dense_bytes / 1e9)
    return min(req, limit), limit


def _ensure_engine_path(engine_root: Path) -> None:
    p = str(Path(engine_root).resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


# ============================================================================ Real engine
class NPlus1Provider(InferenceProvider):
    """Wraps `nplus1_moe.NPlus1Engine` with its own generation loop to capture GenerationMetrics."""

    def __init__(self, model_id: str, model_dir: Path | str, bits: str, engine_root: Path | str,
                 options: dict | None = None):
        options = dict(options or {})
        if bits not in ENGINE_SUPPORTED_BITS:
            raise ValueError(f"Bits '{bits}' is not supported by NPlus1Engine for text chat "
                             f"(supported: {', '.join(ENGINE_SUPPORTED_BITS)}). 3p1 models need the VLM CLI.")
        _ensure_engine_path(Path(engine_root))
        import mlx.core as mx  # noqa: PLC0415
        from nplus1_moe import NPlus1Engine  # noqa: PLC0415

        self._mx = mx
        self.model_id = model_id
        self.model_dir = Path(model_dir)
        self.bits = bits
        cfg_path = self.model_dir / "config.json"
        self.config: dict = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        from .vision_detect import has_vision_weights  # noqa: PLC0415

        self.vision_declared = bool(self.config.get("vision_config"))
        self.supports_vision = has_vision_weights(self.model_dir)
        dense = self.model_dir / "dense_weights.safetensors"
        dense_bytes = dense.stat().st_size if dense.exists() else 0
        ws = metal_device_info().get("working_set_gb")
        self.max_um_gb, self.max_um_gb_limit = clamp_max_um_gb(options.get("max_um_gb"), dense_bytes, ws)
        self.context_length = int(options.get("context_length") or 32768)
        kw: dict[str, Any] = dict(
            model_dir=str(self.model_dir), bits=bits, max_um_gb=self.max_um_gb,
            context_length=self.context_length,
            prefill_step_size=int(options.get("prefill_step_size") or 1024),
        )
        for key, cast in (("top_p", float), ("min_k", int), ("entropy_scale", float), ("warmth_boost", float),
                          ("io_threads", int), ("cache_limit_mb", int)):
            if options.get(key) is not None:
                kw[key] = cast(options[key])
        if options.get("entropy_pruning") is not None:
            kw["entropy_pruning"] = bool(options["entropy_pruning"])
        if "dense_bits" in options:
            kw["dense_bits"] = int(options["dense_bits"]) if options["dense_bits"] else None
        else:
            kw["dense_bits"] = 8
        if options.get("kv_bits"):
            kw["kv_bits"] = int(options["kv_bits"])
        kw["zero_sync"] = bool(options.get("zero_sync", True))
        self.engine = NPlus1Engine(**kw)
        self.load_seconds = float(self.engine.load_seconds)
        self._metrics = GenerationMetrics()
        self._processor = None

    # ------------------------------------------------------------- prompt
    def _template(self, messages: list[dict], tools: list[dict] | None, thinking: bool | None = None) -> str:
        tok = self.engine.tokenizer
        if getattr(tok, "chat_template", None):
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if tools:
                kwargs["tools"] = tools
            if thinking is not None:
                kwargs["enable_thinking"] = bool(thinking)
            return tok.apply_chat_template(messages, **kwargs)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

    def _prepare(self, messages: Sequence[Any], tools: list[dict] | None,
                 thinking: bool | None = None) -> tuple[Any, dict]:
        """Returns (prompt, extra stream_generate kwargs). Vision only when the LAST user turn has images."""
        dicts = [message_dict(m) for m in messages]
        last_user = max((i for i, d in enumerate(dicts) if d.get("role") == "user"), default=-1)
        images = list(getattr(messages[last_user], "images", None) or []) if last_user >= 0 else []
        if not images:
            return self._template(dicts, tools, thinking), {}
        if not self.supports_vision:
            raise ValueError(
                "This model has no vision-tower weights (its config declares vision, but the conversion did not include them), "
                "so images can't be read. Use a model converted with vision weights."
                if getattr(self, "vision_declared", False) else
                "The loaded model has no vision support; images are not supported.")
        try:
            import numpy as np  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415
            from mlx_lm.models.qwen4_exp.processor import Processor  # noqa: PLC0415

            if self._processor is None:
                self._processor = Processor.from_config(self.config)
            dicts[last_user]["content"] = VISION_PREFIX * len(images) + (dicts[last_user].get("content") or "")
            text = self._template(dicts, tools, thinking)
            arrays = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in images]
            expanded, extra = self._processor(text, images=arrays)
            ids = self.engine.tokenizer.encode(expanded, add_special_tokens=False)
            mx = self._mx
            embeds = self.engine.model.embed_inputs(mx.array(ids)[None], pixel_values=extra["pixel_values"])
            return ids, {"input_embeddings": embeds[0]}
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Vision input could not be prepared for this model: {e}") from e

    # ------------------------------------------------------------- generation
    def stream_chat(self, messages: Sequence[ChatMessage], params: GenerationParams,
                    tools: list[dict] | None = None) -> Iterator[str]:
        yield from self._generate(lambda: self._prepare(messages, tools, params.thinking), params)

    def stream_completion(self, prompt: str, params: GenerationParams) -> Iterator[str]:
        """Raw (non-chat-templated) completion for /v1/completions."""
        yield from self._generate(lambda: (prompt, {}), params)

    def _generate(self, prepare: Any, params: GenerationParams) -> Iterator[str]:
        """Generation loop modelled on NPlus1Engine._stream_raw with metrics capture + guaranteed cleanup."""
        from mlx_lm.generate import stream_generate  # noqa: PLC0415

        eng, mx = self.engine, self._mx
        if getattr(eng, "_closed", False):
            raise RuntimeError("Engine has been closed.")
        kwargs: dict[str, Any] = {"max_tokens": int(params.max_tokens), "prefill_step_size": eng.prefill_step_size}
        if eng.kv_bits is not None:
            kwargs.update(kv_bits=eng.kv_bits, kv_group_size=64, quantized_kv_start=2048)
        if params.temperature and params.temperature > 0:
            from mlx_lm.sample_utils import make_sampler  # noqa: PLC0415

            kwargs["sampler"] = make_sampler(temp=float(params.temperature), top_p=float(params.top_p or 1.0))

        with eng._lock:
            gen, prompt_tokens, prompt_tps, gen_tps = 0, 0, 0.0, 0.0
            acc, finish = "", "length"
            t0 = time.perf_counter()
            t_first: float | None = None
            try:
                prompt, extra = prepare()
                kwargs.update(extra)
                opens_think = isinstance(prompt, str) and prompt.rstrip().endswith("<think>")
                eng.store.reset_stats()
                for m in eng.moes:
                    m.reset_stats()
                if opens_think:
                    yield "<think>"
                flush_every = int(getattr(eng, "cache_flush_interval", 256) or 0)
                for resp in stream_generate(eng.model, eng.tokenizer, prompt=prompt, **kwargs):
                    if t_first is None:
                        t_first = time.perf_counter()
                    gen += 1
                    if flush_every > 0 and (gen % flush_every) == 0:
                        mx.clear_cache()
                    prompt_tokens = int(getattr(resp, "prompt_tokens", prompt_tokens) or prompt_tokens)
                    prompt_tps = float(getattr(resp, "prompt_tps", prompt_tps) or prompt_tps)
                    gen_tps = float(getattr(resp, "generation_tps", gen_tps) or gen_tps)
                    chunk = resp.text
                    if getattr(resp, "finish_reason", None):
                        finish = resp.finish_reason
                    if params.stop:
                        acc += chunk
                        hit = next((s for s in params.stop if s and s in acc), None)
                        if hit:
                            delta = acc.split(hit, 1)[0][len(acc) - len(chunk):]
                            if delta:
                                yield delta
                            finish = "stop"
                            break
                    if chunk:
                        yield chunk
                else:
                    if gen < int(params.max_tokens):
                        finish = "stop"
            except GeneratorExit:
                finish = "cancelled"
                raise
            finally:
                eng._reset_transient()
                eng._flush_slabs(only_heavy=False)
                mx.clear_cache()
                self._record(gen, prompt_tokens, prompt_tps, gen_tps, t0, t_first, finish)

    def _record(self, gen: int, prompt_tokens: int, prompt_tps: float, gen_tps: float, t0: float,
                t_first: float | None, finish: str) -> None:
        eng = self.engine
        try:
            now = time.perf_counter()
            dec_el = (now - t_first) if t_first else 0.0
            n_dec = max(gen - 1, 1)
            tps = gen_tps or (n_dec / dec_el if dec_el > 0 else 0.0)
            hits = sum(getattr(m, "decode_hits", 0) for m in eng.moes)
            misses = sum(getattr(m, "decode_misses", 0) for m in eng.moes)
            ssd = getattr(getattr(eng.store, "stats", None), "ssd_bytes_read", 0) / (1024 * 1024) / n_dec
            loaded = sum(getattr(m, "num_loaded", 0) for m in eng.moes)
            self._metrics = GenerationMetrics(
                tokens_generated=gen, prompt_tokens=prompt_tokens, tokens_per_second=tps,
                prefill_tokens_per_second=prompt_tps, elapsed_seconds=now - t0,
                reuse_pct=hits / max(hits + misses, 1) * 100.0, ssd_mb_per_token=ssd,
                um_gb=eng._slab_gb(loaded), finish_reason=finish)
        except Exception:  # noqa: BLE001
            log.exception("metrics capture failed")

    def last_metrics(self) -> GenerationMetrics:
        return self._metrics

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        try:
            return len(self.engine.tokenizer.encode(text))
        except Exception:  # noqa: BLE001
            return (len(text) + 3) // 4

    def reset_context_warmth(self) -> None:
        self.engine.reset_context_warmth()  # GPU expert slab stays warm (never reloads)

    def flush_cache(self) -> None:
        self._mx.clear_cache()

    def stats(self) -> dict[str, Any]:
        s = self.engine.stats()
        d = dict(s.__dict__)
        d["slab_gb"] = d.get("um_gb", 0.0)
        return d

    def close(self) -> None:
        try:
            self.engine.close()
        finally:
            self._mx.clear_cache()


# ============================================================================ factory
def default_provider_factory(settings: Any):
    """Returns `factory(model_id, model_info: dict | None, options: dict) -> InferenceProvider`."""

    def factory(model_id: str, model_info: dict | None, options: dict) -> InferenceProvider:
        mock = bool(getattr(settings, "mock_engine", False)) or os.environ.get("TT_MOCK_ENGINE") == "1"
        if mock or model_id == MOCK_MODEL_ID:
            return MockProvider(model_id=model_id, bits=(model_info or {}).get("bits") or "4p1",
                                context_length=int(options.get("context_length") or settings.default_context_length))
        if not model_info:
            raise FileNotFoundError(f"Model '{model_id}' not found")
        return NPlus1Provider(model_id=model_id, model_dir=model_info["path"], bits=model_info["bits"],
                              engine_root=settings.engine_root, options=options)

    return factory
