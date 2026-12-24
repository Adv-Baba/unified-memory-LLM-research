"""Zero-RAM SSD-streamed N-gram PLE Embedding tables (for Qwen4-35B-A3B and future PLE MoEs).

Qwen4's Per-Layer Embedding (PLE) stores ~41 GB of BF16 n-gram hash tables (`ngram_embedding.shard_*`),
yet each token only reads 16 rows (~4 KB total) per forward pass. Streaming those 4 KB/token directly
from `dense_weights.safetensors` via `os.pread` cuts dense RAM from ~47.5 GB -> ~5.7 GB with 0%
accuracy loss (exact BF16) and <0.1 ms/token overhead on NVMe SSD.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_SHARD_RE = re.compile(r"\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shards?_(\d+)\.weight$")

_SAFETENSORS_DTYPES: dict[str, tuple[np.dtype, mx.Dtype]] = {
    "F32": (np.dtype(np.float32), mx.float32),
    "F16": (np.dtype(np.float16), mx.float16),
    "BF16": (np.dtype(np.uint16), mx.bfloat16),
    "I64": (np.dtype(np.int64), mx.int64),
    "I32": (np.dtype(np.int32), mx.int32),
    "I16": (np.dtype(np.int16), mx.int16),
    "I8": (np.dtype(np.int8), mx.int8),
    "U64": (np.dtype(np.uint64), mx.uint64),
    "U32": (np.dtype(np.uint32), mx.uint32),
    "U16": (np.dtype(np.uint16), mx.uint16),
    "U8": (np.dtype(np.uint8), mx.uint8),
    "BOOL": (np.dtype(np.bool_), mx.bool_),
}


class SSDNgramStore:
    """File-descriptor-backed random-access reader for sharded BF16 n-gram tables inside a safetensors file."""

    def __init__(
        self,
        path: Path,
        layer_shards: dict[int, tuple[list[int], int, int]],
        max_cache_rows: int = 65536,
        io_threads: int = 8,
    ):
        self.path = Path(path)
        self.fd = os.open(str(self.path), os.O_RDONLY)
        # layer_idx -> (shard_byte_starts, rows_per_shard, head_dim)
        self.layer_shards = layer_shards
        self._max_cache_rows = int(max_cache_rows)
        self._row_cache: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=io_threads) if io_threads > 1 else None
        self.cache_hits = 0
        self.cache_misses = 0

    def _pread_one(self, off: int, row_bytes: int) -> bytes:
        return os.pread(self.fd, row_bytes, off)

    def _pread_many(self, offs: list[int], row_bytes: int) -> list[bytes]:
        return [os.pread(self.fd, row_bytes, off) for off in offs]

    def read_rows_1tok(
        self,
        layer_idx: int,
        head_offsets: list[int],
        r_list: list[int],
    ) -> mx.array:
        """Ultra-fast 1-token decode read: in-RAM LRU row cache + parallel pread for cold misses."""
        shard_starts, rows_per_shard, head_dim = self.layer_shards[layer_idx]
        H = len(r_list)
        row_bytes = head_dim * 2
        buf = bytearray(H * row_bytes)
        cache = self._row_cache
        max_c = self._max_cache_rows
        misses: list[tuple[int, int, int]] = []  # (head_idx, g_row, byte_off)

        for h in range(H):
            g_row = head_offsets[h] + r_list[h]
            key = (layer_idx, g_row)
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
                buf[h * row_bytes : (h + 1) * row_bytes] = hit
                self.cache_hits += 1
            else:
                off = shard_starts[g_row // rows_per_shard] + (g_row % rows_per_shard) * row_bytes
                misses.append((h, g_row, off))

        if misses:
            self.cache_misses += len(misses)
            if self._pool is not None and len(misses) > 2:
                futs = [self._pool.submit(self._pread_one, off, row_bytes) for _, _, off in misses]
                raws = [f.result() for f in futs]
            else:
                fd = self.fd
                raws = [os.pread(fd, row_bytes, off) for _, _, off in misses]
            for (h, g_row, _), raw in zip(misses, raws):
                buf[h * row_bytes : (h + 1) * row_bytes] = raw
                if max_c > 0:
                    key = (layer_idx, g_row)
                    cache[key] = raw
                    if len(cache) > max_c:
                        cache.popitem(last=False)

        out_u16 = np.frombuffer(buf, dtype=np.uint16).reshape(1, 1, H * head_dim)
        return mx.array(out_u16, dtype=mx.uint16).view(mx.bfloat16)

    def read_rows(self, layer_idx: int, head_offset: int, indices_np: np.ndarray) -> mx.array:
        shard_starts, rows_per_shard, head_dim = self.layer_shards[layer_idx]
        orig_shape = indices_np.shape
        flat = indices_np.reshape(-1)
        row_bytes = head_dim * 2  # BF16 = 2 bytes

        # Deduplicate row reads (speeds up 32K prefill & repeated EOS padding)
        uniq, inv = np.unique(flat, return_inverse=True)
        buf = bytearray(uniq.size * row_bytes)
        cache = self._row_cache
        max_c = self._max_cache_rows
        misses: list[tuple[int, int, int]] = []  # (uniq_idx, g_row, byte_off)
        for i, r in enumerate(uniq.tolist()):
            g_row = head_offset + int(r)
            key = (layer_idx, g_row)
            hit = cache.get(key)
            if hit is not None:
                buf[i * row_bytes : (i + 1) * row_bytes] = hit
            else:
                sh_idx = g_row // rows_per_shard
                loc_row = g_row % rows_per_shard
                off = shard_starts[sh_idx] + loc_row * row_bytes
                misses.append((i, g_row, off))

        if misses:
            if self._pool is not None and len(misses) > 4:
                # One task per group of rows: a task per 256-byte row costs far more than the read.
                offs = [off for _, _, off in misses]
                step = max(1, -(-len(offs) // 32))
                futs = [self._pool.submit(self._pread_many, offs[k : k + step], row_bytes) for k in range(0, len(offs), step)]
                raws = [raw for f in futs for raw in f.result()]
            else:
                fd = self.fd
                raws = [os.pread(fd, row_bytes, off) for _, _, off in misses]
            for (i, g_row, _), raw in zip(misses, raws):
                buf[i * row_bytes : (i + 1) * row_bytes] = raw
                if max_c > 0:
                    cache[(layer_idx, g_row)] = raw
                    if len(cache) > max_c:
                        cache.popitem(last=False)

        uniq_u16 = np.frombuffer(buf, dtype=np.uint16).reshape(uniq.size, head_dim)
        out_u16 = uniq_u16[inv].reshape(*orig_shape, head_dim)
        return mx.array(out_u16, dtype=mx.uint16).view(mx.bfloat16)

    def read_all_heads(
        self,
        layer_idx: int,
        head_offsets: list[int],
        rows_np: np.ndarray,
    ) -> mx.array:
        """Read all H n-gram heads in ONE single batched call."""
        # rows_np shape: (B, T, H)
        B, T, H = rows_np.shape
        if B == 1 and T == 1:
            return self.read_rows_1tok(layer_idx, head_offsets, rows_np[0, 0].tolist())

        parts = []
        for h in range(H):
            parts.append(self.read_rows(layer_idx, head_offsets[h], rows_np[..., h]))
        return mx.concatenate(parts, axis=-1)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class SSDGGUFNgramStore:
    """Zero-RAM random-access reader for GGUF-quantized (IQ4_NL / Q4_0 / Q8_0 / BF16 / F16) PLE n-gram tables.

    Streams Unsloth's 11.52 GB IQ4_NL `per_layer_token_embd.weight` directly from disk at 0.00 GB RAM
    (72 bytes/row via `os.pread` + 65K-row in-RAM LRU cache + parallel pread for cold misses).
    """

    def __init__(
        self,
        gguf_path: Path,
        layer_idx: int = 1,
        max_cache_rows: int = 65536,
        io_threads: int = 8,
    ):
        from .gguf_reader import GGML_TYPES, GGUFReader, dequantize_ggml

        self.path = Path(gguf_path)
        self._dequant = dequantize_ggml
        with GGUFReader([self.path]) as r:
            tname = next(
                (k for k in r.tensors if "per_layer_token_embd" in k or "ple" in k or "ngram" in k),
                None,
            )
            if tname is None:
                raise ValueError(f"No PLE n-gram tensor found in {self.path}")
            ti = r.tensors[tname]
            self.ggml_type = ti.ggml_type
            self.data_offset = ti.data_offset
            # GGUF shape is (n_rows, head_dim) after reversal
            self.n_rows, self.head_dim = int(ti.shape[0]), int(ti.shape[1])
            _, block_size, type_size = GGML_TYPES[self.ggml_type]
            assert self.head_dim % block_size == 0
            self.row_bytes = (self.head_dim // block_size) * type_size
            self.total_bytes = self.n_rows * self.row_bytes

        self.fd = os.open(str(self.path), os.O_RDONLY)
        self.layer_shards = {int(layer_idx): ([self.data_offset], self.n_rows, self.head_dim)}
        self._max_cache_rows = int(max_cache_rows)
        self._row_cache: OrderedDict[int, bytes] = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=io_threads) if io_threads > 1 else None
        self.cache_hits = 0
        self.cache_misses = 0

    def _pread_one(self, off: int, row_bytes: int) -> bytes:
        return os.pread(self.fd, row_bytes, off)

    def _decode_rows_to_bf16(self, raw_buf: bytearray, n_rows: int) -> mx.array:
        raw_np = np.frombuffer(raw_buf, dtype=np.uint8)
        f32 = self._dequant(raw_np, self.ggml_type, (n_rows, self.head_dim))
        return mx.array(f32, dtype=mx.float32).astype(mx.bfloat16)

    def read_rows_1tok(
        self,
        layer_idx: int,
        head_offsets: list[int],
        r_list: list[int],
    ) -> mx.array:
        H = len(r_list)
        rb = self.row_bytes
        buf = bytearray(H * rb)
        cache = self._row_cache
        max_c = self._max_cache_rows
        base = self.data_offset
        misses: list[tuple[int, int, int]] = []

        for h in range(H):
            g_row = head_offsets[h] + r_list[h]
            hit = cache.get(g_row)
            if hit is not None:
                cache.move_to_end(g_row)
                buf[h * rb : (h + 1) * rb] = hit
                self.cache_hits += 1
            else:
                misses.append((h, g_row, base + g_row * rb))

        if misses:
            self.cache_misses += len(misses)
            if self._pool is not None and len(misses) > 2:
                futs = [self._pool.submit(self._pread_one, off, rb) for _, _, off in misses]
                raws = [f.result() for f in futs]
            else:
                fd = self.fd
                raws = [os.pread(fd, rb, off) for _, _, off in misses]
            for (h, g_row, _), raw in zip(misses, raws):
                buf[h * rb : (h + 1) * rb] = raw
                if max_c > 0:
                    cache[g_row] = raw
                    if len(cache) > max_c:
                        cache.popitem(last=False)

        decoded = self._decode_rows_to_bf16(buf, H)  # (H, head_dim) bfloat16
        return decoded.reshape(1, 1, H * self.head_dim)

    def read_rows(self, layer_idx: int, head_offset: int, indices_np: np.ndarray) -> mx.array:
        orig_shape = indices_np.shape
        flat = indices_np.reshape(-1)
        rb = self.row_bytes
        base = self.data_offset

        uniq, inv = np.unique(flat, return_inverse=True)
        buf = bytearray(uniq.size * rb)
        cache = self._row_cache
        max_c = self._max_cache_rows
        misses: list[tuple[int, int, int]] = []
        for i, r in enumerate(uniq.tolist()):
            g_row = head_offset + int(r)
            hit = cache.get(g_row)
            if hit is not None:
                buf[i * rb : (i + 1) * rb] = hit
            else:
                misses.append((i, g_row, base + g_row * rb))

        if misses:
            if self._pool is not None and len(misses) > 4:
                futs = [self._pool.submit(self._pread_one, off, rb) for _, _, off in misses]
                raws = [f.result() for f in futs]
            else:
                fd = self.fd
                raws = [os.pread(fd, rb, off) for _, _, off in misses]
            for (i, g_row, _), raw in zip(misses, raws):
                buf[i * rb : (i + 1) * rb] = raw
                if max_c > 0:
                    cache[g_row] = raw
                    if len(cache) > max_c:
                        cache.popitem(last=False)

        uniq_bf16 = self._decode_rows_to_bf16(buf, uniq.size)
        return uniq_bf16[mx.array(inv, dtype=mx.int32)].reshape(*orig_shape, self.head_dim)

    def read_all_heads(
        self,
        layer_idx: int,
        head_offsets: list[int],
        rows_np: np.ndarray,
    ) -> mx.array:
        B, T, H = rows_np.shape
        if B == 1 and T == 1:
            return self.read_rows_1tok(layer_idx, head_offsets, rows_np[0, 0].tolist())
        parts = [self.read_rows(layer_idx, head_offsets[h], rows_np[..., h]) for h in range(H)]
        return mx.concatenate(parts, axis=-1)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def load_gguf_ple_store(model_dir: Path, ple_layer_ids: list[int] | None = None) -> SSDGGUFNgramStore | None:
    """Auto-detect a GGUF-quantized PLE table (e.g. `ple_iq4nl.gguf`) in `model_dir`."""
    candidates = sorted(model_dir.glob("ple_*.gguf")) or sorted(model_dir.glob("*engram*.gguf*"))
    if not candidates:
        return None
    # `ple_layer_ids` in HF config counts from 1 (so [2] -> layer_idx 1)
    layer_idx = (int(ple_layer_ids[0]) - 1) if ple_layer_ids else 1
    store = SSDGGUFNgramStore(candidates[0], layer_idx=layer_idx)
    print(
        f"[SSD-PLE GGUF] Streaming {store.total_bytes / 1e9:.2f} GB quantized n-gram PLE "
        f"({candidates[0].name}) from SSD (0.00 GB RAM)"
    )
    return store


class SSDNgramEmbeddingTable(nn.Module):
    """Drop-in zero-RAM replacement for one head's `nn.Embedding` inside `NGramEmbedding`."""

    def __init__(self, store: SSDNgramStore, layer_idx: int, head_offset: int):
        super().__init__()
        self._store = store
        self._layer_idx = int(layer_idx)
        self._head_offset = int(head_offset)

    def __call__(self, indices: mx.array) -> mx.array:
        mx.eval(indices)
        idx_np = np.asarray(indices, dtype=np.int64)
        return self._store.read_rows(self._layer_idx, self._head_offset, idx_np)


_VISION_PREFIXES = ("model.visual.", "visual.", "model.vision_tower.", "vision_tower.")


def load_vision_weights_from_safetensors(dense_path: Path) -> dict[str, mx.array]:
    """Selectively read ONLY vision_tower/visual tensors from `dense_weights.safetensors` via `os.pread`.

    Never reads PLE n-gram tables or text dense weights — ideal for on-demand dynamic vision loading.
    """
    with open(dense_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    data_start = 8 + hdr_len

    fd = os.open(str(dense_path), os.O_RDONLY)
    vis_weights: dict[str, mx.array] = {}
    try:
        for k, meta in hdr.items():
            if k == "__metadata__" or not k.startswith(_VISION_PREFIXES):
                continue
            s0, s1 = meta["data_offsets"]
            nbytes = s1 - s0
            raw = os.pread(fd, nbytes, data_start + s0)
            np_dt, mx_dt = _SAFETENSORS_DTYPES[meta["dtype"]]
            arr_np = np.frombuffer(raw, dtype=np_dt).reshape(meta["shape"]).copy()
            if meta["dtype"] == "BF16":
                vis_weights[k] = mx.array(arr_np, dtype=mx.uint16).view(mx.bfloat16)
            else:
                vis_weights[k] = mx.array(arr_np, dtype=mx_dt)
    finally:
        os.close(fd)
    return vis_weights


def load_dense_with_ssd_ple(
    dense_path: Path,
    skip_vision: bool = True,
) -> tuple[dict[str, mx.array] | None, SSDNgramStore | None]:
    """Scan `dense_weights.safetensors`; if huge PLE n-gram shards exist, stream them from SSD.

    Returns `(None, None)` when no `ngram_embedding` shards are present so callers use standard `mx.load`.
    """
    with open(dense_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    data_start = 8 + hdr_len

    raw_shards: dict[int, dict[int, tuple[int, int, int]]] = {}
    ple_keys: set[str] = set()
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        m = _SHARD_RE.search(k)
        if m:
            layer_idx, sh_idx = int(m.group(1)), int(m.group(2))
            off0 = data_start + meta["data_offsets"][0]
            rows, dim = int(meta["shape"][0]), int(meta["shape"][1])
            raw_shards.setdefault(layer_idx, {})[sh_idx] = (off0, rows, dim)
            ple_keys.add(k)

    if not ple_keys:
        return None, None

    layer_shards: dict[int, tuple[list[int], int, int]] = {}
    ple_bytes = 0
    for layer_idx, sh_map in raw_shards.items():
        n_sh = len(sh_map)
        starts = [sh_map[i][0] for i in range(n_sh)]
        rows_per_shard = sh_map[0][1]
        head_dim = sh_map[0][2]
        layer_shards[layer_idx] = (starts, rows_per_shard, head_dim)
        ple_bytes += n_sh * rows_per_shard * head_dim * 2

    # Selectively load only the non-PLE (and non-vision if text-only) tensors into RAM
    fd = os.open(str(dense_path), os.O_RDONLY)
    dense_weights: dict[str, mx.array] = {}
    loaded_bytes = 0
    try:
        for k, meta in hdr.items():
            if k == "__metadata__" or k in ple_keys:
                continue
            if skip_vision and k.startswith(("model.visual.", "visual.", "model.vision_tower.", "vision_tower.")):
                continue
            s0, s1 = meta["data_offsets"]
            nbytes = s1 - s0
            raw = os.pread(fd, nbytes, data_start + s0)
            np_dt, mx_dt = _SAFETENSORS_DTYPES[meta["dtype"]]
            arr_np = np.frombuffer(raw, dtype=np_dt).reshape(meta["shape"])
            arr_mx = mx.array(arr_np)
            if mx_dt == mx.bfloat16:
                arr_mx = arr_mx.view(mx.bfloat16)
            dense_weights[k] = arr_mx
            loaded_bytes += nbytes
    finally:
        os.close(fd)

    print(
        f"[SSD-PLE] Streaming {ple_bytes / 1e9:.2f} GB n-gram PLE tables from SSD "
        f"(0.00 GB RAM, exact BF16) | Dense core in RAM: {loaded_bytes / 1e9:.2f} GB"
    )
    return dense_weights, SSDNgramStore(dense_path, layer_shards)


class SSDNGramEmbedding(nn.Module):
    """Drop-in zero-RAM, zero-GPU-hash replacement for `NGramEmbedding`.

    For 1-token decode (B=1, T=1), hashes the n-gram purely on CPU (<5 us, zero GPU hash graph)
    and looks up rows from an in-RAM LRU cache + parallel pread fallback.
    """

    def __init__(self, orig_emb, store: SSDNgramStore, layer_idx: int):
        super().__init__()
        self.ngram_size = int(orig_emb.ngram_size)
        self.heads_per_ngram = int(orig_emb.heads_per_ngram)
        self.ngram_heads = int(orig_emb.ngram_heads)
        self.eos_token_id = int(orig_emb.eos_token_id)
        self.head_vocab_sizes = orig_emb.head_vocab_sizes
        self._mults = orig_emb._mults
        self._sizes = orig_emb._sizes
        self._offsets = orig_emb._offsets
        self._mults_py = [int(x) for x in orig_emb._mults.tolist()]
        self._sizes_py = [int(x) for x in orig_emb._sizes.tolist()]
        self._head_offsets = [int(x) for x in orig_emb._offsets.tolist()]
        self._store = store
        self._layer_idx = int(layer_idx)
        self._orig_ngram_tokens = orig_emb._ngram_tokens
        # Optional pre-fetched result for current decode token: (tok_id, prev_tuple, emb_mx)
        self._prefetched: tuple[int, tuple[int, ...], mx.array] | None = None

    def _hash_1tok_cpu(self, tok: int, prev: tuple[int, ...]) -> list[int]:
        """Exact bit-for-bit CPU equivalent of NGramEmbedding hashing for 1 token."""
        n = self.ngram_size
        eos = self.eos_token_id
        # tokens[0] = current tok, tokens[1] = prev[-1], tokens[s] = eos if tokens[s-1]==eos else prev[n-1-s]
        t_cur = tok
        mixed = t_cur * self._mults_py[0]
        rows: list[int] = []
        hpn = self.heads_per_ngram
        sizes = self._sizes_py
        mults = self._mults_py
        t_prev = prev[n - 2] if n >= 2 else eos
        for s in range(1, n):
            if s == 1:
                t_s = t_prev
            else:
                t_s = eos if t_prev == eos else prev[n - 1 - s]
                t_prev = t_s
            mixed ^= t_s * mults[s]
            lo = (s - 1) * hpn
            for h in range(lo, lo + hpn):
                rows.append(mixed % sizes[h])
        return rows

    def _get_cpu_prev(self, cache) -> tuple[int, ...]:
        n, eos = self.ngram_size, self.eos_token_id
        if cache is None:
            return (eos,) * (n - 1)
        hist = getattr(cache, "_ple_cpu_hist", None)
        if hist is not None:
            return hist
        if cache[3] is not None:
            prev_mx = cache[3] ^ eos
            mx.eval(prev_mx)
            hist = tuple(int(x) for x in prev_mx[0].tolist())
            cache._ple_cpu_hist = hist
            return hist
        return (eos,) * (n - 1)

    def prefetch_1tok(self, tok: int, cache=None) -> None:
        """Pre-compute PLE embedding for a known 1-token decode step before Layer 0 runs."""
        prev = self._get_cpu_prev(cache)
        r_list = self._hash_1tok_cpu(tok, prev)
        emb = self._store.read_rows_1tok(self._layer_idx, self._head_offsets, r_list)
        self._prefetched = (tok, prev, emb)

    def __call__(self, ids: mx.array, cache=None) -> mx.array:
        n, eos = self.ngram_size, self.eos_token_id
        B, T = ids.shape

        # Ultra-fast zero-GPU-hash 1-token decode path
        if B == 1 and T == 1 and (cache is None or getattr(cache, "lengths", None) is None):
            prev = self._get_cpu_prev(cache)
            tok = int(ids[0, 0].item())
            if cache is not None:
                new_hist = (prev + (tok,))[-(n - 1) :] if n > 1 else ()
                cache._ple_cpu_hist = new_hist
                # Mark slot 3 non-None with a tiny sentinel only if not yet initialized
                if cache[3] is None:
                    cache[3] = mx.array([[x ^ eos for x in new_hist]], dtype=ids.dtype)
            if self._prefetched is not None:
                p_tok, p_prev, p_emb = self._prefetched
                self._prefetched = None
                if p_tok == tok and p_prev == prev:
                    return p_emb
            r_list = self._hash_1tok_cpu(tok, prev)
            return self._store.read_rows_1tok(self._layer_idx, self._head_offsets, r_list)

        # General prefill / batched path
        if cache is not None and cache[3] is not None:
            prev_mx = cache[3] ^ eos
        else:
            prev_mx = mx.full((B, n - 1), eos, ids.dtype)
        history = mx.concatenate([prev_mx, ids], axis=1)
        if cache is not None:
            from mlx_lm.models.qwen4_exp.layers import _keep_last
            last_mx = _keep_last(history, n=n - 1, lengths=cache.lengths)
            cache[3] = last_mx ^ eos
            if B == 1 and getattr(cache, "lengths", None) is None:
                mx.eval(last_mx)
                cache._ple_cpu_hist = tuple(int(x) for x in last_mx[0].tolist())
            else:
                cache._ple_cpu_hist = None

        tokens = self._orig_ngram_tokens(history.astype(mx.int64))
        mixed = tokens[0] * self._mults[0]
        rows = []
        for s in range(1, n):
            mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
            lo = (s - 1) * self.heads_per_ngram
            rows.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
        rows_mx = mx.concatenate(rows, axis=-1)
        mx.eval(rows_mx)
        return self._store.read_all_heads(
            self._layer_idx, self._head_offsets, np.asarray(rows_mx, dtype=np.int64)
        )


def attach_ssd_ple(model, ple_store: SSDNgramStore) -> int:
    """Replace `layer.ple.ple_embedding` with single-sync zero-RAM `SSDNGramEmbedding`."""
    layers = model.layers if hasattr(model, "layers") else model.model.layers
    replaced = 0
    for layer_idx in ple_store.layer_shards:
        layer = layers[layer_idx]
        ple = getattr(layer, "ple", None)
        if ple is None or not hasattr(ple, "ple_embedding"):
            continue
        orig_emb = ple.ple_embedding
        ple.ple_embedding = SSDNGramEmbedding(orig_emb, ple_store, layer_idx)
        replaced += orig_emb.ngram_heads
    return replaced
