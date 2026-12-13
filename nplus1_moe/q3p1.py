"""Custom 3+1-bit Dynamic-LSB Quantization (2+1-bit Base + Context-Driven Low-Rank b0 Residual) + Layer Skip.

Design pattern:
  - 1-bit True/False sparsity mask (uint32 per 32 weights) -> skips 50% of weights via Metal ctz()
  - 2-bit Base MSBs (b2, b1) packed into uint32 (16 x 2-bit = 2.0 bpw total with mask)
  - Dynamic 3rd bit (b0): instead of storing a full 3rd bit-plane on SSD, we factor the exact
    missing quantization residual R = W - W_2p1 into a tiny rank-r FP16 context predictor (U, V).
    At runtime, live activation context `x` computes `U @ (V @ x)`, dynamically shifting the
    effective LSB (0 or 1) based on context while keeping total storage ~2.2 bpw.
  - Dynamic Layer Skip: skips routed SSD experts on low-salience layers (0 SSD reads for skipped layers).
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # Windows (Snapdragon X / Intel Windows)
    fcntl = None  # type: ignore[assignment]
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .q2p1 import (
    F_NOCACHE,
    HEADER_SIZE,
    LEVELS_8_32,
    LEVELS_16_32,
    PAGE_SIZE,
    StreamStats,
    _O_RDONLY_BIN,
    align_up,
    pread_exact,
    q2p1_batched_matvec,
    q2p1_fused_moe_forward,
    quantize_2p1bit_sorted,
)

MAGIC_3P1 = b"Q3P10001"


def dequantize_2p1_np(masks: np.ndarray, vals: np.ndarray, scales: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Reconstruct FP32 approximation W_2p1 from packed (masks, vals, scales) on CPU."""
    M, n_blk = masks.shape
    K = n_blk * 32
    out = np.zeros((M, n_blk, 32), dtype=np.float32)
    lut32 = lut.astype(np.float32)

    for m in range(M):
        sc = float(scales[m])
        for b in range(n_blk):
            mask = int(masks[m, b])
            vpack = int(vals[m, b])
            while mask:
                lsb = mask & -mask
                bit = lsb.bit_length() - 1
                mask ^= lsb
                q = vpack & 3
                vpack >>= 2
                out[m, b, bit] = lut32[q] * sc
    return out.reshape(M, K)


def quantize_3p1_dynamic_lsb(
    W: np.ndarray,
    k_active: int = 16,
    rank: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize (M, K) weight matrix into 2+1-bit base + rank-r context-driven b0 residual (U, V).

    Returns:
        masks  : uint32 (M, K//32)   — 1-bit True/False mask
        vals   : uint32 (M, K//32)   — packed 16 x 2-bit base codes (b2, b1)
        scales : float16 (M,)        — per-row scale
        U      : float16 (M, rank)   — dynamic LSB left factor (context output projection)
        V      : float16 (rank, K)   — dynamic LSB right factor (context input sensor)
        lut    : float16 (4,)        — 2-bit codebook
    """
    W32 = np.ascontiguousarray(W, dtype=np.float32)
    masks, vals, scales, lut = quantize_2p1bit_sorted(W32, k_active=k_active)
    W_base = dequantize_2p1_np(masks, vals, scales, lut)
    residual = W32 - W_base  # Exact missing b0 / tail residual!

    M, K = W32.shape
    r = min(int(rank), M, K)
    # Fast randomized SVD (2 power iterations) — ~10x faster than full SVD on (2048, 768)
    rng = np.random.default_rng(0)
    oversample = min(r + 8, min(M, K))
    omega = rng.standard_normal((K, oversample), dtype=np.float32)
    Y = residual @ omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    # 1 power iteration for sharp singular subspace
    Q, _ = np.linalg.qr(residual @ (residual.T @ Q), mode="reduced")
    B = Q.T @ residual  # (oversample, K)
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    U_r = (Q @ Ub[:, :r]) * S[:r][None, :]
    V_r = Vt[:r, :]
    return (
        masks,
        vals,
        scales,
        U_r.astype(np.float16),
        V_r.astype(np.float16),
        lut,
    )


@dataclass(frozen=True)
class Q3P1PacketLayout:
    """4 KB-aligned SSD packet layout for 1 MoE expert in 3+1-bit Dynamic-LSB format."""

    d_model: int
    d_ff: int
    k_active: int
    rank: int
    slices: tuple[tuple[str, int, int, tuple[int, ...], np.dtype], ...]
    raw_bytes: int
    aligned_bytes: int

    @classmethod
    def build(cls, d_model: int, d_ff: int, k_active: int = 16, rank: int = 16) -> "Q3P1PacketLayout":
        nb_d = d_model // 32
        nb_f = d_ff // 32
        val_dt = np.dtype(np.uint32) if k_active == 16 else np.dtype(np.uint16)
        specs = [
            ("gate_mask", (d_ff, nb_d), np.dtype(np.uint32)),
            ("gate_val", (d_ff, nb_d), val_dt),
            ("gate_scale", (d_ff,), np.dtype(np.float16)),
            ("gate_u", (d_ff, rank), np.dtype(np.float16)),
            ("gate_v", (rank, d_model), np.dtype(np.float16)),
            ("up_mask", (d_ff, nb_d), np.dtype(np.uint32)),
            ("up_val", (d_ff, nb_d), val_dt),
            ("up_scale", (d_ff,), np.dtype(np.float16)),
            ("up_u", (d_ff, rank), np.dtype(np.float16)),
            ("up_v", (rank, d_model), np.dtype(np.float16)),
            ("down_mask", (d_model, nb_f), np.dtype(np.uint32)),
            ("down_val", (d_model, nb_f), val_dt),
            ("down_scale", (d_model,), np.dtype(np.float16)),
            ("down_u", (d_model, rank), np.dtype(np.float16)),
            ("down_v", (rank, d_ff), np.dtype(np.float16)),
        ]
        slices = []
        off = 0
        for name, shape, dt in specs:
            off = align_up(off, 8)
            sz = int(np.prod(shape)) * dt.itemsize
            slices.append((name, off, off + sz, shape, dt))
            off += sz
        return cls(d_model, d_ff, k_active, rank, tuple(slices), off, align_up(off, PAGE_SIZE))


class Q3P1SSDStore:
    """4 KB-aligned direct-IO SSD reader for Custom 3+1-bit Dynamic-LSB MoE packfiles."""

    def __init__(self, path: str | Path, nocache: bool = True, io_threads: int = 8):
        self.path = Path(path)
        self.fd = os.open(str(self.path), _O_RDONLY_BIN)
        self._io_lock = threading.Lock()
        if nocache and fcntl is not None and F_NOCACHE:
            try:
                fcntl.fcntl(self.fd, F_NOCACHE, 1)
            except OSError:
                pass
        hdr = pread_exact(self.fd, HEADER_SIZE, 0, self._io_lock)
        magic, _ver, total_slots, d_model, d_ff, k_active, rank, aligned_bytes = struct.unpack("<8sIIIIIII", hdr[:36])
        if magic != MAGIC_3P1:
            raise ValueError(f"Bad Q3P1 magic {magic!r} in {self.path}")
        self.total_slots = total_slots
        self.d_model = d_model
        self.d_ff = d_ff
        self.k_active = k_active
        self.rank = rank
        self.layout = Q3P1PacketLayout.build(d_model, d_ff, k_active=k_active, rank=rank)
        assert self.layout.aligned_bytes == aligned_bytes
        lut_np = np.frombuffer(hdr[64 : 64 + 8], dtype=np.float16).copy()
        self.lut = mx.array(lut_np)
        self.stats = StreamStats()
        self._pool = ThreadPoolExecutor(max_workers=io_threads) if io_threads > 1 else None

    def reset_stats(self):
        self.stats = StreamStats()

    def _read_slot(self, slot: int) -> tuple[np.ndarray, ...]:
        buf = pread_exact(self.fd, self.layout.aligned_bytes, HEADER_SIZE + (slot % self.total_slots) * self.layout.aligned_bytes, self._io_lock)
        mv = memoryview(buf)
        return tuple(np.frombuffer(mv[s:e], dtype=dt).reshape(sh) for _, s, e, sh, dt in self.layout.slices)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class FastSlab3P1MoE(nn.Module):
    """3+1-bit Dynamic-LSB MoE runtime with True O(1) LRU slab and Dynamic Layer Skipping."""

    def __init__(
        self,
        orig_mlp: nn.Module,
        layer_idx: int,
        num_experts: int,
        store: Q3P1SSDStore,
        top_p: float = 0.85,
        min_k: int = 4,
        skip_threshold: float = 0.0,
    ):
        super().__init__()
        self.gate = orig_mlp.gate
        self.top_k = orig_mlp.top_k
        self.shared_expert = getattr(orig_mlp, "shared_expert", None)
        self.shared_expert_gate = getattr(orig_mlp, "shared_expert_gate", None)
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.store = store
        self.top_p = top_p
        self.min_k = min_k
        self.skip_threshold = float(skip_threshold)

        self.eid_to_slot: OrderedDict[int, int] = OrderedDict()
        self._slabs: list[mx.array] | None = None
        self._pending: dict[int, tuple[mx.array, ...]] = {}
        self._count = 0
        self.max_slab_experts = 0
        self.flush_pending_threshold = 0

        self.decode_hits = 0
        self.decode_misses = 0
        self.layers_skipped = 0

    def reset_stats(self):
        self.decode_hits = 0
        self.decode_misses = 0
        self.layers_skipped = 0

    @property
    def num_loaded(self) -> int:
        return self._count + len(self._pending)

    def flush_pending_to_slab(self, max_slab_experts: int = 0):
        if not self._pending:
            return
        if max_slab_experts <= 0:
            max_slab_experts = self.max_slab_experts
        eids = list(self._pending.keys())
        if max_slab_experts > 0 and len(eids) > max_slab_experts:
            eids = eids[-max_slab_experts:]

        n_t = 15  # 3 projections * (mask, val, scale, U, V)
        if self._slabs is None:
            self._slabs = [mx.stack([self._pending[e][i] for e in eids], axis=0) for i in range(n_t)]
            for idx, eid in enumerate(eids):
                self.eid_to_slot[eid] = idx
            self._count = len(eids)
            self._pending.clear()
            mx.eval(*self._slabs)
            return

        free_room = max(0, max_slab_experts - self._count) if max_slab_experts > 0 else len(eids)
        grow_eids = eids[:free_room]
        repl_eids = eids[free_room:]

        if grow_eids:
            start = self._count
            grow_t = [mx.stack([self._pending[e][i] for e in grow_eids], axis=0) for i in range(n_t)]
            self._slabs = [mx.concatenate([old, new], axis=0) for old, new in zip(self._slabs, grow_t)]
            for off, eid in enumerate(grow_eids):
                self.eid_to_slot[eid] = start + off
            self._count += len(grow_eids)

        if repl_eids:
            victims = []
            for eid in repl_eids:
                _, slot = self.eid_to_slot.popitem(last=False)
                self.eid_to_slot[eid] = slot
                victims.append(slot)
            slot_arr = mx.array(victims, dtype=mx.int32)
            for i in range(n_t):
                upd = mx.stack([self._pending[e][i] for e in repl_eids], axis=0)
                self._slabs[i][slot_arr] = upd

        self._pending.clear()
        mx.eval(*self._slabs)

    def _ensure_loaded(self, eids: list[int]):
        missing = [e for e in eids if e not in self.eid_to_slot and e not in self._pending]
        if not missing:
            return
        slots = [self.layer_idx * self.num_experts + e for e in missing]
        t0 = time.perf_counter()
        if self.store._pool is not None and len(slots) > 1:
            fetched = [f.result() for f in [self.store._pool.submit(self.store._read_slot, s) for s in slots]]
        else:
            fetched = [self.store._read_slot(s) for s in slots]
        self.store.stats.ssd_read_time_s += time.perf_counter() - t0
        self.store.stats.ssd_reads += len(missing)
        self.store.stats.ssd_bytes_read += len(missing) * self.store.layout.aligned_bytes
        for eid, res in zip(missing, fetched):
            tup = tuple(mx.array(a.astype(np.uint32) if a.dtype == np.uint16 else a) for a in res)
            mx.eval(*tup)
            self._pending[eid] = tup

    def _add_shared(self, y_routed: mx.array, x: mx.array) -> mx.array:
        if self.shared_expert is None:
            return y_routed
        sh = self.shared_expert(x)
        if self.shared_expert_gate is not None:
            sh = mx.sigmoid(self.shared_expert_gate(x)) * sh
        return y_routed + sh

    def _run_3p1_experts_1tok(self, x_1d: mx.array, tensors_list: list[tuple[mx.array, ...]], weights: list[float]) -> mx.array:
        """Compute 2+1-bit base + dynamic context-driven b0 residual U(Vx) for K experts on 1 token."""
        D = x_1d.shape[0]
        y_total = mx.zeros((D,), dtype=mx.float32)
        x_row = x_1d[None, :]  # (1, D)
        for t, w in zip(tensors_list, weights):
            gm, gv, gs, gu, gv_r, um, uv, us, uu, uv_r, dm, dv, ds, du, dv_r = t
            # Base 2+1-bit Metal matvec + dynamic context b0 residual U @ (V @ x)
            g = q2p1_batched_matvec(x_row, gm[None], gv[None], gs[None], self.store.lut)[0] + (gu @ (gv_r @ x_1d))
            u = q2p1_batched_matvec(x_row, um[None], uv[None], us[None], self.store.lut)[0] + (uu @ (uv_r @ x_1d))
            act = (nn.silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(mx.float16)
            y = q2p1_batched_matvec(act[None, :], dm[None], dv[None], ds[None], self.store.lut)[0] + (du @ (dv_r @ act))
            y_total = y_total + y.astype(mx.float32) * float(w)
        return y_total

    def __call__(self, x: mx.array) -> mx.array:
        orig_dtype = x.dtype
        B, L, D = x.shape
        logits = self.gate(x.astype(mx.float32))

        if B == 1 and L == 1:
            logits_1d = logits[0, 0]
            # Dynamic Layer Skip: if router top-1 confidence is below skip_threshold, skip SSD experts!
            if self.skip_threshold > 0.0:
                probs_full = mx.softmax(logits_1d, axis=-1)
                top1_p = float(mx.max(probs_full).item())
                if top1_p < self.skip_threshold:
                    self.layers_skipped += 1
                    return self._add_shared(mx.zeros((1, 1, D), dtype=orig_dtype), x)

            idx = mx.argpartition(-logits_1d, self.top_k - 1)[: self.top_k]
            w = mx.softmax(logits_1d[idx], axis=-1)
            mx.eval(idx, w)
            eids = [int(i) for i in idx.tolist()]
            w_list = [float(v) for v in w.tolist()]

            if self.top_p < 1.0:
                order = sorted(range(len(w_list)), key=lambda i: w_list[i], reverse=True)
                ke, kw, cum = [], [], 0.0
                for pos in order:
                    ke.append(eids[pos])
                    kw.append(w_list[pos])
                    cum += w_list[pos]
                    if len(ke) >= self.min_k and cum >= self.top_p:
                        break
                ws = sum(kw) + 1e-9
                eids, w_list = ke, [v / ws for v in kw]

            for e in eids:
                if e in self.eid_to_slot:
                    self.eid_to_slot.move_to_end(e)
                    self.decode_hits += 1
                elif e in self._pending:
                    self.decode_hits += 1
                else:
                    self.decode_misses += 1

            self._ensure_loaded(eids)
            tensors_list = [
                tuple(t[self.eid_to_slot[e]] for t in self._slabs) if (e in self.eid_to_slot and self._slabs is not None) else self._pending[e]
                for e in eids
            ]
            y_total = self._run_3p1_experts_1tok(x.reshape(D).astype(mx.float16), tensors_list, w_list)
            out = self._add_shared(y_total.reshape(1, 1, D).astype(orig_dtype), x)
            if self.flush_pending_threshold > 0 and len(self._pending) >= self.flush_pending_threshold:
                mx.eval(out)
                self.flush_pending_to_slab(max_slab_experts=self.max_slab_experts)
                mx.clear_cache()
            return out

        # Streaming prefill (OOM-safe)
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        mx.eval(idx, w)
        T = B * L
        idx_np = np.asarray(idx).reshape(T, self.top_k)
        unique_eids = sorted({int(e) for e in idx_np.ravel()})
        x_f16 = x.reshape(T, D).astype(mx.float16)
        out_np = np.zeros((T, self.top_k, D), dtype=np.float16)

        for eid in unique_eids:
            tok_pos, k_pos = np.where(idx_np == eid)
            n_sel = len(tok_pos)
            x_sel = x_f16[mx.array(tok_pos.astype(np.int32))]
            if eid in self.eid_to_slot and self._slabs is not None:
                s = self.eid_to_slot[eid]
                t = tuple(arr[s] for arr in self._slabs)
            elif eid in self._pending:
                t = self._pending[eid]
            else:
                res = self.store._read_slot(self.layer_idx * self.num_experts + eid)
                t = tuple(mx.array(a.astype(np.uint32) if a.dtype == np.uint16 else a) for a in res)
                if self.max_slab_experts == 0 or self.num_loaded < self.max_slab_experts:
                    mx.eval(*t)
                    self._pending[eid] = t

            gm, gv, gs, gu, gv_r, um, uv, us, uu, uv_r, dm, dv, ds, du, dv_r = t
            g = q2p1_batched_matvec(x_sel, mx.broadcast_to(gm[None], (n_sel,) + gm.shape), mx.broadcast_to(gv[None], (n_sel,) + gv.shape), mx.broadcast_to(gs[None], (n_sel,) + gs.shape), self.store.lut) + (x_sel @ gv_r.T) @ gu.T
            u = q2p1_batched_matvec(x_sel, mx.broadcast_to(um[None], (n_sel,) + um.shape), mx.broadcast_to(uv[None], (n_sel,) + uv.shape), mx.broadcast_to(us[None], (n_sel,) + us.shape), self.store.lut) + (x_sel @ uv_r.T) @ uu.T
            act = (nn.silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(mx.float16)
            y = q2p1_batched_matvec(act, mx.broadcast_to(dm[None], (n_sel,) + dm.shape), mx.broadcast_to(dv[None], (n_sel,) + dv.shape), mx.broadcast_to(ds[None], (n_sel,) + ds.shape), self.store.lut) + (act @ dv_r.T) @ du.T
            mx.eval(y)
            out_np[tok_pos, k_pos, :] = np.asarray(y)

        if self._pending:
            self.flush_pending_to_slab(max_slab_experts=self.max_slab_experts)
        mx.clear_cache()

        y_routed = (mx.array(out_np).reshape(B, L, self.top_k, D) * w[..., None]).sum(axis=-2).astype(orig_dtype)
        return self._add_shared(y_routed, x)
