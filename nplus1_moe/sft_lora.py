"""LoRA fine-tuning of the compressed (256 -> 4+1) MoE layers with a real next-token loss.

Unlike `train_cognitive_pillar.py`, which only regularizes the Brahma controller, this trains the experts
that lost capacity to predict the tokens of worked solutions.

- Trainable: LoRA on the 4 experts and the shared expert of every compressed layer. All else is frozen.
- The Brahma controller is off, in training and in generation: during decode it carries state from one token
  to the next, which a parallel training pass cannot reproduce.
- Backward runs one decoder layer at a time from saved layer inputs, so only one layer's experts are ever
  dequantized for gradients.
- The gated delta rule has no gradient in the fused kernels; `gated_delta_parallel` is an exact closed form.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.layers.recurrent import compute_g, normalize_qk
from mlx_lm.models.qwen4_exp.layers import _inject

from .pillar_compressor import _Differentiable4P1MoE
from .q16p1 import _dequant_16p1_mx

HEAD_CHUNK = 256  # target positions per lm_head pass (248k vocabulary)


# --- Differentiable linear attention ---------------------------------------------------------------------


def _unit_lower_inverse(N: mx.array) -> mx.array:
    """Inverse of I + N for strictly lower-triangular N `(..., T, T)`, T a power of two."""
    T = N.shape[-1]
    lead = N.shape[:-2]
    X = mx.ones((*lead, T, 1, 1), dtype=N.dtype)
    s = 1
    while s < T:
        n = T // s
        odd, even = mx.arange(1, n, 2), mx.arange(0, n, 2)
        blocks = N.reshape(*lead, n, s, n, s).swapaxes(-3, -2)  # (..., n, n, s, s)
        C = blocks[..., odd, even, :, :]
        X1, X2 = X[..., even, :, :], X[..., odd, :, :]
        low = -(X2 @ (C @ X1))
        X = mx.concatenate(
            [mx.concatenate([X1, mx.zeros_like(X1)], axis=-1), mx.concatenate([low, X2], axis=-1)], axis=-2
        )
        s *= 2
    return X[..., 0, :, :]


def gated_delta_parallel(q: mx.array, k: mx.array, v: mx.array, g: mx.array, beta: mx.array) -> mx.array:
    """Output of `mlx_lm...gated_delta_ops` from a zero state, without the per-token loop.

    With D[t,i] = g[i+1]...g[t], the per-token errors d solve the triangular system
    d[t] + beta[t] * sum_{i<t} D[t,i] (k[t].k[i]) d[i] = beta[t] v[t], and y[t] = sum_{i<=t} D[t,i] (q[t].k[i]) d[i].
    """
    B, T, Hk, _ = k.shape
    Hv = v.shape[2]
    rep = Hv // Hk
    q, k, v = (a.astype(mx.float32).transpose(0, 2, 1, 3) for a in (q, k, v))
    kk, qk = k @ k.swapaxes(-1, -2), q @ k.swapaxes(-1, -2)
    if rep > 1:
        kk, qk = mx.repeat(kk, rep, axis=1), mx.repeat(qk, rep, axis=1)
    beta = beta.astype(mx.float32).transpose(0, 2, 1)[..., None]
    lg = mx.cumsum(mx.log(mx.maximum(g.astype(mx.float32), 1e-30)), axis=1).transpose(0, 2, 1)
    causal = mx.tril(mx.ones((T, T), dtype=mx.bool_))
    D = mx.exp(mx.where(causal, lg[..., :, None] - lg[..., None, :], -1e9))
    N = mx.tril(beta * D * kk, -1)
    P = 1 << max(0, T - 1).bit_length()
    N = mx.pad(N, [(0, 0), (0, 0), (0, P - T), (0, P - T)])
    d = _unit_lower_inverse(N)[..., :T, :T] @ (beta * v)
    return ((D * qk) @ d).transpose(0, 2, 1, 3)


def _linear_attention(m: Any, x: mx.array) -> mx.array:
    """`GatedDeltaNet.__call__` without cache or mask, differentiable on every backend."""
    B, S, _ = x.shape
    mixed = m.in_proj_qkv(x)
    pad = m.conv_kernel_size - 1
    c = mx.concatenate([mx.zeros((B, pad, m.conv_dim), dtype=mixed.dtype), mixed], axis=1)
    w = m.conv1d.weight[..., 0]  # depthwise (C, K): plain sums avoid the grouped-convolution gradient
    conv = nn.silu(sum(c[:, j : j + S] * w[:, j] for j in range(pad + 1)))
    q, k, v = mx.split(conv, [m.key_dim, 2 * m.key_dim], axis=-1)
    q, k = normalize_qk(
        q.reshape(B, S, m.n_k, m.dk), k.reshape(B, S, m.n_k, m.dk), inv_scale=m.dk**-0.5, eps=1e-6
    )
    y = gated_delta_parallel(
        q, k, v.reshape(B, S, m.n_v, m.dv), compute_g(m.A_log, m.in_proj_a(x), m.dt_bias), mx.sigmoid(m.in_proj_b(x))
    ).astype(x.dtype)
    return m.out_proj(m.norm(y, gate=m.in_proj_z(x).reshape(B, S, m.n_v, m.dv)).reshape(B, S, -1))


# --- MoE blocks ------------------------------------------------------------------------------------------


def _expert_stacks(m: Any) -> tuple[mx.array, mx.array, mx.array]:
    """All experts of a compact layer as dense `(P, d_ff, D)`, `(P, d_ff, D)`, `(P, D, d_ff)`."""
    m._ensure_loaded(list(range(m.num_experts)))
    slot = mx.array([m.eid_to_slot[e] for e in range(m.num_experts)], dtype=mx.int32)
    gm, gv, um, uv, dm, dv = (t[slot] for t in m._slabs)
    return tuple(_dequant_16p1_mx(a, b) for a, b in ((gm, gv), (um, uv), (dm, dv)))


def _build_lora_moe(m: Any, rank: int) -> _Differentiable4P1MoE:
    new = _Differentiable4P1MoE(
        m,
        *_expert_stacks(m),
        lora_rank=rank,
        quant_bits="none",  # the adapter is applied in floating point, never re-packed to 16 of 32 weights
        knowledge_first=m.knowledge_first,
        adaptive_k=m.adaptive_k,
        coord_top_p=m.coord_top_p,
        coord_min_k=m.coord_min_k,
        coord_max_k=m.coord_max_k,
        interlinked=m.interlinked,
        factorial_routing=m.factorial_routing,
        max_loops=m.max_loops,
        loop_threshold=m.loop_threshold,
        loop_tol=m.loop_tol,
    )
    new.eval()
    mx.eval(new.parameters())
    return new


def _plan_experts(m: Any, x: mx.array, max_group: int = 32) -> tuple[mx.array, list[tuple[mx.array, ...]]]:
    """Fixed routing of an uncompressed layer: top-k ids plus groups of experts with similar token counts."""
    D = x.shape[-1]
    logits = m.gate(x.reshape(-1, D).astype(mx.float32))
    idx = mx.argpartition(-logits, m.top_k - 1, axis=-1)[..., : m.top_k]
    idx_np = np.asarray(idx.astype(mx.int32))
    m._ensure_loaded(np.unique(idx_np).tolist())
    rows, cols = np.unravel_index(np.argsort(idx_np, axis=None, kind="stable"), idx_np.shape)
    eids, starts = np.unique(idx_np[rows, cols], return_index=True)
    buckets: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for e, r, c in zip(eids.tolist(), np.split(rows, starts[1:]), np.split(cols, starts[1:])):
        buckets.setdefault(1 << (len(r) - 1).bit_length(), []).append((e, r, c))
    groups = []
    for n, members in sorted(buckets.items()):
        for s in range(0, len(members), max_group):
            part = members[s : s + max_group]
            tok, pos, on = (np.zeros((len(part), n), dtype=t) for t in (np.int32, np.int32, np.float32))
            for i, (_, r, c) in enumerate(part):
                tok[i, : len(r)], pos[i, : len(r)], on[i, : len(r)] = r, c, 1.0
            slots = mx.array([m.eid_to_slot[e] for e, _, _ in part], dtype=mx.int32)
            groups.append((slots, mx.array(tok), mx.array(pos), mx.array(on)))
    return idx, groups


def _frozen_moe(m: Any, x: mx.array, plan: tuple[mx.array, list[tuple[mx.array, ...]]]) -> mx.array:
    """Uncompressed 256-expert layer: frozen weights, differentiable in `x` (including the routing weights)."""
    idx, groups = plan
    B, L, D = x.shape
    xf = x.reshape(-1, D).astype(mx.float32)
    w = mx.softmax(mx.take_along_axis(m.gate(xf), idx, axis=-1), axis=-1)
    y = mx.zeros_like(xf)
    for slots, tok, pos, on in groups:
        gm, gv, um, uv, dm, dv = (t[slots] for t in m._slabs)
        Wg, Wu, Wd = (_dequant_16p1_mx(a, b, mx.float32) for a, b in ((gm, gv), (um, uv), (dm, dv)))
        xs = xf[tok]
        out = (nn.silu(xs @ Wg.swapaxes(-1, -2)) * (xs @ Wu.swapaxes(-1, -2))) @ Wd.swapaxes(-1, -2)
        y = y.at[tok.reshape(-1)].add((out * (w[tok, pos] * on)[..., None]).reshape(-1, D))
    return m._add_shared(y.reshape(B, L, D).astype(x.dtype), x)


# --- Trainer core ----------------------------------------------------------------------------------------


class LoRATrainer:
    """Loss and LoRA gradients for one token sequence at a time."""

    def __init__(self, model: nn.Module, moes: list[Any], rank: int, max_len: int = 8192):
        self.model, self.core, self.layers = model, model.model, model.model.layers
        self.max_len = max_len
        self.lora: dict[int, _Differentiable4P1MoE] = {}
        for m in moes:
            if m.knowledge_first:
                m._brahma_state = None
                self.lora[m.layer_idx] = _build_lora_moe(m, rank)
            else:
                m._ensure_loaded(list(range(m.num_experts)))
                if len(m.eid_to_slot) < m.num_experts:
                    raise RuntimeError(f"Layer {m.layer_idx}: only {len(m.eid_to_slot)} of {m.num_experts} experts fit; raise --max-um-gb")
        if not self.lora:
            raise ValueError("This checkpoint has no compressed layers to train")
        self.first = min(self.lora)  # nothing below this layer needs a gradient
        if any(getattr(l, "ple", None) is not None for l in self.layers[self.first :]):
            raise NotImplementedError("The n-gram layer must be below the first trained layer")

    @property
    def params(self) -> dict[str, mx.array]:
        return {f"{i}/{n}": v for i, m in self.lora.items() for n, v in tree_flatten(m.parameters()) if "lora_" in n}

    def set_params(self, params: dict[str, mx.array]) -> None:
        by_layer: dict[int, list[tuple[str, mx.array]]] = {}
        for key, v in params.items():
            i, name = key.split("/", 1)
            by_layer.setdefault(int(i), []).append((name, v))
        for i, items in by_layer.items():
            self.lora[i].update(tree_unflatten(items))

    def _layer(self, i: int, h: mx.array, moe: Callable[[mx.array], mx.array]) -> mx.array:
        layer = self.layers[i]
        x, inject = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            x = _linear_attention(layer.linear_attn, x)
        else:
            x = layer.self_attn(x, "causal")
        h = _inject(h, x, inject)
        x, inject = layer.mlp_hyper_connection(h)
        return _inject(h, moe(x).astype(h.dtype), inject)

    def _forward(self, ids: mx.array) -> tuple[mx.array, dict[int, mx.array], dict[int, Any]]:
        if ids.shape[1] > self.max_len:
            raise ValueError(f"{ids.shape[1]} tokens; the limit is {self.max_len} (dense attention only)")
        # float32 throughout: with bfloat16, rounding noise grows on the way back and swamps the early layers' gradients
        h = mx.tile(self.core.embed_tokens(ids), (1, 1, self.core.hc)).astype(mx.float32)
        inputs: dict[int, mx.array] = {}
        plans: dict[int, Any] = {}
        for i, layer in enumerate(self.layers):
            if getattr(layer, "ple", None) is not None:
                h = h + layer.ple(h, ids)
            if i >= self.first:
                inputs[i] = h

            def frozen(x: mx.array, i: int = i, m: Any = layer.mlp) -> mx.array:
                plans[i] = _plan_experts(m, x)
                return _frozen_moe(m, x, plans[i])

            h = self._layer(i, h, self.lora.get(i, frozen))
            mx.eval(h)
        return h, inputs, plans

    def _head(self, h: mx.array, ids: mx.array, start: int, *, grad: bool) -> tuple[float, mx.array | None]:
        """Mean cross-entropy of tokens `start..T-1`, and its gradient with respect to `h`."""
        T = ids.shape[1]
        total, g_acc = 0.0, None

        def part_loss(hh: mx.array, a: int, b: int) -> mx.array:
            logits = self.model.lm_head(self.core.hyper_connection_mixer(hh[:, a - 1 : b - 1])).astype(mx.float32)
            return nn.losses.cross_entropy(logits, ids[:, a:b], reduction="sum") / (T - start)

        for a in range(start, T, HEAD_CHUNK):
            b = min(T, a + HEAD_CHUNK)
            if grad:
                loss, g = mx.value_and_grad(part_loss)(h, a, b)
                g_acc = g if g_acc is None else g_acc + g
                mx.eval(loss, g_acc)
            else:
                loss = part_loss(h, a, b)
            total += float(loss.item())
        return total, g_acc

    def loss(self, tokens: list[int], start: int) -> float:
        ids = mx.array([tokens])
        return self._head(self._forward(ids)[0], ids, start, grad=False)[0]

    def loss_and_grads(self, tokens: list[int], start: int) -> tuple[float, dict[str, mx.array]]:
        ids = mx.array([tokens])
        h, inputs, plans = self._forward(ids)
        loss, g = self._head(h, ids, start, grad=True)
        grads: dict[str, mx.array] = {}
        for i in range(len(self.layers) - 1, self.first - 1, -1):
            if i in self.lora:
                m = self.lora[i]
                names, values = zip(*((n, v) for n, v in tree_flatten(m.parameters()) if "lora_" in n))

                def f(hh: mx.array, *p: mx.array) -> mx.array:
                    m.update(tree_unflatten(list(zip(names, p))))
                    return self._layer(i, hh, m)

                try:
                    _, vjps = mx.vjp(f, [inputs[i], *values], [g])
                finally:
                    m.update(tree_unflatten(list(zip(names, values))))  # drop the traced arrays
                grads.update({f"{i}/{n}": v for n, v in zip(names, vjps[1:])})
                g = vjps[0]
                mx.eval(g, vjps[1:])
            else:
                _, vjps = mx.vjp(
                    lambda hh: self._layer(i, hh, lambda x: _frozen_moe(self.layers[i].mlp, x, plans[i])), [inputs[i]], [g]
                )
                g = vjps[0]
                mx.eval(g)
            del inputs[i]
        return loss, grads


def attach_for_inference(model: nn.Module, moes: list[Any], adapter: str | Path | None) -> None:
    """Turn the Brahma controller off and, if given, apply a trained adapter to the loaded model."""
    compact = {m.layer_idx: m for m in moes if m.knowledge_first}
    for m in compact.values():
        m._brahma_state = None
    if adapter is None:
        return
    weights, meta = mx.load(str(adapter), return_metadata=True)
    by_layer: dict[int, list[tuple[str, mx.array]]] = {}
    for key, v in weights.items():
        i, name = key.split("/", 1)
        by_layer.setdefault(int(i), []).append((name, v))
    if set(by_layer) != set(compact):
        raise ValueError(f"{adapter} does not match this checkpoint's compressed layers")
    for i, items in by_layer.items():
        new = _build_lora_moe(compact[i], int(meta["rank"]))
        want = {n: v.shape for n, v in tree_flatten(new.parameters()) if "lora_" in n}
        if want != {n: v.shape for n, v in items}:
            raise ValueError(f"{adapter}: layer {i} has different LoRA tensors than expected")
        new.update(tree_unflatten(items))
        new.wg_stack, new.wu_stack, new.wd_stack = new.merged_pillar_weights()
        new.has_pillar_lora = False
        for n in ("wg", "wu", "wd"):
            del new[f"{n}_lora_a"], new[f"{n}_lora_b"]
        mx.eval(new.parameters())
        model.model.layers[i].mlp = new


# --- Optimizer step --------------------------------------------------------------------------------------


def lr_at(step: int, steps: int, peak: float, warmup: int = 10) -> float:
    if step <= warmup:
        return peak * step / warmup
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))


def grad_norm(grads: dict[str, mx.array]) -> float:
    return math.sqrt(float(sum(mx.sum(g.astype(mx.float32) ** 2) for g in grads.values()).item()))
