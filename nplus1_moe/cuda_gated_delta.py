"""CUDA kernel for the gated delta rule (linear-attention layers) on NVIDIA GPUs.

mlx-lm only ships a Metal kernel for ``gated_delta_update``. On CUDA it falls back to
``gated_delta_ops``: a Python loop over every token (512 steps per prefill window per layer),
which leaves the GPU mostly idle. This module ports the Metal kernel to ``mx.fast.cuda_kernel``
and swaps it in for ``mlx_lm.layers.recurrent.gated_delta_ops`` on CUDA only.

Supported: scalar gates ``g: [B, T, Hv]``, no mask, ``Dk % 32 == 0``. Anything else keeps
mlx-lm's reference loop. Forward only (no VJP): use it for frozen-model prefill and decode.
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx

_SOURCE = """
    constexpr int n_per_t = Dk / 32;
    const int T = q_shape[1];
    const int n = blockIdx.z * blockDim.z + threadIdx.z;
    const int b_idx = n / Hv;
    const int hv_idx = n % Hv;
    const int hk_idx = hv_idx / (Hv / Hk);
    const int dk_idx = threadIdx.x;
    const int dv_idx = blockIdx.y * blockDim.y + threadIdx.y;

    // q, k: [B, T, Hk, Dk]; v, y: [B, T, Hv, Dv]; g, beta: [B, T, Hv]; state: [B, Hv, Dv, Dk]
    const auto* q_ = q + ((size_t)b_idx * T * Hk + hk_idx) * Dk;
    const auto* k_ = k + ((size_t)b_idx * T * Hk + hk_idx) * Dk;
    const auto* v_ = v + ((size_t)b_idx * T * Hv + hv_idx) * Dv;
    auto* y_ = y + ((size_t)b_idx * T * Hv + hv_idx) * Dv;
    const auto* g_ = g + (size_t)b_idx * T * Hv;
    const auto* beta_ = beta + (size_t)b_idx * T * Hv;
    const auto* i_state = state_in + ((size_t)n * Dv + dv_idx) * Dk;
    auto* o_state = state_out + ((size_t)n * Dv + dv_idx) * Dk;

    float st[n_per_t];
    #pragma unroll
    for (int i = 0; i < n_per_t; ++i) {
      st[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
    }

    for (int t = 0; t < T; ++t) {
      const float gt = static_cast<float>(g_[hv_idx]);
      float kv_mem = 0.0f;
      #pragma unroll
      for (int i = 0; i < n_per_t; ++i) {
        st[i] = st[i] * gt;
        kv_mem += st[i] * static_cast<float>(k_[n_per_t * dk_idx + i]);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        kv_mem += __shfl_xor_sync(0xffffffffu, kv_mem, off);
      }
      const float delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);
      float out = 0.0f;
      #pragma unroll
      for (int i = 0; i < n_per_t; ++i) {
        st[i] = st[i] + static_cast<float>(k_[n_per_t * dk_idx + i]) * delta;
        out += st[i] * static_cast<float>(q_[n_per_t * dk_idx + i]);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        out += __shfl_xor_sync(0xffffffffu, out, off);
      }
      if (dk_idx == 0) {
        y_[dv_idx] = static_cast<InT>(out);
      }
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y_ += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }
    #pragma unroll
    for (int i = 0; i < n_per_t; ++i) {
      o_state[n_per_t * dk_idx + i] = static_cast<StT>(st[i]);
    }
"""

_KERNEL = None
_ORIG_OPS = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.cuda_kernel(
            name="nplus1_gated_delta",
            input_names=["q", "k", "v", "g", "beta", "state_in"],
            output_names=["y", "state_out"],
            source=_SOURCE,
        )
    return _KERNEL


def supported(q: mx.array, k: mx.array, v: mx.array, g: mx.array, mask: Optional[mx.array]) -> bool:
    if mask is not None or g.ndim != 3 or q.ndim != 4 or v.ndim != 4:
        return False
    Dk = k.shape[-1]
    Hk, Hv, Dv = k.shape[-2], v.shape[-2], v.shape[-1]
    return Dk % 32 == 0 and Dk >= 32 and Hv % Hk == 0 and Dv % 4 == 0 and q.shape[1] > 0


def gated_delta_cuda(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Same contract as ``mlx_lm.layers.recurrent.gated_delta_ops``."""
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if not supported(q, k, v, g, mask):
        return _ORIG_OPS(q, k, v, g, beta, state, mask)
    return _kernel()(
        inputs=[q, k, v, g, beta, state],
        template=[("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, Dv, B * Hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[q.dtype, state.dtype],
    )


def install() -> bool:
    """Route mlx-lm's gated delta fallback to the CUDA kernel. No-op on Metal or CPU.

    Set ``NPLUS1_CUDA_GDN=0`` to keep mlx-lm's reference loop.
    """
    global _ORIG_OPS
    import os

    if os.environ.get("NPLUS1_CUDA_GDN", "1") == "0":
        return False
    try:
        if mx.metal.is_available() or not (hasattr(mx, "cuda") and mx.cuda.is_available()):
            return False
    except Exception:
        return False
    import mlx_lm.layers.recurrent as rec

    if getattr(rec, "_nplus1_cuda_gdn", False):
        return True
    _ORIG_OPS = rec.gated_delta_ops
    rec.gated_delta_ops = gated_delta_cuda
    rec._nplus1_cuda_gdn = True
    return True
