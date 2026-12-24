#!/usr/bin/env python3
"""Colab/CUDA check for the CUDA prefill speedups (run on the NVIDIA GPU, not on a Mac).

1. Gated delta CUDA kernel vs mlx-lm's per-token reference loop.
2. One-launch CUDA 16+1-bit dequant vs the MLX-ops dequant (bit-exact), timed in expert prefill.
3. Batched experts vs one expert at a time, on one full escaped layer.

Prints the max error and the time for each. Exits non-zero if a result is off.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe import cuda_gated_delta as gdn  # noqa: E402
from nplus1_moe.q16p1 import (  # noqa: E402
    q16p1_backend,
    q16p1_prefill_experts_mx,
    q16p1_prefill_mlp_mx,
)


def _timed(fn, reps=3):
    mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    return (time.perf_counter() - t0) / reps


def _rel_err(a, b):
    a = np.asarray(a.astype(mx.float32))
    b = np.asarray(b.astype(mx.float32))
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-12))


def check_gated_delta() -> bool:
    import mlx_lm.layers.recurrent as rec

    if not gdn.install():
        print("[GDN] not installed (not a CUDA GPU?)")
        return False
    ref_ops = gdn._ORIG_OPS
    ok = True
    rng = np.random.default_rng(0)
    for dtype in (mx.bfloat16, mx.float16):
        for T, Hk, Hv, Dk, Dv in ((512, 16, 32, 128, 128), (37, 16, 16, 64, 128)):
            q = mx.array(rng.standard_normal((1, T, Hk, Dk)) * 0.1, dtype=dtype)
            k = mx.array(rng.standard_normal((1, T, Hk, Dk)) * 0.1, dtype=dtype)
            v = mx.array(rng.standard_normal((1, T, Hv, Dv)), dtype=dtype)
            g = mx.array(rng.uniform(0.85, 1.0, (1, T, Hv)), dtype=mx.float32)
            beta = mx.array(rng.uniform(0.0, 1.0, (1, T, Hv)), dtype=dtype)
            s0 = mx.array(rng.standard_normal((1, Hv, Dv, Dk)) * 0.1, dtype=mx.float32)
            y_ref, s_ref = ref_ops(q, k, v, g, beta, s0, None)
            y_new, s_new = rec.gated_delta_ops(q, k, v, g, beta, s0, None)
            ey, es = _rel_err(y_new, y_ref), _rel_err(s_new, s_ref)
            t_ref = _timed(lambda: ref_ops(q, k, v, g, beta, s0, None), reps=1)
            t_new = _timed(lambda: rec.gated_delta_ops(q, k, v, g, beta, s0, None))
            good = ey < 2e-2 and es < 1e-3
            ok &= good
            print(f"[GDN] {dtype} T={T} Hk={Hk} Hv={Hv} Dk={Dk}: y err {ey:.1e}, state err {es:.1e} | "
                  f"loop {t_ref*1e3:.1f} ms -> kernel {t_new*1e3:.2f} ms ({t_ref/t_new:.0f}x) {'OK' if good else 'FAIL'}")
    return ok


def _random_16p1(rng, C, M, K):
    nblk = K // 32
    keep = np.argsort(rng.random((C * M * nblk, 32)), axis=1)[:, :16]
    bits = np.zeros((C * M * nblk, 32), dtype=np.uint64)
    np.put_along_axis(bits, keep, 1, axis=1)
    masks = (bits << np.arange(32, dtype=np.uint64)).sum(axis=1).astype(np.uint32).reshape(C, M, nblk)
    vals = (rng.standard_normal((C, M, nblk, 16)) * 0.02).astype(np.float16)
    return mx.array(masks), mx.array(vals)


def check_dequant_16p1() -> bool:
    import nplus1_moe.q16p1 as q

    if q16p1_backend() != "mlx_gpu" or not q._cuda_dequant_enabled():
        print(f"[16p1] backend {q16p1_backend()}, CUDA dequant off: skipped")
        return False
    rng = np.random.default_rng(1)
    E, D, I, n_tok = 64, 2048, 512, 16  # escaped-layer prefill: ~16 tokens per expert per window
    gm, gv = _random_16p1(rng, E, I, D)
    um, uv = _random_16p1(rng, E, I, D)
    dm, dv = _random_16p1(rng, E, D, I)
    ref = q._dequant_16p1_ops(gm, gv)
    exact = bool(mx.array_equal(q._dequant_16p1_cuda(gm, gv), ref).item())
    exact32 = bool(mx.array_equal(q._dequant_16p1_cuda(gm, gv, mx.float32), ref.astype(mx.float32)).item())
    xs = [mx.array(rng.standard_normal((n_tok, D)), dtype=mx.float16) for _ in range(E)]

    def experts():
        return [q16p1_prefill_mlp_mx(xs[e], gm[e], gv[e], um[e], uv[e], dm[e], dv[e]) for e in range(E)]

    q._DEQUANT_CUDA_OK = False
    y_ops = mx.concatenate(experts())
    t_ops = _timed(experts)
    q._DEQUANT_CUDA_OK = True
    y_cuda = mx.concatenate(experts())
    t_cuda = _timed(experts)
    err = _rel_err(y_cuda, y_ops)
    good = exact and exact32 and err < 1e-3
    print(f"[16p1] dequant bit-exact fp16={exact} fp32={exact32} | {E} experts x {n_tok} tokens: err {err:.1e} | "
          f"ops {t_ops/E*1e3:.2f} ms/expert -> kernel {t_cuda/E*1e3:.2f} ms/expert ({t_ops/t_cuda:.1f}x) "
          f"{'OK' if good else 'FAIL'}")
    return good


def check_batched_experts(E=256, D=2048, I=512, T=1024, K=8, reps=3) -> bool:
    rng = np.random.default_rng(2)
    slabs = [a for M, N in ((I, D), (I, D), (D, I)) for a in _random_16p1(rng, E, M, N)]
    x = mx.array(rng.standard_normal((T, D)), dtype=mx.float16)
    # Skewed routing, like real prompts: some experts get many tokens, most get a few.
    pop = rng.permutation(1.0 / np.arange(1, E + 1) ** 0.6)
    keys = rng.random((T, E)) ** (1.0 / pop)
    idx = np.argsort(-keys, axis=1)[:, :K]
    w = rng.dirichlet(np.ones(K), size=T).astype(np.float32)
    toks = [np.flatnonzero((idx == e).any(axis=1)).astype(np.int32) for e in range(E)]
    eids = [e for e in range(E) if len(toks[e])]
    wts = {e: w[toks[e], np.argmax(idx[toks[e]] == e, axis=1)] for e in eids}

    def loop():
        y = mx.zeros((T, D), dtype=mx.float32)
        for e in eids:
            tok = mx.array(toks[e])
            out = q16p1_prefill_mlp_mx(x[tok], *(t[e : e + 1][0] for t in slabs))
            y = y.at[tok].add(out.astype(mx.float32) * mx.array(wts[e])[:, None])
        return y

    def batched():
        return q16p1_prefill_experts_mx(x, eids, [toks[e] for e in eids], [wts[e] for e in eids], slabs)

    err = _rel_err(batched(), loop())
    t_loop, t_new = _timed(loop, reps), _timed(batched, reps)
    good = err < 2e-3
    print(f"[MoE] {len(eids)} experts x {T} tokens: err {err:.1e} | one by one {t_loop*1e3:.0f} ms/layer -> "
          f"batched {t_new*1e3:.0f} ms/layer ({t_loop/t_new:.1f}x) {'OK' if good else 'FAIL'}")
    return good


def main() -> int:
    print(f"MLX {mx.__version__} | {mx.default_device()}")
    ok = check_gated_delta()
    ok = check_dequant_16p1() and ok
    ok = check_batched_experts() and ok
    print("[OK] CUDA speedups match the reference paths." if ok else "[FAIL] Do not restart training with these changes.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
