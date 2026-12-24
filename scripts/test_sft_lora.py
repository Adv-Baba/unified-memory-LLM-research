#!/usr/bin/env python3
"""Checks for sft_lora on a tiny random model: engine parity, gradients, adapter save/load, causal decode."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlx_lm.layers.recurrent import gated_delta_ops  # noqa: E402
from mlx_lm.models.qwen4_exp import Model, ModelArgs  # noqa: E402

from nplus1_moe.moe_runtime import FastSlab16P1MoE  # noqa: E402
from nplus1_moe.q16p1 import Q16P1PacketLayout, quantize_16p1bit_sorted  # noqa: E402
from nplus1_moe.sft_lora import LoRATrainer, attach_for_inference, gated_delta_parallel, grad_norm  # noqa: E402

D, FF, VOCAB = 64, 32, 97


class FakeStore:
    """Random 16+1-bit experts in memory."""

    def __init__(self, n: int, seed: int):
        rng = np.random.default_rng(seed)
        self._pool = None
        self.stats = SimpleNamespace(ssd_read_time_s=0.0, ssd_reads=0, ssd_bytes_read=0)
        self.layout = Q16P1PacketLayout.build(D, FF)
        self.slots = []
        for _ in range(n):
            t = []
            for shape in ((FF, D), (FF, D), (D, FF)):
                t += quantize_16p1bit_sorted((rng.standard_normal(shape) * 0.2).astype(np.float32))
            self.slots.append(tuple(t))

    def _read_slot(self, i: int):
        return self.slots[i]


def build():
    mx.random.seed(0)
    kinds = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2
    cfg = dict(
        hidden_size=D, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=VOCAB,
        rms_norm_eps=1e-6, rope_parameters={"rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [3, 3, 2]},
        eos_token_id=0, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=FF, shared_expert_intermediate_size=FF,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
        linear_conv_kernel_dim=4, hc_count=4, hc_lowrank=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32,
        indexer_budget=2048, indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=50,
        ple_embed_dim=64, ple_layer_ids=[2], layer_types=kinds, output_gate_type="sigmoid",
    )
    model = Model(ModelArgs(model_type="qwen4_moe", text_config=cfg))
    model.update(tree_map(lambda v: v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v, model.parameters()))
    model.eval()
    moes = []
    for i, layer in enumerate(model.model.layers):
        compact = i in (3, 4, 6)
        n = 4 if compact else 12
        layer.mlp.gate.weight = mx.random.normal((n, D)) * 0.5
        kw = dict(knowledge_first=True, adaptive_k=True, interlinked=True, factorial_routing=True, max_loops=3,
                  pillar_link=mx.random.normal((4, 4))) if compact else {}
        m = FastSlab16P1MoE(layer.mlp, i, n, FakeStore(n, i), top_p=1.0, min_k=1, entropy_pruning=False,
                            warmth_boost=0.0, slot_base=0, **kw)
        layer.mlp = m
        moes.append(m)
    mx.eval(model.parameters())
    return model, moes


TOKENS = np.random.default_rng(3).integers(1, VOCAB, 21).tolist()


def engine_logits(model, tokens):
    return model(mx.array([tokens])).astype(mx.float32)


def ce(logits, tokens, start):
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return -float(np.mean([lp[0, t - 1, tokens[t]].item() for t in range(start, len(tokens))]))


class SFTTests(unittest.TestCase):
    def test_gated_delta_matches_reference_values_and_gradients(self):
        rng = np.random.default_rng(1)
        for T in (1, 5, 16, 37):
            unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
            q, k = (mx.array(unit(rng.standard_normal((1, T, 2, 32))).astype(np.float32)) for _ in range(2))
            v = mx.array(rng.standard_normal((1, T, 4, 32)).astype(np.float32))
            g, b = (mx.array(rng.uniform(lo, 1, (1, T, 4)).astype(np.float32)) for lo in (0.3, 0.0))
            c = mx.array(rng.standard_normal((1, T, 4, 32)).astype(np.float32))
            args = (q, k, v, g, b)
            ref = lambda *a: mx.sum(gated_delta_ops(*a)[0] * c)
            new = lambda *a: mx.sum(gated_delta_parallel(*a) * c)
            np.testing.assert_allclose(gated_delta_parallel(*args), gated_delta_ops(*args)[0], atol=2e-5)
            for x, y in zip(mx.grad(ref, argnums=(0, 1, 2, 3, 4))(*args), mx.grad(new, argnums=(0, 1, 2, 3, 4))(*args)):
                np.testing.assert_allclose(x, y, atol=2e-4, rtol=2e-3)

    def test_loss_matches_engine(self):
        model, moes = build()
        want = ce(engine_logits(model, TOKENS), TOKENS, 6)
        self.assertAlmostEqual(LoRATrainer(model, moes, 4).loss(TOKENS, 6), want, delta=3e-3)

    def test_gradients_match_finite_differences(self):
        model, moes = build()
        tr = LoRATrainer(model, moes, 4)
        base = {k: mx.random.normal(v.shape) * 0.02 if "lora_b" in k else v for k, v in tr.params.items()}
        tr.set_params(base)
        loss, grads = tr.loss_and_grads(TOKENS, 6)
        self.assertAlmostEqual(loss, tr.loss(TOKENS, 6), places=5)
        self.assertEqual(set(grads), set(base))
        self.assertEqual({k.split("/")[0] for k in grads}, {"3", "4", "6"})
        for layer in ("3/", "4/", "6/"):
            g = {k: v for k, v in grads.items() if k.startswith(layer)}
            n = grad_norm(g)
            self.assertGreater(n, 0)
            ends = []
            for s in (1, -1):
                tr.set_params({**base, **{k: base[k] + s * 0.01 / n * g[k] for k in g}})
                ends.append(tr.loss(TOKENS, 6))
            self.assertAlmostEqual((ends[0] - ends[1]) / (0.02 * n), 1.0, delta=0.05, msg=layer)

    def test_half_precision_model_is_trained_in_float32(self):
        model, moes = build()
        half = lambda v: v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
        model.update(tree_map(half, model.parameters()))
        h, inputs, _ = LoRATrainer(model, moes, 4)._forward(mx.array([TOKENS]))
        self.assertEqual({a.dtype for a in (h, *inputs.values())}, {mx.float32})

    def test_adapter_file_gives_the_trained_loss_and_decodes_like_prefill(self):
        model, moes = build()
        tr = LoRATrainer(model, moes, 4)
        params = {k: mx.random.normal(v.shape) * 0.1 if "lora_b" in k else v for k, v in tr.params.items()}
        before = tr.loss(TOKENS, 6)
        tr.set_params(params)
        want = tr.loss(TOKENS, 6)
        self.assertGreater(abs(want - before), 1e-3)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.safetensors"
            mx.save_safetensors(str(path), params, metadata={"rank": "4"})
            fresh, fresh_moes = build()
            attach_for_inference(fresh, fresh_moes, path)
        full = engine_logits(fresh, TOKENS)
        self.assertAlmostEqual(ce(full, TOKENS, 6), want, delta=3e-3)
        cache = fresh.make_cache()
        steps = [fresh(mx.array([TOKENS[:6]]), cache=cache)[:, -1]]
        for t in TOKENS[6:]:
            steps.append(fresh(mx.array([[t]]), cache=cache)[:, -1])
        np.testing.assert_allclose(mx.stack(steps, axis=1), full[:, 5:], atol=0.02)


if __name__ == "__main__":
    unittest.main(verbosity=2)
