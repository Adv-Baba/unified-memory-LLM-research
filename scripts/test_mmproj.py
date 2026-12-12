#!/usr/bin/env python3
"""Fast (no model download) test: GGUF mmproj vision tower -> HF `model.visual.*` names in dense_weights.

Covers the llama.cpp -> HF tensor-name mapping, the patch-embed temporal re-stack, split q/k/v fusion,
the streaming safetensors append used for already-converted models, and a tiny end-to-end GGUF
conversion that the app's `vision_detect` then reports as `has_vision: true`.
Runs as a script or under pytest.
"""

from __future__ import annotations

import json
import re
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))  # repo root, for backend.core.vision_detect

from nplus1_moe.converters import ConvertConfig, EncoderRegistry, GGUFModelConverter  # noqa: E402
from nplus1_moe.converters.vision_mappers import (  # noqa: E402
    QwenVLMergerMapper,
    append_tensors_to_safetensors,
    attach_mmproj_to_model,
    export_mmproj_vision,
    pick_mmproj_file,
)

# Tiny Qwen-VL-style tower
VC = {
    "depth": 2,
    "hidden_size": 8,
    "intermediate_size": 12,
    "out_hidden_size": 6,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "patch_size": 4,
    "in_channels": 3,
    "num_position_embeddings": 16,
}

# The 21 per-name patterns the safetensors path writes for Qwen4 (see models/convert/qwen4-35b-16p1).
EXPECTED_PATTERNS = {
    *(f"model.visual.blocks.N.{p}.{k}" for p in ("attn.proj", "attn.qkv", "mlp.linear_fc1", "mlp.linear_fc2", "norm1", "norm2") for k in ("weight", "bias")),
    *(f"model.visual.merger.{p}.{k}" for p in ("linear_fc1", "linear_fc2", "norm") for k in ("weight", "bias")),
    "model.visual.patch_embed.proj.weight",
    "model.visual.patch_embed.proj.bias",
    "model.visual.pos_embed.weight",
}


def _write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def write_f32_gguf(path: Path, kv: dict[str, str], tensors: dict[str, np.ndarray]) -> None:
    """Minimal GGUF v3 writer: string KVs + F32 tensors (numpy shape = reversed GGUF dims)."""
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, v in kv.items():
        _write_str(buf, k)
        buf.extend(struct.pack("<I", 8))
        _write_str(buf, v)
    data = bytearray()
    for name, arr in tensors.items():
        while len(data) % 32:
            data.append(0)
        off = len(data)
        data.extend(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        _write_str(buf, name)
        buf.extend(struct.pack("<I", arr.ndim))
        for d in reversed(arr.shape):
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", 0, off))
    while len(buf) % 32:
        buf.append(0)
    buf.extend(data)
    path.write_bytes(buf)


def make_mmproj(split_qkv: bool = False, seed: int = 0) -> dict[str, np.ndarray]:
    """llama.cpp-named mmproj tensors (as convert_hf_to_gguf emits for Qwen-VL towers)."""
    rng = np.random.default_rng(seed)
    h, i, o, p = VC["hidden_size"], VC["intermediate_size"], VC["out_hidden_size"], VC["patch_size"]
    m = h * VC["spatial_merge_size"] ** 2
    r = lambda *s: rng.normal(0, 1, s).astype(np.float32)  # noqa: E731
    t: dict[str, np.ndarray] = {
        "v.patch_embd.weight": r(h, 3, p, p),
        "v.patch_embd.weight.1": r(h, 3, p, p),
        "v.patch_embd.bias": r(h),
        "v.position_embd.weight": r(VC["num_position_embeddings"], h),
        "v.post_ln.weight": r(h),
        "v.post_ln.bias": r(h),
        "mm.0.weight": r(m, m),
        "mm.0.bias": r(m),
        "mm.2.weight": r(o, m),
        "mm.2.bias": r(o),
    }
    for b in range(VC["depth"]):
        g = f"v.blk.{b}."
        if split_qkv:
            for x in "qkv":
                t[f"{g}attn_{x}.weight"] = r(h, h)
                t[f"{g}attn_{x}.bias"] = r(h)
        else:
            t[f"{g}attn_qkv.weight"] = r(3 * h, h)
            t[f"{g}attn_qkv.bias"] = r(3 * h)
        t[f"{g}attn_out.weight"] = r(h, h)
        t[f"{g}attn_out.bias"] = r(h)
        for ln in ("ln1", "ln2"):
            t[f"{g}{ln}.weight"] = r(h)
            t[f"{g}{ln}.bias"] = r(h)
        t[f"{g}ffn_up.weight"] = r(i, h)
        t[f"{g}ffn_up.bias"] = r(i)
        t[f"{g}ffn_down.weight"] = r(h, i)
        t[f"{g}ffn_down.bias"] = r(h)
    return t


MMPROJ_KV = {"general.architecture": "clip", "clip.projector_type": "qwen3vl_merger"}


def _pattern(k: str) -> str:
    return re.sub(r"\.\d+\.", ".N.", k)


def test_name_mapping_pure():
    m = QwenVLMergerMapper.map_name
    assert m("v.blk.26.attn_qkv.weight") == "model.visual.blocks.26.attn.qkv.weight"
    assert m("v.blk.0.attn_out.bias") == "model.visual.blocks.0.attn.proj.bias"
    assert m("v.blk.3.ln1.weight") == "model.visual.blocks.3.norm1.weight"
    assert m("v.blk.3.ln2.bias") == "model.visual.blocks.3.norm2.bias"
    assert m("v.blk.1.ffn_up.weight") == "model.visual.blocks.1.mlp.linear_fc1.weight"
    assert m("v.blk.1.ffn_down.bias") == "model.visual.blocks.1.mlp.linear_fc2.bias"
    assert m("v.post_ln.weight") == "model.visual.merger.norm.weight"
    assert m("mm.0.weight") == "model.visual.merger.linear_fc1.weight"
    assert m("mm.2.bias") == "model.visual.merger.linear_fc2.bias"
    assert m("v.position_embd.weight") == "model.visual.pos_embed.weight"
    assert m("v.patch_embd.bias") == "model.visual.patch_embed.proj.bias"
    assert m("v.deepstack.1.fc2.weight") == "model.visual.deepstack_merger_list.1.linear_fc2.weight"
    assert m("v.patch_embd.weight") is None  # needs the temporal re-stack
    assert m("v.blk.0.attn_q.weight") is None  # needs q/k/v fusion
    assert m("blk.0.attn_q.weight") is None  # text tensors are not vision


def test_pick_mmproj_file():
    files = ["Qwen4-UD-Q4_K_M-00001-of-00002.gguf", "mmproj-F32.gguf", "mmproj-F16.gguf", "mmproj-BF16.gguf"]
    assert pick_mmproj_file(files) == "mmproj-BF16.gguf"
    assert pick_mmproj_file(files, "F32") == "mmproj-F32.gguf"
    assert pick_mmproj_file(files[:1]) is None


def test_mmproj_export_names_and_shapes(split_qkv: bool = False):
    with tempfile.TemporaryDirectory() as td:
        src = make_mmproj(split_qkv=split_qkv)
        path = Path(td) / "mmproj-F32.gguf"
        write_f32_gguf(path, MMPROJ_KV, src)
        out = export_mmproj_vision(path, VC)

    assert {_pattern(k) for k in out} == EXPECTED_PATTERNS
    assert len(out) == VC["depth"] * 12 + 9
    h, p = VC["hidden_size"], VC["patch_size"]
    pe = out["model.visual.patch_embed.proj.weight"]
    assert pe.shape == (h, 3, 2, p, p)  # PyTorch Conv3d layout, as in the HF / 16p1 checkpoint
    np.testing.assert_array_equal(pe[:, :, 0], src["v.patch_embd.weight"])
    np.testing.assert_array_equal(pe[:, :, 1], src["v.patch_embd.weight.1"])
    qkv = out["model.visual.blocks.1.attn.qkv.weight"]
    assert qkv.shape == (3 * h, h)
    if split_qkv:
        np.testing.assert_array_equal(qkv[h : 2 * h], src["v.blk.1.attn_k.weight"])
    else:
        np.testing.assert_array_equal(qkv, src["v.blk.1.attn_qkv.weight"])
    np.testing.assert_array_equal(out["model.visual.merger.linear_fc1.weight"], src["mm.0.weight"])


def test_mmproj_split_qkv():
    test_mmproj_export_names_and_shapes(split_qkv=True)


def test_expected_patterns_match_reference_model():
    """When the real safetensors-converted Qwen4 model is on disk, its vision names must match ours."""
    ref = ROOT.parent / "models/convert/qwen4-35b-16p1/dense_weights.safetensors"
    if not ref.exists():
        print("  (skip: reference model not present)")
        return
    with open(ref, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        keys = [k for k in json.loads(f.read(n)) if k.startswith("model.visual.")]
    assert {_pattern(k) for k in keys} == EXPECTED_PATTERNS


def _fake_hf_files(out_dir: Path, with_vision: bool = True) -> None:
    cfg = {"model_type": "qwen4_moe", "text_config": {}}
    if with_vision:
        cfg["vision_config"] = VC
    (out_dir / "config.json").write_text(json.dumps(cfg))
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
              "preprocessor_config.json", "video_preprocessor_config.json"):
        (out_dir / f).write_text("{}")


def _tiny_text_gguf(path: Path) -> None:
    rng = np.random.default_rng(1)
    e, d, f = 2, 32, 32
    write_f32_gguf(
        path,
        {"general.architecture": "qwen4exp"},
        {
            "blk.0.ffn_gate_exps.weight": rng.normal(0, 0.1, (e, f, d)).astype(np.float32),
            "blk.0.ffn_up_exps.weight": rng.normal(0, 0.1, (e, f, d)).astype(np.float32),
            "blk.0.ffn_down_exps.weight": rng.normal(0, 0.1, (e, d, f)).astype(np.float32),
            "blk.0.ffn_gate_inp.weight": rng.normal(0, 0.1, (e, d)).astype(np.float32),
        },
    )


def test_gguf_conversion_exports_vision_tower():
    import mlx.core as mx
    from backend.core.vision_detect import has_vision_weights

    with tempfile.TemporaryDirectory() as td:
        src_dir = Path(td) / "src"
        src_dir.mkdir()
        _tiny_text_gguf(src_dir / "tiny-Q4.gguf")
        src = make_mmproj()
        write_f32_gguf(src_dir / "mmproj-F32.gguf", MMPROJ_KV, src)  # beside the shards: auto-detected
        out_dir = Path(td) / "out"
        out_dir.mkdir()
        _fake_hf_files(out_dir)

        cfg = ConvertConfig(bits="4p1", gguf=str(src_dir), workers=1)
        conv = GGUFModelConverter(EncoderRegistry.get("4p1"))
        paths, _ = conv._resolve_gguf_paths(cfg)
        assert [p.name for p in paths] == ["tiny-Q4.gguf"], "mmproj must not be treated as a text shard"
        conv.convert(cfg, out_dir)

        w = mx.load(str(out_dir / "dense_weights.safetensors"))
        vis = {k for k in w if k.startswith("model.visual.")}
        assert {_pattern(k) for k in vis} == EXPECTED_PATTERNS
        assert w["model.visual.patch_embed.proj.weight"].dtype == mx.bfloat16
        got = np.array(w["model.visual.blocks.0.attn.qkv.weight"].astype(mx.float32))
        np.testing.assert_allclose(got, src["v.blk.0.attn_qkv.weight"], rtol=1e-2, atol=1e-2)
        assert "model.layers.0.mlp.gate.weight" in w  # text dense core still exported
        assert has_vision_weights(out_dir), "vision_detect should report has_vision=true"

        # --no-mmproj leaves vision out (and vision_detect says so)
        out2 = Path(td) / "out2"
        out2.mkdir()
        _fake_hf_files(out2)
        GGUFModelConverter(EncoderRegistry.get("4p1")).convert(
            ConvertConfig(bits="4p1", gguf=str(src_dir), workers=1, no_mmproj=True), out2
        )
        assert not has_vision_weights(out2)


def test_attach_to_existing_model():
    import mlx.core as mx
    from backend.core.vision_detect import has_vision_weights

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _fake_hf_files(d)
        base = {"model.embed_tokens.weight": mx.arange(12, dtype=mx.float32).reshape(3, 4).astype(mx.bfloat16),
                "lm_head.weight": mx.ones((2, 4), dtype=mx.float32)}
        mx.save_safetensors(str(d / "dense_weights.safetensors"), base)
        assert not has_vision_weights(d)

        mm = d / "mmproj-F32.gguf"
        write_f32_gguf(mm, MMPROJ_KV, make_mmproj())
        n = attach_mmproj_to_model(d, mm)
        assert n == VC["depth"] * 12 + 9

        w = mx.load(str(d / "dense_weights.safetensors"))
        assert mx.array_equal(w["model.embed_tokens.weight"], base["model.embed_tokens.weight"]).item()
        assert mx.array_equal(w["lm_head.weight"], base["lm_head.weight"]).item()
        assert {_pattern(k) for k in w if k.startswith("model.visual.")} == EXPECTED_PATTERNS
        assert has_vision_weights(d)
        try:
            attach_mmproj_to_model(d, mm)
            raise AssertionError("second attach should be refused")
        except ValueError:
            pass

        # BF16 rounding of the streaming writer matches MLX's cast
        x = np.random.default_rng(3).normal(0, 1, (5, 7)).astype(np.float32)
        p = d / "rt.safetensors"
        mx.save_safetensors(str(p), {"a": mx.zeros((1,))})
        append_tensors_to_safetensors(p, {"b": x})
        assert mx.array_equal(mx.load(str(p))["b"], mx.array(x).astype(mx.bfloat16)).item()


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  {t.__name__}: ok")
    print(f"GGUF mmproj -> HF vision-tower export ({len(tests)} tests) -> PASS")


if __name__ == "__main__":
    main()
