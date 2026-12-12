"""Architecture-specific GGUF -> MLX dense weight mappers (Open/Closed + Liskov Substitution)."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .base import ConvertConfig, DenseMapper, fetch_hf_file


class Qwen4GGUFDenseMapper(DenseMapper):
    """Maps `qwen4exp` GGUF dense weights + IQ4_NL PLE shard into native `mlx-lm` `qwen4_moe` layout."""

    DEFAULT_HF_CONFIG_REPO = "Qwen/Qwen4-35B-A3B"

    def supports(self, arch: str) -> bool:
        return arch.lower() in ("qwen4exp", "qwen4_moe", "qwen4moe")

    def prepare_config(self, out_dir: Path, cfg: ConvertConfig) -> None:
        """Fetch config.json/tokenizer up front so the converter can read `vision_config` before export."""
        self._ensure_config_and_tokenizer(out_dir, cfg)

    def _ensure_config_and_tokenizer(self, out_dir: Path, cfg: ConvertConfig) -> None:
        src_repo = cfg.hf_config_repo or self.DEFAULT_HF_CONFIG_REPO
        files = (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        )
        for fname in files:
            dest = out_dir / fname
            if dest.exists():
                continue
            if not fetch_hf_file(src_repo, fname, dest):
                fetch_hf_file(src_repo, f"tokenizer-compat/{fname}", dest)

    def _link_or_copy_ple_gguf(self, reader: Any, out_dir: Path, delete_shards: bool) -> Path | None:
        ple_info = reader.tensors.get("per_layer_token_embd.weight")
        if ple_info is None:
            return None
        src = Path(ple_info.file_path).resolve()
        dst = out_dir / "ple_iq4nl.gguf"
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            return dst
        if dst.exists():
            dst.unlink()
        # Move/hardlink when deleting shards to avoid 11.5 GB duplicate disk usage; else copy/hardlink
        try:
            os.link(src, dst)
        except OSError:
            if delete_shards:
                shutil.move(str(src), str(dst))
            else:
                shutil.copy2(str(src), str(dst))
        print(f"  Zero-RAM GGUF PLE table ready: {dst} ({dst.stat().st_size / 1e9:.2f} GB, 0.00 GB RAM)")
        return dst

    def export_dense(
        self,
        reader: Any,
        out_dir: Path,
        cfg: ConvertConfig,
        gguf_paths: list[Path],
        extra_tensors: dict[str, Any] | None = None,
    ) -> Path | None:
        self._ensure_config_and_tokenizer(out_dir, cfg)
        self._link_or_copy_ple_gguf(reader, out_dir, cfg.delete_shards)

        # Detect MTP / nextn layer indices to skip
        nextn_layers = {
            int(m.group(1))
            for name in reader.tensors
            if (m := re.match(r"^blk\.(\d+)\.nextn\.", name))
        }

        def _bf16(arr: np.ndarray) -> mx.array:
            return mx.array(arr, dtype=mx.float32).astype(mx.bfloat16)

        def _f32(arr: np.ndarray) -> mx.array:
            return mx.array(arr, dtype=mx.float32)

        dense: dict[str, mx.array] = {}
        # Global tensors
        global_map = {
            "token_embd.weight": ("model.embed_tokens.weight", _bf16),
            "output.weight": ("lm_head.weight", _bf16),
            "output_hc_norm.weight": ("model.hyper_connection_mixer.hc_norm.weight", _bf16),
            "output_hc_down.weight": ("model.hyper_connection_mixer.input_mix_weight_down.weight", _bf16),
            "output_hc_up.weight": ("model.hyper_connection_mixer.input_mix_weight_up.weight", _bf16),
        }
        for g_name, (m_name, cast_fn) in global_map.items():
            if g_name in reader.tensors:
                dense[m_name] = cast_fn(reader.read_tensor(g_name))

        # Determine active main layers
        layer_ids = sorted({
            int(m.group(1))
            for name in reader.tensors
            if (m := re.match(r"^blk\.(\d+)\.", name)) and int(m.group(1)) not in nextn_layers
        })
        if cfg.max_layers > 0:
            layer_ids = layer_ids[: cfg.max_layers]

        # DeltaNet head layout in GGUF stores v_heads as (ratio, k_heads) while mlx_lm uses (k_heads, ratio)
        k_heads = int(reader.metadata.get("qwen4exp.ssm.group_count", 16))
        v_heads = int(reader.metadata.get("qwen4exp.ssm.time_step_rank", 32))
        ratio = max(1, v_heads // max(k_heads, 1))
        v_perm = np.arange(v_heads).reshape(ratio, k_heads).T.reshape(v_heads)
        v_head_dim = int(reader.metadata.get("qwen4exp.ssm.state_size", 128))
        k_dim = k_heads * v_head_dim  # 2048
        v_dim = v_heads * v_head_dim  # 4096

        for i in layer_ids:
            gp = f"blk.{i}."
            mp = f"model.layers.{i}."

            # Hyper-connections (attention + MLP)
            for g_hc, m_hc in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
                if f"{gp}{g_hc}_norm.weight" in reader.tensors:
                    dense[f"{mp}{m_hc}.hc_norm.weight"] = _bf16(reader.read_tensor(f"{gp}{g_hc}_norm.weight"))
                if f"{gp}{g_hc}_down_inject.weight" in reader.tensors:
                    dense[f"{mp}{m_hc}.input_mix_weight_down.weight"] = _bf16(reader.read_tensor(f"{gp}{g_hc}_down_inject.weight"))
                if f"{gp}{g_hc}_up.weight" in reader.tensors:
                    dense[f"{mp}{m_hc}.input_mix_weight_up.weight"] = _bf16(reader.read_tensor(f"{gp}{g_hc}_up.weight"))

            # MoE router + shared expert
            if f"{gp}ffn_gate_inp.weight" in reader.tensors:
                dense[f"{mp}mlp.gate.weight"] = _bf16(reader.read_tensor(f"{gp}ffn_gate_inp.weight"))
            if f"{gp}ffn_gate_inp_shexp.weight" in reader.tensors:
                w_sg = reader.read_tensor(f"{gp}ffn_gate_inp_shexp.weight").reshape(1, -1)
                dense[f"{mp}mlp.shared_expert_gate.weight"] = _bf16(w_sg)
            for proj in ("gate", "up", "down"):
                k = f"{gp}ffn_{proj}_shexp.weight"
                if k in reader.tensors:
                    dense[f"{mp}mlp.shared_expert.{proj}_proj.weight"] = _bf16(reader.read_tensor(k))

            # Linear attention (GatedDeltaNet) — un-permute llama.cpp (ratio, k_heads) -> mlx_lm (k_heads, ratio)
            if f"{gp}attn_qkv_gate.weight" in reader.tensors:
                qkv_z = reader.read_tensor(f"{gp}attn_qkv_gate.weight")  # (12288, 2048) -> [Q, K, V, Z]
                q_part = qkv_z[:k_dim]
                k_part = qkv_z[k_dim : 2 * k_dim]
                v_part = qkv_z[2 * k_dim : 2 * k_dim + v_dim].reshape(v_heads, v_head_dim, -1)[v_perm].reshape(v_dim, -1)
                z_part = qkv_z[2 * k_dim + v_dim :].reshape(v_heads, v_head_dim, -1)[v_perm].reshape(v_dim, -1)
                dense[f"{mp}linear_attn.in_proj_qkv.weight"] = _bf16(np.concatenate([q_part, k_part, v_part], axis=0))
                dense[f"{mp}linear_attn.in_proj_z.weight"] = _bf16(z_part)
            if f"{gp}ssm_beta_alpha.weight" in reader.tensors:
                ba = reader.read_tensor(f"{gp}ssm_beta_alpha.weight")  # (64, 2048) -> [beta:32, alpha:32]
                dense[f"{mp}linear_attn.in_proj_b.weight"] = _bf16(ba[:v_heads][v_perm])
                dense[f"{mp}linear_attn.in_proj_a.weight"] = _bf16(ba[v_heads:][v_perm])
            if f"{gp}ssm_a" in reader.tensors:
                ssm_a = reader.read_tensor(f"{gp}ssm_a")
                a_log = np.log(np.maximum(-ssm_a, 1e-12)) if float(np.max(ssm_a)) < 0.0 else ssm_a
                dense[f"{mp}linear_attn.A_log"] = _f32(a_log[v_perm])
            if f"{gp}ssm_dt.bias" in reader.tensors:
                dense[f"{mp}linear_attn.dt_bias"] = _bf16(reader.read_tensor(f"{gp}ssm_dt.bias")[v_perm])
            if f"{gp}ssm_conv1d.weight" in reader.tensors:
                c1d = reader.read_tensor(f"{gp}ssm_conv1d.weight")  # (8192, 4) -> [Q, K, V]
                c_q = c1d[:k_dim]
                c_k = c1d[k_dim : 2 * k_dim]
                c_v = c1d[2 * k_dim :].reshape(v_heads, v_head_dim, -1)[v_perm].reshape(v_dim, -1)
                c1d_fixed = np.concatenate([c_q, c_k, c_v], axis=0)
                if c1d_fixed.ndim == 2:
                    c1d_fixed = c1d_fixed[:, :, None]
                dense[f"{mp}linear_attn.conv1d.weight"] = _bf16(c1d_fixed)
            if f"{gp}ssm_norm.weight" in reader.tensors:
                dense[f"{mp}linear_attn.norm.weight"] = _bf16(reader.read_tensor(f"{gp}ssm_norm.weight"))
            if f"{gp}ssm_out.weight" in reader.tensors:
                so = reader.read_tensor(f"{gp}ssm_out.weight")  # (2048, 4096)
                so_fixed = so.reshape(so.shape[0], v_heads, v_head_dim)[:, v_perm, :].reshape(so.shape[0], v_dim)
                dense[f"{mp}linear_attn.out_proj.weight"] = _bf16(so_fixed)

            # Full attention + QSA Indexer
            for g_a, m_a in (
                ("attn_q.weight", "self_attn.q_proj.weight"),
                ("attn_k.weight", "self_attn.k_proj.weight"),
                ("attn_v.weight", "self_attn.v_proj.weight"),
                ("attn_output.weight", "self_attn.o_proj.weight"),
                ("attn_q_norm.weight", "self_attn.q_norm.weight"),
                ("attn_k_norm.weight", "self_attn.k_norm.weight"),
                ("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"),
                ("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight"),
            ):
                if f"{gp}{g_a}" in reader.tensors:
                    dense[f"{mp}{m_a}"] = _bf16(reader.read_tensor(f"{gp}{g_a}"))
            if f"{gp}indexer.q_proj.weight" in reader.tensors and f"{gp}indexer.k_proj.weight" in reader.tensors:
                iq = reader.read_tensor(f"{gp}indexer.q_proj.weight")
                ik = reader.read_tensor(f"{gp}indexer.k_proj.weight")
                dense[f"{mp}self_attn.indexer.index_qk_proj.weight"] = _bf16(np.concatenate([iq, ik], axis=0))

            # Per-Layer Embedding (PLE) projections & norms (huge n-gram table stays on SSD in ple_iq4nl.gguf!)
            for g_p, m_p in (
                ("ple_key.weight", "ple.key_proj.weight"),
                ("ple_value.weight", "ple.value_proj.weight"),
                ("ple_norm_key.weight", "ple.norm_key.weight"),
                ("ple_norm_query.weight", "ple.norm_query.weight"),
                ("ple_norm_conv.weight", "ple.norm_conv.weight"),
            ):
                if f"{gp}{g_p}" in reader.tensors:
                    dense[f"{mp}{m_p}"] = _bf16(reader.read_tensor(f"{gp}{g_p}"))
            if f"{gp}ple_conv1d.weight" in reader.tensors:
                pc = reader.read_tensor(f"{gp}ple_conv1d.weight")
                if pc.ndim == 2:
                    pc = pc[:, :, None]
                dense[f"{mp}ple.conv1d.weight"] = _bf16(pc)

        for k, v in (extra_tensors or {}).items():
            dense[k] = _bf16(v)

        dense_path = out_dir / "dense_weights.safetensors"
        mx.save_safetensors(str(dense_path), dense)
        print(f"  Qwen4 dense core exported: {dense_path} ({dense_path.stat().st_size / 1e9:.2f} GB, BF16)")
        return dense_path


class RawGGUFDenseMapper(DenseMapper):
    """Default fallback mapper preserving raw GGUF dense tensor names (e.g., DeepSeek-V4-Flash)."""

    def supports(self, arch: str) -> bool:
        return True

    def export_dense(
        self,
        reader: Any,
        out_dir: Path,
        cfg: ConvertConfig,
        gguf_paths: list[Path],
        extra_tensors: dict[str, Any] | None = None,
    ) -> Path | None:
        dense_path = out_dir / "dense_weights_gguf.safetensors"
        dense_tensors: dict[str, mx.array] = {}
        for name in reader.tensors:
            if (
                "_exps." in name
                or ".ffn_gate." in name
                or ".ffn_up." in name
                or ".ffn_down." in name
                or "per_layer_token_embd" in name
            ):
                continue
            arr = reader.read_tensor(name).astype(np.float16)
            dense_tensors[name] = mx.array(arr)
        for k, v in (extra_tensors or {}).items():
            dense_tensors[k] = mx.array(np.asarray(v, dtype=np.float32)).astype(mx.bfloat16)
        if dense_tensors:
            mx.save_safetensors(str(dense_path), dense_tensors)
            print(f"  Dense weights exported: {dense_path} ({dense_path.stat().st_size / 1e9:.2f} GB)")
            return dense_path
        return None


class DenseMapperRegistry:
    """Ordered registry of GGUF dense mappers (specialized mappers checked before raw fallback)."""

    _mappers: list[DenseMapper] = [
        Qwen4GGUFDenseMapper(),
    ]
    _fallback: DenseMapper = RawGGUFDenseMapper()

    @classmethod
    def register(cls, mapper: DenseMapper) -> None:
        cls._mappers.insert(0, mapper)

    @classmethod
    def resolve(cls, arch: str) -> DenseMapper:
        for mapper in cls._mappers:
            if mapper.supports(arch):
                return mapper
        return cls._fallback
