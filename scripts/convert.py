#!/usr/bin/env python3
"""ONE-TIME Model Converter CLI: HuggingFace Safetensors OR GGUF MoE -> Custom N+1-bit SSD Packfile.

Defaults converted outputs under `models/convert/<model>-<bits>` (configurable via `--out-dir`).

Examples:
  # 1. Unsloth Qwen4-35B-A3B 4-bit GGUF -> Custom 4+1-bit (3.0 bpw) under models/convert/:
  python3 scripts/convert.py \
      --repo unsloth/Qwen4-35B-A3B-GGUF \
      --gguf-pattern UD-Q4_K_M \
      --bits 4p1 --delete-shards

  # 2. HuggingFace MLX Safetensors -> Custom 2+1 / 3+1 / 4+1 / 16+1-bit:
  python3 scripts/convert.py \
      --repo mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit \
      --bits 4p1 --delete-shards
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.converters import (
    ConvertConfig,
    EncoderRegistry,
    attach_mmproj_to_model,
    create_converter,
    resolve_convert_out_dir,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ONE-TIME converter: HF Safetensors OR GGUF MoE -> Custom N+1-bit SSD packfile (default: models/convert/)"
    )
    parser.add_argument("--repo", default="mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit", help="HuggingFace repo ID (safetensors or GGUF)")
    parser.add_argument("--gguf", default=None, help="Local .gguf file, directory of shards, or glob pattern")
    parser.add_argument("--gguf-pattern", default=None, help="Substring to select GGUF file(s) from a HF GGUF repo (e.g. UD-Q4_K_M)")
    parser.add_argument("--hf-config-repo", default=None, help="Optional HF repo for config.json/tokenizer when converting from GGUF")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: models/convert/<model>-<bits>)")
    parser.add_argument("--bits", default="4p1", choices=EncoderRegistry.choices(), help="N+1 design pattern (2p1, 3p1, 4p1, 16p1)")
    parser.add_argument("--lsb-rank", type=int, default=16, help="Context-driven dynamic LSB rank for --bits 3p1")
    parser.add_argument("--k-active", type=int, default=16, choices=[8, 16], help="Active True weights per 32 (16 = 50%% skip)")
    parser.add_argument("--max-layers", type=int, default=0, help="0 = all layers")
    parser.add_argument("--delete-shards", action="store_true", help="Delete downloaded HF shards right after encoding")
    parser.add_argument("--skip-dense", action="store_true", help="(GGUF mode) Only write the N+1-bit expert packfile")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--mmproj",
        default=None,
        help="(GGUF mode) Vision projector: local mmproj .gguf path, or a substring selecting it in --repo "
        "(e.g. BF16). Default: auto-detect when config.json declares vision_config.",
    )
    parser.add_argument("--no-mmproj", action="store_true", help="(GGUF mode) Do not export the vision tower")
    parser.add_argument(
        "--attach-mmproj-to",
        default=None,
        metavar="MODEL_DIR",
        help="Only add vision weights from --mmproj (a local file) to an already-converted model dir; no re-conversion",
    )
    args = parser.parse_args()

    if args.attach_mmproj_to:
        if not args.mmproj or not Path(args.mmproj).is_file():
            parser.error("--attach-mmproj-to needs --mmproj <local mmproj .gguf file>")
        attach_mmproj_to_model(args.attach_mmproj_to, args.mmproj)
        return

    cfg = ConvertConfig(
        bits=args.bits,
        k_active=args.k_active,
        lsb_rank=args.lsb_rank,
        max_layers=args.max_layers,
        workers=args.workers,
        delete_shards=args.delete_shards,
        skip_dense=args.skip_dense,
        repo=args.repo,
        gguf=args.gguf,
        gguf_pattern=args.gguf_pattern,
        hf_config_repo=args.hf_config_repo,
        mmproj=args.mmproj,
        no_mmproj=args.no_mmproj,
    )
    out_dir = resolve_convert_out_dir(args.out_dir, args.gguf or args.repo, args.bits)
    converter = create_converter(cfg)
    converter.convert(cfg, out_dir)
    print(f"\nNow chat anytime with:\n  python3 nplus1-moe/scripts/chat.py --model-dir {out_dir} --bits {args.bits}")


if __name__ == "__main__":
    main()
