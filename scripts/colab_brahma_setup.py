#!/usr/bin/env python3
"""Prepare a Google Colab GPU runtime for Brahma-21L cognitive training.

1. Checks the NVIDIA GPU (L4 24 GB works; A100 is faster) and installs MLX with the CUDA backend.
2. Copies the checkpoint from Google Drive to the runtime's local disk. Training rewrites the
   44.7 GB `dense_weights.safetensors`, which is far too slow through the Drive mount.

Usage (Colab cell):  !python3 /content/nplus1-moe/scripts/colab_brahma_setup.py
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path

DRIVE_MODEL_DIR = Path("/content/drive/MyDrive/models/convert/qwen4-35b-16p1-Brahma21L-CogChunk-7E")
LOCAL_MODEL_DIR = Path("/content/brahma21l")
DELTA_PATH = Path("/content/drive/MyDrive/nplus1_colab/brahma_openthoughts/latest_delta.safetensors")
REQUIRED = ("config.json", "dense_weights.safetensors", "experts_16p1bit_k16.bin", "experts_escaped_16p1bit_k16.bin")
MLX_LM = "git+https://github.com/ml-explore/mlx-lm.git@9e1accb772d078c8702a5173b0ba4dfc3d50d030"
MIN_GPU_GB = 16  # dense core ~3.2 GB (8-bit) + expert slab sized to the GPU by colab_brahma_train.py


def check_gpu() -> None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        sys.exit("No NVIDIA GPU. Runtime > Change runtime type > A100 GPU, then rerun.")
    name, mem_mb = (s.strip() for s in out.splitlines()[0].split(","))
    gb = int(mem_mb) / 1024
    print(f"GPU: {name} ({gb:.0f} GB)", flush=True)
    if gb < MIN_GPU_GB:
        sys.exit(f"{name} has {gb:.0f} GB; Brahma-21L needs >= {MIN_GPU_GB} GB. Switch the runtime to an L4 or A100.")


def install_mlx_cuda() -> None:
    req = ["mlx[cuda13]", "numpy", "safetensors"]
    if importlib.util.find_spec("mlx_lm") is None:
        req.append(MLX_LM)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *req], check=True)
    probe = "import mlx.core as mx; assert mx.cuda.is_available(), 'MLX CUDA unavailable'; a = mx.ones((64, 64)); mx.eval(a @ a); print('MLX', mx.__version__, mx.default_device())"
    subprocess.run([sys.executable, "-c", probe], check=True)


def stage_checkpoint(src: Path, dst: Path) -> None:
    missing = [f for f in REQUIRED if not (src / f).is_file()]
    if missing:
        sys.exit(f"Checkpoint incomplete in {src}: missing {missing}")
    files = sorted(p for p in src.iterdir() if p.is_file())
    dst.mkdir(parents=True, exist_ok=True)
    todo = [p for p in files if not _same(p, dst / p.name)]
    need = sum(p.stat().st_size for p in todo)
    dense = (src / "dense_weights.safetensors").stat().st_size
    free = shutil.disk_usage(dst).free
    if free < need + dense + 5 * 1024**3:  # training writes a temporary second copy of dense_weights
        sys.exit(f"Local disk too small: {free / 1024**3:.0f} GB free, need {(need + dense) / 1024**3 + 5:.0f} GB")
    if any(p.name == "dense_weights.safetensors" for p in todo):
        # A fresh base copy has no trained tensors, so apply_delta() must patch it again.
        (dst / ".applied_delta.txt").unlink(missing_ok=True)
    for p in todo:
        t0 = time.perf_counter()
        shutil.copy2(p, dst / p.name)  # keep mtime so training resume keys survive a runtime reset
        size = p.stat().st_size
        if size > 100 * 1024**2:
            print(f"  copied {p.name}: {size / 1024**3:.1f} GB in {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"Checkpoint on local disk: {dst} ({len(files)} files, {len(todo)} copied)", flush=True)


def _same(a: Path, b: Path) -> bool:
    if not b.is_file():
        return False
    sa, sb = a.stat(), b.stat()
    return sa.st_size == sb.st_size and int(sa.st_mtime) == int(sb.st_mtime)


def apply_delta(delta_path: Path, local_model_dir: Path) -> None:
    if not delta_path.is_file():
        return
    marker = local_model_dir / ".applied_delta.txt"
    sig = f"{delta_path.stat().st_size}:{int(delta_path.stat().st_mtime)}"
    if marker.is_file() and marker.read_text().strip() == sig:
        print(f"Delta already applied ({delta_path.name}); skipping patch.", flush=True)
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mlx.core as mx
    from nplus1_moe.pillar_compressor import _patch_safetensors_streaming
    t0 = time.perf_counter()
    updates = mx.load(str(delta_path))
    dense = local_model_dir / "dense_weights.safetensors"
    print(f"Applying {len(updates)} trained tensors from {delta_path.name} -> {dense.name}...", flush=True)
    _patch_safetensors_streaming(dense, dense, updates)
    marker.write_text(sig)
    print(f"  patched {len(updates)} tensors in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive-model-dir", type=Path, default=DRIVE_MODEL_DIR)
    ap.add_argument("--local-model-dir", type=Path, default=LOCAL_MODEL_DIR)
    ap.add_argument("--delta-path", type=Path, default=DELTA_PATH)
    args = ap.parse_args()
    check_gpu()
    install_mlx_cuda()
    stage_checkpoint(args.drive_model_dir, args.local_model_dir)
    apply_delta(args.delta_path, args.local_model_dir)
    print("[OK] Ready. Run B1 (OpenThoughts dataset), then B2 (start training).", flush=True)


if __name__ == "__main__":
    main()
