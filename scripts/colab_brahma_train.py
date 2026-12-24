#!/usr/bin/env python3
"""Run Brahma-21L OpenThoughts P0/P1 cognitive training on a Colab GPU, detached from the notebook.

Resumes from the Mac checkpoint progress (P0 + first 5 P1 batches already done) by skipping any
batch with a `.done` marker in Drive STATE_DIR. After each 2,048-prompt batch finishes, saves a
compact (~160 MB) trained-tensor delta to Drive (`latest_delta.safetensors`) + `.done` marker so
progress is preserved in seconds even if Colab disconnects.

Each 2,048-prompt batch is sampled: by default the first 320 of its shuffled prompts are used, each
capped at 1,024 tokens (first and last 512). Override with --prompts-per-batch / --max-seq-len
(2048 and 0 train on every token). A `.done` marker means the batch was sampled, not fully read.

Usage (Colab cells):
    !python3 /content/nplus1-moe/scripts/colab_brahma_train.py start
    !python3 /content/nplus1-moe/scripts/colab_brahma_train.py status --follow
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL_DIR = Path("/content/brahma21l")
DRIVE_MODEL_DIR = Path("/content/drive/MyDrive/models/convert/qwen4-35b-16p1-Brahma21L-CogChunk-7E")
STATE_DIR = Path("/content/drive/MyDrive/nplus1_colab/brahma_openthoughts")
DATA_DIR = ROOT / "data/openthoughts"
PID_FILE = Path("/content/brahma_train.pid")
BATCH_SIZE = 2048


def _gpu_gb() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return int(out.splitlines()[0].strip()) / 1024


def _running() -> int | None:
    try:
        pid = int(PID_FILE.read_text())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _build_plan(data_dir: Path) -> list[tuple[str, int, int, Path, float]]:
    manifest = data_dir / "manifest.json"
    if not manifest.is_file():
        sys.exit(f"Missing {manifest}: run B1 (OpenThoughts dataset) first.")
    counts = json.loads(manifest.read_text())["counts"]
    plan: list[tuple[str, int, int, Path, float]] = []
    for pillar in ("P0", "P1"):
        total = counts[pillar + "_train"]
        source = data_dir / f"{pillar}_train.jsonl"
        if not source.is_file():
            sys.exit(f"Missing {source}: run B1 first.")
        for start in range(0, total, BATCH_SIZE):
            size = min(BATCH_SIZE, total - start)
            plan.append((pillar, start, size, source, size / total))
    return plan


def _save_delta(dense_path: Path, out_path: Path, meta: dict[str, str]) -> int:
    """Extract only trained Brahma/router tensors (~160 MB) into a bit-exact safetensors delta."""
    with open(dense_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_off = 8 + hlen
        keys = [k for k in hdr if k != "__metadata__" and (k.startswith("brahma.subtle_controller.") or k.endswith(".mlp.gate.weight"))]
        out_hdr: dict[str, object] = {"__metadata__": meta}
        chunks: list[bytes] = []
        offset = 0
        for k in keys:
            info = hdr[k]
            s, e = info["data_offsets"]
            f.seek(data_off + s)
            blob = f.read(e - s)
            out_hdr[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + len(blob)]}
            chunks.append(blob)
            offset += len(blob)
    tmp = out_path.with_suffix(".tmp.safetensors")
    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    tmp.replace(out_path)
    return len(chunks)


def _saved_step(cache: Path) -> int:
    """Last training step saved for this batch (0 if none), read from the newest progress file."""
    files = [p for p in cache.glob("*.safetensors") if not p.name.endswith(".tmp.safetensors")]
    if not files:
        return 0
    with open(max(files, key=lambda p: p.stat().st_mtime), "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        return int(json.loads(f.read(hlen))["__metadata__"]["step"])


def run(args: argparse.Namespace) -> None:
    """Train each unfinished OpenThoughts batch in order, saving delta + .done to Drive after each."""
    gpu_gb = _gpu_gb()
    slabs = [max(4.0, min(60.0, gpu_gb - extra)) for extra in (10.5, 14.0, 18.0)]
    plan = _build_plan(args.data_dir)
    (STATE_DIR / "capture").mkdir(parents=True, exist_ok=True)
    for pillar, start, size, source, fraction in plan:
        name = f"{pillar}_{start:06d}"
        done = STATE_DIR / f"{name}.done"
        if done.is_file():
            continue
        steps = 120 if pillar == "P0" else 40
        router_nudge = 0.015 * fraction
        count = min(size, args.prompts_per_batch)
        cache = STATE_DIR / "capture" / name
        cache.mkdir(parents=True, exist_ok=True)
        # MLX CUDA sometimes segfaults at random inside mx.eval. The trainer saves every step, so restart
        # it for as long as it moves forward; give up after 3 failures in a row with no new step.
        stuck, step = 0, _saved_step(cache)
        while True:
            max_um_gb = slabs[stuck]
            _log(f"{name}: {count}/{size} prompts, max {args.max_seq_len or 'all'} tokens each, {steps} steps, GPU {gpu_gb:.0f} GB, slab {max_um_gb:.1f} GB")
            rc = subprocess.run([
                sys.executable, "-u", str(ROOT / "scripts/train_cognitive_pillar.py"),
                "--model-dir", str(args.local_model_dir), "--pillar", pillar,
                "--prompts-file", str(source),
                "--start", str(start), "--count", str(count),
                "--capture-dir", str(cache),
                "--max-seq-len", str(args.max_seq_len), "--max-tokens-per-prompt", "0",
                "--window", str(args.window),
                "--steps", str(steps), "--lr", "2e-4",
                "--router-nudge", str(router_nudge),
                "--max-um-gb", f"{max_um_gb:.1f}",
            ]).returncode
            if rc == 0:
                break
            now = _saved_step(cache)
            stuck = 0 if now > step else stuck + 1
            step = now
            _log(f"{name}: trainer exited with {rc} at step {step}/{steps} (failures without progress: {stuck}/{len(slabs)})")
            if stuck == len(slabs):
                sys.exit(f"{name} failed {len(slabs)} times without progress; see the log above")
        summary = json.loads((args.local_model_dir / f"cognitive_train_{pillar}.json").read_text())
        delta_out = STATE_DIR / "latest_delta.safetensors"
        n_tensors = _save_delta(
            args.local_model_dir / "dense_weights.safetensors",
            delta_out,
            {"last_batch": name, "saved": time.strftime("%Y-%m-%d %H:%M:%S")},
        )
        shutil.copy2(args.local_model_dir / f"cognitive_train_{pillar}.json", STATE_DIR / f"cognitive_train_{pillar}.json")
        done.write_text(json.dumps(summary, indent=2))
        if cache.exists():
            shutil.rmtree(cache)
        _log(f"[SAVED] {name} -> {delta_out.name} ({n_tensors} tensors) | loss {summary['initial_loss']:.5f} -> {summary['final_loss']:.5f}")
    _log("[ALL DONE] All OpenThoughts P0 and P1 batches trained and saved to Drive")


def start(args: argparse.Namespace) -> None:
    pid = _running()
    if pid:
        sys.exit(f"Training already running (pid {pid}). Watch it with: status --follow")
    plan = _build_plan(args.data_dir)
    if not (args.local_model_dir / "dense_weights.safetensors").is_file():
        sys.exit(f"No checkpoint in {args.local_model_dir}: run B0 (colab_brahma_setup.py) first.")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    done_count = sum(1 for p, s, *_ in plan if (STATE_DIR / f"{p}_{s:06d}.done").is_file())
    log = open(STATE_DIR / "train.log", "a")
    proc = subprocess.Popen(
        [sys.executable, "-u", __file__, "run",
         "--local-model-dir", str(args.local_model_dir),
         "--drive-model-dir", str(args.drive_model_dir),
         "--data-dir", str(args.data_dir),
         "--prompts-per-batch", str(args.prompts_per_batch),
         "--max-seq-len", str(args.max_seq_len),
         "--window", str(args.window)],
        stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True,
    )
    PID_FILE.write_text(str(proc.pid))
    print(f"Started detached OpenThoughts training (pid {proc.pid}) | {done_count}/{len(plan)} batches already done.")
    print(f"Log: {STATE_DIR / 'train.log'}")
    print("Watch it (and keep Colab awake) with the status cell; interrupting the status cell is safe.")


def status(args: argparse.Namespace) -> None:
    log = STATE_DIR / "train.log"
    while True:
        done_files = sorted(p.stem for p in STATE_DIR.glob("P*_*.done")) if STATE_DIR.is_dir() else []
        pid = _running()
        state = f"running (pid {pid})" if pid else "not running"
        print(f"\n=== {time.strftime('%H:%M:%S')} | {state} | done: {len(done_files)}/52 ({done_files[-1] if done_files else 'none'}) ===", flush=True)
        if log.is_file():
            lines = log.read_text(errors="replace").splitlines()
            print("\n".join(lines[-(8 if args.follow else 30):]), flush=True)
        if not args.follow or not pid:
            return
        time.sleep(60)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("start", "status", "run"))
    ap.add_argument("--follow", action="store_true", help="status: refresh every minute until training stops")
    ap.add_argument("--local-model-dir", type=Path, default=LOCAL_MODEL_DIR)
    ap.add_argument("--drive-model-dir", type=Path, default=DRIVE_MODEL_DIR)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--prompts-per-batch", type=int, default=320, help=f"prompts used from each batch (1-{BATCH_SIZE})")
    ap.add_argument("--max-seq-len", type=int, default=1024, help="tokens kept per prompt, half from each end (0 = all)")
    ap.add_argument("--window", type=int, default=1024, help="tokens per forward/backward pass")
    args = ap.parse_args()
    if not 1 <= args.prompts_per_batch <= BATCH_SIZE or args.max_seq_len < 0 or args.window < 1:
        ap.error("Need 1 <= --prompts-per-batch <= 2048, --max-seq-len >= 0 and --window >= 1")
    {"start": start, "status": status, "run": run}[args.command](args)


if __name__ == "__main__":
    main()
