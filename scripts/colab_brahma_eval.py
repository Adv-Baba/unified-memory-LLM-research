#!/usr/bin/env python3
"""Score the trained Brahma-21L on the 110 P1 questions (50 GSM8K, 30 HumanEval, 30 MBPP) on a Colab GPU.

Same items, generation and scoring as mac_eval4/ceiling_p1.py, so scores compare with its results.
Answers are cached on Drive one by one: a crash or a lost session loses only the current question.
Model-written programs run as the unprivileged `nobody` user in an empty temp folder.

Usage (Colab cell):
    !python3 /content/nplus1-moe/scripts/colab_brahma_eval.py start
    !python3 /content/nplus1-moe/scripts/colab_brahma_eval.py status --follow

Add --before to both commands to test the checkpoint from before OpenThoughts training instead.
Add --adapter FILE to test a colab_brahma_sft.py adapter, or --no-controller to test without the Brahma
controller. --every 4 asks only every 4th question (a quick look, not a final score).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path("/content/brahma21l")
DRIVE = Path("/content/drive/MyDrive/nplus1_colab")
DELTA = DRIVE / "brahma_openthoughts/latest_delta.safetensors"
OUT_DIR = DRIVE / "brahma_eval"
ITEMS = OUT_DIR / "eval_items.json"
PID_FILE = Path("/content/brahma_eval.pid")
BEFORE_SRC = Path("/content/drive/MyDrive/models/convert/qwen4-35b-16p1-Brahma21L-CogChunk-7E")
BEFORE_DIR = Path("/content/brahma21l_before")
BEFORE_NAME = "before_openthoughts"
BEFORE_FINGERPRINT = "256c1a86188c9afd"  # trainable tensors of the Mac checkpoint saved 2026-12-19 02:53
NOBODY = 65534
MAX_STUCK = 3


def _header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def check_trained(model_dir: Path, delta: Path) -> str:
    """Stop unless every trained tensor saved on Drive is byte-identical in the local checkpoint."""
    dense = model_dir / "dense_weights.safetensors"
    dh, doff = _header(delta)
    mh, moff = _header(dense)
    names = [k for k in dh if k != "__metadata__"]
    with open(delta, "rb") as fd, open(dense, "rb") as fm:
        for k in names:
            (a, b), (c, d) = dh[k]["data_offsets"], mh[k]["data_offsets"]
            fd.seek(doff + a)
            fm.seek(moff + c)
            if fd.read(b - a) != fm.read(d - c):
                sys.exit(f"Local checkpoint does not hold the trained weights ({k} differs from {delta.name})")
    batch = dh["__metadata__"]["last_batch"]
    print(f"[OK] local checkpoint holds all {len(names)} trained tensors from {batch}", flush=True)
    return batch


def fingerprint(dense: Path) -> str:
    """Hash of every tensor that cognitive training can change."""
    hdr, off = _header(dense)
    out = {}
    with open(dense, "rb") as f:
        for k, v in hdr.items():
            if k.startswith("brahma.subtle_controller.") or k.endswith(".mlp.gate.weight"):
                a, b = v["data_offsets"]
                f.seek(off + a)
                out[k] = hashlib.sha256(f.read(b - a)).hexdigest()
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]


def prepare_before(src: Path, trained_dir: Path, dst: Path) -> str:
    """Pre-training dense weights from Drive in their own folder; experts are linked (training never changes them)."""
    dst.mkdir(exist_ok=True)
    for p in src.iterdir():
        local, link = trained_dir / p.name, dst / p.name
        if p.name == "dense_weights.safetensors" or not p.is_file() or link.exists():
            continue
        if p.name.startswith("experts_"):
            if local.stat().st_size != p.stat().st_size:
                sys.exit(f"{local} does not match Drive")
            link.symlink_to(local)
        else:
            shutil.copy2(p, link)
    a, b = src / "dense_weights.safetensors", dst / "dense_weights.safetensors"
    if not b.is_file():
        print("copying the before-training weights from Drive (48 GB)...", flush=True)
        t0, tmp = time.perf_counter(), dst / "dense_weights.partial"
        shutil.copy2(a, tmp)
        tmp.replace(b)
        print(f"copied in {time.perf_counter() - t0:.0f}s", flush=True)
    if b.stat().st_size != a.stat().st_size or fingerprint(b) != BEFORE_FINGERPRINT:
        sys.exit("These are not the before-training weights; not testing")
    print(f"[OK] before-training weights confirmed ({BEFORE_FINGERPRINT})", flush=True)
    return BEFORE_NAME


def _limits() -> None:
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CPU, (12, 12))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_program(prog: str, timeout: int = 10) -> bool:
    """Run model-written code without root rights, so it cannot touch Drive, the model or this process."""
    if os.geteuid() != 0:
        raise RuntimeError("needs root to drop to the nobody user")
    with tempfile.TemporaryDirectory(prefix="p1ext_") as tmp:
        os.chown(tmp, NOBODY, NOBODY)
        p = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", prog], cwd=tmp, env={"PATH": "/usr/bin:/bin"},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            user=NOBODY, group=NOBODY, extra_groups=[], start_new_session=True, preexec_fn=_limits,
        )
        try:
            return p.wait(timeout) == 0
        except subprocess.TimeoutExpired:
            return False
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()


def check_sandbox(model_dir: Path) -> None:
    if not run_program("assert 1 + 1 == 2") or run_program("assert False"):
        sys.exit("Test-program runner is broken; not scoring")
    for path in (OUT_DIR, model_dir):
        if run_program(f"open({str(path / 'sandbox_probe')!r}, 'w').write('x')"):
            (path / "sandbox_probe").unlink(missing_ok=True)
            sys.exit(f"Test programs can write to {path}; not scoring")
    print("[OK] test programs run as nobody and cannot write to Drive or the model", flush=True)


def score(it: dict, ans: str) -> bool:
    """Same rules as mac_eval4/ceiling_p1.py."""
    from nplus1_moe import p1_curriculum as pc

    if it["set"] == "gsm8k":
        return bool(pc.score_math_answer(ans, it["expected"]))
    code = pc.extract_code_block(ans) or ""
    if it["set"] == "humaneval":
        if f"def {it['entry_point']}" not in code:
            code = it["prompt"] + code
        prog = it["header"] + "\n" + code + "\n\n" + it["test"] + f"\n\ncheck({it['entry_point']})\n"
    else:
        prog = it["setup"] + "\n" + code + "\n\n" + "\n".join(it["tests"]) + "\n"
    return bool(code.strip()) and run_program(prog)


def _key(it: dict) -> str:
    return hashlib.sha256(json.dumps([it["system"], it["user"], int(it["max_tokens"])]).encode()).hexdigest()


def _read_cache(path: Path) -> dict[str, tuple]:
    memo = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
                memo[rec["k"]] = tuple(rec["v"])
            except (ValueError, KeyError):
                pass  # torn last line from a crash
    return memo


def worker(model_dir: Path, batch: str, max_um_gb: float, args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT))
    from nplus1_moe import evo_distill as ed
    from nplus1_moe.moe_runtime import configure_dynamic_slab, load_nplus1_model

    items = json.loads(ITEMS.read_text())[:: args.every]
    cache = OUT_DIR / f"{batch}.answers.jsonl"
    memo = _read_cache(cache)
    cfg = ed.EvoDistillConfig(heldout_p1_size=100, max_um_gb=max_um_gb, seed=42)
    t0 = time.perf_counter()
    model, tok, store, moes, _ = load_nplus1_model(
        model_dir, mode="16p1", dense_bits=8, top_p=1.0, min_k=1,
        entropy_pruning=False, warmth_boost=0.0, zero_sync=False)
    rows = []
    try:
        configure_dynamic_slab(moes, store, max_um_gb=max_um_gb, model=model)
        if args.adapter or args.no_controller:
            from nplus1_moe.sft_lora import attach_for_inference

            attach_for_inference(model, moes, args.adapter)
        print(f"loaded in {time.perf_counter() - t0:.0f}s | {len(memo)} cached answers", flush=True)
        for i, it in enumerate(items, 1):
            k, t = _key(it), time.perf_counter()
            tag = "cached"
            if k not in memo:
                memo[k] = tuple(ed._generate_guarded_answer(model, tok, moes, it["system"], it["user"], it["max_tokens"], cfg))
                with cache.open("a") as fh:
                    fh.write("\n" + json.dumps({"k": k, "v": list(memo[k])}) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                dt = time.perf_counter() - t
                tag = f"{dt:.1f}s, {len(tok.encode(memo[k][0])) / dt:.1f} tok/s"
            raw, ans, _ = memo[k]
            rows.append({"id": it["id"], "set": it["set"], "ok": score(it, ans), "answer": ans[:2000], "raw": raw[:3000]})
            print(f"  [prompt {i:3d}/{len(items)}] {tag} | {it['set']:<9} | {'OK' if rows[-1]['ok'] else '--'} | correct {sum(r['ok'] for r in rows)}", flush=True)
    finally:
        store.close()
    by_set = {s: [sum(r["ok"] for r in rows if r["set"] == s), sum(r["set"] == s for r in rows)] for s in ("gsm8k", "humaneval", "mbpp")}
    correct = sum(r["ok"] for r in rows)
    (OUT_DIR / f"{batch}{'' if args.every == 1 else f'.every{args.every}'}.result.json").write_text(json.dumps({"batch": batch, "correct": correct, "total": len(rows), "by_set": by_set, "items": rows}, indent=1))
    print("[EVAL DONE] " + f"{correct}/{len(rows)} | " + " | ".join(f"{s} {a}/{b}" for s, (a, b) in by_set.items()), flush=True)


def run(args: argparse.Namespace) -> None:
    model_dir = BEFORE_DIR if args.before else MODEL_DIR
    batch = prepare_before(BEFORE_SRC, MODEL_DIR, BEFORE_DIR) if args.before else check_trained(MODEL_DIR, DELTA)
    batch += _variant(args)
    check_sandbox(model_dir)
    cache, stuck = OUT_DIR / f"{batch}.answers.jsonl", 0
    have = len(_read_cache(cache))
    while True:
        rc = subprocess.run([sys.executable, "-u", __file__, "worker", "--batch", batch, "--max-um-gb", str(args.max_um_gb), *_flag(args)]).returncode
        if rc == 0:
            return
        now = len(_read_cache(cache))
        stuck = 0 if now > have else stuck + 1
        have = now
        print(f"test process exited with {rc}; {have} answers saved (failures without progress: {stuck}/{MAX_STUCK})", flush=True)
        if stuck == MAX_STUCK:
            sys.exit("[EVAL FAILED] no progress in 3 attempts; see the log above")


def _flag(args: argparse.Namespace) -> list[str]:
    out = ["--before"] if args.before else []
    out += ["--no-controller"] if args.no_controller else []
    out += ["--adapter", str(args.adapter)] if args.adapter else []
    return out + ["--every", str(args.every)]


def _variant(args: argparse.Namespace) -> str:
    """Name suffix, so answers from different models are never mixed in one cache."""
    if args.adapter:
        return "_sft_" + hashlib.sha256(args.adapter.read_bytes()).hexdigest()[:10]
    return "_no_controller" if args.no_controller else ""


def _log_path(args: argparse.Namespace) -> Path:
    return OUT_DIR / f"eval{'_before' if args.before else ''}{_variant(args)}.log"


def _running() -> int | None:
    try:
        pid = int(PID_FILE.read_text())
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
        return pid if b"colab_brahma_eval.py" in cmd else None
    except (OSError, ValueError):
        return None


def start(args: argparse.Namespace) -> None:
    if _running():
        print(f"Test already running (pid {_running()}).")
        return
    if not ITEMS.is_file():
        sys.exit(f"Missing {ITEMS}")
    with open(_log_path(args), "a") as log:
        p = subprocess.Popen([sys.executable, "-u", __file__, "run", "--max-um-gb", str(args.max_um_gb), *_flag(args)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
    PID_FILE.write_text(str(p.pid))
    print(f"Started the 110-question test (pid {p.pid}). Log: {_log_path(args)}")


def status(args: argparse.Namespace) -> None:
    while True:
        pid = _running()
        log = _log_path(args)
        lines = log.read_text(errors="replace").splitlines() if log.is_file() else []
        n = [m for m in (re.search(r"\[prompt +(\d+)/", x) for x in lines) if m]
        print(f"\n=== {time.strftime('%H:%M:%S')} | {'running (pid %d)' % pid if pid else 'not running'} | question {n[-1][1] if n else 0}/{len(range(0, 110, args.every))} ===", flush=True)
        print("\n".join(lines[-6:]), flush=True)
        if not args.follow or not pid:
            return
        time.sleep(60)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("start", "status", "run", "worker"))
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--before", action="store_true", help="test the checkpoint from before OpenThoughts training")
    ap.add_argument("--adapter", type=Path, help="colab_brahma_sft.py adapter to apply (turns the controller off)")
    ap.add_argument("--no-controller", action="store_true", help="test with the Brahma controller off")
    ap.add_argument("--every", type=int, default=1, help="ask only every Nth question")
    ap.add_argument("--batch", default="")
    ap.add_argument("--max-um-gb", type=float, default=24.0)
    args = ap.parse_args()
    if args.command == "worker":
        worker(BEFORE_DIR if args.before else MODEL_DIR, args.batch, args.max_um_gb, args)
    else:
        {"start": start, "status": status, "run": run}[args.command](args)


if __name__ == "__main__":
    main()
