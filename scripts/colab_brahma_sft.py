#!/usr/bin/env python3
"""Fine-tune Brahma-21L on worked OpenThoughts solutions (real next-token loss, LoRA) on a Colab GPU.

Order of use (Colab cells). `start` refuses to run until `probe` has passed.
    !python3 /content/nplus1-moe/scripts/colab_brahma_sft.py probe     # a few minutes, trains nothing
    !python3 /content/nplus1-moe/scripts/colab_brahma_sft.py start     # detached, resumes by itself
    !python3 /content/nplus1-moe/scripts/colab_brahma_sft.py status --follow

The checkpoint is never changed. The result is a separate adapter on Drive:
    MyDrive/nplus1_colab/brahma_sft/best_adapter.safetensors
Score it with: colab_brahma_eval.py start --adapter <that file>
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/openthoughts"
MODEL_DIRS = {"before": Path("/content/brahma21l_before"), "trained": Path("/content/brahma21l")}
DRIVE = Path("/content/drive/MyDrive/nplus1_colab")
OUT_DIR = DRIVE / "brahma_sft"
EVAL_ITEMS = DRIVE / "brahma_eval/eval_items.json"
WORK_DIR = Path("/content/brahma_sft")
PID_FILE = Path("/content/brahma_sft.pid")
ON_MAC = sys.platform == "darwin"
if ON_MAC:  # only `probe` runs here; training needs the Colab setup
    MODEL_DIRS = {"before": ROOT.parent / "models/convert/qwen4-35b-16p1-Brahma21L-CogChunk-7E"}
    OUT_DIR = ROOT.parent / "mac_eval4/brahma_sft"
    EVAL_ITEMS = ROOT.parent / "mac_eval4/bundle/eval_items.json"
SYSTEM = {"math": "You are a helpful, concise AI assistant.", "code": "You are a concise Python engineer."}
SETTINGS = ("base", "rank", "lr", "steps", "batch", "max_tokens", "seed")
MAX_STUCK = 3


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _ngrams(text: str, n: int = 10) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def build_examples(tok, path: Path, split: str, count: int, max_tokens: int, seed: int, banned: set) -> list[dict]:
    """`count` complete examples (or ALL qualifying examples when `count == 0`); nothing is ever cut to fit.

    Math keeps its full reasoning. Code reasoning is almost always too long, so code trains on the solution only.
    Questions sharing a 10-word phrase with the test questions are skipped.
    """
    offsets = []
    with path.open("rb") as f:
        while True:
            pos = f.tell()
            if not f.readline():
                break
            offsets.append(pos)
        np.random.default_rng(seed).shuffle(offsets)
        full = count == 0
        want = {"math": count - count // 2, "code": count // 2} if not full else {"math": 10**9, "code": 10**9}
        got: dict[str, list[dict]] = {"math": [], "code": []}
        for pos in offsets:
            if not full and all(len(got[d]) == want[d] for d in want):
                break
            f.seek(pos)
            r = json.loads(f.readline())
            if r["split"] != split:
                raise ValueError(f"{path} holds a {r['split']} row, expected {split}")
            d = r["domain"]
            if d not in want or len(got[d]) == want[d]:
                continue
            think = r["reasoning"].strip() if d == "math" else ""
            if len(r["question"]) + len(think) + len(r["solution"]) > 6 * max_tokens:
                continue
            if d == "code" and "```python" not in r["solution"]:
                continue
            if banned & _ngrams(r["question"]):
                continue
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM[d]}, {"role": "user", "content": r["question"]}],
                tokenize=False, add_generation_prompt=True)
            if not prompt.endswith("<think>"):
                raise ValueError("The chat template no longer opens a <think> block; update build_examples")
            p_ids = list(tok.encode(prompt))
            ids = p_ids + list(tok.encode(f"\n{think}\n</think>\n\n{r['solution'].strip()}<|im_end|>"))
            if len(ids) <= max_tokens:
                got[d].append({"id": r["id"], "tokens": ids, "start": len(p_ids)})
    if not full and any(len(got[d]) < want[d] for d in want):
        sys.exit(f"Only {len(got['math'])} math and {len(got['code'])} code examples fit in {max_tokens} tokens; need {want}")
    if full:
        all_ex = got["math"] + got["code"]
        if not all_ex:
            sys.exit(f"No examples fit in {max_tokens} tokens")
        rng = np.random.default_rng(seed + 1)
        order = rng.permutation(len(all_ex))
        print(f"[full dataset] {len(got['math'])} math + {len(got['code'])} code = {len(all_ex)} examples fit in {max_tokens} tokens", flush=True)
        return [all_ex[i] for i in order]
    # Alternate so every batch has both kinds.
    out = [x for pair in zip(got["math"], got["code"]) for x in pair]
    return out + got["math"][len(got["code"]) :]


def load(args: argparse.Namespace):
    sys.path.insert(0, str(ROOT))
    from nplus1_moe.moe_runtime import configure_dynamic_slab, load_nplus1_model

    model_dir = MODEL_DIRS[args.base]
    if not (model_dir / "dense_weights.safetensors").is_file():
        sys.exit(f"No checkpoint in {model_dir}. Run colab_brahma_eval.py start --before once to copy it.")
    # Same load settings as colab_brahma_eval.py.
    model, tok, store, moes, _ = load_nplus1_model(
        model_dir, mode="16p1", dense_bits=8, top_p=1.0, min_k=1, entropy_pruning=False, warmth_boost=0.0, zero_sync=False)
    configure_dynamic_slab(moes, store, max_um_gb=args.max_um_gb, model=model)
    import mlx.core as mx

    mx.set_cache_limit(2 << 30)  # cap idle cache pool on both Mac and Colab CUDA
    return model, tok, store, moes


def _data(tok, args: argparse.Namespace, train: int | None) -> tuple[list[dict], list[dict]]:
    if not EVAL_ITEMS.is_file():
        sys.exit(f"Missing {EVAL_ITEMS}: needed to keep test questions out of the training data")
    banned = set().union(*(_ngrams(it["user"]) for it in json.loads(EVAL_ITEMS.read_text())))
    val = build_examples(tok, DATA_DIR / "P1_validation.jsonl", "validation", args.val, args.max_tokens, args.seed, banned)
    tr = build_examples(tok, DATA_DIR / "P1_train.jsonl", "train", train, args.max_tokens, args.seed, banned) if train is not None else []
    return tr, val


def probe(args: argparse.Namespace) -> None:
    """Check the training math on the real model and compare controller on/off. Trains and saves no weights."""
    import mlx.core as mx

    model, tok, store, moes = load(args)
    from nplus1_moe.sft_lora import LoRATrainer, grad_norm

    mx.random.seed(args.seed)
    _, val = _data(tok, args, None)

    def runtime_loss(ex: dict) -> float:
        if getattr(model, "brahma_state", None) is not None:
            model.brahma_state.reset()
        ids = mx.array([ex["tokens"]])
        a, n = ex["start"], len(ex["tokens"])
        total = 0.0
        h = model.model(ids)
        mx.eval(h)
        for s in range(a, n, 256):
            e = min(n, s + 256)
            lp = model.lm_head(h[:, s - 1 : e - 1]).astype(mx.float32)
            lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
            total -= float(mx.sum(mx.take_along_axis(lp, ids[:, s:e, None], axis=-1)).item())
        return total / (n - a)

    on = [runtime_loss(ex) for ex in val]
    for m in moes:
        m._brahma_state = None
    off = [runtime_loss(ex) for ex in val]
    trainer = LoRATrainer(model, moes, args.rank, max_len=args.max_tokens)
    mine = [trainer.loss(ex["tokens"], ex["start"]) for ex in val]
    parity = max(abs(a - b) for a, b in zip(off, mine))
    print(f"loss with controller on {np.mean(on):.4f} | off {np.mean(off):.4f} (lower is better)", flush=True)
    print(f"trainer vs engine, largest loss difference: {parity:.4f}", flush=True)

    ex = val[0]
    trainer.loss_and_grads(ex["tokens"], ex["start"])  # warm-up, so the timing below is fair
    t0 = time.perf_counter()
    _, grads = trainer.loss_and_grads(ex["tokens"], ex["start"])
    sec = (time.perf_counter() - t0) * float(np.mean([len(v["tokens"]) for v in val])) / len(ex["tokens"])
    # Move along the gradient: the measured change in loss must match the predicted one.
    norm = grad_norm(grads)
    base, ratios = trainer.params, []
    for size in (0.05, 0.2):
        ends = []
        for sign in (1, -1):
            trainer.set_params({k: base[k] + sign * size / norm * grads[k] for k in base})
            ends.append(trainer.loss(ex["tokens"], ex["start"]))
        ratios.append((ends[0] - ends[1]) / (2 * size * norm))
    trainer.set_params(base)
    print(f"gradient check, measured/predicted: {', '.join(f'{r:.2f}' for r in ratios)} (should be near 1)", flush=True)
    hours = sec * args.steps * args.batch / 3600
    print(f"{sec:.1f}s per example -> about {hours:.1f} h for {args.steps} steps of {args.batch}, plus validation | peak GPU {mx.get_peak_memory() / 1e9:.1f} GB")
    checks = {
        "trainer matches engine": parity < 0.05,
        "gradient is correct": any(0.8 < r < 1.25 for r in ratios),
        "controller off is not worse": float(np.mean(off)) <= float(np.mean(on)) + 0.05,
    }
    for name, ok in checks.items():
        print(f"[{'OK' if ok else 'FAILED'}] {name}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "probe.json").write_text(json.dumps(
        {"passed": all(checks.values()), "checks": checks, "loss_on": on, "loss_off": off, "loss_trainer": mine,
         "gradient_ratio": ratios, "seconds_per_example": sec, "settings": {k: getattr(args, k) for k in SETTINGS}}, indent=1))
    store.close()
    print("[PROBE PASSED] training can start" if all(checks.values()) else "[PROBE FAILED] do not train; see above")


def _save(mx, path: Path, arrays: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp_" + path.name)
    mx.save_safetensors(str(tmp), arrays, metadata={k: str(v) for k, v in meta.items()})
    tmp.replace(path)


def _newest_state() -> Path | None:
    found = [p for p in (WORK_DIR / "state.safetensors", OUT_DIR / "state.safetensors") if p.is_file()]
    return max(found, key=_state_step) if found else None


def _state_step(path: Path) -> int:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return int(json.loads(f.read(n))["__metadata__"]["step"])


def worker(args: argparse.Namespace) -> None:
    import mlx.core as mx
    import mlx.optimizers as optim

    settings = json.dumps({k: getattr(args, k) for k in SETTINGS}, sort_keys=True)
    model, tok, store, moes = load(args)
    from nplus1_moe.sft_lora import LoRATrainer, grad_norm, lr_at

    mx.random.seed(args.seed)
    want_examples = 0 if args.steps == 0 else args.steps * args.batch
    train, val = _data(tok, args, want_examples)
    total_steps = len(train) // args.batch if args.steps == 0 else args.steps
    trainer = LoRATrainer(model, moes, args.rank, max_len=args.max_tokens)
    params = trainer.params
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
    opt.init(params)
    step, best, bad = 0, float("inf"), 0
    state = _newest_state()
    if state is not None:
        arrays, meta = mx.load(str(state), return_metadata=True)
        if meta["settings"] != settings:
            sys.exit(f"{state} belongs to a run with other settings: {meta['settings']}. Move it away to start over.")
        step, best, bad = int(meta["step"]), float(meta["best"]), int(meta["bad"])
        params = {k: arrays[f"p:{k}"] for k in params}
        for k in params:
            opt.state[k] = {"m": arrays[f"m:{k}"], "v": arrays[f"v:{k}"]}
        opt.state["step"] = mx.array(step, dtype=mx.uint64)
        trainer.set_params(params)
        print(f"resumed after step {step} (best validation loss {best:.4f})", flush=True)

    def validate() -> float:
        return float(np.mean([trainer.loss(ex["tokens"], ex["start"]) for ex in val]))

    def save_state(path: Path) -> None:
        arrays = {f"p:{k}": v for k, v in params.items()}
        arrays |= {f"{s}:{k}": opt.state[k][s] for k in params for s in ("m", "v")}
        _save(mx, path, arrays, {"step": step, "best": best, "bad": bad, "settings": settings})

    if step == 0:
        best = validate()
        print(f"[step 0/{total_steps}] validation loss {best:.4f} before training", flush=True)
        save_state(WORK_DIR / "state.safetensors")
    print(f"{len(params)} LoRA tensors, {sum(v.size for v in params.values()) / 1e6:.0f}M numbers | {len(train)} training ({total_steps} steps) and {len(val)} validation examples", flush=True)
    while step < total_steps and bad < args.patience:
        t0 = time.perf_counter()
        acc, losses = None, []
        for ex in train[step * args.batch : (step + 1) * args.batch]:
            loss, grads = trainer.loss_and_grads(ex["tokens"], ex["start"])
            losses.append(loss)
            acc = grads if acc is None else {k: acc[k] + grads[k] for k in acc}
            mx.eval(acc)
            mx.clear_cache()
        acc = {k: v / len(losses) for k, v in acc.items()}
        norm = grad_norm(acc)
        if not np.isfinite(norm) or not np.isfinite(losses).all():
            sys.exit(f"step {step + 1}: loss {losses} or gradient {norm} is not finite")
        scale = min(1.0, 1.0 / (norm + 1e-6))
        step += 1
        opt.learning_rate = lr_at(step, total_steps, args.lr)
        params = opt.apply_gradients({k: v * scale for k, v in acc.items()}, params)
        mx.eval(params, opt.state)
        trainer.set_params(params)
        print(f"[step {step}/{total_steps}] training loss {np.mean(losses):.4f} | gradient {norm:.2f} | {time.perf_counter() - t0:.0f}s", flush=True)
        check = step % args.check_every == 0 or step == total_steps
        if check:
            v = validate()
            better = v < best
            best, bad = (v, 0) if better else (best, bad + 1)
            print(f"[step {step}/{total_steps}] validation loss {v:.4f} | {'best so far, adapter saved' if better else f'no improvement ({bad}/{args.patience})'}", flush=True)
            if better:
                _save(mx, OUT_DIR / "best_adapter.safetensors", params, {"rank": args.rank, "step": step, "val_loss": v, "settings": settings})
        save_state(WORK_DIR / "state.safetensors")
        if check:
            shutil.copyfile(WORK_DIR / "state.safetensors", OUT_DIR / "tmp_state.safetensors")
            (OUT_DIR / "tmp_state.safetensors").replace(OUT_DIR / "state.safetensors")
    store.close()
    saved = (OUT_DIR / "best_adapter.safetensors").is_file()
    print(f"[SFT DONE] best validation loss {best:.4f} | {'adapter: ' + str(OUT_DIR / 'best_adapter.safetensors') if saved else 'validation never improved, no adapter saved'}", flush=True)


def _forwarded(args: argparse.Namespace) -> list[str]:
    names = (*SETTINGS, "val", "check_every", "patience", "max_um_gb")
    return [x for n in names for x in ("--" + n.replace("_", "-"), str(getattr(args, n)))]


def run(args: argparse.Namespace) -> None:
    """Restart after random MLX CUDA crashes for as long as training moves forward."""
    stuck = 0
    while True:
        path = _newest_state()
        before = _state_step(path) if path else -1
        rc = subprocess.run([sys.executable, "-u", __file__, "worker", *_forwarded(args)]).returncode
        if rc == 0:
            return
        path = _newest_state()
        now = _state_step(path) if path else -1
        stuck = 0 if now > before else stuck + 1
        print(f"trainer exited with {rc} at saved step {max(now, 0)} (failures without progress: {stuck}/{MAX_STUCK})", flush=True)
        if stuck == MAX_STUCK:
            sys.exit("[SFT FAILED] no progress in 3 attempts; see the log above")


def _running() -> int | None:
    try:
        pid = int(PID_FILE.read_text())
        return pid if b"colab_brahma_sft.py" in Path(f"/proc/{pid}/cmdline").read_bytes() else None
    except (OSError, ValueError):
        return None


def start(args: argparse.Namespace) -> None:
    if _running():
        sys.exit(f"Already running (pid {_running()}).")
    report = OUT_DIR / "probe.json"
    result = json.loads(report.read_text()) if report.is_file() else {}
    same = all(result.get("settings", {}).get(k) == getattr(args, k) for k in ("base", "rank", "max_tokens"))
    if not (result.get("passed") and same):
        sys.exit("Run `probe` first with the same --base, --rank and --max-tokens; training starts only after it passes.")
    with open(OUT_DIR / "sft.log", "a") as log:
        p = subprocess.Popen([sys.executable, "-u", __file__, "run", *_forwarded(args)], stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
    PID_FILE.write_text(str(p.pid))
    print(f"Started fine-tuning (pid {p.pid}). Log: {OUT_DIR / 'sft.log'}")


def status(args: argparse.Namespace) -> None:
    while True:
        pid, log = _running(), OUT_DIR / "sft.log"
        lines = log.read_text(errors="replace").splitlines() if log.is_file() else []
        print(f"\n=== {time.strftime('%H:%M:%S')} | {f'running (pid {pid})' if pid else 'not running'} ===", flush=True)
        print("\n".join(lines[-8:]), flush=True)
        if not args.follow or not pid:
            return
        time.sleep(60)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("probe", "start", "status", "run", "worker"))
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--base", choices=tuple(MODEL_DIRS), default="before", help="checkpoint from before or after the OpenThoughts controller training")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4, help="examples per step")
    ap.add_argument("--max-tokens", type=int, default=1024, help="longer examples are skipped, never cut (limit 8192)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=int, default=16, help="validation examples")
    ap.add_argument("--check-every", type=int, default=20)
    ap.add_argument("--patience", type=int, default=2, help="stop after this many validation checks without improvement")
    ap.add_argument("--max-um-gb", type=float, default=24.0)
    args = ap.parse_args()
    if args.steps < 0 or min(args.rank, args.batch, args.val, args.check_every, args.patience) < 1 or not 64 <= args.max_tokens <= 8192:
        ap.error("counts must be positive (steps >= 0, where 0 = full dataset) and --max-tokens between 64 and 8192")
    if ON_MAC and args.command != "probe":
        ap.error("only `probe` runs on a Mac; training runs on Colab")
    {"probe": probe, "start": start, "status": status, "run": run, "worker": worker}[args.command](args)


if __name__ == "__main__":
    main()
