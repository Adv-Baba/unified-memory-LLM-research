#!/bin/zsh
set -euo pipefail
cd "${0:A:h}/.."
python_bin=${PYTHON_BIN:-/opt/homebrew/Caskroom/miniconda/base/bin/python}
if [[ -z ${PYTHON_BIN:-} && ! -x $python_bin ]]; then
    python_bin=$HOME/miniconda3/bin/python
fi
exec "$python_bin" -u - "$@" <<'PY'
import base64, ctypes, fcntl, hashlib, json, os, shutil, signal, subprocess, sys, time
from importlib.metadata import distribution, version
from importlib.util import find_spec
from pathlib import Path

metal_pkg = distribution('mlx-metal')
print(f"Python: {sys.executable} | MLX {version('mlx')} | mlx-lm {version('mlx-lm')}")
if metal_pkg.version != version('mlx'):
    raise SystemExit("MLX and mlx-metal versions differ. Set PYTHON_BIN to a matching installation.")
library = Path(find_spec('mlx.core').origin).parent / 'lib/mlx.metallib'
record = next((f for f in metal_pkg.files or [] if str(f) == 'mlx/lib/mlx.metallib'), None)
if not library.is_file() or not library.stat().st_size:
    raise SystemExit(f"Missing {library}. Set PYTHON_BIN to a complete MLX installation.")
if record and record.hash:
    with library.open('rb') as stream:
        digest = hashlib.file_digest(stream, record.hash.mode).digest()
    if base64.urlsafe_b64encode(digest).decode().rstrip('=') != record.hash.value:
        raise SystemExit(f"Checksum mismatch for {library}")
print(f"Metal library: {library}")
root = Path.cwd()
base = root.parent / 'models/convert/qwen4-35b-16p1-Brahma21L-CogChunk-7E'
work = root.parent / 'mac_eval4/openthoughts_metal'
lock_path = work / 'run.lock'
work = work / 'full_tokens'
candidate = work / 'Brahma21L-CogChunk-7E'
data = root / 'data/openthoughts'
counts = json.loads((data / 'manifest.json').read_text())['counts']
plan = []
for pillar in ('P0', 'P1'):
    total = counts[pillar + '_train']
    source = data / (pillar + '_train.jsonl')
    if not source.is_file() or not (base / 'dense_weights.safetensors').is_file():
        raise SystemExit("Missing training data or checkpoint")
    for start in range(0, total, 2048):
        size = min(2048, total - start)
        plan.append((pillar, start, size, source, size / total))
def legacy_pair():
    # Only target the original launcher writing the old P0 log and its
    # child reading the old checkpoint. Full-token runs use a separate tree.
    old = lock_path.parent
    def owners(path):
        result = subprocess.run(['/usr/sbin/lsof', '-nP', '-FpR', str(path)],
                                capture_output=True, text=True)
        if result.returncode:
            return {}
        found = {}
        for line in result.stdout.splitlines():
            if line.startswith('p'):
                pid = int(line[1:])
            elif line.startswith('R'):
                found[pid] = int(line[1:])
        return found
    holders = owners(lock_path)
    holders.pop(os.getpid(), None)  # Our open descriptor also appears in lsof.
    logs = owners(old / 'P0_000000.log')
    readers = owners(old / candidate.name / 'experts_16p1bit_k16.bin')
    for child, parent in holders.items():
        if (set(holders) == {child, parent} and parent in logs
                and readers.get(child) == parent and child != parent):
            return parent, child
    # A suspended caffeinate can outlive the worker, keeping stdout open
    # and preventing the old launcher from reaching EOF and releasing flock.
    if len(holders) == 1:
        parent = next(iter(holders))
        if parent in logs and not readers and os.getpgid(parent) == parent:
            with (old / 'P0_000000.log').open('rb') as log:
                log.seek(max(0, log.seek(0, 2) - 256))
                if log.read().rstrip().endswith(b'KeyboardInterrupt'):
                    return parent, None
    return None

def wake_helpers(parent):
    # Only resume caffeinate in the verified old launcher's job group.
    result = subprocess.run(['/usr/sbin/lsof', '-nP', '-a', '-g', str(parent),
                             '-c', 'caffeinate', '-d', '1', '-FpR'],
                            capture_output=True, text=True)
    for line in result.stdout.splitlines():
        if line.startswith('p'):
            pid = int(line[1:])
        elif line.startswith('R'):
            try:
                if os.getpgid(pid) == parent:
                    if line == 'R1':  # orphaned helper, worker already exited
                        os.kill(pid, signal.SIGTERM)
                    print(f"Resuming old caffeinate helper {pid} to close the output pipe")
                    os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass

print(f"Metal training plan (full sequences, all positions): {len(plan)} batches, {sum(p[2] for p in plan)} prompts")
if sys.argv[1:] == ['--check']:
    print("Legacy P0 launcher and worker:", legacy_pair())
    sys.exit(0)
if sys.argv[1:] not in ([], ['--switch']):
    raise SystemExit("Usage: start_p0_p1.command [--check | --switch]")
metal = ctypes.CDLL('/System/Library/Frameworks/Metal.framework/Metal')
metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
if not metal.MTLCreateSystemDefaultDevice():
    raise SystemExit("Metal GPU unavailable. Start this file in macOS Terminal.")
subprocess.run([sys.executable, '-c', """
import mlx.core as mx
mx.set_default_device(mx.gpu)
if not mx.metal.is_available() or (mx.array([2]) * 3).item() != 6:
    raise SystemExit("MLX Metal calculation failed")
print("MLX GPU check passed:", mx.default_device())
"""], check=True)
work.mkdir(parents=True, exist_ok=True)
lock = lock_path.open('a')
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    pair = legacy_pair()
    if not pair:
        raise SystemExit("Another run holds the lock. No verified legacy P0 run to stop.")
    if sys.argv[1:] != ['--switch']:
        raise SystemExit("Old P0 run active. Use start_p0_p1.command --switch to replace it.")
    parent, child = pair
    if child is not None:
        print(f"Interrupting old P0 worker {child}...")
        try:
            os.kill(child, signal.SIGINT)
            os.kill(child, signal.SIGCONT)
        except ProcessLookupError:
            pass
    print(f"Waiting for old P0 launcher {parent} to exit...")
    wake_helpers(parent)
    # A suspended launcher must also wake up to reap its child and exit.
    try:
        os.kill(parent, signal.SIGCONT)
    except ProcessLookupError:
        pass
    for _ in range(120):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            time.sleep(0.5)
    else:
        raise SystemExit("Previous run still holds the lock after 60s. No new run started.")
if not candidate.exists():
    temp = work / 'initializing'
    if temp.exists():
        raise SystemExit(f"Inspect incomplete checkpoint copy at {temp}")
    subprocess.run(['cp','-cR',str(base),str(temp)],check=True)
    temp.rename(candidate)
for pillar, start, size, source, fraction in plan:
    name = f'{pillar}_{start:06d}'
    done = work / (name + '.done')
    if done.exists():
        continue
    cache = work / 'capture' / name
    cmd = ['caffeinate','-i',sys.executable,'-u','scripts/train_cognitive_pillar.py',
           '--model-dir',str(candidate),'--pillar',pillar,'--prompts-file',str(source),
           '--start',str(start),'--count',str(size),'--capture-dir',str(cache),
           '--max-seq-len','0','--max-tokens-per-prompt','0',
           '--steps','120' if pillar=='P0' else '40','--lr','0.0002',
           '--router-nudge',str(0.015 * fraction)]
    print('Starting',name,'with',size,'prompts')
    with (work / (name+'.log')).open('a', buffering=1) as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,pass_fds=(lock.fileno(),)) as job:
            for line in job.stdout:
                log.write(line)
                print(line,end='')
            if job.wait():
                raise SystemExit(f"{name} failed. Review {log.name}")
    summary = json.loads((candidate / f'cognitive_train_{pillar}.json').read_text())
    if summary['start'] != start or summary['num_prompts'] != size:
        raise SystemExit('Unexpected training summary')
    done.write_text(json.dumps(summary,indent=2))
    if cache.exists():
        shutil.rmtree(cache)
print('Training finished:',candidate)
PY
