#!/usr/bin/env python3
"""Download full simplescaling/s1K (~1,000 rows) for P0 and full openai/gsm8k train (~7,473 rows) for P1."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path


def fetch_page(dataset: str, config: str, split: str, offset: int, length: int = 100) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nplus1-moe/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8")).get("rows", [])
        except Exception as exc:
            if attempt == 3:
                raise
            print(f"  [retry {attempt+1}] {dataset} offset={offset}: {exc}", flush=True)
            time.sleep(2.0 * (attempt + 1))
    return []


def fetch_all(dataset: str, config: str, split: str, max_rows: int = 10000) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while offset < max_rows:
        page = fetch_page(dataset, config, split, offset=offset, length=100)
        if not page:
            break
        rows.extend(page)
        offset += len(page)
        if offset % 500 == 0 or len(page) < 100:
            print(f"  [{dataset}] downloaded {len(rows)} rows...", flush=True)
        if len(page) < 100:
            break
    return rows


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. FULL simplescaling/s1K (~1,000 rows) for P0 (Logic + Reasoning)
    print("Downloading FULL simplescaling/s1K (train) for P0...", flush=True)
    s1_rows = fetch_all("simplescaling/s1K", "default", "train", max_rows=1200)
    p0_prompts: list[str] = []
    for r in s1_rows:
        row = r["row"]
        q = str(row.get("question", ""))[:400]
        t = row.get("thinking_trajectories", "")
        if isinstance(t, list):
            t = t[0] if t else ""
        a = str(row.get("attempt", row.get("solution", "")))[:300]
        p0_prompts.append(f"Question: {q}\nReasoning: {str(t)[:500]}\nAnswer: {a}")
    p0_path = out_dir / "hf_p0_s1k_full.json"
    p0_path.write_text(json.dumps({"source": f"simplescaling/s1K (train, {len(p0_prompts)} rows)", "prompts": p0_prompts}, indent=2))
    print(f"[DONE] P0 saved {len(p0_prompts)} rows -> {p0_path} ({p0_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # 2. FULL openai/gsm8k train (~7,473 rows) for P1 (Math + Coding)
    print("Downloading FULL openai/gsm8k (train) for P1...", flush=True)
    gsm_rows = fetch_all("openai/gsm8k", "main", "train", max_rows=8000)
    p1_prompts = [
        f"Question: {r['row']['question']}\nSolution: {r['row']['answer']}"
        for r in gsm_rows
    ]
    p1_path = out_dir / "hf_p1_gsm8k_full.json"
    p1_path.write_text(json.dumps({"source": f"openai/gsm8k (train, {len(p1_prompts)} rows)", "prompts": p1_prompts}, indent=2))
    print(f"[DONE] P1 saved {len(p1_prompts)} rows -> {p1_path} ({p1_path.stat().st_size / 1024:.1f} KB)", flush=True)


def prepare_openthoughts(root: Path) -> None:
    """Stream the OpenThoughts-114k metadata split, without running dataset code."""
    from collections import Counter
    from contextlib import ExitStack
    import hashlib
    import pyarrow.parquet as pq

    counts = Counter()
    seen = set()
    files = [root / "raw" / f"train-{i:05d}-of-00012.parquet" for i in range(12)]
    with ExitStack() as stack:
        outputs = {k: stack.enter_context((root / (k + ".tmp")).open("w"))
                   for k in ("P0_train", "P0_validation", "P1_train", "P1_validation")}
        for file in files:
            for batch in pq.ParquetFile(file).iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    counts["total"] += 1
                    domain = row["domain"]
                    if domain not in ("puzzle", "math", "code"):
                        counts["excluded"] += 1
                        continue
                    q = (row["problem"] or "").strip()
                    answer = (row["deepseek_solution"] or "").strip()
                    if not q or not answer:
                        counts["missing"] += 1
                        continue
                    key = hashlib.sha256(" ".join(q.split()).encode()).hexdigest()
                    if key in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(key)
                    pillar = "P0" if domain == "puzzle" else "P1"
                    split = "validation" if int(key, 16) % 20 == 0 else "train"
                    group = pillar + "_" + split
                    counts[group] += 1
                    counts[domain + "_" + split] += 1
                    if row["starter_code"]:
                        q += "\n" + row["starter_code"]
                    record = dict(id=key, domain=domain, pillar=pillar, split=split,
                                  source=row["source"], question=q, solution=answer,
                                  reasoning=row["deepseek_reasoning"] or "")
                    outputs[group].write(json.dumps(record, ensure_ascii=False) + "\n")
            print(file.name, counts["total"], flush=True)
    if counts["total"] != 113957 or any(not counts[k] for k in outputs):
        raise ValueError(counts)
    for k in outputs:
        (root / (k + ".tmp")).replace(root / (k + ".jsonl"))
    (root / "manifest.json").write_text(json.dumps(dict(
        source="https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k/tree/main/metadata",
        license="apache-2.0", counts=counts), indent=2))
    print(counts)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--openthoughts", type=Path, help="Directory containing raw/ Parquet shards")
    args = parser.parse_args()
    if args.openthoughts:
        prepare_openthoughts(args.openthoughts)
    else:
        main()
