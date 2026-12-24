#!/usr/bin/env python3
"""Fetch compact real Hugging Face reasoning datasets for Brahma-21L P0 and P1 training."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path


def fetch_rows(dataset: str, config: str, split: str, offset: int = 0, length: int = 100) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "nplus1-moe/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8")).get("rows", [])


def main() -> None:
    out_dir = Path("/Users/rakesh/speed-up/nplus1-moe/data")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. P1: 100 real openai/gsm8k train rows (Question + step-by-step CoT Answer)
    gsm_rows = fetch_rows("openai/gsm8k", "main", "train", offset=0, length=100)
    p1_prompts = [
        f"Question: {r['row']['question']}\nSolution: {r['row']['answer']}"
        for r in gsm_rows
    ]
    p1_path = out_dir / "hf_p1_gsm8k_train100.json"
    p1_path.write_text(json.dumps({"source": "openai/gsm8k (train, 0:100)", "prompts": p1_prompts}, indent=2))
    print(f"[OK] P1 saved {len(p1_prompts)} real GSM8K Q+CoT+A traces -> {p1_path} ({p1_path.stat().st_size / 1024:.1f} KB)")

    # 2. P0: Try simplescaling/s1K (first 50) -> fallback aiqtech/Metacognitive
    p0_prompts: list[str] = []
    p0_src = ""
    for ds, cfg, split, lim in [
        ("simplescaling/s1K", "default", "train", 50),
        ("simplescaling/s1K-1.1", "default", "train", 50),
        ("aiqtech/Metacognitive", "default", "train", 100),
    ]:
        try:
            rows = fetch_rows(ds, cfg, split, offset=0, length=lim)
            if not rows:
                continue
            for r in rows:
                row = r["row"]
                q = row.get("question", row.get("prompt", row.get("input", "")))
                t = row.get("thinking_trajectories", row.get("reasoning", ""))
                if isinstance(t, list):
                    t = t[0] if t else ""
                a = row.get("attempt", row.get("solution", row.get("answer", row.get("output", ""))))
                if q or a:
                    p0_prompts.append(f"Question: {str(q)[:400]}\nReasoning: {str(t)[:500]}\nAnswer: {str(a)[:300]}")
                else:
                    p0_prompts.append(json.dumps(row, ensure_ascii=False)[:900])
            p0_src = f"{ds} ({split}, {len(p0_prompts)} rows)"
            break
        except Exception as exc:
            print(f"[WARN] {ds} skipped: {exc}")

    p0_path = out_dir / "hf_p0_reasoning.json"
    p0_path.write_text(json.dumps({"source": p0_src, "prompts": p0_prompts}, indent=2))
    print(f"[OK] P0 saved {len(p0_prompts)} real reasoning traces from {p0_src} -> {p0_path} ({p0_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
