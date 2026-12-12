# speed-up (`nplus1-moe`)

[![Donate via PayPal](https://img.shields.io/badge/Donate-PayPal-00457C?logo=paypal&logoColor=white)](https://paypal.me/mrRak)

![speed-up Visual Benchmark & Vision-Language Proof](docs/benchmark_showcase.png)

**Run 30B–300B+ Mixture-of-Experts (MoE) Text & Vision-Language LLMs on Apple Silicon Macs without loading the full model into RAM.**

This repository implements the **`2+1`-bit (`2.0 bpw`)**, **`3+1` Dynamic-LSB (`~2.2 bpw`)**, **`4+1`-bit (`3.0 bpw`)**, and **`16+1`-bit (`9.0 bpw`, lossless FP16)** **True/False Sorted Sparse Quantization** design patterns combined with:

- **Apple Metal `ctz()` bit-skipping kernels + Zero-Weight Early Exit** — skip 50% of weights (`0` bits in the mask) in hardware, cutting memory bandwidth and FLOPs in half (`0.19 ms/tok` across 40 layers).
- **Chunked Zero-Sync Speculative GPU Decode + Entropy/Warmth-Sorted Routing** — replaces 40 per-layer GPU sync stalls with 10-layer zero-sync chunks, an `@mx.compile` Shannon entropy (`K_eff = exp(H(p))`) + prompt context-warmth router, pre-allocated in-place GPU slabs, and coldest-first eviction.
- **Required-Pattern-Only SSD Streaming + Zero-Sync CPU-Hash SSD-PLE + 32K Context + Universal Memory Guard** — stream active experts from 4 KB-aligned SSD files with double-buffered parallel prefill, stream giant n-gram PLE tables (both `40.96 GB` BF16 `ple_table.bin` and `11.52 GB` `IQ4_NL` `ple_iq4nl.gguf`) directly from SSD at **`0.00 GB` RAM** with CPU-side hashing + LRU cache, support **`32,768`-token context** (with `/file` document loading & optional `--dense-bits 8|4`), and auto-clamp RAM safely below Apple Metal's working-set limit.
- **SOLID Converter Architecture (`models/convert/`) + Dynamic On-Demand Vision & Direct GGUF Support** — modular SOLID converter package (`nplus1_moe/converters/`) outputting cleanly into `models/convert/`, zero-dependency GGUF v2/v3 reader (`IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `MXFP4`, etc.) supporting `unsloth/Qwen4-35B-A3B-GGUF` and `DeepSeek-V4-Flash`, plus dynamic on-demand `vision_tower` streaming (`0.00 GB` RAM during text chat, `~0.20s` load on image input) and `Qwen3-VL` via `mlx-vlm`.

---

## How the `N+1` Design Pattern Works

Every group of **32 weights** is magnitude-sorted into the top-16 **True** (kept) weights and bottom-16 **False** (pruned to 0) weights:

```text
32 FP16 weights (64 bytes)
        │
        ▼  Sort by |w| → keep top 16 (True), zero bottom 16 (False)
┌─────────────────────────────────┬──────────────────────────────────────┐
│  32-bit True/False Bitmask (4B) │  Packed Non-Zero Values (16 weights) │
│  1 = active, 0 = skipped        │  • 2+1-bit:  uint32  (4B)  → 16 × 2-bit  │
│                                 │  • 4+1-bit:  uint64  (8B)  → 16 × 4-bit  │
│                                 │  • 16+1-bit: float16 (32B) → 16 × FP16   │
└─────────────────────────────────┴──────────────────────────────────────┘
        + 1 × FP16 scale per 64-weight group (1B/block amortized)
```

| Format | Mask | Values (16 active) | Effective Bits/Weight | 80B MoE SSD Size | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`16+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `float16` (16 × FP16, no scales) | **`9.0 bpw`** | **`~38 GB` (35B) / `~87 GB` (80B)** | **Zero quantization error** on kept weights (exact FP16 + 50% hardware skip) |
| **Standard 4-bit** | none | 32 × 4-bit | `4.5 bpw` | `43.5 GB` | Baseline reference |
| **`4+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `uint64` (16 × 4-bit) | **`3.0 bpw`** | **`29.3 GB`** | Near-lossless quality (`93.2%` Top-1 match) |
| **`3+1` Dynamic-LSB** | `uint32` (1 bit/wt) | `uint32` (16 × 2-bit) + rank-16 context `b0` | **`~2.2 bpw`** | **`~22 GB`** | Higher accuracy than `2+1` + dynamic layer skip (great for VLMs!) |
| **`2+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `uint32` (16 × 2-bit) | **`2.0 bpw`** | **`19.5 GB`** | Maximum speed & smallest SSD/RAM footprint |

During inference, the Apple Metal kernel loops **only 16 times** per 32-weight block using `ctz(mask)` (Count Trailing Zeros) and `mask &= mask - 1` to jump straight to active lanes — zero wasted multiplies on pruned weights.

---

## Verified Benchmarks (`Qwen3-Next-80B-A3B-Instruct`, Apple M3 Max 48 GB)

### 1. Quality & Correctness Scorecard (3-Way Comparison)

| Format | SSD Size | WikiText PPL (↓) | Python `pass@1` | Math / Logic | Top-1 Token Match vs 4-bit | Mean KL vs 4-bit (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lossless 4-bit (baseline) | 43.5 GB | `3.297` | `4 / 4` | `3 / 3` | `100.0%` | `0.0000` |
| **`4+1`-bit (`16:32`)** | **29.3 GB** | **`3.656`** | **`4 / 4`** | **`3 / 3`** | **`93.2%`** | **`0.0685`** |
| **`2+1`-bit (`16:32`)** | **19.5 GB** | **`3.781`** | **`4 / 4`** | **`3 / 3`** | **`88.8%`** | **`0.1112`** |

### 2. Multi-Turn Interactive Speed (`2+1`-bit `16:32`, Zero-Copy Slab + 2-Launch Metal)

| Metric | Cold Start (Turn 1) | Warm Slab (Turns 2–3) |
| :--- | :---: | :---: |
| **Model Load Time** | **`0.35 – 0.44 s`** (0 experts loaded at startup) | — |
| **Decode Speed** | `13.1 – 15.0 tok/s` | **`25.5 – 26.6 tok/s`** |
| **Expert Cache Reuse** | `90.4%` | **`96.9%`** |
| **SSD Read Bandwidth** | `26.3 MB/tok` | **`8.6 MB/tok`** |
| **Unified Memory (Peak)** | `~6.5 GB` | `~8.3 – 10.0 GB` (capped via `--max-um-gb`) |

### 3. Vision-Language MoE (`Qwen3-VL-30B-A3B-Instruct`, `3+1` Dynamic-LSB, Text + Image → Text)

| Metric | Measured Result (`test_desk.jpg` Vision + OCR) |
| :--- | :---: |
| **Model Load Time** | **`0.48 s`** (`~8.9 GB` SSD packfile) |
| **Decode Speed** | **`13.2 – 14.1 tok/s`** |
| **Peak Unified Memory** | **`11.45 GB`** |
| **Vision + OCR Accuracy** | **8 / 8 objects + exact handwritten OCR (`"3+1 MoE Ready!"`)** |

### 4. Lossless Sparse FP16 (`Qwen/Qwen4-35B-A3B`, `16+1`-bit `9.0 bpw` + Zero-RAM SSD-PLE + 32K Context)

![Qwen4-35B-A3B 16+1-bit + 8-bit Dense + 32K Context Live Session](docs/qwen4_35b_16p1_32k_live.png)

| Metric | Measured Result (Apple M3 Max 48 GB) |
| :--- | :---: |
| **Model Load Time** | **`1.6 – 4.4 s`** (`36.24 GB` `16+1` SSD packfile vs `~70 GB` BF16; `vision_tower` lazy-loaded on demand in `0.20s`) |
| **Context Window** | **`32,768` tokens (32K)** default with double-buffered parallel prefill & `/file` document loading |
| **PLE N-Gram Tables (`40.96 GB` BF16)** | **`0.00 GB` RAM** (zero-GPU-sync CPU hashing + 65K-row LRU cache + parallel `pread`, exact BF16) |
| **Dense Core in RAM** | **`3.02 GB`** (`--dense-bits 8`, near-lossless) / **`1.62 GB`** (`--dense-bits 4`) / `5.65 GB` (BF16) |
| **Fused `16+1` Metal Kernels (40 layers)** | **`0.19 ms/tok`** pipelined (`half4` + unrolled `ctz()` 50% skip + zero-weight early exit) |
| **Decode Speed (`--dense-bits 8`)** | **`22.3 tok/s`** cold → **`27.9 – 36.2 tok/s`** warm (`99.7% – 100.0%` reuse, `1.9 – 7.8 MB/tok` SSD, `24.55 – 24.70 GB` active Metal) |
| **Decode Speed (`--dense-bits 4`)** | **`23.2 tok/s`** cold → **`34.8 – 48.2 tok/s`** warm (`99.9% – 100.0%` reuse, `23.9 GB` active Metal) |
| **Reasoning & Long-Context Verified** | Exact Python state-trace JSON (`process_queue`), exact conflicting-policy JSON (`3/3`), and exact 5.4K-token `/file` needle retrieval (`COBALT-7749-FALCON`) |

### 5. `4+1`-bit GGUF + Zero-RAM `IQ4_NL` SSD-PLE (`unsloth/Qwen4-35B-A3B-GGUF`, `3.0 bpw`, `12.4 GB` Metal)

![Qwen4-35B-A3B 4+1-bit GGUF + 8-bit Dense + 32K Context Live Session](docs/qwen4_35b_4p1_gguf_live.jpg)

*Live 3,616-token single-file Three.js 3D crystal cavern + reflective water pool generation (`36.9 tok/s | 100.0% reuse | 0.7 MB/tok SSD | 9.61 GB slab / 12.43 GB Metal`).*

| Metric | Measured Result (Apple M3 Max 48 GB) |
| :--- | :---: |
| **Source Model & Conversion** | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`) → `models/convert/qwen4-35b-a3b-gguf-4p1` in `175.6 s` |
| **Total Disk Footprint** | **`29.3 GB`** (`12.16 GB` `4+1` experts + `11.52 GB` `IQ4_NL` SSD-PLE + `5.65 GB` dense; vs `~78 GB` BF16+`16+1`) |
| **Model Load Time** | **`1.34 s`** (`--dense-bits 8`) / **`0.87 s`** (`--dense-bits 4`) — all `256/256` experts/layer fit in `11.3 GB` RAM |
| **PLE N-Gram Tables (`11.52 GB` `IQ4_NL` GGUF)** | **`0.00 GB` RAM** (streamed directly from `ple_iq4nl.gguf` via `SSDGGUFNgramStore`; `0.9974` cosine parity vs BF16) |
| **Decode Speed (`--dense-bits 8`)** | **`26.0 tok/s`** cold → **`36.9 – 40.1 tok/s`** warm (`100.0%` reuse, `0.0 – 0.7 MB/tok` SSD, `12.43 – 13.53 GB` active Metal) |
| **Decode Speed (`--dense-bits 4`)** | **`38.7 tok/s`** cold → **`44.5 tok/s`** warm (`100.0%` reuse, `11.34 – 12.22 GB` active Metal) |
| **Coding & Reasoning Verified** | Full 3,616-token Three.js WebGL app, Python Quicksort PASS, exact `process_queue` JSON, and `3/3` Expense Policy JSON |

---

## Prerequisites

- **Apple Silicon Mac** (M1 / M2 / M3 / M4) running macOS
- **Python 3.10+**
- Install dependencies:

```bash
pip install -r requirements.txt
# Optional — for Vision-Language (Text + Image -> Text) MoE models:
pip install --no-deps mlx-vlm
```

### Quick 3-Second Sanity Checks (No Model Download Required)

Verify the **`2+1`-bit**, **`3+1` Dynamic-LSB**, **`4+1`-bit**, **`16+1`-bit**, **GGUF**, and **API** self-tests:

```bash
python3 scripts/test_kernels.py
python3 scripts/test_3p1.py
python3 scripts/test_16p1.py
python3 scripts/test_gguf.py
python3 scripts/test_api.py
```

---

## Step 1: One-Time Model Conversion (Offline Prep)

> **IMPORTANT — ONE-TIME ACTIVITY:**
> Model conversion is a **one-time offline preparation step** that you run **once** before executing chat.
> It downloads one HuggingFace `.safetensors` shard at a time, converts each MoE expert into 4 KB-aligned `2+1`-bit or `4+1`-bit SSD files, and extracts the tiny dense core (`dense_weights.safetensors`).
>
> Once converted, you **never need to run conversion again** — `scripts/chat.py` loads directly from the converted directory in **`~0.4 seconds`**.

### Option A: Convert to `2+1`-bit (`2.0 bpw` — Fastest & Smallest, ~19.5 GB for 80B)

```bash
python3 scripts/convert.py \
  --repo mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit \
  --out-dir ./models/qwen80b-2p1 \
  --bits 2p1 \
  --delete-shards
```

### Option B: Convert to `4+1`-bit (`3.0 bpw` — Highest Quality, ~29.3 GB for 80B)

```bash
python3 scripts/convert.py \
  --repo mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit \
  --out-dir ./models/qwen80b-4p1 \
  --bits 4p1 \
  --delete-shards
```

### Option C: Convert a Vision-Language MoE (`Text + Image → Text`) to `3+1` Dynamic-LSB (`~8.9 GB` for 30B)

```bash
python3 scripts/convert.py \
  --repo mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit \
  --out-dir ./models/qwen3-vl-30b \
  --bits 3p1 --lsb-rank 16 \
  --delete-shards
```

### Option D: Convert to `16+1`-bit (`9.0 bpw` — Lossless FP16 on Kept Weights, ~36.2 GB for `Qwen4-35B-A3B`)

```bash
python3 scripts/convert.py \
  --repo Qwen/Qwen4-35B-A3B \
  --out-dir ./models/qwen4-35b-16p1 \
  --bits 16p1 \
  --delete-shards
```

### Option E: Convert Directly from GGUF (Local File, Shards, or HuggingFace GGUF Repo)

`scripts/convert.py` uses our SOLID `nplus1_moe/converters/` pipeline and built-in zero-dependency GGUF v2/v3 reader (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ4_NL`, `IQ4_XS`, `MXFP4`) that streams one expert at a time directly into `models/convert/<model>-<bits>` (`16+1`, `4+1`, `3+1`, or `2+1`-bit):

```bash
# Unsloth Qwen4-35B-A3B GGUF (UD-Q4_K_M) -> 4+1-bit + Zero-RAM IQ4_NL SSD-PLE
# Outputs automatically to ./models/convert/qwen4-35b-a3b-gguf-4p1 when --out-dir is omitted:
python3 scripts/convert.py \
  --repo unsloth/Qwen4-35B-A3B-GGUF \
  --gguf-pattern UD-Q4_K_M \
  --bits 4p1 \
  --delete-shards

# Directly from a HuggingFace GGUF repo (e.g., DeepSeek-V4-Flash):
python3 scripts/convert.py \
  --repo huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF \
  --gguf-pattern DeepSeek-V4-Flash-Q4_K-0731.gguf \
  --out-dir ./models/convert/deepseek-v4-4p1 \
  --bits 4p1 \
  --delete-shards

# Quantize DeepSeek-V4 GGUF dense weights (14.6 GB FP16 -> 4.4 GB 4-bit) + fetch tokenizer:
python3 scripts/prepare_deepseek4.py \
  --model-dir ./models/convert/deepseek-v4-4p1 \
  --bits 4 --delete-fp16-dense
```

> **Tip:** When `--out-dir` is omitted, `scripts/convert.py` defaults to `models/convert/<model-slug>-<bits>` (e.g. `./models/convert/qwen4-35b-a3b-gguf-4p1`). `--delete-shards` removes each downloaded HuggingFace `.safetensors`/`.gguf` shard immediately after converting it, keeping your peak disk usage low. You can also point `--model` at any local directory or `.gguf` file.

---

## Step 2: Run Interactive Chat

After your one-time conversion finishes, launch interactive chat anytime (starts in `~0.4s`):

### Chat with `2+1`-bit

```bash
python3 scripts/chat.py \
  --model-dir ./models/qwen80b-2p1 \
  --bits 2p1 \
  --max-um-gb 12
```

### Chat with `4+1`-bit

```bash
python3 scripts/chat.py \
  --model-dir ./models/qwen80b-4p1 \
  --bits 4p1 \
  --max-um-gb 16
```

### Chat with `4+1`-bit (`Qwen4-35B-A3B` GGUF + 8-bit Dense + 32K Context + `12.4 GB` Metal)

```bash
python3 scripts/chat.py \
  --model-dir ./models/convert/qwen4-35b-a3b-gguf-4p1 \
  --bits 4p1 --dense-bits 8 \
  --ctx 32768 --max-tokens 4096 \
  --max-um-gb 14 --top-p 0.75 --min-k 2
```

*(Loads in `1.34s`, runs `36.9–40.1 tok/s` warm in `~12.4–13.5 GB` Metal; swap `--dense-bits 8` for `--dense-bits 4` for `44.5 tok/s` in `~11.3–12.2 GB` Metal.)*

### Chat with `16+1`-bit (`Qwen4-35B-A3B` + 8-bit Dense + 32K Context + Zero-RAM SSD-PLE)

```bash
python3 scripts/chat.py \
  --model-dir ./models/qwen4-35b-16p1 \
  --bits 16p1 --dense-bits 8 \
  --ctx 32768 --max-tokens 4096 \
  --max-um-gb 22 --top-p 0.75 --min-k 2
```

*(Swap `--dense-bits 8` for `--dense-bits 4` for up to `~48 tok/s` warm decode, or omit `--dense-bits` for pure BF16 dense.)*

### Vision-Language (`Text + Image → Text`) Chat with `3+1` Dynamic-LSB

```bash
# Interactive multi-turn Vision + Text chat (warm GPU slab, switch images with /image):
python3 scripts/vlm_chat.py \
  --model-dir ./models/qwen3-vl-30b \
  --bits 3p1 --max-um-gb 12.0 \
  --image ./photo.jpg

# Or one-shot image Q&A:
python3 scripts/vlm_chat.py \
  --model-dir ./models/qwen3-vl-30b \
  --bits 3p1 --max-um-gb 12.0 \
  --image ./photo.jpg \
  --prompt "Describe this image in detail."
```

### Useful Chat Flags & Commands

- `--ctx 32768` (`--context-length`) — Context window length in tokens (default: **`32768` / 32K**).
- `--dense-bits 8` (or `4`) — Optional runtime quantization of the BF16 dense core (keeps router gates & norms in full precision).
- `--max-um-gb 22` — Hard Unified Memory cap (in GB) for the expert slab (auto-clamped safely below Metal's working-set limit).
- `--top-p 0.75` / `--min-k 2` — Dynamic router probability + Shannon entropy (`K_eff = exp(H)`) pruning with context-warmth sorting (`--entropy-scale`, `--warmth-boost`).
- `--max-tokens 4096` — Maximum generated tokens per turn (default: `2048`).
- `--temp 0` (`--temperature`) — Sampling temperature (`0.0` = greedy deterministic decode, default: `0.0`).
- `--prefill-step-size 512` / `--kv-bits 4|8` / `--no-auto-clear` — Tune chunked 32K prefill, optional KV cache quantization, and multi-turn history retention.
- Interactive commands inside chat:
  - `/file <path> [prompt]` — Load a local document or source file directly into the 32K context.
  - `/stats` — Show live context usage, expert cache reuse, slab GB, active Metal GB, and peak RSS.
  - `/clear` — Reset conversation history & prompt warmth while keeping the GPU expert slab warm.
  - `/quit` — Exit cleanly.
  - `Ctrl+C` while generating — Interrupt the current generation without exiting chat.

---

## Use in Other Projects (API — No Chat)

Once you have run the **one-time conversion** (`scripts/convert.py`), you can embed the model directly inside any Python project or serve it over HTTP without using the chat CLI.

### Option 1: Direct Python API (`NPlus1Engine`)

Install directly into your project:

```bash
pip install git+https://github.com/Adv-Baba/speed-up.git
```

Call the model directly from Python (`generate`, `stream`, `complete_messages`, `stats`):

```python
from nplus1_moe import NPlus1Engine

# Loads in ~0.4s (0 experts in RAM until needed), capped at 12 GB Unified Memory
with NPlus1Engine("./models/qwen80b-2p1", bits="2p1", max_um_gb=12.0) as engine:
    # 1. Single-shot generation
    res = engine.generate(
        "Write a Python function to merge two sorted lists.",
        system="You are a concise coding assistant.",
        max_tokens=256,
    )
    print(res.text)
    print(f"{res.tokens_per_second:.1f} tok/s | {res.reuse_pct:.1f}% reuse | {res.um_gb:.2f} GB UM")

    # 2. Token streaming (great for web apps, agents, pipelines)
    for chunk in engine.stream("Explain 2+1-bit quantization in 2 sentences.", max_tokens=128):
        print(chunk, end="", flush=True)

    # 3. OpenAI-style messages list
    res2 = engine.complete_messages(
        [
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": "List 3 Apple Silicon chips."},
        ],
        max_tokens=128,
    )
    print(res2.text)
```

### Option 2: OpenAI-Compatible Local HTTP API Server (`scripts/serve.py`)

Use the model from **any language** (JavaScript/TypeScript, Go, Rust, Python `openai` SDK, LangChain, `curl`) with zero extra server dependencies:

```bash
python3 scripts/serve.py \
  --model-dir ./models/qwen80b-2p1 \
  --bits 2p1 \
  --max-um-gb 12 \
  --port 8000
```

Call it with `curl` or any OpenAI-compatible client:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Write a 1-line Python quicksort."}],
    "max_tokens": 128
  }'
```

Or with the standard `openai` Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
resp = client.chat.completions.create(
    model="qwen80b-2p1",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

Available endpoints: `GET /health`, `GET /stats`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` (both support `"stream": true`).

---

## Repository Structure

```text
speed-up/
├── nplus1_moe/
│   ├── __init__.py          # Package exports
│   ├── api.py               # High-level NPlus1Engine Python API (generate, stream, stats)
│   ├── q2p1.py              # 2+1-bit (2.0 bpw) quantizer, 4 KB SSD store, fused Metal kernels
│   ├── q3p1.py              # 3+1 Dynamic-LSB (~2.2 bpw) quantizer, SSD store, dynamic layer skip
│   ├── q4p1.py              # 4+1-bit (3.0 bpw) quantizer, 4 KB SSD store, fused Metal kernels
│   ├── q16p1.py             # 16+1-bit (9.0 bpw lossless FP16) quantizer, SSD store, half4 Metal kernels
│   ├── ssd_ple.py           # Zero-RAM CPU-hash SSD-PLE streamer (BF16 ple_table.bin & IQ4_NL ple_iq4nl.gguf)
│   ├── moe_runtime.py       # Chunked zero-sync GPU decode, entropy/warmth router, True LRU slab, Metal memory guard
│   ├── deepseek4.py         # Native DeepSeek-V4-Flash MLX runtime (mHC, KV Compressor + Indexer)
│   ├── vlm_runtime.py       # Vision-Language (Text + Image -> Text) MoE loader via mlx-vlm
│   ├── gguf_reader.py       # Zero-dependency mmap GGUF v2/v3 reader & dequantizer (incl. IQ4_NL, IQ4_XS, IQ2_XXS)
│   └── converters/          # SOLID model converter package (default output: models/convert/)
│       ├── __init__.py      # Converter factory (create_converter) & package exports
│       ├── base.py          # ConvertConfig, PacketEncoder, DenseMapper, ModelConverter ABCs & HF helpers
│       ├── encoders.py      # Q2P1 / Q3P1 / Q4P1 / Q16P1 encoders + EncoderRegistry
│       ├── mappers.py       # Qwen4GGUFDenseMapper (DeltaNet V-head un-permutation) + DenseMapperRegistry
│       ├── vision_mappers.py        # GGUF mmproj vision tower -> HF `model.visual.*` dense weights
│       ├── gguf_converter.py        # Streaming GGUF -> n+1-bit + Zero-RAM IQ4_NL SSD-PLE converter
│       └── safetensors_converter.py # Streaming HF/local Safetensors -> n+1-bit + BF16 SSD-PLE converter
├── scripts/
│   ├── convert.py           # Thin CLI entry point for SOLID converters (outputs to models/convert/)
│   ├── prepare_deepseek4.py # 4-bit dense quantizer + tokenizer fetcher for GGUF DeepSeek-V4
│   ├── chat.py              # Interactive terminal chat CLI with auto-context reset & memory guard
│   ├── vlm_chat.py          # Interactive & one-shot Vision-Language (Text + Image -> Text) CLI
│   ├── serve.py             # OpenAI-compatible HTTP API server (zero extra dependencies)
│   ├── test_kernels.py      # Fast (<3s) standalone 2+1 & 4+1 Metal kernel self-test
│   ├── test_3p1.py          # Fast (<3s) 3+1 Dynamic-LSB & Dynamic Layer Skip self-test
│   ├── test_16p1.py         # Fast (<3s) 16+1-bit lossless FP16 Metal kernel & SSD store self-test
│   ├── test_gguf.py         # Fast (<1s) GGUF v3 reader & dequantizer self-test
│   ├── test_api.py          # Fast (<1s) NPlus1Engine & HTTP server unit test
│   └── test_mmproj.py       # Fast GGUF mmproj -> HF vision-tower export test (no model download)
├── backend/                 # Tt aiStudio Python backend (FastAPI): chat, OpenAI API, plugins/MCP, automations, agents
│   ├── main.py              # `python -m backend.main` -> studio API on 127.0.0.1:7860
│   ├── config.py            # AppSettings (TT_* env overrides: models root, engine root, ports, data dir)
│   ├── core/ api/ plugins/ automation/ agents/ storage/
│   └── tests/               # pytest suite (mock engine, no model download)
├── pyproject.toml           # Pip-installable package config
├── requirements.txt
├── LICENSE                  # MIT License
└── README.md
```

### Tt aiStudio Python backend (`backend/`)

A FastAPI service on top of `NPlus1Engine` that shares one warm expert slab between chat sessions, an
OpenAI-compatible API, custom endpoints, plugins/MCP tools, scheduled automations and a multi-agent
project runner. From the repository root:

```bash
pip install -r requirements.txt -r backend/requirements.txt
python -m backend.main                                         # studio API on http://127.0.0.1:7860
TT_MOCK_ENGINE=1 python -m pytest backend/tests -q            # tests (mock engine, no model needed)
```

Converted models are read from `models/convert/` (override with `TT_MODELS_ROOT`); app data lives in
`~/.tt-aistudio` (override with `TT_DATA_DIR`).

---

## Low-Level Kernel Usage

You can also use the `2+1`-bit or `4+1`-bit quantizer and Metal kernels directly in Python:

```python
import numpy as np
import mlx.core as mx
from nplus1_moe import (
    quantize_2p1bit_sorted,
    quantize_4p1bit_sorted,
    q2p1_batched_matvec,
    q4p1_batched_matvec,
)

# Quantize any (N, K) weight matrix (K divisible by 64)
W = np.random.randn(512, 2048).astype(np.float32) * 0.02
masks, vals, scales = quantize_2p1bit_sorted(W)  # or quantize_4p1bit_sorted(W)

x = mx.random.normal((1, 2048)).astype(mx.float16)
y = q2p1_batched_matvec(x, mx.array(masks), mx.array(vals), mx.array(scales))
mx.eval(y)
```

---

## Support This Project

If you find `speed-up` (`2+1`-bit / `4+1`-bit sparse Metal quantization) useful and would like to support further open-source work:

[![Donate via PayPal](https://img.shields.io/badge/Donate_via_PayPal-@mrRak-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/mrRak)

PayPal: **[@mrRak](https://paypal.me/mrRak)** (`https://paypal.me/mrRak`)

---

## License

MIT License — see [LICENSE](LICENSE).
