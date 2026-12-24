# unified-memory-LLM-research (`nplus1-moe`)

[![Donate via PayPal](https://img.shields.io/badge/Donate-PayPal-00457C?logo=paypal&logoColor=white)](https://paypal.me/mrRak)

![1+4 Coordinated Interlinked Pillars & N+1 Sparse Architecture](docs/brahma_1plus4_architecture.png)

## Brahma-21L Architecture & Verified SFT LoRA Progress (`develop/unified-memory-brahma`)

![Brahma-21L Cognitive Chunking & Subtle System Controller Architecture](docs/brahma_21l_architecture.png)

- **Interactive Architecture & Docs:**
  - [Brahma-21L Architecture HTML (`docs/brahma_21l_architecture.html`)](docs/brahma_21l_architecture.html)
  - [Brahma-21L Layer Explorer (`docs/brahma_21l_explorer.html`)](docs/brahma_21l_explorer.html)
  - [Architecture & Build Memory (`docs/memory.md`)](docs/memory.md)
- **Model Layout:** `21` compressed `1+4` MoE layers (`P0` Logic/Reasoning, `P1` Math/Coding, `P2` Saved Memory/Vision, `P3` Philosophy/Emotion + always-active `+1` Shared Knowledge `K`) + `19` escaped 256-expert layers (`16+1` bit) + `40.96 GB` zero-RAM SSD-PLE tables.
- **Verified Controller-Off SFT LoRA Results (`scripts/colab_brahma_sft.py`, `nplus1_moe/sft_lora.py`):**

| Model / Checkpoint | GSM8K (50) | HumanEval (30) | MBPP (30) | Total (110) |
| :--- | :---: | :---: | :---: | :---: |
| Before SFT (controller off) | 4.0% (2) | 3.3% (1) | 3.3% (1) | **4 / 110 (3.6%)** |
| Previous 21L ceiling (`Comp21L_from16p1`) | 16.0% (8) | 13.3% (4) | 3.3% (1) | **13 / 110 (11.8%)** |
| SFT LoRA (`100 steps`, 400 examples, val loss `0.5506`) | 22.0% (11) | 20.0% (6) | 23.3% (7) | **24 / 110 (21.8%)** |
| **SFT LoRA Full 1024 (`Step 1,600`, val loss `0.4666`)** | **22.0% (11)** | **30.0% (9)** | **33.3% (10)** | **30 / 110 (27.3%)** |

---

**Run 30B–300B+ Mixture-of-Experts (MoE) Text & Vision-Language LLMs on Unified Memory machines — Apple Silicon (`M1–M6+`), Intel (`Core Ultra / x86_64`), and Qualcomm Snapdragon (`X Elite / X Plus / X2 ARM64`) — without loading the full model into RAM.**

This repository combines two co-designed architectural patterns:

1. **`1+4` Knowledge-First Threshold-Gated `4!` (`24`-Way) Factorial & Independent/Interlinked Pillar Routing (`4 + 1` MoE Compression):**
   - Compresses 256-expert MoE layers into **1 always-active `+1` Knowledge Pillar + 4 independently capable, internally interlinked specialist pillars** (`Reasoning`, `Code/Math`, `World Facts`, `Synthesis`) via active-first mass-balanced co-activation clustering, neuron alignment, and **closed-loop sequential STE distillation** (`_ste_q4p1` / `_ste_q16p1`) with independent solo (`solo_loss`) + pillar orthogonality (`ortho_loss`) regularization and a **64 MB streaming safetensors patcher** (`0.06 GB` save RAM even on 44 GB BF16 PLE checkpoints).
   - At runtime, the **`+1` Knowledge Pillar runs first** and evaluates the fast direct `+1 -> 4` gate `gate(x_cur + k_out)`. **Threshold-Gated `4!` Early-Exit:** whenever direct `+1 -> 4` already satisfies `conf_direct >= loop_threshold`, the full **`4! = 24`-way symmetric-group (`S_4`) factorial expansion** (`perm_gate` + dynamic chain coupling) is **bypassed completely** and generation exits in 1 pass; only ambiguous/hard tokens below `loop_threshold` escalate into all `4! = 24` ordered pathways and iterative refinement loops (up to `max_loops`), with hardware zero-weight Metal skipping on inactive loops.
   - **Independent Capability + Internal Interconnection:** every pillar preserves standalone capability (`w_total = gamma * probs + sigma(link_mix) * (probs @ L_off)`, plus standalone `run_independent_pillar(pillar_idx, x)` execution) alongside learned static + `4!`-conditioned inter-pillar coupling.
   - **Hybrid Water-Filling Slab (`14L 1+4 + 26L Escaped`):** keeps all 14 compressed `1+4` layers **100% resident** (`0.25 GB` in `4+1` / `0.76 GB` in `16+1`) and flows all remaining unified memory budget to the 26 escaped 256-expert layers (including PLE, arithmetic, and algebra anchor layers).
2. **`N+1`-Bit True/False Sorted Sparse Quantization (`2+1`, `3+1`, `4+1`, `16+1`) + Next-Gen Fused Kernels:**
   - **Fused Metal SRAM & Half16 Kernels (`M1–M6+`):** cooperative `threadgroup half x_sh[K_SH]` SRAM caching in gate+up (**`1.44×`** on sparse `1+4` pillars), 2-rows-per-simdgroup (16 lanes/row) Half16 down-projection for `d_ff <= 512` (**`1.31×`**, 100% SIMD occupancy across escaped layers), barrier-free L1 down-projection for `d_ff = 2048`, and periodic Metal cache flush every 256 tokens during long generations.
   - **Cross-Platform Multi-Core CPU Backend (`Intel` & `Snapdragon`):** auto-compiled C99 shared libraries (`AVX2/F16C/TZCNT` on Intel x86_64, `ARM64 NEON/FP16/RBIT+CLZ` on Qualcomm Snapdragon, Apple GCD / OpenMP multi-core threading, plus vectorized NumPy fallback) and Windows/Linux/macOS portable SSD I/O (`pread_exact`, optional `fcntl`/`termios`).
   - **Universal `--auto-tune` (`HardwareProfile`):** auto-detects Apple Silicon (`M1–M4` `g13–g16` and `M5–M6+` `g17–g18+`), Intel Core Ultra, and Qualcomm Snapdragon unified memory tiers to select optimal `dense_bits`, `kv_bits`, `max_um_gb`, `loop_threshold`, `coord_top_p`, and zero-sync chunk size.
   - **Zero-RAM SSD-PLE Streaming + 32K Context + SOLID Converters:** streams `40.96 GB` BF16 `ple_table.bin` and `11.52 GB` `IQ4_NL` `ple_iq4nl.gguf` directly from SSD at **`0.00 GB` RAM**, supports persistent SSD KV sessions (`kv_session.py`), lazy on-demand `vision_tower` streaming (`0.00 GB` idle RAM), and direct GGUF v2/v3 & Safetensors conversion into `models/convert/`.

---

## Verified `1+4` Brahma Benchmarks (`Qwen4-35B-A3B`, `4+1` & `16+1` + `4 GB` Cap)

![Verified 1+4 Brahma Benchmarks (4+1, 16+1 & 4 GB Hard Cap)](docs/brahma_1plus4_benchmarks.png)

### 1. Live Long-Context Speedup & Quality Parity (`14L 1+4 Coordinated Interlinked + 26L Escaped`, M3 Max 48 GB)

| Checkpoint / Mode | `1+4` / Escaped Slab Caps | Slab / Active Metal | Long Context Speed | Reuse / SSD | Verified Quality (`17×24`, Bat&Ball, Greeting, Code) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Previous `4+1` baseline (`2048 tok`) | — | `2.97 / 5.85 GB` | `17.5 tok/s` | `99.3%` / `0.0 MB/t` | Baseline |
| **`4+1` `1+4-14L` `--auto-tune` (`2048 tok`, `dense=8b`)** | `4/4` (14L) + `200/256` (26L) | **`7.28 / 9.44 GB`** | **`32.6 tok/s`** (**1.86×**) | **`100.0%` / `0.00 MB/t`** | **`4 / 4 PASS`** (`408`, `$0.05`, typed Py) |
| **`4+1` `1+4-14L` `--auto-tune --dense-bits 4` (`1024 tok`)** | `4/4` (14L) + `200/256` (26L) | **`6.86 GB` slab (`1.61 GB` dense)** | **`36.3 tok/s`** (**2.07×**) | **`100.0%` / `0.00 MB/t`** | **`408` PASS** (16 GB Base profile) |
| **`4+1` `1+4-14L` `--max-um-gb 4` (`512 tok`, 4 GB cap)** | `4/4` (14L) + **`130/256`** (26L) | **`3.98 / 7.30 GB`** | **`24.9 tok/s`** (**2.4× vs 16+1**) | **`99.9%`** | **`4 / 4 PASS`** (`408`, `$0.05`) |
| **`16+1` `1+4-14L` `--auto-tune` (`1024 tok`, FP16 + 41G BF16 PLE)** | `4/4` (14L) + `200/256` (26L) | **`21.09 / 25.67 GB`** | **`30.2 tok/s`** | **`100.0%` / `0.00 MB/t`** | **`4 / 4 EXACT FP16`** (`408`, `$0.05`) |
| **`16+1` `1+4-14L` `--max-um-gb 4` (`512 tok`, 4 GB cap, `dense=8b`)** | `4/4` (14L) + **`38/256`** (26L) | **`3.99 / 7.31 GB`** | **`10.4 tok/s`** | `92.6–94.4%` | `408` ✅ (exact FP16 + BF16 PLE) |

### 2. Metal Kernel Microbenchmarks (Per-Layer GPU-Synced Latency)

| Layer Shape | Previous Metal Kernel | Upgraded SRAM / Half16 Kernel | Speedup |
| :--- | :---: | :---: | :---: |
| **`4+1` Escaped 256e (`D=2048, d_ff=512, top_k=8`)** | `76.7 µs` | **`58.5 µs`** (16-lane Half16, 100% SIMD occ.) | **`1.31×`** |
| **`4+1` `1+4` Pillar (`D=2048, d_ff=2048, 1 active + 3 zero-wt`)** | `60.2 µs` | **`41.8 µs`** (`x_sh` SRAM + uniform 0-wt skip) | **`1.44×`** |
| **`16+1` `1+4` Pillar (`D=2048, d_ff=2048, 4 active FP16`)** | `178.4 µs` | **`165.3 µs`** (`x_sh` SRAM + `half4` loads) | **`1.08×`** |
| **Zero-Copy `BT=8` Tiled Prefill (`135 tok` warm slab, `4 GB` cap)** | `2,881.8 ms` (`46.8 t/s`) | **`797.5 ms` (`169.3 tok/s`)** | **`3.61×`** |
| **Zero-Copy `BT=8` Tiled Prefill (`512 tok` warm slab, `4 GB` cap)** | `12,070.9 ms` (`42.4 t/s`) | **`2,616.3 ms` (`195.7 tok/s`)** | **`4.62×`** |

### 3. Universal `--auto-tune` Hardware Profiles (`detect_hardware_profile()`)

| Silicon Family | Detected Backend | Default Dense / KV | `1+4` Loop Threshold / `top_p` | Execution Strategy |
| :--- | :--- | :---: | :---: | :--- |
| **Apple Silicon M1–M4** (`g13–g16`, 8–16 GB Base) | `apple_metal` | `4-bit` / `8-bit` KV | `0.50` / `0.80` | Metal SRAM+Half16, chunk `8`, cache flush `128` |
| **Apple Silicon M1–M4** (`g13–g16`, 24–192 GB Pro/Max/Ultra) | `apple_metal` | `8-bit` / `8-bit` KV | `0.50` / `0.80` | Metal SRAM+Half16, chunk `10`, cache flush `256` |
| **Apple Silicon M5–M6+** (`g17–g18+`, 24–512 GB) | `apple_metal` | `8-bit` / `8-bit` KV | `0.50` / `0.80` | Metal SRAM+Half16, chunk **`12`**, slab up to `48 GB` (≤85% WS) |
| **Intel Core Ultra / x86_64** (macOS / Linux / Windows) | `intel_x86_cpu` | `4-bit` / `8-bit` KV | `0.50` / `0.80` | C99 `AVX2/F16C/TZCNT` + GCD/OpenMP, exact CPU early-exit |
| **Qualcomm Snapdragon X Elite / X Plus / X2** (Win/Linux ARM64) | `snapdragon_arm64_cpu` | `4-bit` / `8-bit` KV | `0.50` / `0.80` | C99 `ARM64 NEON/FP16/RBIT+CLZ` + OpenMP, exact CPU early-exit |

---

## How the `1+4` & `N+1` Design Patterns Work Together

### A. `1+4` Knowledge-First Threshold-Gated `4!` (`24`-Way) & Independent/Interlinked Pillar Pattern

Every compressed MoE layer replaces 256 fragmented routed experts with **1 always-active `+1` Knowledge Pillar** and **4 wide (`d_ff = 2048`), independently capable & internally interlinked specialist pillars**:

```text
x_cur ──► [+1 Knowledge Pillar (always active)] ──► k_out
                        │
                        ▼  Stage 1: Fast Direct +1 -> 4 Check (@mx.compile)
            direct_logits = gate(x_cur + k_out)
            probs_d, conf_d = adaptive_top_p(direct_logits, k in 1..4)
                        │
        ┌───────────────┴───────────────────────────────┐
        │ conf_d >= loop_threshold (FAST PATH)          │ conf_d < loop_threshold (ESCALATE TO 4!)
        ▼  SKIP 4! (0 perm_gate compute, 1 loop!)       ▼  Stage 2: 4! = 24-Way S_4 Factorial Routing
   w = gamma*probs_d + mix*(probs_d @ L_static)    q_perm = softmax(perm_gate(x_cur + k_out))   [24 paths]
                                                   logits_f = direct_logits + 0.5*(q_perm @ perm_prios)
                                                   L_off = L_static + beta*(q_perm @ perm_adj)  [a0->a1->a2->a3]
                                                   w = gamma*probs_f + mix*(probs_f @ L_off)
        └───────────────┬───────────────────────────────┘
                        ▼  Independent + Interlinked 4 Pillars (P0..P3, also runnable standalone)
            if conf >= loop_threshold or ||dy||/||y|| < loop_tol:
                return y_routed + k_out   (remaining loops skipped in Metal!)
            else:
                x_cur = x + fb * y_routed  ──► repeat (up to max_loops)
```

### B. `N+1`-Bit True/False Sorted Sparse Quantization (`2+1`, `3+1`, `4+1`, `16+1`)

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
        + 1 × FP16 scale per row (for 2+1 / 4+1; none needed for 16+1 FP16)
```

| Format | Mask | Values (16 active) | Effective Bits/Weight | 35B / 80B MoE SSD Size | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`16+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `float16` (16 × FP16, no scales) | **`9.0 bpw`** | `23.2 GB` (`1+4-14L`) / `~87 GB` (80B) | **Zero quantization error** on kept weights (exact FP16 + 50% hardware skip) |
| **Standard 4-bit** | none | 32 × 4-bit | `4.5 bpw` | `43.5 GB` (80B) | Baseline reference |
| **`4+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `uint64` (16 × 4-bit) | **`3.0 bpw`** | **`13 GB` (`35B 1+4-14L`)** / **`29.3 GB` (80B)** | Best speed/RAM/quality balance (`32.6–36.3 tok/s`, **`24.9 tok/s @ 4 GB`**) |
| **`3+1` Dynamic-LSB** | `uint32` (1 bit/wt) | `uint32` (16 × 2-bit) + rank-16 `b0` | **`~2.2 bpw`** | **`~8.9 GB` (30B VL)** / **`~22 GB` (80B)** | Vision-Language MoE + dynamic layer skip |
| **`2+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `uint32` (16 × 2-bit) | **`2.0 bpw`** | **`19.5 GB` (80B)** | Maximum compression & smallest footprint |

During inference, the Metal GPU (`ctz(mask)`), Intel CPU (`TZCNT`), and Snapdragon ARM64 CPU (`RBIT + CLZ`) loop **only 16 times** per 32-weight block — zero wasted multiplies on pruned weights.

---

## Full Visual Benchmark & Live Session Gallery

### 1. Multi-Model MoE Scorecard & Vision-Language (`3+1` Dynamic-LSB) Proof

![Visual Benchmark & Vision-Language Proof](docs/benchmark_showcase.png)

#### `Qwen3-Next-80B-A3B-Instruct` Quality & Multi-Turn Speed (Apple M3 Max 48 GB)

| Format | SSD Size | WikiText PPL (↓) | Python `pass@1` | Math / Logic | Top-1 Match vs 4-bit | Warm Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lossless 4-bit (baseline) | 43.5 GB | `3.297` | `4 / 4` | `3 / 3` | `100.0%` | — |
| **`4+1`-bit (`16:32`)** | **29.3 GB** | **`3.656`** | **`4 / 4`** | **`3 / 3`** | **`93.2%`** | **`25.5 – 34.7 tok/s`** |
| **`2+1`-bit (`16:32`)** | **19.5 GB** | **`3.781`** | **`4 / 4`** | **`3 / 3`** | **`88.8%`** | **`25.5 – 26.6 tok/s`** |

#### Vision-Language MoE (`Qwen3-VL-30B-A3B-Instruct`, `3+1` Dynamic-LSB)
- **Model Load:** `0.48 s` (`~8.9 GB` SSD packfile) | **Speed:** `13.2 – 14.1 tok/s` | **Peak UM:** `11.45 GB` | **Accuracy:** `8 / 8` objects + exact handwritten OCR (`"3+1 MoE Ready!"`).

---

### 2. Lossless Sparse FP16 (`Qwen4-35B-A3B`, `16+1`-bit `9.0 bpw` + Zero-RAM `40.96 GB` BF16 SSD-PLE + 32K Context)

![Qwen4-35B-A3B 16+1-bit + 8-bit Dense + 32K Context Live Session](docs/qwen4_35b_16p1_32k_live.png)

| Metric | Measured Result (Apple M3 Max 48 GB) |
| :--- | :--- |
| **PLE N-Gram Tables (`40.96 GB` BF16)** | **`0.00 GB` RAM** (CPU-side hashing + 65K-row LRU cache + parallel `pread`, exact BF16) |
| **Dense Core in RAM** | **`3.02 GB`** (`--dense-bits 8`) / **`1.61 GB`** (`--dense-bits 4`) / `5.65 GB` (BF16) |
| **Decode Speed (`--dense-bits 8`)** | **`22.3 tok/s`** cold → **`27.9 – 36.2 tok/s`** warm (`99.7% – 100.0%` reuse, `24.55 – 24.70 GB` Metal) |
| **Decode Speed (`--dense-bits 4`)** | **`23.2 tok/s`** cold → **`34.8 – 48.2 tok/s`** warm (`99.9% – 100.0%` reuse, `23.9 GB` Metal) |
| **32K Long-Context Verified** | Exact Python `process_queue` JSON, conflicting-policy JSON (`3/3`), and 5.4K-token `/file` needle (`COBALT-7749-FALCON`) |

---

### 3. Brahma `4+1`-Bit GGUF + `1+4` Coordinated Interlinked + Zero-RAM `IQ4_NL` SSD-PLE (`13 GB` Disk, `9.4 GB` Metal / `4 GB` Cap)

![Qwen4-35B-A3B Brahma 4+1-bit GGUF + 1+4 Coordinated Interlinked + Zero-RAM IQ4_NL SSD-PLE Live Session](docs/brahma_4p1_gguf_1plus4_live.png)

*Live verified `1+4` Brahma session (`qwen4-35b-4p1-1plus4-14L`, built from `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`): `32.6 tok/s` across 2,048 tokens (`100.0%` reuse, `0.00 MB/tok` SSD, `7.28 GB` slab / `9.44 GB` Metal) and `24.9 tok/s` under a hard `4 GB` slab cap (`130/256` escaped experts, `99.9%` reuse, `408` & `$0.05` PASS).*

| Metric | Measured Result (`qwen4-35b-4p1-1plus4-14L`, Apple M3 Max 48 GB) |
| :--- | :--- |
| **Source Model & Checkpoint Size** | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`) → `models/convert/qwen4-35b-4p1-1plus4-14L` (**`13 GB`** total on disk) |
| **PLE N-Gram Tables (`11.52 GB` `IQ4_NL` GGUF)** | **`0.00 GB` RAM** (streamed directly via `SSDGGUFNgramStore`; `0.9974` cosine parity vs BF16) |
| **Decode Speed (`--auto-tune`, `dense=8b` / `4b`)** | **`32.6 tok/s`** (`q8`, 2,048 tok, `100.0%` reuse) / **`36.3 tok/s`** (`q4`, 1,024 tok, `1.61 GB` dense) |
| **Hard 4 GB Cap (`--max-um-gb 4`)** | **`24.9 tok/s`** (`99.9%` reuse, `3.98 GB` slab / `7.30 GB` Metal, `4/4` quality PASS) |

---

## Prerequisites & Quick Self-Tests

- **Hardware:** Apple Silicon (`M1 / M2 / M3 / M4 / M5 / M6+` macOS), Intel (`Core Ultra / x86_64` macOS/Linux/Windows), or Qualcomm Snapdragon (`X Elite / X Plus / X2` Windows/Linux ARM64)
- **Python 3.10+**

```bash
pip install -r requirements.txt
# Optional — for Vision-Language (Text + Image -> Text) MoE models:
pip install --no-deps mlx-vlm
```

### Fast Self-Tests (No Model Download Required)

```bash
python3 scripts/test_kernels.py             # 2+1, 4+1, 16+1 Metal + Intel/Snapdragon C99 + NumPy + M1-M6+ auto-tuner
python3 scripts/test_pillar_compressor.py   # 10/10 1+4 coordinated interlinked loop, STE, closed-loop & streaming save
python3 scripts/test_knowledge_pillar.py    # +1 Knowledge Pillar anchor & synthesis tests
python3 scripts/test_knowledge_mcp.py       # Live +1 Knowledge Pillar MCP server (HTTP + stdio + FTS5)
python3 scripts/test_kv_session.py          # Persistent SSD KV session cache tests
python3 scripts/test_3p1.py                 # 3+1 Dynamic-LSB & Dynamic Layer Skip
python3 scripts/test_16p1.py                # 16+1-bit lossless FP16 Metal & SSD store
python3 scripts/test_gguf.py                # GGUF v2/v3 reader & dequantizers
python3 scripts/test_api.py                 # NPlus1Engine & HTTP server
```

---

## Step 1: One-Time Conversion & Optional `1+4` Pillar Compression

### 1A. Convert Any HF Safetensors or GGUF MoE into `models/convert/`

```bash
# Unsloth Qwen4-35B-A3B GGUF -> 4+1-bit (3.0 bpw) + Zero-RAM IQ4_NL SSD-PLE
python3 scripts/convert.py \
  --repo unsloth/Qwen4-35B-A3B-GGUF \
  --gguf-pattern UD-Q4_K_M \
  --bits 4p1 \
  --delete-shards

# Exact Lossless FP16 16+1-bit (9.0 bpw) + Zero-RAM BF16 SSD-PLE
python3 scripts/convert.py \
  --repo Qwen/Qwen4-35B-A3B \
  --out-dir ./models/convert/qwen4-35b-16p1 \
  --bits 16p1 \
  --delete-shards

# Vision-Language MoE (Qwen3-VL-30B-A3B) -> 3+1 Dynamic-LSB (~8.9 GB)
python3 scripts/convert.py \
  --repo mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit \
  --out-dir ./models/convert/qwen3-vl-30b \
  --bits 3p1 --lsb-rank 16 \
  --delete-shards
```

### 1B. Compress into a `1+4` Coordinated Interlinked Pillar Checkpoint (`4+1` or `16+1`)

```bash
# 4+1-bit 1+4 Coordinated Interlinked Checkpoint (13 GB total, 32.6–36.3 tok/s, 24.9 tok/s @ 4 GB cap)
python3 scripts/compress_4plus1.py \
  --model-dir ./models/convert/qwen4-35b-a3b-gguf-4p1 \
  --out-dir ./models/convert/qwen4-35b-4p1-1plus4-14L \
  --source-bits 4p1 --bits 4p1 \
  --pillar-intermediate-size 2048 \
  --escape-layers 0,1,11,12,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,32,33,36,38,39 \
  --calibrate-steps 128 --lora-rank 32 --shared-lora-rank 0 \
  --loop-threshold 0.75

# 16+1-bit Lossless FP16 1+4 Coordinated Interlinked Checkpoint (30.2 tok/s, exact FP16 + BF16 PLE)
python3 scripts/compress_4plus1.py \
  --model-dir ./models/convert/qwen4-35b-16p1 \
  --out-dir ./models/convert/qwen4-35b-16p1-1plus4-14L \
  --source-bits 16p1 --bits 16p1 \
  --pillar-intermediate-size 2048 \
  --escape-layers 0,1,11,12,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,32,33,36,38,39 \
  --calibrate-steps 128 --lora-rank 32 --shared-lora-rank 0 \
  --loop-threshold 0.75
```

---

## Step 2: Run Interactive Chat (`--auto-tune` + Embedded `[Knowledge-MCP]` Logger)

`scripts/chat.py` automatically starts an **in-process `+1` Knowledge Pillar MCP server** (`http://127.0.0.1:8765/mcp`, `0.00 GB` extra GPU RAM) that logs every MCP tool call right inside chat — no separate MCP process needed!

```bash
# 4+1-bit 1+4 Coordinated Interlinked (32.6 tok/s @ 2048 tok, 100% reuse; add --dense-bits 4 for 36.3 tok/s)
python3 scripts/chat.py \
  --model-dir ./models/convert/qwen4-35b-4p1-1plus4-14L \
  --bits 4p1 --auto-tune --session brahma-4p1

# 16+1-bit Lossless FP16 1+4 Coordinated Interlinked (30.2 tok/s, 40.96 GB BF16 PLE @ 0.00 GB RAM)
python3 scripts/chat.py \
  --model-dir ./models/convert/qwen4-35b-16p1-1plus4-14L \
  --bits 16p1 --auto-tune --session brahma-16p1

# Hard 4 GB Unified Memory Cap:
#   4+1 1+4-14L -> 24.9–28.1 tok/s @ 99.9% reuse | Base 4+1 256e -> 20.3–24.9 tok/s (100% OCR/JSON/French/CSP)
python3 scripts/chat.py \
  --model-dir ./models/convert/qwen4-35b-4p1-1plus4-14L \
  --bits 4p1 --auto-tune --max-um-gb 4 --dense-bits 8 --session brahma-4p1-4gb

# Base 4+1 (256e, L2-L10 lexical layers intact) @ 4 GB Cap — best for strict OCR, raw JSON, CSP & French:
python3 scripts/chat.py \
  --model-dir ./models/convert/qwen4-35b-a3b-gguf-4p1 \
  --bits 4p1 --auto-tune --max-um-gb 4 --dense-bits 8 --session brahma-base-4gb

# Vision-Language Chat (3+1 Dynamic-LSB)
python3 scripts/vlm_chat.py \
  --model-dir ./models/convert/qwen3-vl-30b \
  --bits 3p1 --max-um-gb 12.0 --image ./photo.jpg
```

### Key Runtime Flags & Chat Commands
- `--auto-tune` — Auto-selects `dense_bits`, `kv_bits`, `max_um_gb`, `cache_flush_interval`, `loop_threshold`, `coord_top_p`, and zero-sync settings for **Apple M1–M6+**, **Intel Core Ultra / x86_64**, or **Qualcomm Snapdragon X**.
- `--loop-threshold 0.50` / `--coord-top-p 0.80` — Runtime overrides for `1+4` interlinked loop convergence and adaptive `1..4` pillar selection.
- `--cache-flush-interval 256` — Periodically flushes dead Metal buffers every N decode tokens during long generations (`0` = disable).
- `--max-um-gb 4` — Hard Unified Memory cap (GB) for the expert slab (water-filling keeps all `1+4` layers 100% resident first).
- `--session mychat` — Persist conversation history and KV cache to SSD (`~/.tt-aistudio/kv-cache/`) for bit-identical reload across restarts (`KL = 0.00000 nats`).
- `--no-mcp` / `--mcp-port 8765` / `--mcp-db <path>` / `--mcp-live-url <url>` — Control the embedded `+1` Knowledge Pillar MCP server (defaults to using the already-loaded live model in-process with zero extra RAM).
- Clean multi-turn isolation: automatically strips both closed `<think>...</think>` and unclosed `<think>` blocks from history and auto-clears unrelated task switches (`>32` tokens, ignoring generic schema/formatting words) while preserving real follow-ups.
- Interactive commands: `/file <path> [prompt]`, `/translate <lang> <text>`, `/know <key> = <content>`, `/mcp`, `/stats`, `/clear`, `/quit`.

---

## Use in Other Projects (Python API, HTTP Server & Tt aiStudio Backend)

### Option 1: Direct Python API (`NPlus1Engine`)

```bash
pip install git+https://github.com/Adv-Baba/unified-memory-LLM-research.git
```

```python
from nplus1_moe import NPlus1Engine, detect_hardware_profile

print(detect_hardware_profile())

with NPlus1Engine("./models/convert/qwen4-35b-4p1-1plus4-14L", bits="4p1", auto_tune=True) as engine:
    res = engine.generate("What is 17 * 24? Show the final number clearly.", max_tokens=256)
    print(res.text)
    print(f"{res.tokens_per_second:.1f} tok/s | {res.reuse_pct:.1f}% reuse | {res.um_gb:.2f} GB slab")

    for chunk in engine.stream("Explain 1+4 interlinked MoE pillars in 2 sentences.", max_tokens=128):
        print(chunk, end="", flush=True)
```

### Option 2: OpenAI-Compatible Local HTTP Server (`scripts/serve.py`)

```bash
python3 scripts/serve.py \
  --model-dir ./models/convert/qwen4-35b-4p1-1plus4-14L \
  --bits 4p1 --auto-tune --port 8000
```

Available endpoints: `GET /health`, `GET /stats`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` (`"stream": true` supported).

### Option 3: Live `+1` Knowledge Pillar MCP Server (Embedded in `chat.py` or Standalone)

- **Embedded (default):** Automatically starts inside `scripts/chat.py` on `http://127.0.0.1:8765/mcp` (`0.00 GB` extra GPU RAM) using the already-loaded model (`embedded-live`) and logs every tool call live in chat (`[Knowledge-MCP] ...`).
- **Pure dynamic translation:** `knowledge_translate` uses **zero hardcoded static seeds** — every translation runs dynamically through the live inference bridge with strict `system`/`user` role isolation (immune to prompt injection) and automatic `<think>` stripping. The SQLite FTS5 store starts empty (`0` entries) and only holds user-added knowledge (`/know` / `knowledge_upsert`).
- **Standalone CLI** (runs even on headless/Intel/Snapdragon/Linux machines without `mlx`):

```bash
# Optional standalone mode (Streamable HTTP on :8765/mcp; also supports --transport stdio)
python3 scripts/knowledge_mcp_server.py \
  --transport http --host 127.0.0.1 --port 8765 \
  --live-server-url http://127.0.0.1:8000/v1
```

Exposes 6 MCP tools (`knowledge_translate`, `knowledge_lookup`, `knowledge_upsert`, `knowledge_delete`, `knowledge_ask`, `knowledge_status`). Connect from any MCP client (`backend/` via `POST /api/mcp` or any Streamable HTTP / stdio MCP client) using URL `http://127.0.0.1:8765/mcp` (and set policy to `allow`).

### Option 4: Tt aiStudio Python Backend (`backend/`)

FastAPI service on `NPlus1Engine` sharing one warm expert slab across chat sessions, OpenAI-compatible endpoints, custom APIs, plugins/MCP tools, automations, and multi-agent projects:

```bash
pip install -r requirements.txt -r backend/requirements.txt
python -m backend.main                                        # Studio API on http://127.0.0.1:7860
TT_MOCK_ENGINE=1 python -m pytest backend/tests/test_core_*.py -q
```

---

## Repository Structure

```text
unified-memory-LLM-research/
├── nplus1_moe/
│   ├── __init__.py            # Package exports (incl. HardwareProfile, detect_hardware_profile)
│   ├── api.py                 # High-level NPlus1Engine Python API (auto_tune, KV sessions, cache flush)
│   ├── q2p1.py                # 2+1-bit (2.0 bpw) quantizer, portable pread_exact SSD store, Metal kernels
│   ├── q3p1.py                # 3+1 Dynamic-LSB (~2.2 bpw) quantizer, SSD store, dynamic layer skip
│   ├── q4p1.py                # 4+1-bit (3.0 bpw) Metal SRAM/Half16 + Intel/Snapdragon C99/NumPy kernels
│   ├── q16p1.py               # 16+1-bit (9.0 bpw FP16) Metal SRAM/Half16 + Intel/Snapdragon C99/NumPy kernels
│   ├── knowledge_pillar.py    # +1 Knowledge Pillar extraction & synthesis (keep_shared / centroid / residual)
│   ├── knowledge_mcp.py       # Live +1 Knowledge Pillar MCP Server (SQLite FTS5 + live bridge, HTTP & stdio)
│   ├── pillar_compressor.py   # 256 -> 1+4 coordinated interlinked compressor, closed-loop STE, 64MB streaming save
│   ├── kv_session.py          # Persistent SSD KV cache & multi-turn session manager
│   ├── ssd_ple.py             # Zero-RAM CPU-hash SSD-PLE streamer (40.96 GB BF16 & 11.52 GB IQ4_NL GGUF)
│   ├── moe_runtime.py         # 1+4 @mx.compile router, water-filling slab, M1-M6+/Intel/Snapdragon auto-tuner
│   ├── deepseek4.py           # Native DeepSeek-V4-Flash MLX runtime (mHC, KV Compressor + Indexer)
│   ├── vlm_runtime.py         # Vision-Language (Text + Image -> Text) MoE loader via mlx-vlm
│   ├── gguf_reader.py         # Zero-dependency mmap GGUF v2/v3 reader & dequantizer
│   └── converters/            # SOLID converter package (GGUF, Safetensors, mmproj vision mapper)
├── scripts/
│   ├── convert.py             # One-time GGUF / Safetensors -> N+1-bit converter (outputs to models/convert/)
│   ├── build_knowledge_pillar.py # Build/inspect standalone +1 Knowledge Pillar
│   ├── knowledge_mcp_server.py   # Live +1 Knowledge Pillar MCP Server CLI (Streamable HTTP + stdio, stdlib-only)
│   ├── compress_4plus1.py     # Compress 256e MoE -> 1+4 coordinated interlinked pillar checkpoint (4p1/16p1)
│   ├── prepare_deepseek4.py   # 4-bit dense quantizer + tokenizer fetcher for GGUF DeepSeek-V4
│   ├── chat.py                # Interactive CLI (--auto-tune, --loop-threshold, --coord-top-p, --session)
│   ├── vlm_chat.py            # Interactive & one-shot Vision-Language CLI
│   ├── serve.py               # OpenAI-compatible HTTP API server
│   ├── test_kernels.py        # 2+1, 4+1, 16+1 Metal + Intel/Snapdragon CPU + M1-M6+ HardwareProfile tests
│   ├── test_pillar_compressor.py # 10/10 1+4 coordinated loop, STE, closed-loop & streaming patcher tests
│   ├── test_knowledge_pillar.py  # +1 Knowledge Pillar unit tests
│   ├── test_knowledge_mcp.py     # Knowledge Pillar MCP server end-to-end tests (HTTP + stdio)
│   ├── test_kv_session.py     # Persistent KV session cache tests
│   └── test_3p1.py / test_16p1.py / test_gguf.py / test_api.py / test_mmproj.py
├── backend/                   # Tt aiStudio FastAPI backend (chat, OpenAI API, plugins/MCP, agents)
├── docs/
│   ├── brahma_1plus4_architecture.png  # 1+4 coordinated interlinked + N+1 + M1-M6+/Intel/Snapdragon diagram
│   ├── brahma_1plus4_benchmarks.png    # Live verified 4+1, 16+1 & 4 GB hard cap benchmark showcase
│   ├── benchmark_showcase.png          # Multi-model MoE scorecard & 3+1 Vision-Language proof
│   ├── qwen4_35b_16p1_32k_live.png     # Qwen4-35B 16+1 FP16 + 32K context live terminal session
│   └── brahma_4p1_gguf_1plus4_live.png # Qwen4-35B Brahma 4+1 GGUF + 1+4 + IQ4_NL SSD-PLE & 4 GB cap session
├── pyproject.toml
├── requirements.txt
├── LICENSE                    # MIT License
└── README.md
```

---

## Support This Project

If you find `unified-memory-LLM-research` (`nplus1-moe`) useful and would like to support further open-source work:

[![Donate via PayPal](https://img.shields.io/badge/Donate_via_PayPal-@mrRak-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/mrRak)

PayPal: **[@mrRak](https://paypal.me/mrRak)** (`https://paypal.me/mrRak`)

---

## License

MIT License — see [LICENSE](LICENSE).
