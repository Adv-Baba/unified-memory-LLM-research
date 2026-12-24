# Brahma-21L Cognitive Chunking & Subtle System Controller — Architecture & Build Memory

**Date:** 2026-12-18  
**Workspace:** `/Users/rakesh/speed-up`  
**Git Repo & Branch:** `/Users/rakesh/speed-up/nplus1-moe` on `develop/unified-memory-brahma` *(uncommitted until 21L build & eval are verified)*  
**Source Teacher Model (40L `16p1`):** `/Users/rakesh/speed-up/models/convert/qwen4-35b-16p1`  
**Target Output Model:** `/Users/rakesh/speed-up/models/convert/qwen4-35b-16p1-Brahma21L-CogChunk-7E`  
**Live Build Log:** `/Users/rakesh/speed-up/mac_eval4/logs/brahma_21l_build.log`

---

## 1. Core Architecture (`Brahma-21L`, `16p1`)

| Component | Configuration |
|---|---|
| Compressed layers | **21** (`--preset-21l`) |
| Full-size escaped layers | **19** (`16p1`) |
| Precision | **16p1** |
| Shared Knowledge (`+1`) | Always active (`K`), `21 × K` (1 per compressed layer), partitioned internally into **7 Knowledge segments** |
| Cognitive Pillars (`+4`) | **84 total routed pillar experts** (`21` layers × `4` pillars): **`21 × P0`** (Logic + Reasoning), **`21 × P1`** (Math + Coding), **`21 × P2`** (Saved Memory + Vision), **`21 × P3`** (Philosophy + Emotion) — all 6 pairwise interlinks (`P0↔P1..P2↔P3`) + up to **3 mini-loops** per pillar |
| Shared Global Modules | **`22` `CognitiveChunkBank`s total** (`21` per-layer local banks `brahma.layer_chunk_banks.{0..20}.*` + `1` common Final/Master bank `brahma.subtle_controller.chunk_bank.*`, blended by `brahma.layer_chunk_mix_logits`, linked by **RDBMS-style `PK/FK` slot index** `master_pk_ids` / `local_fk_maps` with validated `sync_layer_to_master(min_cosine=0.85)` so noisy layers cannot corrupt the Master bank), `1 × SubtleSystemController` (7 Energy Blocks `E1–E7`, 3 Nadis, `e2_to_e1_net`, `L6` `internet_bridge_net`), `1 × vision_tower` (image encoder feeding all 21 `P2` pillars) |
| Factorial Routing | `4! = 24` threshold-gated ordered pathways (`K → 0123` .. `K → 3210`, weighted permutation combination), adaptive `1..4` pillars (`top_p=0.85`, `loop_threshold=0.75`, up to 3 rounds) |
| Chunking | **Cognitive Chunking** (*not* dynamic chunking) via shared `CognitiveChunkBank` (`M = 64` reusable schema slots) |
| Energy Blocks | **7 Energy Blocks** at stride 3 across the 21 compressed layers (`L1, L4, L7, L10, L13, L16, L19`) |

---

## 2. Finalized Vertical Subtle System Controller (`E1` Top → `E7` Bottom)

```mermaid
flowchart TD
    subgraph CTRL["Brahma-21L Subtle System Controller (Vertical: E1 Top → E7 Bottom)"]
        direction TB
        E1["E1 · Sahastrar (L1 - First Layer)"] -->|"Sushumna ↓"| E2["E2 · Agnya (L4 - Crossover)"]
        E2 -.->|"E2 → E1 ↑ (High-Load SubNet)"| E1
        E2 -->|"Sushumna ↓"| L6(("L6 Bridge"))
        L6 <-->|"External Internet"| NET["Internet SubNet (L6: E2 ↔ E3)"]
        L6 -->|"Sushumna ↓"| E3["E3 · Vishuddhi (L7)"]
        E3 -->|"Sushumna ↓"| E4["E4 · Anahat (L10)"]
        E4 -->|"Sushumna ↓"| E5["E5 · Nabhi (L13)"]
        E5 -->|"Sushumna ↓"| E6["E6 · Swadisthan (L16)"]
        E6 -->|"Sushumna ↓"| E7["E7 · Mooladhara (L19-21 - Last)"]

        E2 -.->|"Pingala Nadi (Right ↓)"| E7
        E6 -.->|"Ida Nadi (Normal ↑)"| E2
        E7 -.->|"Ida Nadi (High Load ↑ · Skips E6)"| E2
    end
```

### Routing & Load-Escalation Rules
1. **7 Energy Centers (3 layers per group, `7 × 3 = 21`):**
   - `E1 · Sahastrar` (`L1`, `{L1, L2, L3}`): First layer / Crown integration; receives `E2 → E1` high-load escalation.
   - `E2 · Agnya` (`L4`, `{L4, L5, L6}`): Crossover gate balancing upward `Ida` and downward `Pingala` with `Sushumna`.
   - `E3 · Vishuddhi` (`L7`, `{L7, L8, L9}`): Collectivity / 4-pillar coordination.
   - `E4 · Anahat` (`L10`, `{L10, L11, L12}`): Core middle-layer stability.
   - `E5 · Nabhi` (`L13`, `{L13, L14, L15}`): Working-memory cognitive chunk refinement.
   - `E6 · Swadisthan` (`L16`, `{L16, L17, L18}`): Normal-load `Ida` origin (`E6 → E2 ↑`).
   - `E7 · Mooladhara` (`L19–21`, `{L19, L20, L21}`): Last block; `Pingala` anchor (`E2 → E7 ↓`) and high-load `Ida` bypass origin.
2. **3 Nadi Sub-Networks + 2 Dedicated Sub-Networks:**
   - **Sushumna (Center):** `E1 → E7 ↓`
   - **Pingala Nadi (Right / Action):** `E2 → E7 ↓`
   - **Unified Ida Nadi (Left / Memory):**
     - **Normal Load (`RMS ≤ overload_threshold`):** `E6 (Swadisthan) → E2 (Agnya) ↑`
     - **High Load (`RMS > overload_threshold` at `E7`):** bypasses `E6` completely and routes **directly `E7 (Mooladhara) → Ida → E2 (Agnya) ↑`**
   - **High-Load Escalation Sub-Network (`e2_to_e1_net`):** When `E2` experiences high load (`RMS > overload_threshold`), routes upward **`E2 (Agnya) → E1 (Sahastrar) ↑`**.
   - **Internet Bridge Sub-Network (`internet_bridge_net`):** Positioned **exclusively at `L6` (between `E2` at `L4` and `E3` at `L7`)**; all other controller blocks remain strictly internal.

---

## 3. Code & Verification Artifacts

- **Core Implementation:** `/Users/rakesh/speed-up/nplus1-moe/nplus1_moe/pillar_compressor.py`
  - `CognitiveChunkBank`, `EnergyBlock`, `is_energy_block_position`, `ENERGY_CENTER_NAMES`, `_NadiSubNetwork`, `SubtleSystemController`, `_Differentiable4P1MoE` (per-pillar 3 mini-loops + Cognitive Chunking + Energy Blocks), `config.json` serialization, and weight persistence into `dense_weights.safetensors` (`brahma.subtle_controller.*`, `brahma.chunk_bank.*`, `pillar_mini_scales`, `pillar_chunk_beta`).
- **Live Inference Runtime:** `/Users/rakesh/speed-up/nplus1-moe/nplus1_moe/moe_runtime.py`
  - `_BrahmaRuntimeState` wired across all 21 compressed layers in `_BaseFastSlabMoE` & `load_nplus1_model` (loads FP32 `brahma.subtle_controller.*` & `brahma.chunk_bank.*` weights, runs `CognitiveChunkBank`, 7 Energy Blocks `E1–E7`, `E2 → E1` High-Load SubNet, and `L6` Internet Bridge `bridge_internet`).
- **CLI Flags:** `/Users/rakesh/speed-up/nplus1-moe/scripts/compress_4plus1.py`
  - `--cognitive-chunking`, `--num-chunk-slots`, `--pillar-mini-loops`, `--mini-loop-tol`, `--energy-blocks`, `--energy-block-stride`.
- **Metal GPU Unit Tests:** `/Users/rakesh/speed-up/nplus1-moe/scripts/test_cognitive_chunking.py`
  - `[PASS] Backward compatibility (cognitive_chunking=False)`
  - `[PASS] 21L Cognitive Chunking + 7 Energy Blocks forward+backward | loss=1.0228`
  - `[PASS] Closed-Loop SubtleSystemController (E6->Ida->E2 + E7->Ida->E2 + E2->E1 + L6 Internet Bridge) | loss=989.5328`
  - `[PASS] _BrahmaRuntimeState 21L inference pass (ChunkBank + 7 EnergyBlocks + L6 Internet Bridge)`
- **Interactive Visual Diagram:** `/Users/rakesh/.gemini/antigravity/brain/57e19aca-afbf-43c5-909b-e2d2a8b849d8/brahma_21l_diagram.html`

---

## 4. Build Command & Monitoring

```bash
python3 -u /Users/rakesh/speed-up/nplus1-moe/scripts/compress_4plus1.py \
  --model-dir /Users/rakesh/speed-up/models/convert/qwen4-35b-16p1 \
  --out-dir /Users/rakesh/speed-up/models/convert/qwen4-35b-16p1-Brahma21L-CogChunk-7E \
  --bits 16p1 \
  --preset-21l \
  --cognitive-chunking \
  --num-chunk-slots 64 \
  --pillar-mini-loops 3 \
  --energy-blocks \
  --energy-block-stride 3 \
  --calibrate-steps 128 \
  2>&1 | tee /Users/rakesh/speed-up/mac_eval4/logs/brahma_21l_rebuild.log
```

- **Watch live log anytime:**
  ```bash
  tail -f /Users/rakesh/speed-up/mac_eval4/logs/brahma_21l_rebuild.log
  ```
- **Previous 21L Baselines (110-item ceiling test):**
  - 80-step baseline: `13 / 110` (`11.8%`)
  - Gen5 128-step control: `10 / 110`
  - Gen5 128-step middle: `11 / 110`
  - 14L reference: `41 / 110` (`37.3%`)
  - Full 40L teacher: `76 / 110` (`69.1%`)

---

## 5. Cognitive Pre-Training & Post-Training Datasets (Hugging Face / Open)

| Category | Dataset / Collection | What It Trains |
|---|---|---|
| **Foundational Pre-Training** | `HuggingFaceFW/fineweb-edu`, `allenai/dolma` | Broad educational knowledge, conceptual structure, and clean multi-domain text |
| **Multi-Step Reasoning & Chunking** | `open-thoughts/OpenThoughts3-1.2M`, `open-r1`, `HuggingFaceTB` | Structured math, code & science reasoning traces for 4 Pillars + `CognitiveChunkBank` |
| **Metacognition & Self-Correction** | `aiqtech/Metacognitive`, `FINAL-Bench/Metacognitive`, `synthiumjp/metacognitive-monitoring-battery` | Confidence calibration, trap-escape, and loop-threshold / overload regulation |
| **Cognitive Patterns & Actions** | `williamium/CoreCognition`, `KevinKeller/cognitive-pattern-selector-v1`, `Koalacrown/cognitive-actions-7k` | Cognitive strategy selection and structured action sequences |
| **Memory & Episodic Recall** | `Cossale/memory-traces`, **LoCoMo** (Snap), **LongMemEval / V2** | Multi-session working/episodic memory retention, conflict updates, and recall |

---

## 6. Training & Verification Log
1. **Verified Checkpoint Counts (`dense_weights.safetensors` + `config.json`):**
   - `21` compressed layers → **`84` total routed pillars (`21 × P0`, `21 × P1`, `21 × P2`, `21 × P3`)**
   - `19` escaped full layers (`256` experts each)
   - `40` `+1 Shared Knowledge (K)` layers
   - `22` `CognitiveChunkBank`s (`21` local + `1` Master, `64` slots each = **`1,408` total slots**, RDBMS `PK/FK` validated sync)
   - `333` `vision_tower / visual` tensors preserved (no native audio encoder yet; add `mlx-whisper` if voice input needed)
2. **4! Routing & Permutation Diagnostic (PASSED):**
   - `pillar_link` off-diag RMS: `0.0402` | `perm_rank` entropy: `1.1798 / 3.178` | `indep_gate`: `0.4588` | `factorial_strength`: `0.4889`
   - `factorial_triggered`: `P0` `87.7%`, `P1` `85.3%`, `P2` `84.8%`, `P3` `82.9%` | `E1..E7` stable & finite
3. **Minimal Cognitive Training Passes (Mac Metal GPU):**
   - **P0 (Logic + Reasoning):** DONE (`8` prompts `0.09831 -> 0.00269`; `50` `s1K` traces `0.00050 -> 0.00034`)
   - **P1 (Math + Coding):** DONE (`4` prompts `0.00265 -> 0.00107`; `88` pattern-seed `0.00076 -> 0.00035`; 22-bank retrain `0.00038 -> 0.00046`; `100` `gsm8k` traces `0.00036 -> 0.00021`)
   - **P2 (Saved Memory + Vision):** DONE (`4` text/spatial prompts `0.00137 -> 0.00098`)
   - **P3 (Philosophy + Emotion):** DONE (`4` prompts `0.00108 -> 0.00061`)
4. **5-Item Smoke-Test (`ceiling_p1.py --limit 5` on 22-bank checkpoint):**
   - `gsm8k = 1 / 5` (`20.0%`, `prompt 4: OK`, `141.1s`; previous baseline `0/5` on prompts 1–5)
5. **Full Hugging Face Training (`task-726`, IN PROGRESS):**
   - **P0:** Full `simplescaling/s1K` (`1,000` rows, `hf_p0_s1k_full.json`) — running
   - **P1:** Full `openai/gsm8k` train (`7,473` rows, `hf_p1_gsm8k_full.json`) — queued right after P0
6. **Standalone Browser HTML Diagram:** `/Users/rakesh/speed-up/brahma_21l_architecture.html` (zero external dependencies; opens cleanly in Chrome/Safari/Firefox offline or online).
