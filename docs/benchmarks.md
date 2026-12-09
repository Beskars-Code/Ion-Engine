# Benchmarks

Every number published here is reproducible from this document on the listed hardware, driver, workload, and commit. Unmeasured hardware cells stay `TBD`.

## Model naming convention

Checkpoints are grouped by base model family so text, draft, image, and video models share one predictable layout:

```text
<models-root>/
  <model-family>/
    <role>-<quant>[-<tier>]/
```

- **Target checkpoints:** `ion-<quant>[-<tier>]` (for example `qwen4-35b-a3b/ion-w2rco-1m`, `qwen4-35b-a3b/ion-w2fast-1m`, `qwen4-35b-a3b/ion-iq3`).
- **Draft models:** `draft-<arch>-<quant>` (for example `qwen4-35b-a3b/draft-dflash2-nvfp4`).
- **Upcoming image and video models:** same `<family>/<role>-<quant>` rule (for example `flux2-dev/ion-nvfp4`, `wan2.2-14b/ion-fp8`, `ltx-video/ion-nvfp4`).

## Machine state

- **GPU:** NVIDIA GeForce RTX 5080 (16 GiB GDDR7, Blackwell `sm_120`, 84 SMs, `799 GB/s` measured DtoD copy bandwidth via `ion info`, `960 GB/s` spec)
- **Host:** 63.84 GiB system RAM, Windows WDDM, CUDA driver 13.5 (`nvcc` 13.4), `cargo build --release`
- **External baseline runtime:** `llama.cpp b13104` (Windows x64 CUDA 13.5, commit `60caf033b`), run back-to-back on the same machine and prompts with `-ngl 99 -fit off -c 32768 -fa on -ctk q4_0 -ctv q4_0 -np 1 --jinja` and `Qwen4-35B-A3B-ngram-IQ4_NL.gguf` (`10.73 GiB`) as shard 2 of 2

## Head-to-head: Ion-Engine vs `llama.cpp` (DASLab & Unsloth) on RTX 5080

All rows below were measured live over OpenAI `/v1/chat/completions` streaming on the same RTX 5080 (`~2.2-2.4 GiB` Windows desktop VRAM active) using identical workloads:

- **5 Mixed Sampled:** `code`, `explanation`, `arithmetic`, `debugging`, `design` at `temp=0.7, top_p=0.95, top_k=40, seed=42, max_tokens=1536` (default reasoning enabled)
- **5 Mixed Greedy:** same 5 prompts at `temp=0, max_tokens=512`, reasoning disabled
- **Quality panel:** frozen 12 GSM8K + 4 sandboxed Node.js coding tasks (`temp=0.7, top_p=0.95, top_k=40, seed=42, max_tokens=1536`)
- **HumanEval-20 body-only:** frozen 20-task WASI CPython 3.12 sandboxed implementation-only tasks (`temp=0, max_tokens=512`, reasoning disabled)

| Engine & Model | Context | Driver VRAM (incl. OS) | 5 Mixed Sampled (med / pooled) | 5 Mixed Greedy (med / pooled) | HumanEval-20 Body (pass, med / pooled) | GSM8K / JS |
| --- | ---: | ---: | --- | --- | --- | --- |
| **Ion `qwen4-35b-a3b/ion-w2fast-1m`** (`DFlash2 M=16`, `t=0.25`) | **1,048,576** | **13.67 GiB** (`13,998 MiB`) | **362.0 / 352.5 tok/s** (`107 ms` TTFT) | 391.9 / **363.8 tok/s** | **16/20 (80%)**, **485.4 / 481.6 tok/s** | 11/12, 1/4 |
| **Ion `qwen4-35b-a3b/ion-w2rco-1m`** (`DFlash2 M=16`, `t=0.25`) | **1,048,576** | **14.18 GiB** (`14,519 MiB`) | 287.3 / 296.6 tok/s (`311.7` idle) | **393.7** / 357.4 tok/s (`404.5` idle) | 15/20 (75%), 483.8 / 475.6 tok/s | **11/12, 3/4** |
| **Ion `qwen4-35b-a3b/ion-iq3`** (DASLab `IQ3_XXS`, `DFlash2 M=16`) | 4,096 | 15.25 GiB (`15,616 MiB`*) | 152.9 / 151.0 tok/s (`230.2` idle) | 208.1 / 188.5 tok/s | **17/20 (85%)**, 269.6 tok/s (`442.9` idle) | **11/12, 3/4** |
| **`llama.cpp b13104` + ISTA-DASLab `GSQ-RCO IQ2_S`** (built-in MTP) | 32,768 | 14.29 GiB (`14,628 MiB`) | 196.7 / 185.6 tok/s (`128 ms` TTFT) | 236.5 / 210.4 tok/s | **16/20 (80%)**, 231.5 / 226.2 tok/s | **12/12, 4/4** |
| **`llama.cpp b13104` + ISTA-DASLab `GSQ-RCO IQ2_S`** (`DFlash2 Q4_K_M`) | 32,768 | 14.03 GiB (`14,362 MiB`) | 170.9 / 150.0 tok/s (`222 ms` TTFT) | 194.5 / 165.5 tok/s | **16/20 (80%)**, 239.2 / 250.1 tok/s | **12/12, 4/4** |
| **`llama.cpp b13104` + Unsloth `UD-IQ2_XS`** (built-in MTP) | 32,768 | 14.6 GiB | 174.5 / 167.0 tok/s (`148 ms` TTFT) | 225.7 / 207.9 tok/s | **16/20 (80%)**, 221.2 / 230.3 tok/s | 11/12, 3/4 |
| **`llama.cpp b13104` + Unsloth `UD-IQ2_XS`** (`DFlash2 Q4_K_M`) | 32,768 | 14.63 GiB (`14,986 MiB`) | 176.3 / 160.9 tok/s | 201.5 / 196.0 tok/s | **16/20 (80%)**, 263.0 / 266.0 tok/s | 11/12, 3/4 |

\*`ion-iq3` holds an `11.28 GiB` routed bank; on a desktop using `2.4+ GiB` VRAM it sits at the WDDM paging ceiling (`15,616 MiB`), whereas headless/idle runs reach `230.2 tok/s` mixed sampled and `137/164` (`83.5%`) full HumanEval body-only at `442.9 tok/s`.

Key takeaways from the live RTX 5080 comparison:

- **Speed at 32x larger context:** At full `1,048,576` context, Ion `ion-w2fast-1m` runs **`1.84x` faster** than `llama.cpp` DASLab MTP (`362.0` vs `196.7 tok/s`) and **`2.07x` faster** than `llama.cpp` Unsloth MTP (`174.5 tok/s`) on mixed sampled chat, **`1.66x - 1.74x` faster** on greedy chat (`393.7` `ion-w2rco-1m` vs `236.5` / `225.7`), and **`2.09x - 2.19x` faster** on HumanEval-20 coding (`485.4` vs `231.5` / `221.2`).
- **1M context VRAM headroom:** Ion's 1M-context runs (`13,998 - 14,519 MiB` driver VRAM including OS + `DFlash2`) use less VRAM than `llama.cpp` at 32K (`14,362 - 14,986 MiB`). When probed at `-c 1048576` (`-ctk q4_0 -ctv q4_0`), `llama.cpp` DASLab `IQ2_S` consumed `15,584 MiB` (`394 MiB` free) with no drafter loaded.
- **Quality parity:** `ion-w2rco-1m` (`11/12` GSM8K, `3/4` JS, `15/20` HE-20) matches Unsloth `UD-IQ2_XS` (`11/12` GSM8K, `3/4` JS, `16/20` HE-20) at ~`2x` speed and 1M context. Full 164-task WASI HumanEval body-only on `ion-w2fast-1m` (4K) measured **542.0 median / 525.4 pooled decode tok/s**, **123/164 (75.0%)** pass, and **378.3 median / 360.4 pooled** mixed sampled (`337.0 tok/s` Dolly). ISTA-DASLab `GSQ-RCO IQ2_S` hit `12/12` GSM8K + `4/4` JS in `llama.cpp` (only 6 tensors use `IQ1_S`, making `IQ1_S` kernel support an easy next quality win for Ion's GGUF importer).

## 1M-context architecture and verification

Ion unlocks native `1,048,576`-token context on 16 GB discrete GPUs while keeping all 10,240 routed experts resident in VRAM (`0 B` expert PCIe traffic) and preserving `KvResidency::Unified` for DGX Spark (`sm_121a`):

- **4x-compressed VRAM QSA indexer + 4-pass radix top-k:** `ion_qsa_compress_idx_k` shrinks 1M indexer cache from `2.58 GiB` to **`660.0 MiB`**, paired with warp-tiled scoring (`ion_qsa_block_scores_compressed`) and 4-pass exact 11+11+10-bit radix selection.
- **Capped snapshot KV pages (`1.03x` vs `3.0x`):** 1M NVFP4 K/V fits in 16,896 blocks (`5.80 GiB` in `PinnedHost` RAM).
- **VRAM sparse-KV staging (`QsaKvStage`, `18.2 MiB`):** deduplicates and gathers only the active top-512 sparse blocks with coalesced `uint4` loads, speeding up Windows WDDM 1M decode **`3.32x`** (`39.03` -> `11.76 ms/step`).
- **Sub-chunked prefill scoring (`QSA_INDEX_CHUNK = 32`):** shrinks 1M `ForwardScratch::block_scores` from `512 MiB` to **`32 MiB`**.

Measured 1M-context proofs on RTX 5080:

- **Offline 4K VRAM KV vs 1M PinnedHost KV (`ion-w2fast-1m`, bit-identical outputs):** `11.51 -> 11.76 ms/step` (**`+2.1%`**) at 128 prompt tokens; `17.76 -> 18.38 ms/step` (**`+3.5%`**) at 4,096 prompt tokens (full 512-block QSA window saturated).
- **Long-context needle retrieval inside `--context 1048576` (`ion-w2rco-1m`):**
  - `10,727` prompt tokens (`2,682` blocks, `5.2x` QSA budget): recalled `AMBER-FALCON-7391` (`169.8 tok/s`)
  - `21,349` prompt tokens (`5,338` blocks, `10.4x` QSA budget): recalled `COBALT-PRISM-4829` (`188.4 tok/s`)
- **Correctness & memory safety:** `ion verify` passed on `official-qwen4-fp8` (`--speculate 3`, `logits KL = 5.788e-7`, 8/8 exact match), `wide-qwen4-mtp`, and `tiny-qwen4-nvfp4`; `compute-sanitizer --tool memcheck` passed with `0 errors` on a live 35B `ion-w2fast-1m` + `draft-dflash2-nvfp4` run at `--context 1048576`.

## Reproduce

```powershell
# Serve 1M-context balanced quality/speed checkpoint (9.25 GiB routed VRAM, 11/12 GSM8K, 3/4 JS)
.\target\release\ion.exe serve Z:\models\qwen4-35b-a3b\ion-w2rco-1m --draft-model Z:\models\qwen4-35b-a3b\draft-dflash2-nvfp4 --context 1048576 --max-batch 1 --preload-ple --spec-accept-threshold 0.25

# Serve 1M-context max sampled-speed checkpoint (8.72 GiB routed VRAM, 362 tok/s sampled @ 1M)
.\target\release\ion.exe serve Z:\models\qwen4-35b-a3b\ion-w2fast-1m --draft-model Z:\models\qwen4-35b-a3b\draft-dflash2-nvfp4 --context 1048576 --max-batch 1 --preload-ple --spec-accept-threshold 0.25

# Connect interactive terminal UI or autonomous benchmark loop
.\target\release\ion.exe chat
.\target\release\ion.exe bench --representative --gen-tokens 1536
.\target\release\ion.exe bench --human-eval --body-only

# Pack an RCO mixed W2/W3 checkpoint or import a GGUF directly
uv run --with numpy python scripts/pack_qwen4_mixed_experts.py <fp8_dir> <w3_dir> Z:/models/qwen4-35b-a3b/ion-w2rco-1m --rco-budget-gib 9.25 --weighted --workers 8
uv run --with numpy python scripts/pack_qwen4_gguf_experts.py <base_dir> <model.gguf> Z:/models/qwen4-35b-a3b/ion-gguf --decode-activations q8_1
```

## Profiling (`nsys` / `ncu`)

```sh
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
  --output=ion-decode ion bench <model> --prompt-tokens 4096 --gen-tokens 64

ncu --graph-profiling node --kernel-name regex:"moe_grouped_gemv|gdn_decode_step|qsa_flash_decode" \
  --launch-count 20 --set full --export ion-kernels ion bench <model> --gen-tokens 8
```

## Hardware matrix

| Machine | Engine | Model | Context | Batch | Decode tok/s (med) | VRAM | Host RAM |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| RTX 5080 | Ion | `qwen4-35b-a3b/ion-w2fast-1m` + `draft-dflash2-nvfp4` | 1,048,576 | 1 | **362.0** sampled / **391.9** greedy / **485.4** HE-20 | 13.67 GiB (driver) | 5.80 GiB KV + 19.07 GiB PLE |
| RTX 5080 | Ion | `qwen4-35b-a3b/ion-w2rco-1m` + `draft-dflash2-nvfp4` | 1,048,576 | 1 | **287.3** (`311.7` idle) sampled / **393.7** (`404.5` idle) greedy | 14.18 GiB (driver) | 5.80 GiB KV + 19.07 GiB PLE |
| RTX 5080 | `llama.cpp b13104` | ISTA-DASLab `GSQ-RCO IQ2_S` (MTP) | 32,768 | 1 | 196.7 sampled / 236.5 greedy / 231.5 HE-20 | 14.29 GiB (driver) | 10.73 GiB ngram + 1.0 GiB embd |
| RTX 5080 | `llama.cpp b13104` | Unsloth `UD-IQ2_XS` (MTP) | 32,768 | 1 | 174.5 sampled / 225.7 greedy / 221.2 HE-20 | 14.6 GiB (driver) | 10.73 GiB ngram + 1.0 GiB embd |
| DGX Spark | Ion | `qwen4-35b-a3b` FP8 / NVFP4 + MTP | 1,048,576 | 1 | TBD | TBD | Unified 128 GB |
