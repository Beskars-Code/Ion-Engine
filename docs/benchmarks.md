# Benchmarks

## Head-to-head against llama.cpp on RTX 5080 (2026-12-11, `3a7d4a3`)

RTX 5080 16 GB (driver 621.01), i7-14700KF, 64 GB RAM, Windows 11 with desktop applications open. Ion serves `ion-v1` (NVFP4 dense weights, 2 to 3-bit GPTQ experts, 15.1 GB without the embedding table) with DFlash2 at seven draft tokens. `llama.cpp b13171` (Windows CUDA 13.5) serves the Unsloth dynamic GGUFs `UD-IQ2_S` (14.0 GB), `UD-Q3_K_XL` (19.4 GB, the publisher's pick for a 16 GB card) and `UD-Q4_K_M` (23.7 GB). Both run `/v1/chat/completions` with streaming, driven by the same script.

The prompt set is six prompts with thinking off: an LRU cache class, an explanation of TCP congestion control, a 600-word story, a four-sentence answer, a refactor of a 1,856-token module and a ten-point summary of an 8,653-token document. Each engine gets one warm-up request, two greedy passes and two sampled passes (temperature 0.7, top_p 0.8, top_k 20). Decode speed pools tokens across the six prompts and the better pass is shown. First-token times come from the first pass. llama.cpp runs its fastest of 35 tested configurations per pack: MTP draft at depth 4 for `UD-IQ2_S`, MTP draft at depth 3 with `--cpu-moe --moe-cache-mib 9500` for the other two.

| Measure | Ion | llama.cpp `UD-IQ2_S` | llama.cpp `UD-Q3_K_XL` | llama.cpp `UD-Q4_K_M` |
| --- | ---: | ---: | ---: | ---: |
| Decode, greedy, 32K context | 476.5 tok/s | 166.2 | 111.1 | 86.2 |
| Decode, sampled, 32K context | 457.0 tok/s | 153.0 | 113.4 | 87.4 |
| Decode, greedy, 131K context | 484.4 tok/s | 106.9 | 77.4 | not run |
| Decode, greedy, 512K context | 487.9 tok/s | not run | not run | not run |
| First token, short prompts (median of 4) | 49 ms | 178 ms | 500 ms | 586 ms |
| First token, 8,653-token document | 1.47 s | 3.37 s | 14.38 s | 16.34 s |
| 12,061-token needle, full answer | 2.08 s | 6.39 s | 11.42 s | 16.57 s |
| 48,061-token needle, full answer | 7.80 s | 22.19 s | 41.84 s | 53.69 s |
| 96,061-token needle, full answer | 15.41 s | 43.87 s | 84.51 s | 108.02 s |
| Prompt reading at 96K | 6,233 tok/s | 2,190 | 1,137 | 889 |
| Four chats at once, generated tokens per wall second, best setup per engine | 367.9 tok/s | 214.6 | 129.3 | 87.1 |
| GPU energy per generated token, one chat | 0.57 J | 1.11 J | 1.61 J | 1.90 J |
| Same top token as BF16, Basalt wide, 9,856 positions | 90.0% | 91.7% | 94.5% | 95.5% |
| Mean grouped KL from BF16, Basalt wide (nats) | 0.217 | 0.121 | 0.060 | 0.047 |
| HumanEval, 164 body-only tasks | 144 | 138 | 139 | 137 |
| GSM8K holdout, 48 rows, thinking on | 45 | 46 | 45 | not run |
| Panel, 16 items, thinking on | 14 | 14 | 14 | not run |
| Generation time for those 64 answers | 15.4 s | 54.9 s | 90.7 s | not run |

Notes:

- The quality sets are small. A gap of 5 to 7 tasks out of 164 is one to two standard errors, so these rows show no loss against the GGUF packs rather than a gain. At the token level `ion-v1` is the furthest of the four from BF16 (90.0% top-token agreement against 91.7% to 95.5%). llama.cpp was scored through `/completion` with `n_probs 1000`; its server returns no probabilities when the top token ends inside a multi-byte character, so 11 to 13 of its 9,856 positions are skipped. On the 71 prompts with no skipped position (9,088 positions) the gaps are the same: 90.2%, 92.1%, 94.6%, 95.6%.
- At a 512K context the engine plans 14.63 GiB of VRAM. With 1.6 GB held by desktop applications the total passed 16 GB, Windows moved GPU memory to system RAM and decode fell to 70 to 79 tok/s. With 0.8 GB held by the desktop the same run read 487.9 tok/s. The 131K context plans 13.93 GiB and was unaffected.
- The command on the model page (`-ot per_layer_token_embd=CPU`) disables llama.cpp's automatic fitting. With the 19.4 GB pack on this card that gave 10 tok/s, so it was not used. llama.cpp's DFlash drafter was slower than its MTP head at every depth tried.
- The long-prompt rows for `UD-Q3_K_XL` and `UD-Q4_K_M` use `-c 131072` with automatic fitting, which read faster than `--cpu-moe --moe-cache-mib 8000` (98.85 s and 122.05 s at 96K).
- Four chats: Ion runs `--max-batch 4 --context 16384` with speculation, which steps one chat at a time, so the total stays near the single-chat speed. llama.cpp runs `-np 4 -c 65536` without a draft, which was faster than MTP at four chats for all three packs. Energy is mean `nvidia-smi` board power times wall time over generated tokens, prompt reading included; at four chats Ion and the 2-bit pack are level (0.60 J and 0.59 J per token).
- An earlier session measured a different 2-bit pack (ISTA-DASLab GSQ-RCO IQ2_S on `b13104`) at 210 tok/s pooled greedy on another prompt set; see the older comparison below. It was not rerun.

Raw outputs, commands and the charts are under `Z:/llm-compare/` (`RESULTS.md`, `runs/`, `chart/ion-vs-llamacpp-rtx5080-scorecard.png`).

## Overnight 2026-12-11

RTX 5080, batch one for Qwen4-35B-A3B. TTFT is time to first token. Each pair uses the baseline and settings of the cited run. Media wall times, model-kernel times, and complete live requests use different timing windows.

### Greedy decode and TTFT

The merged checkpoint `db27d14` used the original RTN `ion-v1` with DFlash2. The 32K and 512K labels are configured contexts. Both runs requested 256 output tokens.

| Workload | Measure | Overnight base | Merged checkpoint |
| --- | --- | ---: | ---: |
| 32K context, 512 prompt tokens | Decode | 850.1 tok/s | 930.1 tok/s |
| 512K context, 3,072 prompt tokens | Decode | 698.4 tok/s | 753.8 tok/s |
| 512K context, 3,072 prompt tokens | TTFT | 777.7 ms | 720.3 ms |

The merged run recorded 117.76 ms TTFT and 222/222 accepted drafts at 32K, and 220/224 accepted drafts at 512K. Sources are the [02:55 execution log](overnight-plan.md#execution-log) and `Z:/ion-overnight/main-w2/bench32k.txt` and `bench512k.txt`.

| Forced hybrid KV run | Before | Wave 2B |
| --- | ---: | ---: |
| 512K context, 8,192 prompt tokens, 2,240 hot tokens | 477.8 tok/s | 503.6 tok/s |
| Gather plus split attention per QSA layer | 290.217 us | 264.368 us |

Source is `Z:/ion-overnight/w2b/metrics.md`.

### Live sampled decode

Each pair uses 512K configured context and `T=0.7`. The GPTQ A/B used the same server binary and draft for both packs.

| Comparison | Measure | Before | After | Evidence under `Z:/ion-overnight/` |
| --- | --- | ---: | ---: | --- |
| Wave 2A in-graph sampling | Poem decode | 115.0 tok/s | 248.9 tok/s | `w2a/metrics.md` |
| Wave 2A in-graph sampling | Mixed chat decode | 167.7 tok/s | 352.2 tok/s | `w2a/metrics.md` |
| Wave 2A in-graph sampling | Target sampler GPU time per step | 13.527 ms | 0.163 ms | `w2a/metrics.md` |
| Wave 3A registered PLE and draft top-16 | Poem decode | 248.9 tok/s | 272.8 tok/s | `w3a/metrics.md` |
| Wave 3A registered PLE and draft top-16 | Mixed chat decode | 352.2 tok/s | 402.8 tok/s | `w3a/metrics.md` |
| RTN to GPTQ experts | Poem decode | 300.9 tok/s | 287.0 tok/s | `gptq-ab/live-ion-v1.out`, `live-ion-v1-gptq.out` |
| RTN to GPTQ experts | Mixed chat decode | 446.7 tok/s | 421.3 tok/s | Same GPTQ A/B logs |
| RTN to GPTQ experts | Emitted tokens per step | 3.31 | 3.19 | [04:47 execution log](overnight-plan.md#execution-log) |
| RTN to GPTQ experts | Drafts accepted | 6,976 / 17,946 | 6,803 / 18,595 | [04:47 execution log](overnight-plan.md#execution-log) |

Both GPTQ A/B arms passed greedy and seeded `T=0.7` repeat checks. For Wave 1 multi-turn prefix reuse, the baseline ranged from 0% to 34%. The updated runtime reused 99.9% to 100%. [00:12 and 04:47 execution log](overnight-plan.md#execution-log)

### Prefill and needle recall

Each prefill improvement has its own baseline. Live needle rates cover the full request, including HTTP and answer generation. The nominal 14K and 65K cases tokenized to 10,561 and 48,812 tokens respectively.

| Comparison | Workload | Before | After | Evidence under `Z:/ion-overnight/` |
| --- | --- | ---: | ---: | --- |
| Tensor Core QSA | 3,072 prompt tokens TTFT | 725.59 ms | 688.76 ms | `t18/metrics.md` |
| Tensor Core QSA | 65,536 prompt tokens TTFT | 18.591 s | 16.120 s | `t18/metrics.md` |
| Tensor Core QSA | 65,536 prompt tokens / TTFT | 3,525.1 tok/s | 4,065.5 tok/s | `t18/metrics.md` |
| Tensor Core QSA | 14K / 65K live needles, both PASS | 2,965.7 / 3,174.4 tok/s | 3,546.1 / 3,796.1 tok/s | `t18/metrics.md` |
| Chunked GDN | 512 prompt tokens TTFT | 117.71 ms | 97.39 ms | `t17/metrics.md` |
| Chunked GDN | 3,072 prompt tokens TTFT | 715.97 ms | 606.53 ms | `t17/metrics.md` |
| Chunked GDN | 65,536 prompt tokens TTFT | 18.704 s | 16.297 s | `t17/metrics.md` |
| Chunked GDN | 3K GDN kernel total, excluding RMS gate | 211.765 ms | 100.289 ms | `t17/metrics.md` |
| Chunked GDN | 14K / 65K live needles, both PASS | 2,927.5 / 3,250.9 tok/s | 3,259.9 / 3,678.3 tok/s | `t17/metrics.md` |
| Native FP4 dense and TileM=16 MoE | 3,072 prompt tokens TTFT | 670.79 ms | 585.15 ms | `t19/metrics.md` |
| Native FP4 dense and TileM=16 MoE | 65,536 prompt tokens TTFT | 16.137 s | 13.804 s | `t19/metrics.md` |

The T19 prefill pair preserved Basalt smoke and wide scores. Both live needles passed. Source is `Z:/ion-overnight/t19/metrics.md`.

### Routed expert fidelity

Basalt entries pair top-1 agreement and mean grouped KL in nats. Both calibrated and original expert shards occupy 11,274,299,648 bytes.

| Basalt set | Original RTN | Calibrated GPTQ |
| --- | ---: | ---: |
| Smoke overall | 0.876 / 0.361 | 0.876 / 0.284 |
| Smoke multilingual | 0.745 / 0.973 | 0.755 / 0.685 |
| Wide overall | 0.893 / 0.245 | 0.900 / 0.217 |
| Wide multilingual | 0.837 / 0.490 | 0.860 / 0.420 |
| Wide chat | 0.822 / 0.378 | 0.824 / 0.367 |

The same A/B measured 117.1 tok/s for RTN and 116.9 tok/s for GPTQ without speculation. Source is `Z:/ion-overnight/qtrack/report.md`.

In the separate ten-layer all-W3 A/B, wide multilingual KL went from 0.490 to 0.421, at a cost of 406 MiB and 7.1% decode throughput. Sources are the [01:56 execution log](overnight-plan.md#execution-log) and `Z:/ion-overnight/t16/report.md`. The merged runtime milestone with RTN recorded the same Basalt smoke results as the base, with 841/960 top-1 and 0.3612 grouped KL. [02:55 execution log](overnight-plan.md#execution-log)

### Serving fidelity and task quality

The original Basalt command captures logits from 32-row prefill chunks. The separate `--decode` mode scores top-1 from undrafted single-token decode. The 16-row tree replay uses the DFlash2 target kernels, prefills unscored gaps, and commits up to eight teacher tokens per tree. Both logit comparisons use the same scored Basalt positions and the default GPTQ `ion-v1` pack.

| Basalt set | Prefill top-1 | Tree top-1 | Prefill grouped KL | Tree grouped KL |
| --- | ---: | ---: | ---: | ---: |
| Smoke, 960 positions | 0.87604 | 0.87500 | 0.28364 | 0.30100 |
| Wide, 9,856 positions | 0.90016 | 0.89894 | 0.21672 | 0.21612 |

The three repeated runs at `c89f99d` returned identical scores per conversation. The checks after rebasing onto `d751620` reproduced both paths exactly. Tree verification lost one top-1 match on smoke and 12 on wide. Smoke grouped KL rose by 0.01736 nats. The Polish smoke conversation accounted for 0.01414 nats of that increase, and wide grouped KL fell by 0.00059 nats.

The smoke tree baseline was 87.50% top-1 / 0.30100 KL overall, 74.48% / 0.78060 for multilingual, and 83.33% / 0.32990 for chat. Each cell below shows top-1 percentage points gained and grouped KL nats reduced by one override. Positive values indicate recovery.

| `--precision` override | Overall Δ top-1 / KL | Multilingual Δ top-1 / KL | Chat Δ top-1 / KL |
| --- | ---: | ---: | ---: |
| `dense-bf16-activations` | +0.104 / +0.00422 | +0.521 / +0.02642 | +0.000 / +0.01084 |
| `routed-bf16-activations` | -0.417 / +0.00408 | -0.521 / -0.01378 | -2.083 / +0.01046 |
| `bf16-dense-weights` | +1.146 / +0.05250 | +2.083 / +0.11094 | +0.521 / +0.06756 |
| `bf16-expert-weights`, layer 0 | +0.521 / +0.01321 | +2.083 / +0.06273 | -0.521 / +0.00493 |
| `bf16-expert-weights`, layer 39 | +0.104 / -0.00114 | +1.562 / +0.00923 | +0.000 / +0.01093 |
| `bf16-head` | -0.104 / -0.00065 | +0.521 / -0.00227 | +0.000 / +0.00245 |
| `bf16-hyperconnections` | +0.208 / -0.01215 | +1.042 / +0.01354 | +0.000 / -0.00068 |
| `fp8-kv` | -0.833 / -0.00835 | -2.083 / +0.00529 | -0.521 / -0.00636 |
| `bf16-kv` | -0.313 / +0.00276 | +0.000 / +0.02540 | -0.521 / -0.02477 |

Switching either dense or routed tree activations from residual FP4 to BF16 recovered about 0.004 nats of smoke KL. Dense BF16 activations also recovered one top-1 match. The largest measured recovery came from restoring 250 original BF16 dense matrices in the mixers and shared experts. Exact fused BF16 routed weights at layer 0 recovered 0.06273 nats of multilingual KL, compared with 0.00923 at layer 39. Each run kept all 10,240 experts resident.

| Wide tree replay | Overall top-1 / KL | Multilingual top-1 / KL | Chat top-1 / KL |
| --- | ---: | ---: | ---: |
| Native | 0.89894 / 0.21612 | 0.85400 / 0.42499 | 0.82422 / 0.35934 |
| BF16 dense activations | 0.89894 / 0.21664 | 0.85596 / 0.42311 | 0.82080 / 0.36292 |
| Original BF16 dense weights | 0.91021 / 0.18623 | 0.86621 / 0.37420 | 0.83984 / 0.32485 |

Restoring the dense weights recovered 0.02989 nats overall on wide, with a 95% paired conversation-bootstrap interval of 0.02074 to 0.03949 nats. The interval for changing dense activations was -0.00454 to +0.00349 nats. The wide layer 0 trial reached its time limit when the batch moved on to the task evaluations.

The task comparison used one `ion serve` session per pack with DFlash2, a 32,768-token context, and exact acceptance. Both packs received the same greedy prompts on the build based on `d751620`. HumanEval used the body-only prompt with reasoning off, then ran the official tests in WASI. The 16-item panel used the frozen math prompts and QuickJS coding grader. The 48 GSM8K holdout rows came from [quality-compression.json](quality-compression.json).

| Greedy task results | GPTQ `ion-v1` | RTN `ion-v1-rtn` |
| --- | ---: | ---: |
| HumanEval | 144/164 | 141/164 |
| GSM8K holdout | 45/48 | 45/48 |
| Frozen panel | 14/16 | 13/16 |

GPTQ alone passed 12 HumanEval cases and RTN alone passed nine. Both passed the same 45 GSM8K items. On the panel, both passed 11/12 math items and GPTQ passed one more JavaScript task, `code-decodeFields`. Reproduction commands are in the [fidelity README](../scripts/fidelity/README.md) and `Z:/ion-overnight/w10q/metrics.md`.

### Media

Warm FP8 rows compare BF16 and FP8 packs on one binary. The other rows compare code changes with each row's matched baseline.

| Model and workload | Measure | Before | After | Evidence under `Z:/ion-overnight/` |
| --- | --- | ---: | ---: | --- |
| FLUX.2, resident FP8 | Warm wall, 1024 x 1024, 28 steps | 56.78 s | 19.62 s | `w5d/metrics.md` |
| FLUX.2, resident FP8 | Peak VRAM | 14,923 MiB | 13,224 MiB | `w5d/metrics.md` |
| FLUX.2, VAE | Decode GPU span | 4,615.7 ms | 601.8 ms | `w5c/metrics.md` |
| Ideogram-4.6, resident FP8 | Warm wall, 1024 x 1024, 12 steps | 15.33 s | 5.56 s | `w5d/metrics.md` |
| Ideogram-4.6, resident FP8 | Peak VRAM | 14,888 MiB | 13,751 MiB | `w5d/metrics.md` |
| Qwen-Image 2.1, 4-step image | Warm wall | 6.05 s | 5.59 s | `w5b/metrics.md` |
| Qwen-Image 2.1, 5-reference streamed edit | Wall | 38.07 s | 31.48 s | `w5b/metrics.md` |
| Qwen-Image 2.1, edit VAE | Encode GPU span | 830.3 ms | 464.8 ms | `w5c/metrics.md` |
| MiniMax-H3, 49 frames | Warm wall | 8.05 s | 7.12 s | `w5b/metrics.md` |
| MiniMax-H3, 17 frames | Cold wall | 30.73 s | 36.60 s | `w5b/metrics.md` |
| MiniMax-H3, audio VAE | Stage wall | 422.8 ms | 320.4 ms | `w5c/metrics.md` |

The FP8 residency trace saw zero host-to-device copies within each DiT span. All 12 seeded repeat pairs matched PNG bytes. Ideogram's FP8 terrarium layout shifted in the BF16/FP8 comparison. The later shared-media refactor preserved pixels across seven seeded cases and MiniMax audio bytes. Sources are `Z:/ion-overnight/w5d/metrics.md` and `Z:/ion-overnight/t31/metrics.md`.

### Reproduce greedy runs

Use the RTN pack for the `db27d14` comparison. After promotion, change `$target` to `Z:/models/qwen4-35b-a3b/ion-v1-rtn` to select that pack. Record the binary revision as well as the checkpoint ID.

```powershell
$target = 'Z:/models/qwen4-35b-a3b/ion-v1'
$draft = 'Z:/models/qwen4-35b-a3b/draft-dflash2-v1-nvfp4'
.\target\release\ion.exe bench $target --draft-model $draft --context 32768 --prompt-tokens 512 --gen-tokens 256
.\target\release\ion.exe bench $target --draft-model $draft --context 524288 --prompt-tokens 3072 --gen-tokens 256
```

### Final gate

| Workload | Final-gate result | Evidence |
| --- | --- | --- |
| Same RTN pack, base `bdc8c57` vs final | 32K 844.1 -> 914.8 tok/s, TTFT 178.1 -> 94.7 ms; 512K 687.5 -> 760.6 tok/s, TTFT 1,045.6 -> 504.6 ms; TTFT 16K 5,960 -> 2,504 ms, 65K 24,088 -> 10,905 ms | `Z:/ion-overnight/t39/bench-*.txt` |
| GPTQ default `ion-v1`, final binary | 32K 857.3 tok/s (221/222, 34 steps), TTFT 85.0 ms; 512K 717.9 tok/s (216/235, 39 steps), TTFT 479.2 ms | `Z:/ion-overnight/t39/bench-final-gptq-*.txt` |
| Live sampled decode, determinism, and prefix reuse | T=0.7 poem 120.1 -> 285.5 tok/s, mixed 174.6 -> 419.3 tok/s (same livecheck harness, GPTQ default); multi-turn reuse 100% and 99.9%; greedy and seeded checks pass | `Z:/ion-overnight/t39/live-final.json`, `Z:/ion-overnight/llm/live-base.json` |
| Prefill and needles | 14K 3,131 -> 5,110 tok/s, 65K 3,034 -> 5,185 tok/s, 128K (96,061 tokens) 4,827 tok/s, 256K (192,061 tokens) 1,316 tok/s; all PASS | `Z:/ion-overnight/t39/live-final.json`, `needles-final.out` |
| Basalt fidelity and sanitizer | RTN pack identical to base (smoke 0.87604 / 0.36123); GPTQ default smoke 0.87604 / 0.28364, wide 0.90016 / 0.21672 (base wide 0.89336 / 0.24506); memcheck 0 errors | `Z:/ion-overnight/t39/fid-final-*.json`, `memcheck.txt` |
| Media per model, base BF16/FP8 vs final default variant, cold / warm wall seconds | FLUX.2 76.2 / 50.8 -> 27.7 / 19.5 (FP8); Ideogram-4.6 39.7 / 16.8 -> 16.5 / 5.6 (FP8); Qwen-Image-2.1 15.1 / 2.4 -> 10.3 / 2.1; MiniMax-H3 256x256 10-step clip 37.6 / 7.9 -> 26.3 / 6.5 (MP4 write needs `ffmpeg` on PATH; timings cover generation and decode). Seeded final images byte-identical across runs | `Z:/ion-overnight/t39/media-times.txt`, `img-*.png` |

## Earlier measurements

These runs cover earlier checkpoint variants and runtime revisions. See the [model catalog](../README.md#model-catalog) for the installed packs.

### Single-stream chat at 524,288 tokens

The tables below use native Qwen4-35B-A3B on one 16 GB RTX 5080. The context column gives the configured window. The mixed suite uses five prompts of 32 to 56 tokens, one request at a time, temperature 0.7, top-p 0.95, top-k 40 and a 1,536-token output cap. Pooled decode speed counts all output tokens after each first token, including thinking, divided by the corresponding streaming time.

| Checkpoint and draft policy | Window | Mixed output tok/s, seed 42 | Math and JavaScript panel, seed 42 |
| --- | ---: | ---: | ---: |
| Balanced W2RCO, target only | 524,288 | 120.9 | Unmeasured |
| Balanced W2RCO, DFlash2 at 0.25 | 1,048,576 | 327.4 | 14/16 |
| Balanced W2RCO, DFlash2 at 0.25 | 524,288 | 328.3 | 14/16 |
| Balanced W2RCO, DFlash2 at 0.25 | 262,144 | 353.0 | 14/16 |
| Balanced W2RCO, DFlash2 at 0.20 | 524,288 | 349.9 | 14/16 |
| Fast W2Fast, DFlash2 at 0.25 | 1,048,576 | 359.6 | 12/16 |

The two larger windows at 0.25 produced identical text on all 21 requests. Halving the window saved 336 MiB of runtime GPU allocation and 2.81 GiB of pinned host memory. At 262,144, the planner could put all KV in VRAM. Explicitly putting all 524,288 tokens of KV in VRAM used about 15.4 GiB on the device and reduced throughput to 198.9 tok/s at 0.20 on this Windows desktop.

At 524,288 and 0.20 with host KV, the balanced checkpoint averaged 339.2 pooled tok/s over the five mixed prompts at seeds 42, 43 and 44. Panel scores were 14, 13 and 14 out of 16. On the disjoint 48-question GSM8K sample it scored 42/48. On the 20-task body-only HumanEval sample it scored 15/20 and delivered 508.4 pooled output tok/s. Each of the 68 per-item grades matched the earlier balanced 0.25 run. These subsets sample math and programming performance.

With an explicit VRAM budget, Ion can keep a subset of whole sparse-attention layers' KV data on the GPU along with all their index keys. All 10,240 routed experts stayed resident in every placement below. The seed-42 speed and panel runs shared the same W2RCO weights and 0.20 threshold.

| KV layers in VRAM out of 10 | Planner budget (MiB) | Mixed output tok/s | Panel |
| ---: | ---: | ---: | ---: |
| 0 | Automatic | 349.9 | 14/16 |
| 4 | 14,050 | 359.5 | 14/16 |
| 7 | 14,950 | 367.5 | 14/16 |
| 8 | 15,250 | 368.4 | 14/16 |
| 9 | 15,550 | 372.4 | 14/16 |
| 10 | 15,900 | 198.9 | 14/16 |

The nine-layer run reported 14.63 GiB of GPU allocation and 1.49 GiB pinned in host RAM at startup. The 19.07 GiB memory-mapped embedding table was preloaded separately. The 15,550 MiB budget is specific to this Windows desktop with the GPU available.

After the compressed-index and sparse-attention changes, the final nine-layer build delivered **362.5 pooled output tok/s** over the 15 mixed requests (17,991 output tokens, 96 ms median time to first token). The seed-42 rate was 374.2 tok/s versus 120.9 with the target alone. The final profile scored 14, 13 and 14 on the repeated 16-item panel, 42/48 on disjoint GSM8K, and 15/20 at 557.9 pooled tok/s on the Python sample.

On the final executable, changing only the window gave 377.9 tok/s at 262,144, **374.2 at 524,288**, and 360.8 at 1,048,576. All three produced the same 21 responses (five speed prompts and 16 graded prompts, seed 42). The 262,144-token setting gained 1.0% while halving capacity. These rates measure short prompts with each window allocated.

On **all 164 HumanEval tasks**, it passed **135/164 at 544.6 pooled output tok/s**. The previously measured balanced 1M profile passed 135/164 at 457.9 pooled tok/s. Task 129 improved and task 150 regressed. Summed local request time across all 164 tasks fell from 123.7 s to 107.4 s. Both runs used greedy body-only prompts and executed the same official tests under WASI.

### Prefill and M=16 decode kernel pass (lossless, deterministic)

After replacing scalar prefill kernels and eliminating M=16 decode bottlenecks (8-way split-V/split-K GDN prefill and tree verify, deterministic expert-grouped FP4 Tensor-Core W2/W3 prefill with zero `atomicAdd`, GQA-8 shared-KV NVFP4 prefill and flash-decode, 64-bit coalesced NVFP4 KV appends, shared-memory QSA block dedup, deterministic BF16 `m16n8k16` split-K, single-pass M=16 dense/MoE/HyperConn weight reuse, 2-stage `SplitPle` CUDA Graph, batched Windows PLE prefetch, and pinned async tree staging), the same `ion-w2rco-1m` + `draft-dflash2-nvfp4` profile (`--context 524288 --preload-ple --spec-accept-threshold 0.20 --vram-budget-mib 14350`, 5 of 10 KV layers in VRAM, 13.43 GiB GPU allocation) measured:

| Workload (RTX 5080, `ion-w2rco-1m` + `draft-dflash2-nvfp4`) | Before (9/10 KV VRAM) | After (5/10 KV VRAM) | Speedup |
| --- | ---: | ---: | ---: |
| 2,048-token cold prefill (`ion bench`, 64K ctx) | 4,742.73 ms (432 in_tok/s) | **406.65 ms (5,036 in_tok/s)** | **11.66x** |
| Cold long-context 3-needle prefill (18,060 tokens) | ~497 in_tok/s baseline | **7.23 s (2,498 in_tok/s)**, 3/3 codes | **5.03x** |
| Cold long-context 3-needle prefill (87,080 tokens) | ~497 in_tok/s baseline | **42.16 s (2,065 in_tok/s)**, 3/3 codes | **4.15x** |
| 524K mixed chat (15 req, seeds 42/43/44, pooled / median) | 362.5 / 361.2 tok/s | **412.9 / 411.4 tok/s** | **+13.9%** |
| 524K mixed chat median TTFT | 96.0 ms | **32.2 ms** | **2.98x** |
| HumanEval-164 body-only decode (pooled / median) | 544.6 / 549.6 tok/s | **591.5 / 608.0 tok/s** | **+8.6% / +10.6%** |
| HumanEval-164 body-only E2E throughput | 173.6 tok/s | **428.1 tok/s** | **2.47x** |
| HumanEval-164 body-only median TTFT | 409.5 ms | **73.4 ms** | **5.58x** |
| HumanEval-164 total wall time (all 164 tasks) | 107.43 s | **45.36 s** | **2.37x** |
| HumanEval-164 WASI pass rate | 135/164 (82.3%) | **138/164 (84.1%)** | +3 tasks |

On the 16-item sampled GSM8K+JS panel (`temp=0.7, max_tokens=1536`, seeds 42/43/44), the build scored 12, 12, and 13 out of 16 (11/12 math on every seed; the JS misses hit the 1,536-token cap during reasoning/closing lines). Three back-to-back 64-token prefill + 512-token greedy decode runs were bit-identical (304/1,056 drafts across 207 steps). `ion verify` passed on `tiny-qwen4-nvfp4` (8/8 greedy), `official-qwen4-fp8` (8/8 greedy, `KL = 5.788e-7`), and `wide-qwen4-mtp` (16/16 greedy, 100.0% top-1), and `compute-sanitizer --tool memcheck` passed with 0 errors on the 524K configuration.

### Pass 2: FP8 HyperConn, SAM tree merge, batched QSA commit, and prefill v2

A second optimization pass targeted the top `nsys` bottlenecks remaining after Pass 1:
- **SAM suffix merge into `M=16` DFlash2 trees:** `DraftTree::merge_branch` merges SAM suffix matches directly into the 16-node DFlash2 tree instead of falling back to linear `M=8` verify, eliminating `343 us/step` fallback gaps.
- **Same-stream `SplitPle` staging and parallel prefill PLE gather:** decode/tree `SplitPle` stages its `<= 64 KiB` PLE rows directly on `self.stream` (removing cross-stream WDDM `wait_event` barriers), while prefill PLE expansion batches one Windows `PrefetchVirtualMemory` call per 512-token chunk and expands FP8->BF16 rows in parallel across host cores.
- **Load-time FP8 block-128 HyperConnections (`in_down` + `out_up`) and `SharedDequantGemm`:** quantizes the 160 `[256, 8192]`/`[8192, 256]` HyperConn tensors to FP8 at load on both discrete and unified arenas (`-328 MiB` dense VRAM; plus `SharedDequantGemm` shares one 32 MiB BF16 scratch + `cuBLASLt` handle across `Nvfp4Gemv` and `Fp8Blockwise`), co-launches FP8 `in_down` + BF16 `block_inject` in `ion_fp8_hc_down16_pair` (removing 80 BF16 launches/step), and adds `uint2` hardware-converted `ion_hc_upmix16_fp8`.
- **Batched QSA tree commit and prefill v2 kernels:** collapses 20 per-layer QSA tree commit launches into 2 `__grid_constant__` batched launches (`ion_kv_cache_append_quant_layers_tree` + `ion_qsa_compress_idx_k_layers_tree`), adds BF16 Tensor-Core FlashAttention-2 causal NVFP4 dense prefill (`ion_qsa_dense_attn_nvfp4_prefill_tc`, `66.95 ms -> 18.88 ms`), register-cached 4-unrolled `ion_gdn_conv1d_silu` (`21.01 ms -> 6.00 ms`), 3-barrier double-buffered `ion_gdn_recurrence_reg128` (`58.13 ms -> 53.52 ms`), vectorized 16-element NVFP4 and 8-element FP8 dequantizers (`23.36 ms -> 14.70 ms`), and lowers the WMMA compressed indexer prefill threshold to `groups >= 1024` (`4,328 ms -> 4,060 ms` on 18,060-token 64K prefill).

| Workload (RTX 5080, `ion-w2rco-1m` + `draft-dflash2-nvfp4`) | Pass 1 (5/10 KV, 13.43 GiB) | Pass 2 (5/10 KV, 13.12 GiB) | Delta |
| --- | ---: | ---: | ---: |
| `nsys` per-step M=16 decode (`wall / gpu / gap`) | 11.504 / 10.199 / 1.305 ms | **9.860 / 8.933 / 0.927 ms** | **-14.3% wall (-1.644 ms/step)** |
| 2,048-token cold prefill (`ion bench`, 64K ctx) | 406.65 ms (5,036 in_tok/s) | **347.82 - 371.91 ms (5,507 - 5,888 in_tok/s)** | **+9.4% to +16.9% (13.64x vs orig)** |
| 18,060-token cold prefill (`ion bench`, 64K ctx) | Unmeasured | **4.06 s (4,448 in_tok/s)** | 10/10 KV VRAM clean |
| 524K mixed chat (15 req, seeds 42/43/44, pooled / median) | 412.9 / 411.4 tok/s | **419.5 / 428.3 tok/s** | **+1.6% / +4.1%** |
| 524K mixed chat median TTFT | 32.2 ms | **28.1 ms** | **-12.7%** |
| HumanEval-164 body-only decode (pooled / median) | 591.5 / 608.0 tok/s | **599.9 / 617.4 tok/s** | **+1.4% / +1.5% (peak 760.5)** |
| HumanEval-164 body-only E2E throughput | 428.1 tok/s | **438.4 tok/s** | **+2.4%** |
| HumanEval-164 body-only median TTFT | 73.4 ms | **72.6 ms** | **-1.1%** |
| HumanEval-164 WASI pass rate | 138/164 (84.1%) | **136/164 (82.9%)** | +1 vs 135/164 baseline |
| Physical VRAM allocated at 524K (5/10 KV VRAM) | 13.43 GiB | **13.12 GiB** | **-317 MiB saved** |

Note on live 524K long-context prefill under desktop load: during the Pass 2 live server run (`--vram-budget-mib 13950`), ~2.0 GiB of desktop VRAM and ~15% background desktop GPU load left 686 MiB free WDDM headroom (`15,292 / 16,303 MiB`), so the host-staged 524K 3-needle probes measured `7.65 s` (`2,362 in_tok/s`, 3/3 codes) at 18,060 tokens and `43.67 s` (`1,994 in_tok/s`, 3/3 codes) at 87,080 tokens (vs `4.06 s` / `4,448 in_tok/s` at 18,060 tokens with full VRAM headroom). On the 16-item sampled GSM8K+JS panel (seeds 42/43/44), Pass 2 scored 12, 11, and 12 out of 16 (11/12, 10/12, 11/12 math). Three consecutive 64-token prefill + 512-token greedy decode runs were bit-identical (433/516 drafts across 78 steps, `662.0 - 729.6 tok/s`), all three `ion verify` suites passed, and `compute-sanitizer --tool memcheck` passed with 0 errors on 524K (`256` prompt / `32` generated tokens).

### Long-input overhead

On a replay with 505,124 native Qwen tokens from text and Python source, reusing BPE results within each text span reduced median CPU tokenization from 1.062 s to 0.666 s across ten alternating pairs. All six comparison inputs produced identical token IDs. During prefill the server checks for a saved snapshot at each 256-token boundary. On the same cold replay, checking just that length reduced CPU time in the 1,973 boundary lookups from 3.70 s to 0.10 ms across six pairs with the 524,288-token cache configuration. These are component timings. GPU prefill and snapshot copies were excluded.

The chat and completion HTTP routes previously rejected the archive's roughly 2.12 MB JSON request with HTTP 413 before checking its model or tokens. At 524,288 tokens both now accept bodies up to 16 MiB and apply the native context check to the encoded prompt.

On a cold 13,725-token archive, the model reproduced three codes placed near 9%, 50% and 91% of the input, in order on the first line. With all KV data in host RAM the first token took 47.26 s. With nine KV layers on the GPU it took 37.72 s. Enabling warp-parallel NVFP4 attention on the same executable lowered that to 27.62 s, still retrieving all three codes. The two nine-layer runs generated 179 and 177 tokens, respectively. The server exposes completed uncached prefill tokens during a request as `prefill_tokens_total` at `/v1/status` and `ion_prefill_tokens_total` at `/metrics`.

The full archive contained 505,124 native tokens before the inserted records, question and chat formatting. The chat endpoint received a 2,123,731-byte JSON request and reported **505,275 prompt tokens**. It streamed 256 output tokens for each request. The same three distinct codes occurred in order in the output on both runs. Both responses reached the output cap while discussing the instructions and failed the requested first-line answer format.

| 505,275-token request | Prompt tokens reused | Time to first token | Output tok/s after first token |
| --- | ---: | ---: | ---: |
| Cold | 0 | 1,016.36 s | 191.4 |
| Exact repeat | 505,216 (99.988%) | 0.94 s | 114.6 |

This is one three-record retrieval probe with greedy decoding and explicit reasoning off. The cold request processed about 497 prompt tok/s. The cache result covers an exact repeat on the same live server. [Settings and measurements](quality-compression.json)

### Original Qwen next-token agreement

The weight-fidelity experiments below used a historical 99% agreement threshold. They compared the highest-scoring next token at identical prefixes with the original BF16 Qwen4-35B-A3B checkpoint. The 960-position smoke slice required 951 matches before qualification on disjoint conversations. Serving throughput is measured separately during generation.

The pinned reference covers chat, multilingual text, code, reasoning and tool calls. The scorer counts every position, including ties, using the teacher's first published top token. [Evaluator and dataset](../scripts/fidelity/README.md)

On the RTX 5080, these native runs used identical scored prefixes, stock top-8 routing, no drafter, and 32-token logit capture. All used Ion’s existing host FP8 n-gram embedding table. The context column records the allocation, and the longest input in this smoke slice was 410 tokens.

The original dense variant uses 894 original text tensors including attention, shared experts, token embeddings and the output head. The BF16 head by itself has SHA256 `a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3`. The FP8 controls use all 61,440 official routed weight and scale tensors. [Original BF16 revision](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [Official FP8 revision](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)

| Routed weights | Dense weights / LM head | KV | Context allocation | Experts in VRAM (of 10,240) | Matches (of 960) | Agreement |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Ion W2RCO | Ion / NVFP4 | NVFP4 | 1,048,576 | 10,240 | 811 | 84.48% |
| Ion W2RCO | Original BF16 / BF16 | BF16 | 4,096 | 10,240 | 803 | 83.65% |
| Ora 3.5 bpw routed | Ion / NVFP4 | NVFP4 | 4,096 | 10,240 | 840 | 87.50% |
| Ora 3.5 bpw routed | Ion / **original BF16** | NVFP4 | 4,096 | 10,240 | 845 | 88.02% |
| Ora 3.5 bpw routed | Original BF16 / BF16 | BF16 | 4,096 | 8,982 | 871 | 90.73% |
| Official FP8 | Ion / NVFP4 | NVFP4 | 512 | 4,251 | 887 | 92.40% |
| Official FP8 | Original BF16 / BF16 | BF16 | 4,096 | 3,375 | 918 | 95.63% |

Changing only the Ora hybrid's output head recovered five matches. Restoring the full dense model also changed the planner's KV precision, so those rows measure the combined change. The Ora rows import the routed expert bytes from the 3.5 bpw release. The publisher's five-benchmark average describes its complete GGUF. None of the native configurations passed the 99% smoke threshold. [Ora model card](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF)

As a separate check, Ion’s native single-token greedy decode replayed the same prefixes. With 1,600 resident experts the Ora/BF16-head variant missed 12 of its first 96 positions. With 256 resident experts the official FP8/BF16-dense control missed 10 of its first 144. Each had already exceeded the nine misses allowed across all 960 positions. The final holdout was kept unused.

The BF16-head-only variant also served the five representative prompts through Ion’s chat HTTP endpoint at 4,096 context, batch one, temperature zero, reasoning off and a 128-token output cap. After warmup each run timed 626 output tokens, excluding the first token of each request. In back-to-back runs starting at 0% GPU utilization and 237 MiB of GPU memory in use, the undrafted run delivered **117.8 median and 115.8 pooled output tok/s**. DFlash2 at acceptance threshold zero delivered **178.6 median and 148.3 pooled output tok/s**. Earlier on the shared desktop, the same DFlash2 setup delivered 65.3 and 97.1 median output tok/s.

All three drafted runs produced identical text per prompt. The two undrafted runs agreed with one another on four of five prompts. In the idle-start comparison the drafted and undrafted responses agreed in full on one prompt. This text-level comparison does not measure the fraction of differing individual token choices. The next-token agreement in the table was measured without drafting.

### Selective expert precision

Ion can load a GGML expert bank with selected layers restored to the official split FP8 tensors. The rest of the layers retain their declared gate, up and down formats. The planner accounts for expert bytes and VRAM slots by layer.

The local weight simulation sampled two original BF16 experts in each of the 40 layers and fed each expert 48 reproducible synthetic input vectors. The metric is median normalized mean squared error in the full expert output, relative to that exact BF16 expert. Simulated integer codes use block-32 FP16 scales.

| Expert weight representation | Effective bits per weight | Median expert output error |
| --- | ---: | ---: |
| 2-bit signed integer | 2.50 | 65.108% |
| 3-bit signed integer | 3.50 | 11.472% |
| 4-bit signed integer | 4.50 | 2.667% |
| 5-bit signed integer | 5.50 | 0.630% |
| 6-bit signed integer | 6.50 | 0.147% |
| Official block FP8 | 8.002 | 0.206% |
| 8-bit signed integer | 8.50 | 0.009% |

Keeping one BF16 outlier in every 3-bit block cost 4.156 bits per weight and yielded 7.542% error. A learned eight-value codebook on the same 3.50-bit budget yielded 8.056% error on 40 independent experts, compared with 11.617% for signed integers on that same subset. Neither simulated format was used in the native runs below. Byte-shuffled lossless compression of original BF16 expert samples used a median of approximately 11.45 bits per weight.

The actual Ora blocks showed median joint expert output error of 28.45% in sampled layers 0 through 4 and 6.27% in layers 15 through 24. Across all samples, replacing only the gate, up or down projection with Ora’s quantized version resulted in 5.83%, 5.29% and 2.79% median output error respectively. In the two sampled experts from layer 39, the down projection alone contributed 23.63% median error. The model replay produced 846/960 with layer 39 in FP8, compared with 847/960 for its shared FP8-head anchor. Local reconstruction error can identify candidates, and output agreement decides whether to keep them.

Restoring layer 26 to official FP8 and packing the original output head to native FP8 saved 485 MiB in head weights and added about 450 MiB in routed weights. At 4,096 context all 10,240 routed experts remained in VRAM. The wider replay was disjoint from the smoke conversations.

| Ora hybrid variant | Smoke matches (of 960) | Wide matches (of 9,856) |
| --- | ---: | ---: |
| Original BF16 head | 845 | 9,006 |
| FP8 head | 847 | 9,009 |
| FP8 head and FP8 routed layer 26 | 850 | 9,017 |
| FP8 head and same-size DASLab projection swaps | 850 | 9,016 |
| FP8 head and DASLab projection swaps adding 80 MiB | 841 | Unmeasured |

On the smoke slice, native single-token decode scored 838 with the BF16 head and 844 with the FP8 head. For the combined head and layer-26 change, the wide set improved by 0.112 percentage points. Paired resampling across 77 conversations gave a 95% interval of −0.172 to +0.396 points. A four-layer allocation picked by prior activation statistics had 869 matches, a spaced four-layer allocation had 872, and their common BF16-dense Ora anchor had 871. These comparisons leave the quality benefit of the selected layers uncertain.

The same-size swap takes gate and up in layers 6 and 8, gate in layer 33, up in layer 34, and gate and down in layer 37 from the local DASLab-derived pack. The swaps preserve the routed bank size of 11.277 GiB, and both swap variants kept all 10,240 experts in VRAM. The same-size variant's wide gain relative to the BF16-head anchor was 0.101 percentage points with a 95% interval of −0.355 to +0.558 points across conversations. A separate single-token replay on the layer-26 hybrid gave 846/960 with Q8 activations and 839/960 with BF16 activations.

The original 38.15 GiB BF16 n-gram table was checked against the upstream SHA-256 hashes and loaded through Ion’s existing host lookup. With official FP8 experts and original BF16 dense weights, its smoke score was 918/960. The FP8-table control scored 918/960 in the original run and 921/960 on the newer runtime. On the fully resident layer-26 hybrid the BF16 table scored 843/960 versus 850 with the FP8 table.

The following runs keep original BF16 dense weights, the BF16 head and KV, and the FP8 n-gram table. They vary which routed layers keep the smaller Ora blocks. All use host RAM for some routed experts.

| Layers kept in Ora IQ | Routed bank | Experts in VRAM | Smoke matches (of 960) |
| --- | ---: | ---: | ---: |
| None, all official FP8 | 30.007 GiB | 3,375 | 921 |
| 15, 16 | 29.151 GiB | 3,474 | 913 |
| 1, 9, 10, 11, 12, 15, 16, 18 | 26.229 GiB | 3,863 | 897 |
| 0, 1, 2, 3, 10, 12, 16, 36 | 26.049 GiB | 3,889 | 886 |

Layer indices start at zero. The weight-based allocation combines sampled Ora output error with estimates of activation energy. The second eight-layer allocation was selected using prior W2/W3 measurements. Restoring the original BF16 table on the two eight-layer checkpoints scored 893 and 877 respectively.

On the same five HTTP prompts and 4,096-token context, the layer-26 hybrid with an FP8 head and speculation disabled ran at 113.7 median and 110.8 pooled output tok/s. The RTX 5080 started at 0% utilization and 245 MiB in use. Driver-reported GPU allocation during the five requests was 14,942 MiB, with all 10,240 experts placed in VRAM by Ion. This configuration falls below the 99% threshold.

The same-size DASLab projection hybrid ran at 111.3 median and 111.3 pooled output tok/s under the same settings, with all 10,240 routed experts placed in VRAM. The GPU started at 0% utilization and 242 MiB in use, and the driver peaked at 14,489 MiB among the request samples. Its head saves 485 MiB compared with the BF16-head anchor. The smoke and wider runs remained below the 99% threshold, so the separate qualification holdout was left unused.

### Calibration using recorded expert inputs

Using previously captured native WikiText activations and router probabilities, the calibration selected Ora or DASLab weights independently for gate, up and down. It scored the eight combinations jointly against official FP8 expert outputs, then picked a train-only allocation under the Ora byte budget. The resulting checkpoint replaces 89 projections across 38 layers and trims 4 MiB from the routed bank. The existing BF16 routers and norms, FP8 output head, and FP8 engram table are shared with the Ora anchor.

The allocation lowered route-weighted expert-output error by 30.6% on WikiText holdout and 29.8% on independent Rich and Flask source files, both against the FP8 expert oracle. On matched WikiText holdout activations from 80 sampled original BF16 experts, it lowered error by 19.9%. Separately, the nine-layer scale refit lowered held-out error in its 72-expert pilot by 5.93% on code and 1.40% on WikiText.

| Native checkpoint | Routed bank | Single-token smoke (of 960) | Wide (of 9,856) |
| --- | ---: | ---: | ---: |
| Ora with FP8 output head | 11.277 GiB | 844 | 9,007 |
| Previous same-size DASLab projection swaps | 11.277 GiB | 848 | 9,020 |
| Calibrated projection allocation | 11.273 GiB | 850 | 9,010 |
| Layer 0 down-projection scale refit | 11.277 GiB | 848 | 9,000 |
| Nine-layer down-projection scale refit | 11.277 GiB | 849 | 8,994 |

All runs used stock top-eight routing at 4,096 context, all 10,240 experts in VRAM, and no drafting. Wide capture runs checked the first conversation against the single-token decode path. The calibrated allocation's wide score differed from the earlier compact checkpoint by −0.101 percentage points, with a paired 95% interval of −0.629 to +0.426 across conversations. The 99% qualification holdout was left unused.

The calibrated allocation served the same five greedy chat prompts at 103.6 median and 104.4 pooled output tok/s, with speculation disabled. The earlier compact checkpoint reached 111.3 pooled output tok/s in its recorded run. These were separate serving sessions.

### Host engram lookup

The host gathers 16 hashed n-gram rows per token, producing 4 KiB of BF16 embeddings. The portable lookup builds each wider hash from the narrower one, avoiding a per-token allocation and repeated multiplication. FP8 expansion writes each entire row into an already-sized buffer.

On the frozen 22,062-token Basalt-wide replay, warm CPU lookup with the FP8 table went from **5.088 to 4.638 µs/token** one token at a time, and **5.061 to 4.633 µs/token** in chunks of 32. The measurement used two paired trials and five warm passes per trial. Full replay, independently replayed prefixes, and EOS reset fixtures produced matching output bytes for both FP8 and BF16 tables, at both chunk sizes.

Before within-process warmup, the unchanged FP8 lookup took 1.30 ms/token on the code stream and 1.84 ms/token on WikiText in the first process. Subsequent processes whose pages were resident took roughly 14-20 µs/token for their first pass. Windows cache residency was observed indirectly through replay order, without flushing system caches. The portable change addresses the warm CPU work.

In a separate Windows experiment, the same FP8 table used native 128-token chunks with paired, previously unexercised documents. The prototype planned the exact mapped rows and passed advisory batches of at most 256 ranges to Windows. Every output hash matched the direct reads.

| First-read workload | Direct lookup | Planned lookup with Windows prefetch | Median paired speedup |
| --- | ---: | ---: | ---: |
| WikiText, 14 pairs | 1.755 ms/token | 0.098 ms/token | 17.5× |
| Django, 14 pairs | 1.226 ms/token | 0.076 ms/token | 16.1× |

The prototype won all 28 matched pairs. The documents on both sides had similar estimated page novelty. The experiment did not measure physical OS cache residency. Native Ion uses the same advisory reads for Windows FP8 engram prefill when at least 32 tokens are available, in groups of at most 128 tokens. The prefill path retains the ordinary synchronous row reads after a rejected hint. [Microsoft memory prefetch API](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-prefetchvirtualmemory)

The compiled Windows prefill path also matched the original lookup hashes for both formats, all four replays, independently truncated prefixes, and EOS boundaries at chunk sizes 1, 32 and 128. For the portable change, the RTX 5080 server was measured before and after in alternating sessions over five repetitions each. The baseline and portable builds gave identical text in all 25 short decode and 25 long prefill requests. Median pooled decode was 121.39 and 121.58 output tok/s, within the observed run-to-run spread. The long-prompt median time to first token was 2.543 and 2.532 seconds.

The final Windows release repeated the 848/960 native single-token score with identical per-conversation records and all 10,240 experts in VRAM. Across five serving repetitions it delivered 121.55 median pooled output tok/s and a 2.534-second median long-prompt time to first token. Both were within the original session spread. The Windows build produced identical text for every short and long request with the same prompt and settings in the baseline comparison.

### Machine state

- **GPU:** NVIDIA GeForce RTX 5080 (16 GiB GDDR7, Blackwell `sm_120`, 84 SMs, `799 GB/s` measured DtoD copy bandwidth via `ion info`, `960 GB/s` spec)
- **Host:** 63.84 GiB system RAM, Windows WDDM, CUDA driver 13.5 (`nvcc` 13.4), `cargo build --release`
- **External baseline runtime:** `llama.cpp b13104` (Windows x64 CUDA 13.5, commit `60caf033b`), run back-to-back on the same machine and prompts with `-ngl 99 -fit off -c 32768 -fa on -ctk q4_0 -ctv q4_0 -np 1 --jinja` and `Qwen4-35B-A3B-ngram-IQ4_NL.gguf` (`10.73 GiB`) as shard 2 of 2

### Head-to-head: Ion-Engine vs `llama.cpp` (DASLab & Unsloth) on RTX 5080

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
| **`llama.cpp b13104` + ISTA-DASLab `GSQ-RCO IQ2_S`** (built-in MTP) | 32,768 | 14.29 GiB (`14,628 MiB`) | 196.7 / 185.6 tok/s (`128 ms` TTFT) | 236.5 / 210.4 tok/s | **16/20 (80%)**, 231.5 / 226.2 tok/s | Unmeasured in original run |
| **`llama.cpp b13104` + ISTA-DASLab `GSQ-RCO IQ2_S`** (`DFlash2 Q4_K_M`) | 32,768 | 14.03 GiB (`14,362 MiB`) | 170.9 / 150.0 tok/s (`222 ms` TTFT) | 194.5 / 165.5 tok/s | Grade unverified, 239.2 / 250.1 tok/s | **12/12, 4/4** |
| **`llama.cpp b13104` + Unsloth `UD-IQ2_XS`** (built-in MTP) | 32,768 | 14.6 GiB | 174.5 / 167.0 tok/s (`148 ms` TTFT) | 225.7 / 207.9 tok/s | **16/20 (80%)**, 221.2 / 230.3 tok/s | Unmeasured in original run |
| **`llama.cpp b13104` + Unsloth `UD-IQ2_XS`** (`DFlash2 Q4_K_M`) | 32,768 | 14.63 GiB (`14,986 MiB`) | 176.3 / 160.9 tok/s | 201.5 / 196.0 tok/s | Grade unverified, 263.0 / 266.0 tok/s | 11/12, 3/4 |

\*`ion-iq3` holds an `11.28 GiB` routed bank; on a desktop using `2.4+ GiB` VRAM it sits at the WDDM paging ceiling (`15,616 MiB`), whereas headless/idle runs reach `230.2 tok/s` mixed sampled and `137/164` (`83.5%`) full HumanEval body-only at `442.9 tok/s`.

Key takeaways from the live RTX 5080 comparison:

- **Short-prompt speed with the 1M window configured:** Ion `ion-w2fast-1m` runs **`1.84x` faster** than `llama.cpp` DASLab MTP (`362.0` vs `196.7 tok/s`) and **`2.07x` faster** than `llama.cpp` Unsloth MTP (`174.5 tok/s`) on mixed sampled chat, **`1.66x - 1.74x` faster** on greedy chat (`393.7` `ion-w2rco-1m` vs `236.5` / `225.7`), and **`2.09x - 2.19x` faster** on HumanEval-20 coding (`485.4` vs `231.5` / `221.2`).
- **1M context VRAM headroom:** Ion's 1M-context runs (`13,998 - 14,519 MiB` driver VRAM including OS + `DFlash2`) use less VRAM than `llama.cpp` at 32K (`14,362 - 14,986 MiB`). When probed at `-c 1048576` (`-ctk q4_0 -ctv q4_0`), `llama.cpp` DASLab `IQ2_S` consumed `15,584 MiB` (`394 MiB` free) with no drafter loaded.
- The original DASLab DFlash2 run scored 12/12 on GSM8K and 4/4 on JavaScript. Its MTP run skipped this panel. The separate MTP HumanEval run scored 16/20. With native Ion, the 4K `ion-w2fast-1m` run passed 123/164 HumanEval tasks at 542.0 median and 525.4 pooled decode tok/s.

### Quality and compression on RTX 5080

The 16-task panel contains 12 GSM8K questions and four JavaScript functions. On all three runs of the balanced Ion checkpoint, the same two items accounted for its 14/16.

- On `gsm-test-0952`, 8 a.m. to 11 p.m. is 15 hours. At 30 reports per 15 minutes, Ion's answer of 1,800 is correct. The official key treats the interval as three hours and expects 360. All scores use the original key. [Source question and answer](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl#L953)
- On `code-scheduleTasks`, Ion exhausted 1,536 tokens before emitting a function. At seed 42, raising the cap to 3,072 had the same outcome. Using `reasoning_effort=off` at the original cap produced a working implementation in 290 tokens. This diagnostic uses a different generation policy from the scored panel.

The two route-calibrated checkpoints use the same dense tensors as `ion-w2rco-1m` and keep all 256 experts in each of 40 layers. Each layer can take its gate/up and down projections from either the balanced or fast packed checkpoint. An exact budget search selected these projections using real inputs and routing weights captured by native Ion. It compared their expert outputs with 480 sampled [FP8 reference experts](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e). The 32 training articles and 32 validation articles came from different [WikiText splits](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3). No benchmark question was used to select the weights.

The 8.875 GiB budget changes precision in 11 layers and saves 384 MiB of routed weights. The 9.125 GiB budget changes nine layers and saves 128 MiB. The balanced baseline uses 9.25 GiB for its routed experts and 33.456 GiB for all indexed tensors. The savings across the full checkpoint are 1.12% and 0.37% respectively. On the validation articles, route-weighted expert-output relative squared error was 0.2140 and 0.2004, versus 0.1962 for the baseline. Lower is better. Each generated checkpoint includes fitted projection choices, checksums and an `ion-calibration/replay.py` recipe that regenerates the routed weights byte for byte from the two source banks.

The native DASLab comparison imports the routed weights, including six `IQ1_S` tensors, into the same Ion base. It uses Ion's GGML kernels and Q8_1 decode activations. The external comparison uses the complete GGUF on llama.cpp b13104. DASLab publishes its per-tensor precision assignment. [DASLab model and calibration method](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)

Each model served one streamed request at a time on the same RTX 5080. Native runs used a 1,048,576-token context limit, DFlash2 and a 0.25 acceptance threshold. External runs used 32,768 and Q4_0 KV. These prompts are short. The panel and the five mixed prompts used temperature 0.7, top-p 0.95, top-k 40, a 1,536-token cap and seeds 42, 43 and 44. The decode rate includes thinking tokens and excludes time to first token. The additional 48 GSM8K questions use seed 42 and exclude all 12 panel questions. HumanEval uses a greedy body-only prompt, a 512-token cap and official tests executed in WASI.

| Configuration | Panel /16 by seed (42, 43, 44) | GSM8K /48 | HumanEval /20 | HumanEval /164 | Mixed output tok/s, median / pooled |
| --- | --- | ---: | ---: | ---: | ---: |
| Ion balanced | 14, 14, 14 | 42 | 15 | 135 | 305.8 / 307.7 |
| Ion 8.875 GiB, synthetic calibration | 12, 12, 12 | 42 | 15 | unmeasured | 313.5 / 311.8 |
| Ion 8.875 GiB, routed calibration | 12, 12, 12 | 41 | 16 | 131 | 318.0 / 308.4 |
| Ion 9.125 GiB, routed calibration | 12, 12, 13 | 42 | 15 | 131 | 303.6 / 302.3 |
| DASLab routed experts in Ion | 14, 14, 14 | 44 | 16 | unmeasured | 177.5 / 158.5 |
| DASLab GGUF, llama.cpp MTP | 14, 14, 13 | 45 | 16 | unmeasured | 180.2 / 172.1 |
| DASLab GGUF, llama.cpp DFlash2 | 16, 13, 13 | 47 | 15 | unmeasured | 168.1 / 157.8 |

The DASLab DFlash2 result of 16/16 reproduced at seed 42, including 360 for the disputed math item. It solved the scheduling function in 1,045 tokens. At seeds 43 and 44 the same setup scored 13/16. Ion balanced and DASLab DFlash2 each earned 42 passes over the three repetitions of the same 16 items. The original benchmark recorded the external n-gram filename, but its original hash is unknown. The repeat-run artifact records all external weight hashes.

The full body-only HumanEval runs averaged different output lengths. The balanced checkpoint reached 469.5 median / 457.9 pooled output tok/s. The 8.875 GiB and 9.125 GiB route-calibrated checkpoints reached 496.6 / 485.4 and 512.0 / 500.1 respectively. Both passed 131/164, versus 135/164 for balanced.

### Effect of the chat template

The original Ion default uses a plain ChatML assistant prefix. The Qwen4 template in both checkpoints defaults to a system message selecting high effort and opens the thinking block. Using explicit `--reasoning-effort high` or `off` exercises Ion's checkpoint-compatible text formatter. The settings below all use seed 42, the same cap and identical weights within each group.

| Ion checkpoint | Effort | Panel /16 | GSM8K /48 | Mixed output tok/s, median / pooled |
| --- | --- | ---: | ---: | ---: |
| Ion balanced | Original default | 14 | 42 | 300.2 / 308.4 |
| Ion balanced | High | 13 | 44 | 326.0 / 307.2 |
| Ion balanced | Off | 12 | 35 | 351.2 / 309.6 |
| Ion 8.875 GiB, routed calibration | Original default | 12 | 41 | 318.0 / 315.4 |
| Ion 8.875 GiB, routed calibration | High | 11 | 40 | 305.7 / 309.3 |
| Ion 8.875 GiB, routed calibration | Off | 9 | 28 | 344.4 / 323.4 |
| Ion 9.125 GiB, routed calibration | Original default | 12 | 42 | 303.6 / 300.1 |
| Ion 9.125 GiB, routed calibration | High | 13 | 44 | 306.0 / 320.9 |
| Ion 9.125 GiB, routed calibration | Off | 10 | 33 | 354.8 / 322.6 |

Sampler settings, case identifiers, per-seed misses, weight hashes and per-run measurements are available in the [benchmark results](quality-compression.json).

### Fitting the compressed expert weights

We fitted the stored W2/W3 output-projection codes and scales against the outputs of Qwen's original FP8 experts. Both sides received the same inputs captured from native Ion. Training used short passages from 128 Django files and 32 WikiText articles. The 9.125 GiB fit changed 432,247,851 discrete weight codes and 104,866,599 shared scales across 8,934 experts. Each checkpoint uses the same native kernels and occupies the same number of inference bytes as its parent.

A separate native run measured how much probability the full model assigned to the actual next token in 32 fresh Python files and 32 fresh WikiText test articles. Each column covers 2,016 next tokens. Lower perplexity is better.

| Routed weights | Fit | Python perplexity | WikiText perplexity |
| --- | --- | ---: | ---: |
| 9.125 GiB | Parent | 5.533 | 18.753 |
| 9.125 GiB | All 40 layers | 5.378 | 16.779 |
| 8.875 GiB | Parent | 5.587 | 18.772 |
| 8.875 GiB | All 40 layers | 5.445 | 16.809 |
| 8.875 GiB | Final 8 layers | 5.573 | 18.571 |

The 8.875 GiB all-layer fit beats the larger parent on both next-token measures while saving 256 MiB of routed weights. At the smaller size, 27 of the 32 articles improved. Code improved on 18 of 32 files, and its paired document-level 95% bootstrap interval includes zero. The 9.125 GiB fit improved 24 of 32 code files and 27 of 32 articles.

With the fast DFlash2 serving configuration, both all-layer fits passed 127/164 executable HumanEval problems, compared with 131/164 for both parents. The 9.125 GiB fit solved nine problems its parent missed and lost thirteen previously passing problems. The 8.875 GiB fit gained twelve and lost sixteen. With the draft model disabled, the 9.125 GiB parent passed 17/20 and its fitted fork passed 15/20 on the frozen subset. [Paired scores, model hashes and settings](weight-fit.json)

Applying the learned weights only in layers 32 through 39 recovered two Python passes, reaching 129/164. It matched its 8.875 GiB parent's 41/48 on the held-out math problems and scored 12/16, 13/16 and 12/16 on the three small-panel seeds. Its parent scored 12/16 on all three. The broader coding result favors the parent.

The following speed measurements repeat the same 15 mixed-chat requests and 20 frozen Python prompts at batch one, excluding other Ion processes before, during and after each timed response. Values are pooled generated tokens per second after the first token. The 1,048,576-token context limit was configured for these short prompts. The separate full quality runs shared the GPU with image work for part of their duration.

| Routed weights | Fit | Mixed chat output tok/s | Python output tok/s |
| --- | --- | ---: | ---: |
| 9.125 GiB | Parent | 310.9 | 518.8 |
| 9.125 GiB | All 40 layers | 320.6 | 478.6 |
| 8.875 GiB | Parent | 316.8 | 521.9 |
| 8.875 GiB | All 40 layers | 337.2 | 482.8 |
| 8.875 GiB | Final 8 layers | 333.8 | 504.2 |

Each local fork contains its own `ion-calibration` directory with a compressed weight delta and a standalone Python replay tool. Rebuilding each fork from the matching parent reproduced all 80 routed tensors and the complete checkpoint manifest byte for byte. The FP8 teacher is required only for fitting. [FP8 source revision](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)

### 1M-context architecture and verification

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

### Reproduce

```powershell
# 524,288-token balanced profile tested with the GPU available, nine KV layers in VRAM
.\target\release\ion.exe serve Z:\models\qwen4-35b-a3b\ion-w2rco-1m --draft-model Z:\models\qwen4-35b-a3b\draft-dflash2-nvfp4 --context 524288 --max-batch 1 --preload-ple --spec-accept-threshold 0.20 --vram-budget-mib 15550

# Serve 1M-context balanced quality/speed checkpoint (9.25 GiB routed VRAM, 11/12 GSM8K, 3/4 JS)
.\target\release\ion.exe serve Z:\models\qwen4-35b-a3b\ion-w2rco-1m --draft-model Z:\models\qwen4-35b-a3b\draft-dflash2-nvfp4 --context 1048576 --max-batch 1 --preload-ple --spec-accept-threshold 0.25

# Serve 1M-context max sampled-speed checkpoint (8.72 GiB routed VRAM, 362 median tok/s on short sampled prompts)
.\target\release\ion.exe serve Z:\models\qwen4-35b-a3b\ion-w2fast-1m --draft-model Z:\models\qwen4-35b-a3b\draft-dflash2-nvfp4 --context 1048576 --max-batch 1 --preload-ple --spec-accept-threshold 0.25

# Connect interactive terminal UI or autonomous benchmark loop
.\target\release\ion.exe chat
.\target\release\ion.exe bench --representative --gen-tokens 1536
.\target\release\ion.exe bench --human-eval --body-only

# Pack an RCO mixed W2/W3 checkpoint or import a GGUF directly
uv run --with numpy python scripts/pack_qwen4_mixed_experts.py <fp8_dir> <w3_dir> Z:/models/qwen4-35b-a3b/ion-w2rco-1m --rco-budget-gib 9.25 --weighted --workers 8
uv run --with numpy python scripts/pack_qwen4_gguf_experts.py <base_dir> <model.gguf> Z:/models/qwen4-35b-a3b/ion-gguf --decode-activations q8_1
```

### Profiling (`nsys` / `ncu`)

```sh
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
  --output=ion-decode ion bench <model> --prompt-tokens 4096 --gen-tokens 64

ncu --graph-profiling node --kernel-name regex:"moe_grouped_gemv|gdn_decode_step|qsa_flash_decode" \
  --launch-count 20 --set full --export ion-kernels ion bench <model> --gen-tokens 8
```

### Hardware matrix

| Machine | Engine | Model | Context | Batch | Decode tok/s (med) | VRAM | Host RAM |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| RTX 5080 | Ion | `qwen4-35b-a3b/ion-w2fast-1m` + `draft-dflash2-nvfp4` | 1,048,576 | 1 | **362.0** sampled / **391.9** greedy / **485.4** HE-20 | 13.67 GiB (driver) | 5.80 GiB KV + 19.07 GiB PLE |
| RTX 5080 | Ion | `qwen4-35b-a3b/ion-w2rco-1m` + `draft-dflash2-nvfp4` | 1,048,576 | 1 | **287.3** (`311.7` idle) sampled / **393.7** (`404.5` idle) greedy | 14.18 GiB (driver) | 5.80 GiB KV + 19.07 GiB PLE |
| RTX 5080 | `llama.cpp b13104` | ISTA-DASLab `GSQ-RCO IQ2_S` (MTP) | 32,768 | 1 | 196.7 sampled / 236.5 greedy / 231.5 HE-20 | 14.29 GiB (driver) | 10.73 GiB ngram + 1.0 GiB embd |
| RTX 5080 | `llama.cpp b13104` | Unsloth `UD-IQ2_XS` (MTP) | 32,768 | 1 | 174.5 sampled / 225.7 greedy / 221.2 HE-20 | 14.6 GiB (driver) | 10.73 GiB ngram + 1.0 GiB embd |
| DGX Spark | Ion | `qwen4-35b-a3b` FP8 / NVFP4 + MTP | 1,048,576 | 1 | TBD | TBD | Unified 128 GB |
