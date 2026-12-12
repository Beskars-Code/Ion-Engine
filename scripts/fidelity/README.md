# Qwen4 BF16 next-token agreement

This evaluator uses the original `Qwen/Qwen4-35B-A3B` BF16 checkpoint at `849378c8db0d4537b7c6731738147378729d8920` as the reference. Basalt published the token streams and raw teacher-forced log probabilities from vLLM `d0635b710a5a8de332bdcd0fc75d537e10f27bb5` on one RTX PRO 6000 Blackwell. The local preparation script checks the pinned dataset file hashes, the reference's BF16 metadata and official checkpoint index hash, and every token ID and scored assistant position against the published corpus. Pass `--candidate` to check the model's tokenizer and chat encoder byte for byte. No model weights are fetched by the preparation script. [Reference dataset and extraction metadata](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/e14d1967ab5158458babf2b79c894667b6df20f5)

Run from the repository root with Python 3.11 or later and an Ion CUDA build environment. Replace `MODEL_DIR` with the candidate checkpoint directory.

```sh
python scripts/fidelity/prepare_basalt.py smoke --fetch --candidate MODEL_DIR
cargo run --release -p ion-cli --example bf16_fidelity -- MODEL_DIR target/ora-eval/basalt-smoke.json --decode-check
```

The preparation step downloads approximately 210 MB into ignored `target/ora-eval`. Omit `--fetch` to reuse the verified files. The smoke slice covers 960 positions from 20 conversations across chat, multilingual, code, reasoning and tool use. It scores the first 48 eligible assistant positions per conversation and keeps all input token IDs from the beginning of each conversation through the scored positions. Selection is deterministic by SHA-256 of `ion-bf16-v1:` and the case ID.

```sh
python scripts/fidelity/prepare_basalt.py wide --candidate MODEL_DIR
cargo run --release -p ion-cli --example bf16_fidelity -- MODEL_DIR target/ora-eval/basalt-wide.json --fail-fast
```

The wider slice covers 9,856 positions in 77 conversations disjoint from smoke. `holdout` covers 158,313 positions in 313 other conversations with up to 5,120 tokens. Keep the holdout unused during tuning, then run it with the same model settings for qualification. `--context` sets the allocation context independently of the reference prefix lengths. `--decode-check` replays the first case with Ion's single-token `decode_one` entry point to measure agreement with the main batched capture and the teacher. `--decode` uses that entry point for every included position and reports top-1 only.

The 99% gate compares the native argmax with the first highest-probability BF16 token published for that position, including reference ties. Smoke has four tied positions. Use the teacher-forced row's choice even when it differs from the token in the original greedy trace. `--fail-fast` stops after a conversation once the observed misses exceed 1% of all planned positions, since perfect agreement on subsequent positions could no longer pass. JSON reports the exact counts and the best possible final agreement. Grouped KL and perplexity ratio are additional distribution measures. Grouped KL collapses the teacher's unpublished vocabulary tail to one bucket and perplexity uses only rows where the observed token is in the teacher's published set.

### Tree verification and precision overrides

The default reads logits from 32-row prefill chunks. With `--tree-verify DRAFT_MODEL`, Ion plans the DFlash2 target and prefills the tokens before and between scored spans. For each scored span it uses the serving tree kernels with a teacher-forced branch of up to eight tokens and fills the other rows with synthetic branches to preserve the 16-row kernel shape. Only the teacher branch is committed and scored. The draft directory supplies the serving plan and target layout. Token proposals come from the replay.

```sh
cargo run --release -p ion-cli --example bf16_fidelity -- MODEL_DIR target/ora-eval/basalt-smoke.json --tree-verify DRAFT_MODEL
cargo run --release -p ion-cli --example bf16_fidelity -- MODEL_DIR target/ora-eval/basalt-smoke.json --tree-verify DRAFT_MODEL --precision routed-bf16-activations
```

Use one `--precision` per run. `dense-bf16-activations` and `routed-bf16-activations` select the BF16-input kernels during tree verification, using the original quantized weights. `bf16-hyperconnections` bypasses load-time FP8 quantization of the stored BF16 HyperConnection weights. `fp8-kv` and `bf16-kv` change attention KV storage and the matching attention kernels.

For exact weights, pass each original shard as `--bf16-weights FILE`. `bf16-head` selects `lm_head.weight`. `bf16-dense-weights` replaces all packed text dense projections covered by the selected checkpoint. `bf16-expert-weights` takes the fused gate/up and down tensors for the zero-based, half-open range `--expert-layers START..END`. The evaluator maps the original files into the model at load time.

### Greedy task evaluation

Use one `ion serve` process per pack and the same DFlash2, context and acceptance settings. Run [task_eval.py](task_eval.py) against the local port to collect responses, then grade that file after stopping the GPU process. The existing `ion500-human-eval` directory contains the pinned HumanEval dataset, `run.py`, WASI Python and its vendored runtime. The `ion500-quality-panel` directory contains the GSM8K test set, frozen panel, `chat.py`, and the QuickJS grader with its Node dependencies. Both directories were created under `target/` for [quality-compression.json](../../docs/quality-compression.json).

```sh
python scripts/fidelity/task_eval.py responses.jsonl --human-dir target/ion500-human-eval --quality-dir target/ion500-quality-panel --port 8116
python scripts/fidelity/task_eval.py responses.jsonl --human-dir target/ion500-human-eval --quality-dir target/ion500-quality-panel --output scores.json
```

HumanEval uses body-only answers with reasoning off and a 512-token cap. The panel and GSM8K holdout use the default chat template and a 1,536-token cap. All requests use temperature zero. Python and JavaScript answers execute in deadline-limited WASI and QuickJS subprocesses launched from temporary scratch directories. The guests have no network or host filesystem access.
