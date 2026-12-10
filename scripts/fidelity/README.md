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
