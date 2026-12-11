# Roadmap

## Qwen4 quality and decode

- Retrain the DFlash2 draft against the calibrated GPTQ target. Use the same live sampled poem and mixed prompts to check recovery of the roughly 5% decode throughput lost to lower draft acceptance. Track accepted drafts and emitted tokens per step. See [Benchmarks](benchmarks.md#overnight-2026-12-11).
- Fuse MoE routing and expert tile preparation where they share work. Recheck the compact M=16 tail and the end-to-end throughput.
- Improve FP4 LM-head fidelity. The prior path reduced projection time and raised grouped KL, so the current LM head retains the existing path.
- Revisit GPU-side commit and Programmatic Dependent Launch only with clean sanitizer runs and a matched throughput gain. The current registered PLE path still has one result readback per warm step.
- Improve HyperConnections and activation packing where profiling shows a gain. The tested norm-into-pack and down-reduction fusion delivered flat throughput or regressed.
- Evaluate per-group scaling for FP8 QSA index keys and higher-precision RoPE phases. Test recall at 128K and 256K with both hot and cold KV paths.
- Profile 256K prefill. The final-gate 256K needle passed at 1,316 tok/s versus 4,827 tok/s at 128K, so a phase past 128K (likely KV offload or QSA top-k growth) dominates.

## DGX Spark

- Enable the tiled NVFP4 layout in the unified-memory planner and loader, then benchmark it on GB10.
- Measure unified PLE and long-context KV behaviour on hardware, including decode bandwidth and memory placement under load.

## Media

- Cut cold first-request time further. Model load still dominates: FLUX.2 FP8 27.7 s cold vs 19.5 s warm, MiniMax-H3 26.3 s cold vs 6.5 s warm.
- Write MP4 without an external `ffmpeg`, or document the dependency. Video output fails at write when `ffmpeg` is not on PATH.
- Recheck Ideogram FP8 composition before changing its opt-in status. Evaluate VAE `force_upcast` configuration against the deployed mixed-precision path.

## Code and release

- Split oversized runtime, server, and UI modules along existing ownership boundaries. Audit unused CUDA entry points and lint suppressions.
- Keep `crates/` and `scripts/` comment-free.

The [execution log](overnight-plan.md#execution-log) records merged changes, rejected experiments, and outstanding measurements.
