# Roadmap

## Qwen4 quality and decode

- Retrain the DFlash2 draft against the calibrated GPTQ target. Use the same live sampled poem and mixed prompts to check recovery of the roughly 5% decode throughput lost to lower draft acceptance. Track accepted drafts and emitted tokens per step. See [Benchmarks](benchmarks.md#overnight-2026-12-11).
- Fuse MoE routing and expert tile preparation where they share work. Recheck the compact M=16 tail and the end-to-end throughput.
- Improve FP4 LM-head fidelity. The prior path reduced projection time and raised grouped KL, so the current LM head retains the existing path.
- Revisit GPU-side commit and Programmatic Dependent Launch only with clean sanitizer runs and a matched throughput gain. The current registered PLE path still has one result readback per warm step.
- Improve HyperConnections and activation packing where profiling shows a gain. The tested norm-into-pack and down-reduction fusion delivered flat throughput or regressed.
- Evaluate per-group scaling for FP8 QSA index keys and higher-precision RoPE phases. Test recall at 128K and 256K with both hot and cold KV paths.

## DGX Spark

- Enable the tiled NVFP4 layout in the unified-memory planner and loader, then benchmark it on GB10.
- Measure unified PLE and long-context KV behaviour on hardware, including decode bandwidth and memory placement under load.

## Media

- Re-measure MiniMax-H3 cold startup without build contention. Wave 5B observed about 5.9 s of extra cold wall time ahead of denoising while the warm request improved.
- Profile the remaining text-encoder, VAE, and host gaps by model. Use matched cold and warm requests to distinguish loading from compute.
- Recheck Ideogram FP8 composition before changing its opt-in status. Evaluate VAE `force_upcast` configuration against the deployed mixed-precision path.

## Code and release

- Split oversized runtime, server, and UI modules along existing ownership boundaries. Audit unused CUDA entry points and lint suppressions.
- Finish source comment cleanup after the remaining LLM work, and check CLI help parity.
- At the final gate, promote the calibrated pack to `ion-v1` and preserve the RTN pack as `ion-v1-rtn`. Record final decode, TTFT, fidelity, long-context needles, and media results in [Benchmarks](benchmarks.md#final-gate).

The [execution log](overnight-plan.md#execution-log) records merged changes, rejected experiments, and outstanding measurements.
