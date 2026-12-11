
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from pack_qwen4_w3_experts import EXPERTS, HIDDEN, LAYERS, build_encoder
from qwen4_gptq.down_refit import DownRefitEncoder
from qwen4_gptq.quantize import Capture, Encoder, energy, gram
from qwen4_gptq.teacher import Teacher, load_layer
from qwen4_gptq.v3 import Checkpoint

def encode_layer(layer, files, checkpoint, captures, args, encoder, pool, output):
    start = perf_counter()
    banks = checkpoint.layer(layer)
    gu_words, down_words = load_layer(files)
    fit, heldout = (capture.layer(layer, encoder) for capture in captures)
    pooled = None
    if not args.down_refit:
        stride = max(1, (captures[0].tokens + 8191) // 8192)
        pooled = gram(fit[0][::stride], np.sqrt(fit[2][::stride]))
        pooled /= pooled.trace() / HIDDEN
    inputs = banks, gu_words, down_words, fit, heldout, pooled, args.damping, args.prior_rows
    worker = partial(encoder.expert, inputs=inputs)
    scales = np.empty_like(banks.scales)
    totals = {}
    counts = []
    confidence = []
    output_sum = np.zeros((3, captures[1].tokens, HIDDEN), dtype=np.float32)
    gu_start = scales.nbytes
    down_start = gu_start + banks.gate_up.nbytes
    with output.open("xb") as stream:
        stream.truncate(down_start + banks.down.nbytes)
        for i, (bank_scales, packed, metrics, cosine, route_count, held_tokens, held_outputs) in enumerate(
                pool.map(worker, range(EXPERTS))):
            scales[i] = bank_scales
            for offset, blob in zip(banks.offsets[i] + [gu_start, gu_start, down_start], packed, strict=True):
                stream.seek(int(offset))
                stream.write(blob)
            for key, terms in metrics.items():
                totals.setdefault(key, np.zeros(3, np.float64))[:] += terms
            counts.append(route_count)
            confidence.append(cosine)
            output_sum[:, held_tokens] += held_outputs
        stream.seek(0)
        stream.write(scales.tobytes())

    truth, baseline, candidate = output_sum
    totals["moe_output"] = np.array([energy(v) for v in (truth, baseline - truth, candidate - truth)])
    stats = {
        "layer": layer,
        "seconds": perf_counter() - start,
        "fit_routes": sum(counts),
        "experts_without_fit_routes": counts.count(0),
        "minimum_neuron_match_cosine": min(confidence),
        "w3_chunks": banks.splits.sum(axis=0).tolist(),
        "relative_rms": {key: dict(zip(("baseline", "candidate"), np.sqrt(terms[1:] / terms[0]).tolist()))
                         for key, terms in totals.items()},
    }
    print(json.dumps(stats), flush=True)
    return stats

def repack(args):
    start = perf_counter()
    source = Checkpoint(args.model.resolve())
    destination = args.destination.resolve()
    evidence = args.evidence.resolve()
    if destination.exists() or destination.is_relative_to(source.root):
        raise ValueError("Choose a new destination outside the input checkpoint")
    if evidence.is_relative_to(source.root) or evidence.is_relative_to(destination):
        raise ValueError("Choose an evidence directory outside both checkpoints")
    captures = Capture(args.fit), Capture(args.heldout)
    evidence.mkdir(parents=True, exist_ok=True)
    teacher = Teacher(args.bf16_layer_dir, evidence)
    layers = {layer: evidence / f"layer-{layer}.bin" for layer in args.layers}
    resume_state = {"inputs": [[str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns]
                               for path in (source.path, args.fit, args.heldout)],
                    "damping": args.damping, "prior_rows": args.prior_rows, "down_refit": args.down_refit}
    state_file = evidence / "pack-inputs.json"
    if args.resume and state_file.is_file() and json.loads(state_file.read_bytes()) != resume_state:
        raise ValueError("Resume inputs differ from the staged pack")
    state_file.write_text(json.dumps(resume_state, indent=2) + "\n", encoding="utf-8")
    report = {"fit_tokens": captures[0].tokens, "heldout_tokens": captures[1].tokens,
              "threads": args.threads, "damping": args.damping, "prior_rows": args.prior_rows,
              "down_refit": args.down_refit, "layers": []}
    completed = {}
    if args.resume:
        for layer, pack in layers.items():
            metrics = evidence / f"layer-{layer}.json"
            if pack.is_file() and metrics.is_file():
                expected = sum(end - start for start, end in
                               (source.span(layer, suffix) for suffix in ("ion_bank_scales", "ion_gate_up", "ion_down")))
                stats = json.loads(metrics.read_bytes())
                if (pack.stat().st_size == expected and stats["layer"] == layer
                        and stats["fit_routes"] <= captures[0].tokens * 8):
                    completed[layer] = stats
    pending = [layer for layer in args.layers if layer not in completed]
    if pending:
        encoder_class = DownRefitEncoder if args.down_refit else Encoder
        with (TemporaryDirectory() as temporary,
              closing(encoder_class(build_encoder(Path(temporary)))) as encoder,
              closing(teacher.prefetch(pending)) as staged,
              ThreadPoolExecutor(max_workers=args.threads) as pool):
            for layer, files in staged:
                if args.pause_file and args.pause_file.is_file():
                    print(f"Paused before layer {layer}", flush=True)
                    return
                pack = layers[layer]
                metrics = evidence / f"layer-{layer}.json"
                with TemporaryDirectory(dir=evidence, prefix=f"pack-{layer}-") as staging:
                    partial_pack = Path(staging) / pack.name
                    print(f"Encoding layer {layer}", flush=True)
                    stats = encode_layer(layer, files, source, captures, args, encoder, pool, partial_pack)
                    partial_pack.replace(pack)
                    metrics.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
                completed[layer] = stats
    if args.pause_file and args.pause_file.is_file():
        print("Paused before checkpoint assembly", flush=True)
        return
    if args.routed_only:
        source.assemble_shard(destination, layers)
    else:
        source.assemble(destination, layers)
    report["layers"] = [completed[layer] for layer in args.layers]
    report["seconds"] = perf_counter() - start
    (evidence / "pack.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for pack in layers.values():
        pack.unlink()

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Repack selected or all Qwen4 routed layers with byte-compatible GPTQ banks.'
        ) if sys.flags.optimize < 2 else None,
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("heldout", type=Path)
    parser.add_argument("bf16_layer_dir", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(LAYERS)))
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--damping", type=float, default=0.35)
    parser.add_argument("--prior-rows", type=float, default=192)
    parser.add_argument("--down-refit", action="store_true")
    parser.add_argument("--routed-only", action="store_true",
                        help="Write just the routed shard to the specified output file")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-file", type=Path)
    args = parser.parse_args()
    if len(set(args.layers)) != len(args.layers) or any(not 0 <= layer < LAYERS for layer in args.layers):
        parser.error(f"layers must be distinct indices from 0 to {LAYERS - 1}")
    if not 1 <= args.threads <= 18:
        parser.error("threads must be from 1 to 18, plus the coordinator and download threads")
    if not 0 < args.damping < float("inf") or not 0 < args.prior_rows < float("inf"):
        parser.error("damping and prior rows must be positive and finite")
    repack(args)

if __name__ == "__main__":
    main()
