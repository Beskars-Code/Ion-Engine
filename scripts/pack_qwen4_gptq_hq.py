import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
import heapq
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.special import expit

from pack_qwen4_iq_experts import INDEX, write_header
from pack_qwen4_w3_experts import E4M3, EXPERTS, HIDDEN, INTERMEDIATE, LAYERS, build_encoder
from qwen4_gptq.quantize import Capture, Encoder, gated_hidden, gram, inverse_factor, match_neurons
from qwen4_gptq.teacher import Teacher, load_layer
from qwen4_gptq.v3 import Checkpoint, PREFIX, SHARD, bank_bytes, bf16, pack_bank, unpack_bank

CHUNK_ROWS = 64
CHUNK_WEIGHT_BYTES = CHUNK_ROWS * HIDDEN // 8
CHUNK_SCALE_BYTES = CHUNK_ROWS * HIDDEN // 64
CHUNKS = INTERMEDIATE // CHUNK_ROWS
W3_CHUNK_BYTES = 3 * CHUNK_WEIGHT_BYTES + CHUNK_SCALE_BYTES


def prepare_expert(i, banks, words, fit, pooled, encoder):
    splits = banks.splits[i, :2]
    scales = banks.scales[i, :2]
    gu_words, down_words = words
    activations, routes, _ = fit
    tokens, route = routes[i]
    scores = np.zeros((2, CHUNKS), dtype=np.float64)
    if not len(tokens) or np.all(splits == CHUNKS):
        return scores, tuple(bytes((CHUNKS - int(split)) * W3_CHUNK_BYTES) for split in splits)
    stride = max(1, (len(tokens) + 255) // 256)
    x, route = activations[tokens[::stride]], route[::stride]
    weights = np.square(route)
    original = tuple(unpack_bank(blob, split, scale, False)
                     for blob, split, scale in zip(banks.expert(i)[:2], splits, scales, strict=True))
    teacher = encoder.rotate(bf16(gu_words[i]), HIDDEN).reshape(2, INTERMEDIATE, HIDDEN)
    order, _ = match_neurons(teacher, original)
    teacher = teacher[:, order, :]
    column_energy = np.square(bf16(down_words[i][:, order])).sum(axis=0)
    full_projection = x @ teacher.reshape(2 * INTERMEDIATE, HIDDEN).T
    target = gated_hidden(full_projection)
    gate, up = (x @ matrix.T for matrix in original)
    silu_gate = gate * expit(gate)
    reference_error = np.square(silu_gate * up - target)
    factor = inverse_factor(x, route, pooled, 0.35, 192)
    upgrades = []
    for side, (split, scale) in enumerate(zip(splits, scales, strict=True)):
        pivot = int(split) * CHUNK_ROWS
        if pivot == INTERMEDIATE:
            upgrades.append(b"")
            continue
        tail = teacher[side, pivot:]
        bits = np.full((len(tail), HIDDEN // 64), 3, dtype=np.uint8)
        table = np.broadcast_to(E4M3[None, :127] * scale, (len(tail), 127)).copy()
        fitted, codes, flags = encoder.quantize(tail, bits, factor, table)
        projected = x @ fitted.T
        if side == 0:
            hidden = projected * expit(projected) * up[:, pivot:]
        else:
            hidden = silu_gate[:, pivot:] * projected
        improvement = weights @ (reference_error[:, pivot:] - np.square(hidden - target[:, pivot:]))
        benefit = improvement * column_energy[pivot:] * (len(tokens) / len(route))
        scores[side, int(split):] = benefit.reshape(-1, CHUNK_ROWS).sum(axis=1)
        upgrades.append(pack_bank(codes, flags, CHUNKS, False))
    return scores, upgrades


def allocate(scores, splits, max_chunks):
    queue = []
    result = splits.copy()

    def enqueue(layer, expert, side, limit):
        start = int(result[layer, expert, side])
        values = scores[layer, expert, side, start:start + limit]
        if len(values):
            gain = np.cumsum(values) / np.arange(1, len(values) + 1)
            best = int(gain.argmax())
            if gain[best] > 0:
                heapq.heappush(queue, (-gain[best], layer, expert, side, best + 1))

    for layer, expert, side in np.ndindex(result.shape):
        enqueue(layer, expert, side, max_chunks)
    while queue and max_chunks:
        _, layer, expert, side, count = heapq.heappop(queue)
        if count <= max_chunks:
            result[layer, expert, side] += count
            max_chunks -= count
        enqueue(layer, expert, side, max_chunks)
    return result


def upgraded_bank(blob, upgrade, old, new):
    w3_planes, w2_planes = 3 * CHUNK_WEIGHT_BYTES, 2 * CHUNK_WEIGHT_BYTES
    added, remaining = new - old, CHUNKS - old
    w3 = blob[:old * W3_CHUNK_BYTES]
    w2 = blob[old * W3_CHUNK_BYTES:]
    return b"".join((w3[:old * w3_planes], upgrade[:added * w3_planes], w3[old * w3_planes:],
                     upgrade[remaining * w3_planes:remaining * w3_planes + added * CHUNK_SCALE_BYTES],
                     w2[added * w2_planes:remaining * w2_planes],
                     w2[remaining * w2_planes + added * CHUNK_SCALE_BYTES:]))


def write_checkpoint(source, destination, tapes, splits):
    replacements = {PREFIX.format(layer) + suffix: layer for layer in range(LAYERS)
                    for suffix in ("ion_splits", "ion_gate_up")}
    tensors = {name: dict(spec) for name, spec in source.spec.items()}
    order = sorted((name for name in tensors if name != "__metadata__"),
                   key=lambda name: tensors[name]["data_offsets"][0])
    offset = extra = 0
    for name in order:
        spec = tensors[name]
        start, end = spec["data_offsets"]
        size = end - start
        if name.endswith("ion_gate_up"):
            expanded = sum(bank_bytes(n) for n in splits[replacements[name], :, :2].flat)
            extra += expanded - size
            size = expanded
            spec["shape"] = [size]
        spec["data_offsets"] = [offset, offset + size]
        offset += size
    with TemporaryDirectory(dir=destination.parent, prefix=".ion-hq32k-") as temporary:
        stage = Path(temporary) / "checkpoint"
        stage.mkdir()
        for path in source.root.rglob("*"):
            relative = path.relative_to(source.root)
            if relative.as_posix() in (SHARD, INDEX) or any(p in (".git", ".cache") for p in relative.parts):
                continue
            target = stage / relative
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(path)
        index = json.loads((source.root / INDEX).read_bytes())
        index["metadata"]["total_size"] += extra
        (stage / INDEX).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        with (stage / SHARD).open("xb") as stream:
            write_header(stream, tensors)
            data_offset = stream.tell()
            for name in order:
                layer = replacements.get(name)
                if name.endswith("ion_splits"):
                    stream.write(splits[layer].tobytes())
                elif name.endswith("ion_gate_up"):
                    banks = source.layer(layer)
                    with tapes[layer].open("rb") as tape:
                        for expert in range(EXPERTS):
                            for side, blob in enumerate(banks.expert(expert)[:2]):
                                old, new = int(banks.splits[expert, side]), int(splits[layer, expert, side])
                                available = (CHUNKS - old) * W3_CHUNK_BYTES
                                upgrade = tape.read(available)
                                if len(upgrade) != available:
                                    raise ValueError(f"Truncated W3 weights from layer {layer}")
                                stream.write(blob if old == new else upgraded_bank(blob, upgrade, old, new))
                else:
                    stream.write(source.tensor(name))
                if stream.tell() != data_offset + tensors[name]["data_offsets"][1]:
                    raise ValueError(f"Invalid packed size for {name}")
        stage.rename(destination)


def prepare_layers(args, source, capture, evidence, tapes, scores, pending):
    teacher = Teacher(args.teacher, evidence)
    with (TemporaryDirectory(dir=evidence) as temp,
          closing(Encoder(build_encoder(Path(temp)))) as encoder,
          closing(teacher.prefetch(pending)) as staged,
          ThreadPoolExecutor(max_workers=args.threads) as pool):
        for layer, files in staged:
            if args.pause_file and args.pause_file.is_file():
                print(f"Paused before layer {layer}", flush=True)
                return False
            words = load_layer(files)
            fit = capture.layer(layer, encoder)
            stride = max(1, (capture.tokens + 8191) // 8192)
            pooled = gram(fit[0][::stride], np.sqrt(fit[2][::stride]))
            pooled /= pooled.trace() / HIDDEN
            worker = partial(prepare_expert, banks=source.layer(layer), words=words, fit=fit, pooled=pooled, encoder=encoder)
            with TemporaryDirectory(dir=evidence) as staging:
                partial_tape = Path(staging) / tapes[layer].name
                partial_scores = Path(staging) / scores[layer].name
                ranking = np.empty((EXPERTS, 2, CHUNKS), dtype=np.float64)
                with partial_tape.open("xb") as tape:
                    for expert, (benefit, upgrades) in enumerate(pool.map(worker, range(EXPERTS))):
                        ranking[expert] = benefit
                        for upgrade in upgrades:
                            tape.write(upgrade)
                np.save(partial_scores, ranking)
                partial_tape.replace(tapes[layer])
                partial_scores.replace(scores[layer])
            del worker, words
            print(f"Prepared layer {layer}", flush=True)
    return True


def repack(args):
    source = Checkpoint(args.source.resolve())
    destination, evidence = args.destination.resolve(), args.evidence.resolve()
    if destination.exists() or destination.is_relative_to(source.root):
        raise ValueError("Choose a new destination outside the source checkpoint")
    if evidence.is_relative_to(source.root) or evidence.is_relative_to(destination):
        raise ValueError("Choose an evidence directory outside both checkpoints")
    evidence.mkdir(parents=True, exist_ok=True)
    capture = Capture(args.fit)
    inputs = [[str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns] for path in (source.path, capture.path)]
    state = evidence / "pack-inputs.json"
    if state.is_file() and json.loads(state.read_bytes()) != inputs:
        raise ValueError("Calibration inputs differ from the staged W3 weights")
    state.write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    original = np.stack([source.layer(layer).splits for layer in range(LAYERS)])
    tapes = [evidence / f"layer-{layer}.bin" for layer in range(LAYERS)]
    score_files = [evidence / f"layer-{layer}.npy" for layer in range(LAYERS)]
    pending = [layer for layer, (tape, scores) in enumerate(zip(tapes, score_files, strict=True))
               if not tape.is_file() or not scores.is_file()
               or tape.stat().st_size != int((CHUNKS - original[layer, :, :2]).sum()) * W3_CHUNK_BYTES]
    if pending and not prepare_layers(args, source, capture, evidence, tapes, score_files, pending):
        return
    if args.pause_file and args.pause_file.is_file():
        print("Paused before checkpoint assembly", flush=True)
        return
    scores = np.stack([np.load(path) for path in score_files])
    splits = original.copy()
    splits[:, :, :2] = allocate(scores, original[:, :, :2], args.extra_mib * (1 << 20) // CHUNK_WEIGHT_BYTES)
    promoted = (splits - original).sum(axis=1)
    chunk = np.arange(CHUNKS)
    selected = (chunk >= original[:, :, :2, None]) & (chunk < splits[:, :, :2, None])
    if not args.prepare_only:
        write_checkpoint(source, destination, tapes, splits)
        for path in (*tapes, *score_files):
            path.unlink()
    (evidence / "allocation.json").write_text(json.dumps({"chunks": promoted.tolist(),
        "estimated_output_error_reduction": float(scores[selected].sum()),
        "additional_routed_bytes": int(promoted.sum()) * CHUNK_WEIGHT_BYTES}, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Promote Qwen4 gate/up chunks by calibrated expert output error.")
    parser.add_argument("source", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--extra-mib", type=int, default=896)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--pause-file", type=Path)
    args = parser.parse_args()
    if args.extra_mib <= 0 or not 1 <= args.threads <= 12:
        parser.error("extra-mib must be positive and threads must be 1 to 12")
    repack(args)


if __name__ == "__main__":
    main()
