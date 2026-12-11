import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from itertools import groupby
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from pack_qwen4_w3_experts import build_encoder
from qwen4_gptq.quantize import Encoder, energy, inverse_factor
from qwen4_gptq.teacher import Teacher
from qwen4_gptq.v3 import bf16
from quantize_lm_head import E4M3, FP4, header


def activation_name(projection):
    if projection == "lm_head":
        return projection
    _, _, _, layer, block, *parts = projection.split(".")
    name = parts[-1]
    if block == "mlp":
        kind = "shared-down" if name == "down_proj" else "shared-in"
    else:
        kind = "mixer-out" if name in ("o_proj", "out_proj") else "mixer-in"
    return f"layer-{layer}-{kind}"


def load_activations(capture, name, width):
    rows = int((capture / "tokens.txt").read_text())
    path = capture / f"{name}.bin"
    if rows < 256 or path.stat().st_size != rows * width * 2:
        raise ValueError(f"Incomplete or incompatible capture for {name}: {path}")
    values = bf16(np.memmap(path, mode="r", dtype="<u2", shape=(rows, width)))
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite capture for {name}: {path}")
    return values


def encode_batch(start, words, factor, scales, encoder):
    weights = bf16(words[start:start + 512])
    _, codes, flags = encoder.quantize(weights, None, factor, scales)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return start, packed, flags


def unpack_rows(shard, data_offset, scale_offset, rows, width, indices, scales):
    packed = np.memmap(shard, mode="r", dtype=np.uint8, offset=data_offset, shape=(rows, width // 2))[indices]
    flags = np.memmap(shard, mode="r", dtype=np.uint8, offset=scale_offset, shape=(rows, width // 16))[indices]
    codes = np.empty((len(indices), width), dtype=np.uint8)
    codes[:, ::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    signed_palette = np.r_[FP4, -FP4]
    return signed_palette[codes] * scales[flags].repeat(16, axis=1)


def write_projection(name, source, target, tensor_specs, factor, heldout, teacher_path, encoder, pool):
    packed, scales, global_scale = tensor_specs
    rows, width = packed["shape"][0], packed["shape"][1] * 2
    if width % 16 or scales["shape"] != [rows, width // 16] or global_scale["dtype"] != "F32":
        raise ValueError(f"Invalid NVFP4 tensors for {name}")
    data_offset, scale_offset, global_offset = (spec["offset"] for spec in tensor_specs)
    with source.open("rb") as stream:
        stream.seek(global_offset)
        divisor = np.frombuffer(stream.read(4), dtype="<f4")[0]
    if not np.isfinite(divisor) or divisor <= 0:
        raise ValueError(f"Invalid NVFP4 global scale for {name}")
    table = E4M3 * np.float32(1.0 / divisor)
    words = np.memmap(teacher_path, mode="r", dtype="<u2", shape=(rows, width))
    encode = partial(encode_batch, words=words, factor=factor, scales=table, encoder=encoder)
    with target.open("r+b") as stream:
        for start, codes, flags in pool.map(encode, range(0, rows, 512)):
            stream.seek(data_offset + start * (width // 2))
            stream.write(codes.tobytes())
            stream.seek(scale_offset + start * (width // 16))
            stream.write(flags.tobytes())
    indices = np.linspace(0, rows - 1, min(rows, 128), dtype=np.int64)
    labels = bf16(words[indices])
    truth = heldout @ labels.T
    baseline, candidate = (heldout @ unpack_rows(path, data_offset, scale_offset, rows, width, indices, table).T
                           for path in (source, target))
    return {"projection": name, "shape": [rows, width],
            "baseline_rms": np.sqrt(energy(baseline - truth) / energy(truth)),
            "candidate_rms": np.sqrt(energy(candidate - truth) / energy(truth))}


def repack(args):
    source, destination = args.source.resolve(), args.destination.resolve()
    evidence = args.evidence.resolve()
    storage = args.shard_storage.resolve() if args.shard_storage else None
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Choose a new destination outside the source checkpoint")
    if evidence.is_relative_to(source) or evidence.is_relative_to(destination):
        raise ValueError("Choose an evidence directory outside both checkpoints")
    if storage and (storage.exists() or storage.is_relative_to(source) or storage.is_relative_to(destination)
                    or evidence.is_relative_to(storage)):
        raise ValueError("Choose a new shard storage directory outside both checkpoints")
    index = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]
    projections = [name.removesuffix(".weight_packed") for name in index if name.endswith(".weight_packed")]
    projections.sort(key=activation_name)
    changed = {index[f"{name}.{suffix}"] for name in projections for suffix in ("weight_packed", "weight_scale")}
    evidence.mkdir(parents=True, exist_ok=True)
    if storage:
        storage.parent.mkdir(parents=True, exist_ok=True)
    teacher = Teacher(args.teacher, evidence)
    with (TemporaryDirectory(dir=destination.parent, prefix=".ion-gptq-dense-") as temporary,
          TemporaryDirectory(dir=storage.parent if storage else temporary) as weights_temp,
          closing(Encoder(build_encoder(Path(temporary)))) as encoder,
          ThreadPoolExecutor(max_workers=args.threads) as pool):
        stage = Path(temporary) / "checkpoint"
        shard_root = Path(weights_temp) / "shards" if storage else stage
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            if any(part in (".git", ".cache") for part in relative.parts):
                continue
            target = stage / relative
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif relative.as_posix() in changed:
                shard = shard_root / relative
                shard.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, shard)
                if not storage:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(storage / relative)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(path)

        headers = {file: header(source / file) for file in changed}
        report = []
        for activation, names in groupby(projections, key=activation_name):
            factor = None
            for name in names:
                shard = index[f"{name}.weight_packed"]
                keys = [f"{name}.{suffix}" for suffix in ("weight_packed", "weight_scale", "weight_global_scale")]
                if any(index[key] != shard for key in keys):
                    raise ValueError(f"Expected all NVFP4 tensors in one shard for {name}")
                specs, offset = headers[shard]
                tensors = [dict(specs[key], offset=offset + specs[key]["data_offsets"][0]) for key in keys]
                rows, width = tensors[0]["shape"][0], tensors[0]["shape"][1] * 2
                if factor is None:
                    x = load_activations(args.fit, activation, width)
                    factor = inverse_factor(x, np.ones(len(x), np.float32), None, args.damping, 0)
                    del x
                    heldout = load_activations(args.heldout, activation, width)
                    heldout = np.ascontiguousarray(heldout[np.linspace(0, len(heldout) - 1, 128, dtype=np.int64)])
                with TemporaryDirectory(dir=evidence) as temp:
                    weights = args.teacher / "teacher-head.bin" if name == "lm_head" else Path(temp) / "weights.bin"
                    if not weights.is_file():
                        weights = Path(temp) / "weights.bin"
                        teacher.fetch_tensor(f"{name}.weight", (rows, width), weights)
                    if weights.stat().st_size != rows * width * 2:
                        raise ValueError(f"Invalid BF16 teacher size for {name}")
                    result = write_projection(name, source / shard, shard_root / shard, tensors, factor, heldout, weights, encoder, pool)
                print(json.dumps(result), flush=True)
                report.append(result)
        for shard in changed:
            if (shard_root / shard).stat().st_size != (source / shard).stat().st_size:
                raise ValueError(f"Repacked NVFP4 shard has changed size: {shard}")
        (evidence / "pack.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if storage:
            shard_root.rename(storage)
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description="Repack Qwen4 NVFP4 dense projections and LM head with GPTQ.")
    parser.add_argument("source", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("heldout", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--damping", type=float, default=0.15)
    parser.add_argument("--shard-storage", type=Path)
    args = parser.parse_args()
    if not 1 <= args.threads <= 12 or not 0 < args.damping < float("inf"):
        parser.error("threads must be 1 to 12 and damping must be positive and finite")
    repack(args)


if __name__ == "__main__":
    main()
