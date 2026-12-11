
import argparse
import sys
import json
from pathlib import Path
import tempfile

import numpy as np

from pack_qwen4_iq_experts import INDEX, link_or_copy, read_header, save, write_header
from pack_qwen4_w3_experts import E4M3, EXPERTS, HIDDEN, INTERMEDIATE, SOURCE_PREFIX, indexed_file, pack_fragments

BANK_BYTES = 409600
SCALE_MIDPOINTS = (E4M3[:126] + E4M3[1:127]) * 0.5
INPUT_SEED = 0x494F4E5F48323034
DOWN_SEED = 0x494F4E5F48303634
PALETTES = np.array([[0.5, 1.5, 3, 6], [0.5, 2, 4, 6]], dtype=np.float32)
CODES = np.array([[0, 1, 2, 3], [0, 2, 1, 3]], dtype=np.uint8)

def splitmix64(value):
    mask = (1 << 64) - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)

def rotate(words, width, seed):
    signs = np.array([
        -1 if (splitmix64(seed ^ (i >> 6)) >> (i % 64)) & 1 else 1
        for i in range(width)
    ], dtype=np.float32)
    data = (words.astype(np.uint32) << 16).view(np.float32).reshape(-1, width) * signs
    for level in range(width.bit_length() - 1):
        half = 1 << level
        blocks = data.reshape(len(data), -1, 2, half)
        left, right = blocks[:, :, 0, :].copy(), blocks[:, :, 1, :].copy()
        blocks[:, :, 0, :] = left + right
        blocks[:, :, 1, :] = left - right
    return (data / np.sqrt(np.float32(width))).reshape(words.shape)

def encode_bank(words, width, seed):
    values = rotate(words, width, seed).reshape(-1, 64)
    magnitudes = np.abs(values)
    maxima = magnitudes.max(axis=1)
    scale = np.float32(max(float(maxima.max()), 1e-15) / (6 * 448))
    base = maxima / (6 * scale)
    best_error = np.full(len(values), np.inf, np.float32)
    best_codes = np.empty_like(values, np.uint8)
    best_flags = np.empty(len(values), np.uint8)
    for factor in (1.0, 0.9, 0.8, 0.7):
        codes = np.searchsorted(SCALE_MIDPOINTS, base * factor).astype(np.uint8)
        scales = E4M3[codes] * scale
        normalized = magnitudes / np.maximum(scales, 1e-30)[:, None]
        for side, levels in enumerate(PALETTES):
            midpoints = (levels[:-1] + levels[1:]) * 0.5
            bins = sum((normalized > mid).astype(np.uint8) for mid in midpoints)
            error = np.square(magnitudes - levels[bins] * scales[:, None]).sum(axis=1)
            better = error < best_error
            best_error[better] = error[better]
            best_codes[better] = CODES[side][bins[better]]
            best_flags[better] = codes[better] | (side << 7)
    best_codes |= (values < 0).astype(np.uint8) << 2
    return pack_fragments(best_codes.reshape(words.shape), best_flags), scale

def bf16_matrix(path, shape):
    if path.stat().st_size != int(np.prod(shape)) * 2:
        raise ValueError(f"Unexpected BF16 tensor size in {path}")
    return np.memmap(path, dtype="<u2", mode="r", shape=shape)

def write_layer(output, source, layer):
    prefix = f"{SOURCE_PREFIX}{layer}.mlp.experts."
    gu = bf16_matrix(source / f"teacher-layer-{layer}-gu.bin", (EXPERTS, 2 * INTERMEDIATE, HIDDEN))
    down = bf16_matrix(source / f"teacher-layer-{layer}-down.bin", (EXPERTS, HIDDEN, INTERMEDIATE))
    spec = {}
    offset = 0
    for name, dtype, shape, size in [
        ("ion_splits", "U8", [EXPERTS, 3], EXPERTS * 3),
        ("ion_bank_scales", "F32", [EXPERTS, 3], EXPERTS * 3 * 4),
        ("ion_gate_up", "U8", [2 * EXPERTS * BANK_BYTES], 2 * EXPERTS * BANK_BYTES),
        ("ion_down", "U8", [EXPERTS * BANK_BYTES], EXPERTS * BANK_BYTES),
    ]:
        spec[prefix + name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size

    with output.open("xb") as out:
        write_header(out, spec)
        start = out.tell()
        out.truncate(start + offset)
        out.write(bytes([8]) * (EXPERTS * 3))
        bank_start = start + EXPERTS * 3 * 5
        scales = np.empty((EXPERTS, 3), dtype="<f4")
        for expert in range(EXPERTS):
            gate_bank, scales[expert, 0] = encode_bank(gu[expert, :INTERMEDIATE], HIDDEN, INPUT_SEED)
            up_bank, scales[expert, 1] = encode_bank(gu[expert, INTERMEDIATE:], HIDDEN, INPUT_SEED)
            down_bank, scales[expert, 2] = encode_bank(down[expert], 64, DOWN_SEED)
            out.seek(bank_start + expert * 2 * BANK_BYTES)
            out.write(gate_bank)
            out.write(up_bank)
            out.seek(bank_start + (2 * EXPERTS + expert) * BANK_BYTES)
            out.write(down_bank)
        out.seek(start + EXPERTS * 3)
        out.write(scales.tobytes())
    return spec.keys()

def copy_remaining_shard(source, output, omit):
    with source.open("rb") as inp:
        source_spec = read_header(inp)
        data_start = inp.tell()
        remaining = {name: spec for name, spec in source_spec.items() if name != "__metadata__" and name not in omit}
        if not remaining:
            return
        rows = sorted(remaining.items(), key=lambda item: item[1]["data_offsets"][0])
        offsets = {}
        if "__metadata__" in source_spec:
            offsets["__metadata__"] = source_spec["__metadata__"]
        out_offset = 0
        for name, spec in rows:
            first, last = spec["data_offsets"]
            offsets[name] = dict(spec, data_offsets=[out_offset, out_offset + last - first])
            out_offset += last - first
        with output.open("xb") as out:
            write_header(out, offsets)
            for _, spec in rows:
                first, last = spec["data_offsets"]
                inp.seek(data_start + first)
                while first < last:
                    chunk = inp.read(min(32 << 20, last - first))
                    if not chunk:
                        raise EOFError(source)
                    out.write(chunk)
                    first += len(chunk)

def repack(model, source, destination, layers):
    if destination.exists() or destination.is_relative_to(model):
        raise ValueError("Choose a new destination outside the input checkpoint")
    config = json.loads((model / "config.json").read_bytes())
    routed = config["ion_routed_experts"]
    if (routed["version"], routed["encoding"]) != (5, "ion_w2_w3_neuron_split_v3"):
        raise ValueError("Expected a version 5 neuron-split v3 checkpoint")
    index = json.loads((model / INDEX).read_bytes())
    mapping = index["weight_map"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".ion-w3-layers-") as temporary:
        stage = Path(temporary) / "checkpoint"
        stage.mkdir()
        excluded = {}
        for layer in layers:
            packed_name = f"model-ion-v3-w3-layer-{layer}.safetensors"
            names = write_layer(stage / packed_name, source, layer)
            for name in names:
                original = indexed_file(model, mapping[name])
                excluded.setdefault(original, set()).add(name)
                mapping[name] = packed_name

        for path in model.rglob("*"):
            relative = path.relative_to(model)
            if any(part in (".git", ".cache") for part in relative.parts) or relative.as_posix() == INDEX:
                continue
            out = stage / relative
            if path.is_dir():
                out.mkdir(exist_ok=True)
            elif path in excluded:
                copy_remaining_shard(path, out, excluded[path])
            else:
                link_or_copy(path, out)
        total_size = 0
        for shard in stage.glob("*.safetensors"):
            with shard.open("rb") as inp:
                read_header(inp)
                total_size += shard.stat().st_size - inp.tell()
        index.setdefault("metadata", {})["total_size"] = total_size
        save(stage / INDEX, index)
        stage.replace(destination)

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Replace selected neuron-split v3 routed layers with all-W3 banks.\n'
            '\n'
            'Each input layer uses the original little-endian BF16 fused gate/up and down\n'
            'tensors as raw files named teacher-layer-L-gu.bin and teacher-layer-L-down.bin.\n'
            'Unpack the named tensors from the pinned original checkpoint without conversion.\n'
        ) if sys.flags.optimize < 2 else None,
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("bf16_layer_dir", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--layers", type=int, required=True, nargs="+")
    args = parser.parse_args()
    if len(set(args.layers)) != len(args.layers) or any(not 0 <= layer < 40 for layer in args.layers):
        parser.error("layers must be distinct indices from 0 to 39")
    repack(args.model.resolve(), args.bf16_layer_dir.resolve(), args.destination.resolve(), args.layers)

if __name__ == "__main__":
    main()
