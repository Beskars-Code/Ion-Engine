# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26"]
# ///
"""Build a separate Ion NVFP4 checkpoint with a weight-only FP4 vocabulary head.

Usage: uv run scripts/quantize_lm_head.py SOURCE NEW_DIRECTORY
"""

import argparse
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np


FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
FP4_MID = (FP4[1:] + FP4[:-1]) / 2
# Positive E4M3FN bit patterns 0x00..0x7e, including subnormals.
E4M3 = np.array([
    (i / 512 if i < 8 else (1 + (i % 8) / 8) * 2 ** ((i // 8) - 7))
    for i in range(127)
], dtype=np.float32)
E4M3_MID = (E4M3[1:] + E4M3[:-1]) / 2


def header(path):
    with path.open("rb") as src:
        length, = struct.unpack("<Q", src.read(8))
        return json.loads(src.read(length)), 8 + length


def write_header(out, tensors):
    raw = json.dumps(tensors, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    out.write(struct.pack("<Q", len(raw)))
    out.write(raw)


def write_without_head(source, dest, name):
    tensors, data = header(source)
    start, end = tensors.pop(name)["data_offsets"]
    for key, tensor in tensors.items():
        if key != "__metadata__" and tensor["data_offsets"][0] >= end:
            tensor["data_offsets"] = [i - (end - start) for i in tensor["data_offsets"]]
    with dest.open("xb") as out, source.open("rb") as src:
        write_header(out, tensors)
        src.seek(data)
        remaining = start
        while remaining:
            chunk = src.read(min(8 << 20, remaining))
            if not chunk:
                raise EOFError(source)
            out.write(chunk)
            remaining -= len(chunk)
        src.seek(data + end)
        shutil.copyfileobj(src, out, 8 << 20)


def encode_nvfp4_blocks(blocks, global_scale, tensor_scale):
    mag = np.abs(blocks)
    # Choose the representable scale of each block by weight reconstruction MSE.
    base = (mag.max(axis=1) / 6) * global_scale
    best_loss = np.full(len(base), np.inf, np.float32)
    best_scale = np.zeros(len(base), np.uint8)
    best_code = np.zeros_like(mag, dtype=np.uint8)
    for factor in (1.0, 0.92, 1.08):
        code = np.searchsorted(E4M3_MID, base * factor).astype(np.uint8)
        scale = E4M3[code] * tensor_scale
        scaled = mag / np.where(scale > 0, scale, 1)[:, None]
        indices = np.searchsorted(FP4_MID, scaled).astype(np.uint8)
        loss = np.square(mag - FP4[indices] * scale[:, None]).sum(axis=1)
        better = loss < best_loss
        best_loss[better] = loss[better]
        best_scale[better] = code[better]
        best_code[better] = indices[better]
    best_code |= (blocks < 0).astype(np.uint8) << 3
    packed = best_code[:, ::2] | (best_code[:, 1::2] << 4)
    return packed, best_scale


def quantize(source, name, output, prefix):
    tensors, data = header(source)
    spec = tensors[name]
    rows, cols = spec["shape"]
    if spec["dtype"] != "BF16" or cols % 16:
        raise ValueError("Expected a BF16 matrix with a width divisible by 16")
    words = np.memmap(source, dtype="<u2", mode="r", shape=(rows, cols),
                      offset=data + spec["data_offsets"][0])
    max_bits = max(int((words[i:i+512] & 0x7fff).max()) for i in range(0, rows, 512))
    maximum = np.array(max_bits << 16, dtype=np.uint32).view(np.float32)
    if not np.isfinite(maximum):
        raise ValueError("Vocabulary head contains non-finite weights")
    global_scale = np.float32(6 * 448 / maximum if maximum else 1)
    tensor_scale = np.float32(1) / global_scale
    arrays = {
        "weight_global_scale": ("F32", [1], 4),
        "weight_scale": ("F8_E4M3", [rows, cols // 16], rows * cols // 16),
        "weight_packed": ("U8", [rows, cols // 2], rows * cols // 2),
    }
    info = {"__metadata__": {"format": "pt"}}
    offset = 0
    for suffix, (dtype, shape, size) in arrays.items():
        info[f"{prefix}.{suffix}"] = {"dtype": dtype, "shape": shape,
                                      "data_offsets": [offset, offset + size]}
        offset += size
    with output.open("xb") as out:
        write_header(out, info)
        data = out.tell()
        out.truncate(data + offset)
        out.write(global_scale.tobytes())
        for i in range(0, rows, 256):
            batch = (words[i:i+256].astype(np.uint32) << 16).view(np.float32)
            blocks = batch.reshape(-1, 16)
            packed, best_scale = encode_nvfp4_blocks(blocks, global_scale, tensor_scale)
            out.seek(data + 4 + i * (cols // 16))
            out.write(best_scale.tobytes())
            out.seek(data + 4 + rows * (cols // 16) + i * (cols // 2))
            out.write(packed.tobytes())
    return [f"{prefix}.{suffix}" for suffix in arrays]


def convert(source, destination):
    if destination.exists() or source in destination.parents:
        raise ValueError("Choose a new directory outside the source checkpoint")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    index_name = "model.safetensors.index.json"
    index = json.loads((source / index_name).read_text(encoding="utf-8"))
    mapping = index["weight_map"]
    quant = config["quantization_config"]
    group = next(g for g in quant["config_groups"].values() if g["format"] == "nvfp4-pack-quantized")
    head = next((k for k in mapping if k == "lm_head.weight" or k.endswith(".lm_head.weight")), None)
    if head is None and not config.get("tie_word_embeddings", config.get("text_config", {}).get("tie_word_embeddings")):
        raise ValueError("Cannot locate the output head")
    donor = head or next(k for k in mapping if k.endswith(".embed_tokens.weight"))
    prefix = head.removesuffix(".weight") if head else "lm_head"
    shard = mapping[donor]
    packed_shard = "model-ion-lm-head.safetensors"
    if (source / packed_shard).exists() or f"{prefix}.weight_packed" in mapping:
        raise ValueError("Checkpoint already has a packed output head")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".ion-head-") as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        for path in source.rglob("*"):
            rel = path.relative_to(source)
            if any(p in (".git", ".cache") for p in rel.parts):
                continue
            dest = stage / rel
            if path.is_dir():
                dest.mkdir(exist_ok=True)
            elif rel.as_posix() in ("config.json", index_name):
                continue
            elif head and rel.as_posix() == shard:
                write_without_head(path, dest, head)
            else:
                try:
                    os.link(path, dest)
                except OSError:
                    shutil.copyfile(path, dest)
        new_names = quantize(source / shard, donor, stage / packed_shard, prefix)
        if head:
            del mapping[head]
        mapping.update(dict.fromkeys(new_names, packed_shard))
        # Tied source checkpoints keep their original BF16 input embeddings.
        config["tie_word_embeddings"] = False
        if "text_config" in config:
            config["text_config"]["tie_word_embeddings"] = False
        quant["ignore"] = [k for k in quant.get("ignore", []) if k not in (prefix, "lm_head")]
        quant["config_groups"]["ion_lm_head"] = {
            **group, "targets": [prefix], "input_activations": None,
            "weights": {**group["weights"], "observer": "static_minmax"},
        }
        index.setdefault("metadata", {})["total_size"] = sum(
            path.stat().st_size - header(path)[1] for path in stage.glob("*.safetensors")
        )
        for name, obj in (("config.json", config), (index_name, index)):
            (stage / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        stage.rename(destination)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source.resolve(), args.destination.resolve())
