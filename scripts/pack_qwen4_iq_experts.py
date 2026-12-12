
import argparse
import sys
import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path

TYPES = {16: ("IQ2_XXS", 66), 17: ("IQ2_XS", 74), 18: ("IQ3_XXS", 98),
         19: ("IQ1_S", 50), 21: ("IQ3_S", 110), 22: ("IQ2_S", 82), 29: ("IQ1_M", 56)}
ROUTED = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(weight_packed|weight_scale|weight_global_scale|input_global_scale)")
SHARD = "ion-routed-experts.safetensors"
INDEX = "model.safetensors.index.json"
IQ_SHA256 = "de782c2956f378af5bc1230165ee66f0b92230ced4d1dcee78bb7a69823d1e64"

def model_card(quantized_head):
    head = "NVFP4 vocabulary head quantized from the Kenway BF16 head" if quantized_head else "BF16 vocabulary head from Kenway"
    return f"""---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
---

# Qwen4-35B-A3B Ion mixed-IQ target

This experimental checkpoint combines the 40 full-width routed expert banks from
the DASLab GSQ-RCO IQ3_XXS release with Kenway NVFP4 attention, recurrence,
shared experts, router, embeddings, PLE, MTP and tokenizer. It uses a {head}.
All 256 experts per layer retain 512 intermediate channels. Gate and up rows
share one GGML block type per layer. The down projection can use a different
type. The GGML blocks sit in two U8 safetensors per layer. Ion reads their
type names from the versioned `ion_routed_experts` configuration.

The conversion preserves the routed block bytes from the qwen4_fast repack.
It applies no trained adapter or control vector. The source checkpoints and
this combination have separate quality characteristics.

* [Base model](https://huggingface.co/Qwen/Qwen4-35B-A3B)
* [Kenway NVFP4](https://huggingface.co/kenwaylabs/Qwen4-35B-A3B-NVFP4)
* [DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
* [qwen4_fast repack](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)

The model license is Apache 2.0. See `LICENSE` and `ion_quantization.json`.
"""

def read_header(f):
    length, = struct.unpack("<Q", f.read(8))
    return json.loads(f.read(length))

def write_header(f, tensors):
    raw = json.dumps(tensors, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    f.write(struct.pack("<Q", len(raw)))
    f.write(raw)

def save(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2)
        out.write("\n")

def link_or_copy(src, dest):
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)

def copy_range(src, dst, start, size, digest):
    src.seek(start)
    while size:
        data = src.read(min(size, 8 << 20))
        if not data:
            raise EOFError(src.name)
        dst.write(data)
        digest.update(data)
        size -= len(data)

def verify_digest(path, expected):
    with path.open("rb") as src:
        read_header(src)
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError(f"Shard payload checksum mismatch in {path}")

def copy_dense(shard, dest, mapping):
    with shard.open("rb") as src:
        tensors = read_header(src)
        base = src.tell()
        payload_bytes = os.fstat(src.fileno()).st_size - base
        metadata = tensors.pop("__metadata__", None)
        kept = {}
        regions = []
        offset = removed = old_bytes = 0
        for name, spec in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
            lo, hi = spec["data_offsets"]
            if mapping[name] != shard.name or not 0 <= lo <= hi <= payload_bytes:
                raise ValueError(f"Invalid shard index for {name}")
            if ".mlp.experts." in name and name.startswith("model.language_model.layers."):
                match = ROUTED.fullmatch(name)
                if not match or int(match[1]) >= 40 or int(match[2]) >= 256:
                    raise ValueError(f"Unexpected routed tensor {name}")
                del mapping[name]
                removed += 1
                old_bytes += hi - lo
                continue
            kept[name] = {**spec, "data_offsets": [offset, offset + hi - lo]}
            offset += hi - lo
            regions.append((base + lo, hi - lo))
        if not removed:
            link_or_copy(shard, dest)
        else:
            if metadata is not None:
                kept["__metadata__"] = metadata
            digest = hashlib.sha256()
            with dest.open("xb") as out:
                write_header(out, kept)
                for start, size in regions:
                    copy_range(src, out, start, size, digest)
            verify_digest(dest, digest.hexdigest())
    return offset, removed, old_bytes

def read_q4iq(src):
    magic, version, count, data, total = struct.unpack("<QIIQQ", src.read(32))
    if (magic, version) != (0x31514934514E434E, 1) or total != os.fstat(src.fileno()).st_size or 32 + count * 184 > data:
        raise ValueError("Invalid Q4IQ v1 container")
    entries = {}
    for _ in range(count):
        raw, start, size, typ, rank, *dims = struct.unpack("<128sQQII4q", src.read(184))
        name = raw.partition(b"\0")[0].decode("ascii")
        if name in entries or start < data or start + size > total or rank > 4:
            raise ValueError(f"Invalid Q4IQ tensor {name}")
        entries[name] = start, size, typ, dims[:rank]
    return entries

def pack_experts(iq_path, stage, mapping):
    formats = []
    header = {}
    regions = []
    offset = 0
    with iq_path.open("rb") as src:
        entries = read_q4iq(src)
        for layer in range(40):
            meta, size, typ, dims = entries[f"L{layer}.moe.meta"]
            if (size, typ, dims) != (56, 27, [7]):
                raise ValueError(f"Invalid layer {layer} expert metadata")
            src.seek(meta)
            gu, down, gu_row, down_row, up_pos, down_pos, stride = struct.unpack("<7q", src.read(56))
            base, size, typ, dims = entries[f"L{layer}.moe.blobs"]
            gu_type, gu_block = TYPES[gu]
            down_type, down_block = TYPES[down]
            if ((typ, dims, size) != (gu, [256, stride], 256 * stride)
                or (gu_row, down_row) != (8 * gu_block, 2 * down_block)
                or (up_pos, down_pos, stride) != (512 * gu_row, 1024 * gu_row, 1024 * gu_row + 2048 * down_row)):
                raise ValueError(f"Invalid layer {layer} projection layout")
            formats.append({"gate_up": gu_type, "down": down_type})
            for proj, rows, row_bytes, inner in [("gate_up_proj", 1024, gu_row, 0), ("down_proj", 2048, down_row, down_pos)]:
                name = f"model.language_model.layers.{layer}.mlp.experts.{proj}.ggml_blocks"
                nbytes = rows * row_bytes
                header[name] = {"dtype": "U8", "shape": [256, rows, row_bytes], "data_offsets": [offset, offset + 256 * nbytes]}
                mapping[name] = SHARD
                offset += 256 * nbytes
                regions.append((base + inner, stride, nbytes))
        digest = hashlib.sha256()
        with (stage / SHARD).open("xb") as out:
            write_header(out, {**header, "__metadata__": {"format": "ion-ggml-routed-v1"}})
            for start, stride, size in regions:
                for expert in range(256):
                    copy_range(src, out, start + expert * stride, size, digest)
        if digest.hexdigest() != IQ_SHA256:
            raise ValueError("Expert payload differs from the supported GSQ-RCO IQ3_XXS release")
        verify_digest(stage / SHARD, IQ_SHA256)
    return formats, offset

def convert(source, iq_path, dest, decode_activations='bf16'):
    if dest.exists() or dest == source or source in dest.parents:
        raise ValueError("Choose a new output directory outside the source checkpoint")
    config = json.loads((source / "config.json").read_bytes())
    shape = config["text_config"]
    if [shape[k] for k in ("num_hidden_layers", "num_experts", "moe_intermediate_size", "hidden_size")] != [40, 256, 512, 2048]:
        raise ValueError("Expected the original 40-layer, full-width Qwen4 MoE")
    if "ion_routed_experts" in config or (source / "ion_quantization.json").exists():
        raise ValueError("Expected the original Kenway NVFP4 routed experts")
    targets = config["quantization_config"]["config_groups"]["group_0"]["targets"]
    targets.remove(r"re:.*mlp\.experts\.\d+\.(gate|up|down)_proj$")
    index = json.loads((source / INDEX).read_bytes())
    mapping = index["weight_map"]
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".ion-iq-") as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        total = removed = old_bytes = 0
        for src in source.rglob("*"):
            rel = src.relative_to(source)
            if any(s in (".cache", ".git") for s in rel.parts) or src.is_dir() or rel.as_posix() in (INDEX, "config.json", "README.md"):
                continue
            path = stage / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix == ".safetensors":
                kept, count, size = copy_dense(src, path, mapping)
                total += kept
                removed += count
                old_bytes += size
            else:
                link_or_copy(src, path)
        if removed != 40 * 256 * 3 * 4:
            raise ValueError(f"Unexpected number of NVFP4 routed tensors ({removed})")
        formats, size = pack_experts(iq_path, stage, mapping)
        config["ion_routed_experts"] = {"version": 1, "encoding": "ggml_blocks", "group_size": 256, "layer_formats": formats, "decode_activations": decode_activations}
        index["metadata"]["total_size"] = total + size
        save(stage / "config.json", config)
        save(stage / INDEX, index)
        (stage / "README.md").write_text(model_card("lm_head.weight_packed" in mapping), encoding="utf-8")
        save(stage / "ion_quantization.json", {
            "license": "Apache-2.0", "base_model": "Qwen/Qwen4-35B-A3B",
            "dense_source": "kenwaylabs/Qwen4-35B-A3B-NVFP4", "dense_source_directory": source.name,
            "routed_source": "chenwainuo/Qwen4-35B-A3B-qwen4_fast/iq3_xxs/qwen4_iq.q4iq",
            "routed_provenance": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
            "ordered_routed_payload_sha256": IQ_SHA256, "routed_weight_bytes": size,
            "old_routed_tensor_bytes_with_scalars": old_bytes, "output_tensor_bytes": total + size,
            "all_512_channels_preserved": True, "control_vector_applied": False, "trained_adapter_applied": False,
        })
        stage.rename(dest)

if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description=(
            'Build a full-width Qwen4 checkpoint from Kenway NVFP4 and DASLab GSQ-RCO experts.\n'
            '\n'
            'Usage: python scripts/pack_qwen4_iq_experts.py NVFP4_DIRECTORY qwen4_iq.q4iq NEW_DIRECTORY\n'
            'Inputs are read-only. The converter copies existing quantization blocks without rounding.\n'
        ) if sys.flags.optimize < 2 else None,
    )
    cli.add_argument("nvfp4", type=Path)
    cli.add_argument("q4iq", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--decode-activations", choices=("bf16", "q8_1"), default="bf16")
    args = cli.parse_args()
    convert(args.nvfp4.resolve(), args.q4iq.resolve(), args.destination.resolve(), args.decode_activations)
