"""Import routed MoE experts directly from a GGUF v2/v3 checkpoint (such as
ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF or unsloth/Qwen4-35B-A3B-GGUF) into Ion-Engine.

Inspect a GGUF file without writing:
  uv run --with numpy python scripts/pack_qwen4_gguf_experts.py --inspect path/to/model.gguf

Build a ready-to-serve Ion checkpoint using dense/LM-head/PLE weights from a base checkpoint:
  uv run --with numpy python scripts/pack_qwen4_gguf_experts.py \
      Z:/models/qwen4-35b-a3b/ion-iq3 \
      path/to/model.gguf \
      Z:/models/qwen4-35b-a3b/ion-gguf \
      --decode-activations q8_1
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

from pack_qwen4_iq_experts import (
    INDEX,
    SHARD,
    TYPES,
    copy_range,
    save,
    verify_digest,
    write_header,
)
from pack_qwen4_w3_experts import EXPERTS, HIDDEN, INTERMEDIATE, LAYERS, prepare_dense

GGUF_MAGIC = b"GGUF"
GGUF_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _read_u32(f):
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f):
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f):
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _skip_value(f, vtype):
    if vtype == 8:  # STRING
        f.seek(_read_u64(f), os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in GGUF_SCALAR_SIZES:
            f.seek(count * GGUF_SCALAR_SIZES[elem_type], os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, elem_type)
    elif vtype in GGUF_SCALAR_SIZES:
        f.seek(GGUF_SCALAR_SIZES[vtype], os.SEEK_CUR)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def read_gguf_tensors(path):
    """Parse a GGUF v2/v3 header and return `(data_offset, {name: (dims, ggml_type, rel_offset)})`."""
    with path.open("rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path}")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")
        tensor_count = _read_u64(f)
        kv_count = _read_u64(f)
        alignment = 32
        for _ in range(kv_count):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "general.alignment" and vtype == 4:
                alignment = _read_u32(f)
            else:
                _skip_value(f, vtype)
        tensors = {}
        for _ in range(tensor_count):
            name = _read_str(f)
            n_dims = _read_u32(f)
            dims = [_read_u64(f) for _ in range(n_dims)]
            ggml_type = _read_u32(f)
            rel_offset = _read_u64(f)
            tensors[name] = (dims, ggml_type, rel_offset)
        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment
    return data_offset, tensors


def inspect_gguf_layers(gguf_path, *, allow_mixed_gate_up=False):
    """Return per-layer GGML IQ layouts for the routed projections."""
    data_offset, tensors = read_gguf_tensors(gguf_path)
    layers = []
    for l in range(LAYERS):
        fused_name = f"blk.{l}.ffn_gate_up_exps.weight"
        gate_name = f"blk.{l}.ffn_gate_exps.weight"
        up_name = f"blk.{l}.ffn_up_exps.weight"
        down_name = f"blk.{l}.ffn_down_exps.weight"
        if down_name not in tensors:
            raise ValueError(f"Missing routed tensor `{down_name}` in {gguf_path}")
        down_dims, down_type, down_off = tensors[down_name]
        if down_type not in TYPES:
            raise ValueError(
                f"Unsupported GGML type {down_type} on `{down_name}`; "
                f"Ion IQ kernels support {sorted(TYPES.values())}"
            )
        down_type_name, down_block = TYPES[down_type]
        if down_dims != [INTERMEDIATE, HIDDEN, EXPERTS]:
            raise ValueError(f"Unexpected shape {down_dims} for `{down_name}`")

        if fused_name in tensors:
            gu_dims, gu_type, gu_off = tensors[fused_name]
            if gu_type not in TYPES:
                raise ValueError(
                    f"Unsupported GGML type {gu_type} on `{fused_name}`; "
                    f"Ion IQ kernels support {sorted(TYPES.values())}"
                )
            gu_type_name, gu_block = TYPES[gu_type]
            if gu_dims != [HIDDEN, 2 * INTERMEDIATE, EXPERTS]:
                raise ValueError(f"Unexpected shape {gu_dims} for `{fused_name}`")
            up_type_name, up_block = gu_type_name, gu_block
            gu_source = ("fused", data_offset + gu_off)
        elif gate_name in tensors and up_name in tensors:
            g_dims, g_type, g_off = tensors[gate_name]
            u_dims, u_type, u_off = tensors[up_name]
            if not allow_mixed_gate_up and g_type != u_type:
                raise ValueError(f"Layer {l} has mismatched gate ({g_type}) and up ({u_type}) GGML types")
            for name, ggml_type in ((gate_name, g_type), (up_name, u_type)):
                if ggml_type not in TYPES:
                    raise ValueError(
                        f"Unsupported GGML type {ggml_type} on `{name}`; "
                        f"Ion IQ kernels support {sorted(TYPES.values())}"
                    )
            gu_type_name, gu_block = TYPES[g_type]
            up_type_name, up_block = TYPES[u_type]
            if g_dims != [HIDDEN, INTERMEDIATE, EXPERTS] or u_dims != [HIDDEN, INTERMEDIATE, EXPERTS]:
                raise ValueError(f"Unexpected gate/up shapes {g_dims} / {u_dims} on layer {l}")
            gu_source = ("split", data_offset + g_off, data_offset + u_off)
        else:
            raise ValueError(f"Missing gate/up routed expert tensors for layer {l} in {gguf_path}")

        layers.append(
            {
                "layer": l,
                "gate_up": gu_type_name,
                "up": up_type_name,
                "down": down_type_name,
                "gu_row_bytes": (HIDDEN // 256) * gu_block,
                "up_row_bytes": (HIDDEN // 256) * up_block,
                "down_row_bytes": (INTERMEDIATE // 256) * down_block,
                "gu_source": gu_source,
                "down_offset": data_offset + down_off,
            }
        )
    return layers


def convert(base_dir, gguf_path, dest_dir, decode_activations="q8_1"):
    if dest_dir.exists():
        raise ValueError(f"Destination already exists: {dest_dir}")
    layers = inspect_gguf_layers(gguf_path, allow_mixed_gate_up=True)

    header = {"__metadata__": {"format": "ion-ggml-routed-v1", "source_gguf": gguf_path.name}}
    layer_formats = []
    offset = 0
    for info in layers:
        l = info["layer"]
        formats = {"gate_up": info["gate_up"], "down": info["down"]}
        gu_expert_bytes = INTERMEDIATE * (info["gu_row_bytes"] + info["up_row_bytes"])
        gu_shape = [EXPERTS, 2 * INTERMEDIATE, info["gu_row_bytes"]]
        if info["up"] != info["gate_up"]:
            formats["up"] = info["up"]
            gu_shape = [EXPERTS, gu_expert_bytes]
        layer_formats.append(formats)
        gu_size = EXPERTS * gu_expert_bytes
        dn_size = EXPERTS * HIDDEN * info["down_row_bytes"]
        gu_name = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj.ggml_blocks"
        dn_name = f"model.language_model.layers.{l}.mlp.experts.down_proj.ggml_blocks"
        header[gu_name] = {
            "dtype": "U8",
            "shape": gu_shape,
            "data_offsets": [offset, offset + gu_size],
        }
        offset += gu_size
        header[dn_name] = {
            "dtype": "U8",
            "shape": [EXPERTS, HIDDEN, info["down_row_bytes"]],
            "data_offsets": [offset, offset + dn_size],
        }
        offset += dn_size

    print(
        f"Importing GGUF IQ routed bank from {gguf_path.name}: {offset / (1 << 30):.2f} GiB",
        flush=True,
    )
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest_dir.parent).free < offset + (1 << 30):
        raise ValueError("Insufficient disk space for GGUF Ion checkpoint")

    config = json.loads((base_dir / "config.json").read_bytes())
    config["ion_routed_experts"] = {
        "version": 1,
        "encoding": "ggml_blocks",
        "group_size": 256,
        "decode_activations": decode_activations,
        "layer_formats": layer_formats,
    }
    index = json.loads((base_dir / INDEX).read_bytes())

    with tempfile.TemporaryDirectory(dir=dest_dir.parent, prefix=".ion-gguf-") as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        dense_bytes = prepare_dense(base_dir, stage, index["weight_map"])
        digest = hashlib.sha256()
        with gguf_path.open("rb") as src, (stage / SHARD).open("xb") as out:
            write_header(out, header)
            for info in layers:
                gate_expert_bytes = INTERMEDIATE * info["gu_row_bytes"]
                up_expert_bytes = INTERMEDIATE * info["up_row_bytes"]
                dn_expert_bytes = HIDDEN * info["down_row_bytes"]
                if info["gu_source"][0] == "fused":
                    base = info["gu_source"][1]
                    copy_range(src, out, base, EXPERTS * (gate_expert_bytes + up_expert_bytes), digest)
                else:
                    _, g_base, u_base = info["gu_source"]
                    for expert in range(EXPERTS):
                        copy_range(src, out, g_base + expert * gate_expert_bytes, gate_expert_bytes, digest)
                        copy_range(src, out, u_base + expert * up_expert_bytes, up_expert_bytes, digest)
                copy_range(src, out, info["down_offset"], EXPERTS * dn_expert_bytes, digest)
                print(
                    f"Layer {info['layer'] + 1:2d}/{LAYERS} "
                    f"[{info['gate_up']}/{info['up']}/{info['down']}] copied",
                    flush=True,
                )
        routed_sha256 = digest.hexdigest()
        verify_digest(stage / SHARD, routed_sha256)

        # Replace any prior routed expert mappings with the new GGML IQ tensors.
        for key in list(index["weight_map"].keys()):
            if ".mlp.experts." in key:
                del index["weight_map"][key]
        for l in range(LAYERS):
            index["weight_map"][
                f"model.language_model.layers.{l}.mlp.experts.gate_up_proj.ggml_blocks"
            ] = SHARD
            index["weight_map"][
                f"model.language_model.layers.{l}.mlp.experts.down_proj.ggml_blocks"
            ] = SHARD
        index.setdefault("metadata", {})["total_size"] = dense_bytes + offset
        save(stage / INDEX, index)
        save(stage / "config.json", config)
        save(
            stage / "ion_quantization.json",
            {
                "format": "ION_GGML_IQ_FROM_GGUF",
                "source_gguf": gguf_path.name,
                "base_source": base_dir.name,
                "imported_weights": "routed_experts_only",
                "decode_activations": decode_activations,
                "routed_weight_bytes": offset,
                "routed_sha256": routed_sha256,
                "layer_formats": layer_formats,
            },
        )
        stage.rename(dest_dir)
    print(f"Saved GGUF-imported Ion checkpoint to {dest_dir}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("args", nargs="+", help="<gguf> with --inspect, or <base_dir> <gguf> <dest_dir>")
    p.add_argument("--inspect", action="store_true", help="Print per-layer IQ types and VRAM size only")
    p.add_argument("--decode-activations", choices=["q8_1", "bf16"], default="q8_1")
    ns = p.parse_args()
    if ns.inspect:
        gguf = Path(ns.args[0])
        layers = inspect_gguf_layers(gguf, allow_mixed_gate_up=True)
        total = sum(
            EXPERTS * (INTERMEDIATE * (i["gu_row_bytes"] + i["up_row_bytes"])
                       + HIDDEN * i["down_row_bytes"])
            for i in layers
        )
        print(f"GGUF routed bank: {gguf.name} -> {total / (1 << 30):.2f} GiB")
        for i in layers:
            gate_up = f"gate_up={i['gate_up']:8s}"
            if i["up"] != i["gate_up"]:
                gate_up = f"gate={i['gate_up']:8s} up={i['up']:8s}"
            print(f"  L{i['layer']:02d}: {gate_up} down={i['down']:8s}")
        return
    if len(ns.args) != 3:
        p.error("Expected <base_dir> <gguf> <dest_dir> (or --inspect <gguf>)")
    convert(Path(ns.args[0]), Path(ns.args[1]), Path(ns.args[2]), ns.decode_activations)


if __name__ == "__main__":
    main()
