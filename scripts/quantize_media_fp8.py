
import argparse
import sys
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np

FP8 = "fp8_e4m3_channelwise"
INT8 = "int8_convrot"
CONVROT = b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'

def quantized_matrix(name, info, family, quant):
    if info["dtype"] != "BF16" or len(info["shape"]) != 2 or not name.endswith(".weight"):
        return False
    if quant == INT8:
        return name.startswith("model.layers.") and (".mlp." in name or ".self_attn." in name)
    if family == "flux2_klein":
        return name.startswith(("transformer_blocks.", "single_transformer_blocks."))
    return name.startswith("layers.") and (".attention." in name or ".feed_forward." in name)

def encode_e4m3(values):
    magnitude = np.abs(values)
    bits = magnitude.view(np.uint32)
    rounded = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20
    codes = (np.maximum(rounded, 960) - 960).clip(0, 126).astype(np.uint8)
    subnormal = magnitude < 2**-6
    codes[subnormal] = np.rint(magnitude[subnormal] * 512).astype(np.uint8)
    sign = (values.view(np.uint32) >> 24).astype(np.uint8) & 128
    return codes | sign

def write_matrix(source, output, shape, quant):
    rows, cols = shape
    if quant == INT8 and cols % 256 != 0:
        raise ValueError(f"ConvRot input width {cols} is not divisible by 256")
    scales = np.empty(rows, dtype="<u2" if quant == FP8 else "<f4")
    batch_rows = max(1, (2 << 20) // cols)
    for start in range(0, rows, batch_rows):
        count = min(batch_rows, rows - start)
        bf16 = np.fromfile(source, dtype="<u2", count=count * cols)
        values = (bf16.astype(np.uint32) << 16).view(np.float32).reshape(count, cols)
        if quant == FP8:
            scale = np.maximum(np.max(np.abs(values), axis=1) / 448, 1e-12)
            scale_bits = (scale.view(np.uint32) + 0xFFFF) & 0xFFFF0000
            scales[start : start + count] = scale_bits >> 16
            encode_e4m3(values / scale_bits.view(np.float32)[:, None]).tofile(output)
        else:
            for stride in (1, 4, 16, 64):
                groups = values.reshape(-1, 4, stride)
                groups[:] = groups.sum(axis=1, keepdims=True) - 2 * groups[:, ::-1, :]
            values *= 1 / 16
            scale = np.maximum(np.max(np.abs(values), axis=1) / 127, 1e-12)
            scales[start : start + count] = scale
            np.rint(values / scale[:, None]).clip(-127, 127).astype(np.int8).tofile(output)
    scales.tofile(output)
    if quant == INT8:
        output.write(CONVROT)

def pack_shard(source_path, destination_path, family, quant):
    with source_path.open("rb") as source:
        data_offset = 8 + struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(data_offset - 8))
        output_header = {"__metadata__": header.pop("__metadata__", {})}
        offset = 0

        def descriptor(name, dtype, shape, size):
            nonlocal offset
            output_header[name] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + size],
            }
            offset += size

        matrices = set()
        for name, info in header.items():
            first, end = info["data_offsets"]
            shape = info["shape"]
            if quantized_matrix(name, info, family, quant):
                matrices.add(name)
                rows, cols = shape
                prefix = name.removesuffix(".weight")
                if quant == FP8:
                    descriptor(name, "F8_E4M3", shape, rows * cols)
                    descriptor(prefix + ".weight_scale", "BF16", [rows], rows * 2)
                else:
                    descriptor(name, "I8", shape, rows * cols)
                    descriptor(prefix + ".weight_scale", "F32", [rows, 1], rows * 4)
                    descriptor(prefix + ".comfy_quant", "U8", [len(CONVROT)], len(CONVROT))
            else:
                descriptor(name, info["dtype"], shape, end - first)

        encoded_header = json.dumps(output_header, separators=(",", ":")).encode()
        encoded_header += b" " * (-len(encoded_header) % 8)
        with destination_path.open("xb") as output:
            output.write(struct.pack("<Q", len(encoded_header)))
            output.write(encoded_header)
            for name, info in header.items():
                start, end = info["data_offsets"]
                source.seek(data_offset + start)
                if name in matrices:
                    write_matrix(source, output, info["shape"], quant)
                else:
                    while start < end:
                        data = source.read(min(end - start, 8 << 20))
                        if not data:
                            raise EOFError(f"Truncated {source_path}: {name}")
                        output.write(data)
                        start += len(data)
            if output.tell() != 8 + len(encoded_header) + offset:
                raise OSError(f"Unexpected packed size for {destination_path}")
    output_header.pop("__metadata__")
    print(f"{source_path.name}: {len(matrices)} matrices, {offset / 1e9:.2f} GB", flush=True)
    return output_header, offset

def pack_pipeline(source, destination):
    manifest_path = Path("ion_pipeline.json")
    manifest = json.loads((source / manifest_path).read_text(encoding="utf-8"))
    family = manifest["family"]
    if family not in ("flux2_klein", "ideogram46"):
        raise ValueError(f"Unsupported family {family}")
    if destination.exists():
        raise FileExistsError(destination)
    manifest["id"] = manifest["id"].rsplit("/", 1)[0] + "/ion-fp8"
    components = {"transformer": FP8}
    if family == "flux2_klein":
        components["text_encoder"] = INT8

    with ExitStack() as cleanup:
        staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
        cleanup.callback(shutil.rmtree, staging, ignore_errors=True)
        replaced = {manifest_path}
        for component, quant in components.items():
            config = manifest["components"][component]
            if config["quant"] != "bf16":
                raise ValueError(f"Expected a BF16 source for {component}")
            config["quant"] = quant
            weight_map = {}
            total_bytes = 0
            for weight in map(Path, config["weights"]):
                replaced.add(weight)
                packed_path = staging / weight
                packed_path.parent.mkdir(parents=True, exist_ok=True)
                header, size = pack_shard(source / weight, packed_path, family, quant)
                weight_map.update(dict.fromkeys(header, weight.name))
                total_bytes += size
            for index in (source / component).glob("*.safetensors.index.json"):
                relative = index.relative_to(source)
                replaced.add(relative)
                metadata = {"total_size": total_bytes}
                (staging / relative).write_text(
                    json.dumps({"metadata": metadata, "weight_map": weight_map}, indent=2) + "\n",
                    encoding="utf-8",
                )

        for path in source.rglob("*"):
            relative = path.relative_to(source)
            if path.is_file() and relative not in replaced:
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(path)
        (staging / manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)
    print(destination, flush=True)

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Pack resident FLUX.2 and Ideogram-4.6 checkpoints on the CPU.'
        ) if sys.flags.optimize < 2 else None,
    )
    parser.add_argument("source", type=Path, help="BF16 Ion checkpoint directory")
    parser.add_argument("destination", type=Path, help="New ion-fp8 checkpoint directory")
    args = parser.parse_args()
    pack_pipeline(args.source.resolve(), args.destination.resolve())

if __name__ == "__main__":
    main()
