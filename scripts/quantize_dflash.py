import argparse
import sys
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from quantize_lm_head import encode_nvfp4_blocks, header, write_header

def projection_groups():
    yield "fc", ["fc"]
    yield "candidate_selector.hidden_projection", ["candidate_selector.hidden_projection"]
    for layer in range(5):
        attn = f"layers.{layer}.self_attn."
        mlp = f"layers.{layer}.mlp."
        yield attn + "qkv_proj", [attn + s + "_proj" for s in ("q", "k", "v")]
        yield attn + "o_proj", [attn + "o_proj"]
        yield mlp + "gate_up_proj", [mlp + s + "_proj" for s in ("gate", "up")]
        yield mlp + "down_proj", [mlp + "down_proj"]

def convert(source, destination):
    if destination.exists() or source in destination.parents:
        raise ValueError("Choose a new sibling directory outside the source checkpoint")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if (config.get("architectures") != ["DFlash2DraftModel"] or config.get("num_hidden_layers") != 5
            or "projection_format" in config["dflash_config"]):
        raise ValueError("Expected the five-layer BF16 DFlash2 source checkpoint")
    source_file = source / "model.safetensors"
    tensors, data_start = header(source_file)
    source_bytes = np.memmap(source_file, dtype=np.uint8, mode="r", offset=data_start)
    packed = {}
    converted = set()
    for prefix, names in projection_groups():
        matrices = []
        for base in names:
            name = base + ".weight"
            spec = tensors[name]
            rows, cols = spec["shape"]
            start, stop = spec["data_offsets"]
            if spec["dtype"] != "BF16" or cols % 16 or stop - start != rows * cols * 2:
                raise ValueError(f"Invalid BF16 matrix {name}")
            matrices.append(source_bytes[start:stop].view("<u2").reshape(rows, cols))
            converted.add(name)
        if len({w.shape[1] for w in matrices}) != 1:
            raise ValueError(f"Incompatible projection widths for {prefix}")
        packed[prefix] = matrices

    output_info = {"__metadata__": tensors.get("__metadata__", {"format": "pt"})}
    offset = 0

    def add(name, dtype, shape, size):
        nonlocal offset
        output_info[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size

    unchanged = {}
    for name, entry in tensors.items():
        if name == "__metadata__" or name in converted:
            continue
        start, stop = entry["data_offsets"]
        add(name, entry["dtype"], entry["shape"], stop - start)
        unchanged[name] = source_bytes[start:stop]
    for prefix, matrices in packed.items():
        rows = sum(w.shape[0] for w in matrices)
        cols = matrices[0].shape[1]
        add(prefix + ".weight_packed", "U8", [rows, cols // 2], rows * cols // 2)
        add(prefix + ".weight_scale", "F8_E4M3", [rows, cols // 16], rows * cols // 16)
        add(prefix + ".weight_scale_2", "F32", [1], 4)

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".ion-dflash-") as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        with (stage / "model.safetensors").open("xb") as out:
            write_header(out, output_info)
            data = out.tell()
            out.truncate(data + offset)

            def write(name, value, relative=0):
                out.seek(data + output_info[name]["data_offsets"][0] + relative)
                value.tofile(out)

            for name, raw in unchanged.items():
                write(name, raw)
            for prefix, matrices in packed.items():
                max_bits = max(int((w[i:i+256] & 0x7fff).max())
                               for w in matrices for i in range(0, len(w), 256))
                maximum = np.array(max_bits << 16, dtype=np.uint32).view(np.float32)
                if not np.isfinite(maximum):
                    raise ValueError(f"Non-finite weight in {prefix}")
                global_scale = np.float32(6 * 448 / maximum if maximum else 1)
                tensor_scale = np.float32(1) / global_scale
                write(prefix + ".weight_scale_2", np.array([tensor_scale], dtype="<f4"))
                row = 0
                for words in matrices:
                    cols = words.shape[1]
                    for i in range(0, words.shape[0], 128):
                        batch = (words[i:i+128].astype(np.uint32) << 16).view(np.float32)
                        codes, scales = encode_nvfp4_blocks(batch.reshape(-1, 16), global_scale, tensor_scale)
                        write(prefix + ".weight_packed", codes, row * (cols // 2))
                        write(prefix + ".weight_scale", scales, row * (cols // 16))
                        row += len(batch)
        config["dflash_config"]["projection_format"] = "ion-nvfp4-v1"
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        shutil.copyfile(source / "LICENSE", stage / "LICENSE")
        stage.rename(destination)
    print(destination)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            'Convert the five-layer RadixArk DFlash2 BF16 checkpoint to native Ion NVFP4.\n'
            '\n'
            'Usage: uv run scripts/quantize_dflash.py SOURCE NEW_DIRECTORY\n'
        ) if sys.flags.optimize < 2 else None,
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source.resolve(), args.destination.resolve())
