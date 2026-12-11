"""Build Ion's full-width Qwen4 W3 target on CPU.

uv run --with numpy python scripts/pack_qwen4_w3_experts.py FP8_DIR DENSE_OR_IQ_DIR NEW_DIR --workers 4 --palette-version 2

Requires Python 3.11+, NumPy and a Rust toolchain with Cargo.
The ordinary NVFP4 source or an existing Ion IQ fork supplies the dense weights,
head, MTP, tokenizer and configuration. Only routed target weights come from FP8.
"""
import argparse
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pack_qwen4_iq_experts import INDEX, copy_dense, link_or_copy, read_header, save, write_header

LAYERS, EXPERTS, HIDDEN, INTERMEDIATE = 40, 256, 2048, 512
PROJECTION_BYTES = 409600
# A format tag selects one fixed nibble mapping in both the loader and encoder.
FORMATS = {1: "ION_W3_E2M1_G64", 2: "ION_W3_E2M1_G64_V2"}
SHARDS = {1: "ion-w3tc-experts.safetensors", 2: "ion-w3tc-v2-experts.safetensors"}
SOURCE_PREFIX = "model.language_model.layers."
GROUP_SCALE = 1 / 512


def e4m3_table():
    codes = np.arange(256)
    exponent = (codes & 127) >> 3
    magnitude = np.where(exponent, np.exp2(exponent - 7) * (1 + (codes & 7) / 8), (codes & 7) / 512)
    values = (magnitude * np.where(codes & 128, -1, 1)).astype(np.float32)
    values[[127, 255]] = np.nan
    return values


E4M3 = e4m3_table()


def tensor_name(layer, gate_up):
    suffix = "ion_gate_up" if gate_up else "ion_down"
    return f"{SOURCE_PREFIX}{layer}.mlp.experts.{suffix}"


def indexed_file(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Shard outside checkpoint: {name}")
    return path


class Fp8Source:
    def __init__(self, root):
        self.root = root
        self.mapping = json.loads((root / INDEX).read_bytes())["weight_map"]
        self.shards = {}

    def tensor(self, name, dtype, shape):
        shard = self.mapping[name]
        if shard not in self.shards:
            with indexed_file(self.root, shard).open("rb") as src:
                specs = read_header(src)
                self.shards[shard] = (specs, src.tell(), mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ))
        specs, start, buf = self.shards[shard]
        spec = specs[name]
        lo, hi = spec["data_offsets"]
        typ = np.dtype("<f4" if dtype == "F32" else "u1")
        if (spec["dtype"] != dtype or tuple(spec["shape"]) != shape or
                not 0 <= lo <= hi <= len(buf) - start or hi - lo != np.prod(shape) * typ.itemsize):
            raise ValueError(f"Invalid {name}: expected {dtype} {shape}")
        return np.ndarray(shape, dtype=typ, buffer=buf, offset=start + lo)

    def projection(self, layer, expert, part):
        prefix = f"{SOURCE_PREFIX}{layer}.mlp.experts.{expert}.{part}_proj."
        rows, width = (HIDDEN, INTERMEDIATE) if part == "down" else (INTERMEDIATE, HIDDEN)
        raw = self.tensor(prefix + "weight", "F8_E4M3", (rows, width))
        scales = self.tensor(prefix + "weight_scale_inv", "F32", (rows // 128, width // 128))
        if not np.isfinite(scales).all() or (scales < 0).any():
            raise ValueError(f"Invalid FP8 block scale in {prefix}")
        weight = E4M3[raw] * scales.repeat(128, 0).repeat(128, 1)
        if not np.isfinite(weight).all():
            raise ValueError(f"Nonfinite FP8 weight in {prefix}")
        return weight


def build_encoder(folder):
    scripts = Path(__file__).resolve().parent
    target = scripts.parent / "target" / "w3tc"
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "-p", "ion-w3tc",
         "--manifest-path", str(scripts / "w3tc" / "Cargo.toml"), "--target-dir", str(target)],
        cwd=scripts.parent,
        check=True,
    )
    name = {"win32": "ion_w3tc.dll", "darwin": "libion_w3tc.dylib"}.get(sys.platform, "libion_w3tc.so")
    library = folder / name
    shutil.copyfile(target / "release" / name, library)
    return library


def load_encoder_library(library, workers):
    native = ctypes.CDLL(str(library))
    configure = native.configure_encoder_threads
    configure.argtypes = [ctypes.c_uint]
    configure.restype = None
    configure(workers)
    return native


def pack_fragments(codes, metadata):
    rows, width = codes.shape
    tiles = codes.reshape(rows // 16, 16, width // 64, 64).transpose(0, 2, 1, 3)
    # Each lane supplies eight consecutive K nibbles in each of four MMA registers:
    # [low row, high row] x [low K, high K], with row offset 8 and K offset 32.
    lane_codes = tiles.reshape(-1, 2, 8, 2, 4, 8).transpose(0, 3, 1, 2, 4, 5).reshape(-1, 4, 32, 8)
    shift = np.arange(8, dtype=np.uint32) * 4
    words = np.bitwise_or.reduce((lane_codes.astype(np.uint32) << 1) << shift, axis=3)
    # Put the missing fourth register's three bit planes in the unused low nibbles.
    planes = [words[:, plane] | ((words[:, 3] >> (plane + 1)) & 0x11111111) for plane in range(3)]
    packed = np.stack(planes, axis=1).astype("<u4", copy=False).tobytes()
    flags = metadata.reshape(rows // 16, 16, width // 64).transpose(0, 2, 1).tobytes()
    return packed + flags


class Encoder:
    def __init__(self, library, version=1, workers=1):
        self.library = load_encoder_library(library, workers)
        pointer = ctypes.c_void_p
        self.fit = self.library.encode_w3_groups_v2 if version == 2 else self.library.encode_w3_groups
        self.fit.argtypes = [pointer, ctypes.c_uint, pointer, pointer, pointer]
        self.fit.restype = None

    def encode(self, weight):
        rows, width = weight.shape
        codes = np.empty((rows, width), np.uint8)
        flags = np.empty((rows, width // 64), np.uint8)
        self.fit(weight.ctypes.data, flags.size, E4M3.ctypes.data, codes.ctypes.data, flags.ctypes.data)
        encoded = pack_fragments(codes, flags)
        if len(encoded) != PROJECTION_BYTES:
            raise ValueError("Unexpected W3 projection size")
        return encoded


def init_worker(source, library, version, workers):
    global worker_source, worker_encoder
    worker_source, worker_encoder = Fp8Source(source), Encoder(library, version, workers)


def convert_expert(item):
    layer, expert = item
    parts = [worker_encoder.encode(worker_source.projection(layer, expert, p)) for p in ("gate", "up", "down")]
    return layer, expert, b"".join(parts)


def write_bank(stage, pool, workers, layers=LAYERS, experts=EXPERTS, version=1):
    header = {"__metadata__": {"format": FORMATS[version], "global_scale": str(GROUP_SCALE)}}
    offset = 0
    for layer in range(layers):
        for gate_up, shape in [(True, [experts, 1024, 800]), (False, [experts, 2048, 200])]:
            size = int(np.prod(shape))
            header[tensor_name(layer, gate_up)] = {"dtype": "U8", "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
    path = stage / SHARDS[version]
    hashes = {}
    with path.open("xb") as out:
        write_header(out, header)
        start = out.tell()
        out.truncate(start + offset)
        for layer in range(layers):
            # Keep completed worker results bounded even if an earlier expert stalls.
            for first in range(0, experts, workers * 2):
                batch = [(layer, e) for e in range(first, min(experts, first + workers * 2))]
                for l, e, data in pool.map(convert_expert, batch):
                    if l != layer or len(data) != 3 * PROJECTION_BYTES:
                        raise ValueError("Invalid encoded expert record")
                    base = layer * experts * 3 * PROJECTION_BYTES
                    cut = 2 * PROJECTION_BYTES
                    out.seek(start + base + e * cut)
                    out.write(data[:cut])
                    out.seek(start + base + experts * cut + e * PROJECTION_BYTES)
                    out.write(data[cut:])
                    hashes[layer, e] = hashlib.sha256(data).digest()
            print(f"Encoded layer {layer + 1}/{layers}", flush=True)
    digest = hashlib.sha256()
    with path.open("rb") as src:
        if read_header(src) != header:
            raise ValueError("Routed bank header mismatch")
        for l in range(layers):
            gate_up = src.read(experts * 2 * PROJECTION_BYTES)
            down = src.read(experts * PROJECTION_BYTES)
            digest.update(gate_up)
            digest.update(down)
            for e in range(experts):
                gu = PROJECTION_BYTES * e * 2
                dn = PROJECTION_BYTES * e
                actual = hashlib.sha256(gate_up[gu:gu + 2 * PROJECTION_BYTES])
                actual.update(down[dn:dn + PROJECTION_BYTES])
                if actual.digest() != hashes[l, e]:
                    raise ValueError(f"W3 readback failed for layer {l}, expert {e}")
        if src.read(1):
            raise ValueError("Unexpected bytes after routed bank")
    return offset, digest.hexdigest()


def is_routed(name):
    return name.startswith(SOURCE_PREFIX) and ".mlp.experts." in name


def preserve_file(src, dest):
    link_or_copy(src, dest)
    if os.path.samefile(src, dest):
        return
    with src.open("rb") as a, dest.open("rb") as b:
        if hashlib.file_digest(a, "sha256").digest() != hashlib.file_digest(b, "sha256").digest():
            raise ValueError(f"Copied file checksum mismatch: {src}")


def prepare_dense(source, stage, mapping):
    """Preserve indexed dense tensors, splitting original mixed NVFP4 shards when needed."""
    original = dict(mapping)
    shards = set(original.values())
    dense_bytes = 0
    for shard in sorted(shards):
        src = indexed_file(source, shard)
        with src.open("rb") as f:
            header = read_header(f)
            remaining = src.stat().st_size - f.tell()
        specs = {n: t for n, t in header.items() if n != "__metadata__"}
        names = {n for n, sh in original.items() if sh == shard}
        if set(specs) != names:
            raise ValueError(f"Shard contents differ from index: {shard}")
        for name, spec in specs.items():
            lo, hi = spec["data_offsets"]
            if not 0 <= lo <= hi <= remaining:
                raise ValueError(f"Invalid dense source offsets: {name}")
            if not is_routed(name):
                dense_bytes += hi - lo
        if all(is_routed(n) for n in names):
            for n in names:
                del mapping[n]
            continue
        dest = stage / shard
        dest.parent.mkdir(parents=True, exist_ok=True)
        if any(is_routed(n) for n in names):
            copy_dense(src, dest, mapping)
        else:
            preserve_file(src, dest)
    if any(is_routed(n) for n in mapping):
        raise ValueError("Dense checkpoint retained unexpected routed tensors")
    ignore = shards | set(SHARDS.values()) | {INDEX, "config.json", "ion_quantization.json", "README.md"}
    for src in source.rglob("*"):
        rel = src.relative_to(source)
        if not src.is_file() or rel.as_posix() in ignore or {".git", ".cache"}.intersection(rel.parts):
            continue
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        preserve_file(src, dest)
    return dense_bytes


def configure_w3(config, version=1):
    config.get("text_config", config)["ion_dense_fp4_residual_m8"] = True
    config["ion_routed_experts"] = {
        "version": version, "encoding": FORMATS[version].lower(), "group_size": 64, "global_scale": GROUP_SCALE,
        "decode_activations": "w3a4r_verify8", "layer_formats": [{"gate_up": FORMATS[version], "down": FORMATS[version]} for _ in range(LAYERS)],
    }
    # The original NVFP4 source also declares an expert regex in the dense quantizer.
    for group in config.get("quantization_config", {}).get("config_groups", {}).values():
        if "targets" in group:
            group["targets"] = [s for s in group["targets"] if s != r"re:.*mlp\.experts\.\d+\.(gate|up|down)_proj$"]
    return config


def convert(fp8, dense, dest, workers, version=1):
    if workers < 1 or dest.exists() or any(dest.is_relative_to(p) for p in (fp8, dense)):
        raise ValueError("Choose a positive worker count and a new directory outside both inputs")
    configs = [json.loads((p / "config.json").read_bytes()) for p in (fp8, dense)]
    for cfg in configs:
        text = cfg.get("text_config", cfg)
        if [text.get(k) for k in ("num_hidden_layers", "num_experts", "hidden_size", "moe_intermediate_size")] != [40, 256, 2048, 512]:
            raise ValueError("Expected the full-width 40-layer Qwen4 MoE")
    config = configure_w3(configs[1], version)
    index = json.loads((dense / INDEX).read_bytes())
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < LAYERS * EXPERTS * 3 * PROJECTION_BYTES:
        raise ValueError("Insufficient space for the W3 routed expert bank")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".ion-w3-") as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        lib = build_encoder(Path(tmp))
        dense_bytes = prepare_dense(dense, stage, index["weight_map"])
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(fp8, lib, version, workers)) as pool:
            size, digest = write_bank(stage, pool, workers, version=version)
        for layer in range(LAYERS):
            for gate_up in (True, False):
                index["weight_map"][tensor_name(layer, gate_up)] = SHARDS[version]
        index.setdefault("metadata", {})["total_size"] = dense_bytes + size
        save(stage / INDEX, index)
        save(stage / "config.json", config)
        provenance = {
            "format": FORMATS[version], "dense_checkpoint": dense.name, "routed_fp8_checkpoint": fp8.name,
            "fp8_index_sha256": hashlib.sha256((fp8 / INDEX).read_bytes()).hexdigest(),
            "dense_index_sha256": hashlib.sha256((dense / INDEX).read_bytes()).hexdigest(),
            "routed_weight_bytes": size, "ordered_routed_payload_sha256": digest,
            "output_tensor_bytes": dense_bytes + size, "routed_experts": LAYERS * EXPERTS,
        }
        if version == 2:
            provenance.update({
                "palette_nibbles": [[1, 3, 5, 7], [1, 6, 4, 7]],
                "palette_selection": "Fixed pair selected by projection-relative squared error on 12,096 FP8 weight groups",
                "quantizer": "Per-group minimum squared error over two palettes and 127 legal E4M3 scales",
                "encoding": config["ion_routed_experts"],
            })
        if (dense / "ion_quantization.json").is_file():
            provenance["dense_parent_provenance"] = json.loads((dense / "ion_quantization.json").read_bytes())
        save(stage / "ion_quantization.json", provenance)
        (stage / "README.md").write_text(
            f"# Qwen4 W3v{version}\n\nRouted experts come from {fp8.name}. All other weights and the tokenizer come from "
            f"{dense.name}. See ion_quantization.json for source indices and the routed payload checksum.\n", encoding="utf-8")
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    print(f"Created {dest} with {size:,} routed bytes. SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp8", type=Path)
    parser.add_argument("dense", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--palette-version", type=int, choices=(1, 2), default=1, help="routed W3 codebook version (default: 1)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    convert(args.fp8.resolve(), args.dense.resolve(), args.destination.resolve(), args.workers, args.palette_version)
