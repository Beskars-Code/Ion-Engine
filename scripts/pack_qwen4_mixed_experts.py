"""Build a per-layer mixed W2/W3 Qwen4-35B-A3B checkpoint from FP8 + an existing W3-v2 checkpoint.

Manual layer split:
  uv run --with numpy python scripts/pack_qwen4_mixed_experts.py \
      <fp8_dir> <w3_dir> Z:/models/qwen4-35b-a3b/ion-w2fast-1m \
      --w3-layers 0,1,2,3,36,37,38,39 --workers 12

RCO sensitivity-guided budget allocation + analytic activation-weighted W2 fitting:
  uv run --with numpy python scripts/pack_qwen4_mixed_experts.py \
      <fp8_dir> <w3_dir> Z:/models/qwen4-35b-a3b/ion-w2rco-1m \
      --rco-budget-gib 9.25 --weighted --workers 12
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
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pack_qwen4_iq_experts import INDEX, read_header, save, write_header
from pack_qwen4_w3_experts import (
    E4M3,
    EXPERTS,
    Fp8Source,
    GROUP_SCALE,
    HIDDEN,
    INTERMEDIATE,
    LAYERS,
    PROJECTION_BYTES as W3_PROJ_BYTES,
    indexed_file,
    prepare_dense,
    tensor_name,
)

W2_PROJ_BYTES = 278528
W2_FORMAT = "ION_W2_E2M1_G64"
W3_FORMAT = "ION_W3_E2M1_G64_V2"
MIXED_SHARD = "ion-w2-w3-mixed-experts.safetensors"

# Default Qwen4-35B-A3B RCO sensitivity profile derived from ISTA-DASLab GSQ-RCO IQ3_XXS
# (effective bits per weight assigned by Riemannian Constrained Optimization per projection).
IQ_BPW = {
    "IQ1_S": 1.5625,
    "IQ1_M": 1.75,
    "IQ2_XXS": 2.25,
    "IQ2_XS": 2.50,
    "IQ2_S": 2.75,
    "IQ3_XXS": 3.25,
    "IQ3_S": 3.50,
}
DEFAULT_QWEN4_RCO_PROFILE = [
    ("IQ2_XXS", "IQ3_S"), ("IQ1_M", "IQ2_XXS"), ("IQ2_XXS", "IQ2_XS"), ("IQ2_S", "IQ2_S"),
    ("IQ2_XXS", "IQ3_S"), ("IQ2_XS", "IQ3_S"), ("IQ2_S", "IQ3_S"), ("IQ3_S", "IQ3_S"),
    ("IQ2_S", "IQ3_XXS"), ("IQ2_XXS", "IQ3_S"), ("IQ2_S", "IQ3_XXS"), ("IQ2_S", "IQ3_S"),
    ("IQ2_XS", "IQ2_S"), ("IQ3_XXS", "IQ3_S"), ("IQ2_XXS", "IQ3_S"), ("IQ3_S", "IQ3_S"),
    ("IQ3_S", "IQ3_S"), ("IQ2_S", "IQ3_S"), ("IQ2_S", "IQ3_S"), ("IQ3_S", "IQ3_S"),
    ("IQ3_S", "IQ3_S"), ("IQ3_S", "IQ3_S"), ("IQ2_XS", "IQ3_S"), ("IQ3_S", "IQ3_S"),
    ("IQ3_S", "IQ3_S"), ("IQ3_S", "IQ3_S"), ("IQ2_XS", "IQ3_XXS"), ("IQ3_S", "IQ3_S"),
    ("IQ2_S", "IQ2_S"), ("IQ3_S", "IQ3_S"), ("IQ3_S", "IQ3_S"), ("IQ3_S", "IQ3_S"),
    ("IQ3_S", "IQ3_S"), ("IQ2_S", "IQ3_S"), ("IQ3_XXS", "IQ3_S"), ("IQ3_S", "IQ2_S"),
    ("IQ3_S", "IQ3_S"), ("IQ3_XXS", "IQ3_XXS"), ("IQ3_S", "IQ3_S"), ("IQ3_S", "IQ3_S"),
]
W2_BASE_LAYER_BYTES = EXPERTS * (2 * INTERMEDIATE * 544 + HIDDEN * 136)
DELTA_GU_BYTES = EXPERTS * 2 * INTERMEDIATE * (800 - 544)
DELTA_DN_BYTES = EXPERTS * HIDDEN * (200 - 136)


def load_rco_profile(ref_path):
    if ref_path is None:
        return list(DEFAULT_QWEN4_RCO_PROFILE)
    if ref_path.suffix.lower() == ".gguf":
        from pack_qwen4_gguf_experts import inspect_gguf_layers

        return [(info["gate_up"], info["down"]) for info in inspect_gguf_layers(ref_path)]
    cfg = json.loads(ref_path.read_bytes())
    lf = cfg["ion_routed_experts"]["layer_formats"]
    return [(entry["gate_up"], entry["down"]) for entry in lf]


def allocate_rco_layers(budget_gib, ref_path=None):
    """Allocate W3 upgrades across all 40x2 projections by RCO target bpw and value-per-byte.

    Upgrading `down` costs 32 MiB (+0.031 GiB) vs 64 MiB (+0.063 GiB) for `gate_up`.
    Using squared excess target bits `(bpw - 2.125)^2` with a mild depth tie-breaker
    matches RCO sensitivity while prioritizing higher-impact late/deep layers.
    """
    profile = load_rco_profile(ref_path)
    if len(profile) != LAYERS:
        raise ValueError(f"Expected {LAYERS} RCO profile layers, got {len(profile)}")
    base_bytes = LAYERS * W2_BASE_LAYER_BYTES
    budget_bytes = int(budget_gib * (1 << 30))
    if budget_bytes < base_bytes:
        raise ValueError(f"Budget {budget_gib:.2f} GiB is smaller than all-W2 floor ({base_bytes / (1 << 30):.2f} GiB)")

    layer_formats = [{"gate_up": W2_FORMAT, "down": W2_FORMAT} for _ in range(LAYERS)]
    candidates = []
    for l, (gu_t, dn_t) in enumerate(profile):
        gu_bpw = IQ_BPW.get(gu_t, 2.5)
        dn_bpw = IQ_BPW.get(dn_t, 2.5)
        # Depth factor (1.0 .. 1.35) breaks ties toward sensitive deeper/output layers.
        # `gate_up` has 2x parameters and 2x upgrade byte cost vs `down`, so per-byte
        # gain is directly proportional to per-weight squared excess bpw (N cancels out).
        # Give `down` a mild 1.05x tie-break since it writes straight to the residual stream.
        depth_w = 1.0 + 0.35 * (l / max(LAYERS - 1, 1))
        gu_gain_per_byte = max(0.0, gu_bpw - 2.125) ** 2 * depth_w
        dn_gain_per_byte = max(0.0, dn_bpw - 2.125) ** 2 * depth_w * 1.05
        candidates.append((gu_gain_per_byte, gu_bpw, l, "gate_up", DELTA_GU_BYTES))
        candidates.append((dn_gain_per_byte, dn_bpw, l, "down", DELTA_DN_BYTES))

    candidates.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
    used = base_bytes
    for _score, _bpw, l, proj, cost in candidates:
        if used + cost <= budget_bytes:
            layer_formats[l][proj] = W3_FORMAT
            used += cost
    return layer_formats, profile


def load_layer_hc_channel_weights(w3_dir):
    """Extract analytic per-input-channel importance h[k] = mean_b((1 + hc_norm[b, k])^2) for gate_up."""
    idx = json.loads((w3_dir / INDEX).read_bytes())["weight_map"]
    files = {}
    out = {}
    try:
        for l in range(LAYERS):
            name = f"model.language_model.layers.{l}.mlp_hyper_connection.hc_norm.weight"
            if name not in idx:
                continue
            shard = idx[name]
            if shard not in files:
                f = indexed_file(w3_dir, shard).open("rb")
                hdr = read_header(f)
                start = f.tell()
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                files[shard] = (f, hdr, start, mm)
            _, hdr, start, mm = files[shard]
            lo, hi = hdr[name]["data_offsets"]
            raw = np.frombuffer(mm[start + lo : start + hi], dtype=np.uint16)
            vals = (raw.astype(np.uint32) << 16).view(np.float32).reshape(-1, HIDDEN)
            h = np.mean((1.0 + vals) ** 2, axis=0)
            med = float(np.median(h))
            if med > 0.0:
                h = np.clip(h / med, 0.25, 4.0)
            else:
                h = np.ones(HIDDEN, dtype=np.float32)
            out[l] = np.ascontiguousarray(h, dtype=np.float32)
    finally:
        for f, _, _, mm in files.values():
            mm.close()
            f.close()
    return out


def compile_w2_encoder(folder, compiler):
    exe = shutil.which(compiler)
    if not exe:
        raise ValueError(f"C++ compiler unavailable: {compiler}")
    library = folder / ("fit_w2.dll" if os.name == "nt" else "libfit_w2.so")
    args = [exe, "-std=c++17", "-O3", "-march=native", "-shared"]
    args += ["-static"] if os.name == "nt" else ["-fPIC"]
    subprocess.run([*args, str(Path(__file__).parent / "w3tc" / "fit_w2.cpp"), "-o", str(library)], check=True)
    return library


def pack_w2_fragments(codes, metadata):
    rows, width = codes.shape
    tiles = codes.reshape(rows // 16, 16, width // 64, 64).transpose(0, 2, 1, 3)
    lane_codes = tiles.reshape(-1, 2, 8, 2, 4, 8).transpose(0, 3, 1, 2, 4, 5).reshape(-1, 4, 32, 8)
    shift = np.arange(8, dtype=np.uint32) * 4
    c0 = lane_codes[:, 0].astype(np.uint32)
    c1 = lane_codes[:, 1].astype(np.uint32)
    c2 = lane_codes[:, 2].astype(np.uint32)
    c3 = lane_codes[:, 3].astype(np.uint32)
    p0 = np.bitwise_or.reduce((c0 | (c2 << 2)) << shift, axis=2)
    p1 = np.bitwise_or.reduce((c1 | (c3 << 2)) << shift, axis=2)
    packed = np.stack([p0, p1], axis=1).astype("<u4", copy=False).tobytes()
    flags = metadata.reshape(rows // 16, 16, width // 64).transpose(0, 2, 1).tobytes()
    return packed + flags


class W2Encoder:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        pointer = ctypes.c_void_p
        self.fit = self.library.encode_w2_groups
        self.fit.argtypes = [pointer, ctypes.c_uint, pointer, pointer, pointer]
        self.fit.restype = None
        self.fit_w = self.library.encode_w2_groups_weighted
        self.fit_w.argtypes = [pointer, pointer, ctypes.c_uint, ctypes.c_uint, pointer, pointer, pointer]
        self.fit_w.restype = None

    def encode(self, weight, col_weights=None):
        rows, width = weight.shape
        codes = np.empty((rows, width), np.uint8)
        flags = np.empty((rows, width // 64), np.uint8)
        if col_weights is None:
            self.fit(weight.ctypes.data, flags.size, E4M3.ctypes.data, codes.ctypes.data, flags.ctypes.data)
        else:
            cw = np.ascontiguousarray(col_weights, dtype=np.float32)
            self.fit_w(
                weight.ctypes.data,
                cw.ctypes.data,
                flags.size,
                width,
                E4M3.ctypes.data,
                codes.ctypes.data,
                flags.ctypes.data,
            )
        encoded = pack_w2_fragments(codes, flags)
        if len(encoded) != W2_PROJ_BYTES:
            raise ValueError(f"Unexpected W2 projection size: {len(encoded)}")
        return encoded


def init_worker(fp8_dir, library, hc_weights, weighted):
    global worker_fp8, worker_enc, worker_hc, worker_weighted
    worker_fp8 = Fp8Source(fp8_dir)
    worker_enc = W2Encoder(library)
    worker_hc = hc_weights
    worker_weighted = weighted


def encode_w2_expert(item):
    layer, expert, parts = item
    out = {}
    need_gu_norms = worker_weighted and ("down" in parts)
    gate_w = worker_fp8.projection(layer, expert, "gate") if ("gate" in parts or need_gu_norms) else None
    up_w = worker_fp8.projection(layer, expert, "up") if ("up" in parts or need_gu_norms) else None
    gu_h = worker_hc.get(layer) if worker_weighted else None
    if "gate" in parts:
        out["gate"] = worker_enc.encode(gate_w, gu_h)
    if "up" in parts:
        out["up"] = worker_enc.encode(up_w, gu_h)
    if "down" in parts:
        down_w = worker_fp8.projection(layer, expert, "down")
        dn_h = None
        if worker_weighted:
            # Analytic channel importance for down_proj: E[(SiLU(gate_c) * up_c)^2] ~ ||gate_c|| * ||up_c||.
            g_norm = np.linalg.norm(gate_w, axis=1)
            u_norm = np.linalg.norm(up_w, axis=1)
            raw_h = g_norm * u_norm
            med = float(np.median(raw_h))
            dn_h = np.clip(raw_h / med, 0.25, 4.0).astype(np.float32) if med > 0.0 else None
        out["down"] = worker_enc.encode(down_w, dn_h)
    return layer, expert, out


class W3BankReader:
    def __init__(self, w3_dir):
        idx = json.loads((w3_dir / INDEX).read_bytes())["weight_map"]
        self.root = w3_dir
        self.mapping = idx
        self.files = {}

    def read_tensor(self, name):
        shard = self.mapping[name]
        if shard not in self.files:
            f = indexed_file(self.root, shard).open("rb")
            hdr = read_header(f)
            start = f.tell()
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.files[shard] = (f, hdr, start, mm)
        _, hdr, start, mm = self.files[shard]
        lo, hi = hdr[name]["data_offsets"]
        return mm[start + lo : start + hi]

    def close(self):
        for f, _, _, mm in self.files.values():
            mm.close()
            f.close()


def convert(
    fp8_dir,
    w3_dir,
    dest_dir,
    w3_layers,
    down_w3,
    workers,
    compiler,
    rco_budget_gib=None,
    rco_ref=None,
    weighted=False,
):
    if dest_dir.exists():
        raise ValueError(f"Destination already exists: {dest_dir}")
    if rco_budget_gib is not None:
        layer_formats, _ = allocate_rco_layers(rco_budget_gib, rco_ref)
        w3_set = sorted(
            l for l in range(LAYERS)
            if layer_formats[l]["gate_up"] == W3_FORMAT and layer_formats[l]["down"] == W3_FORMAT
        )
    else:
        w3_set = sorted(set(w3_layers))
        layer_formats = []
        for l in range(LAYERS):
            if l in w3_set:
                layer_formats.append({"gate_up": W3_FORMAT, "down": W3_FORMAT})
            elif down_w3:
                layer_formats.append({"gate_up": W2_FORMAT, "down": W3_FORMAT})
            else:
                layer_formats.append({"gate_up": W2_FORMAT, "down": W2_FORMAT})

    header = {"__metadata__": {"format": "ION_W2_W3_MIXED", "global_scale": str(GROUP_SCALE)}}
    offsets = {}
    offset = 0
    for l in range(LAYERS):
        gu_w2 = layer_formats[l]["gate_up"] == W2_FORMAT
        dn_w2 = layer_formats[l]["down"] == W2_FORMAT
        gu_shape = [EXPERTS, 2 * INTERMEDIATE, 544 if gu_w2 else 800]
        dn_shape = [EXPERTS, HIDDEN, 136 if dn_w2 else 200]
        for gate_up, shape in [(True, gu_shape), (False, dn_shape)]:
            name = tensor_name(l, gate_up)
            size = int(np.prod(shape))
            header[name] = {"dtype": "U8", "shape": shape, "data_offsets": [offset, offset + size]}
            offsets[name] = (offset, size)
            offset += size

    n_gu_w3 = sum(1 for f in layer_formats if f["gate_up"] == W3_FORMAT)
    n_dn_w3 = sum(1 for f in layer_formats if f["down"] == W3_FORMAT)
    print(
        f"Packing mixed W2/W3 bank ({'RCO' if rco_budget_gib else 'manual'}, "
        f"{'weighted' if weighted else 'unweighted'}): "
        f"{n_gu_w3}/{LAYERS} W3 gate_up, {n_dn_w3}/{LAYERS} W3 down, "
        f"total routed bank = {offset / (1 << 30):.2f} GiB",
        flush=True,
    )

    config = json.loads((w3_dir / "config.json").read_bytes())
    config["ion_routed_experts"] = {
        "version": 3,
        "encoding": "ion_w2_w3_mixed",
        "group_size": 64,
        "global_scale": GROUP_SCALE,
        "decode_activations": "w3a4r_verify8",
        "layer_formats": layer_formats,
    }
    index = json.loads((w3_dir / INDEX).read_bytes())
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest_dir.parent).free < offset + (1 << 30):
        raise ValueError("Insufficient disk space for mixed W2/W3 checkpoint")

    hc_weights = load_layer_hc_channel_weights(w3_dir) if weighted else {}

    with tempfile.TemporaryDirectory(dir=dest_dir.parent, prefix=".ion-w2mix-") as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        lib = compile_w2_encoder(Path(tmp), compiler)
        dense_bytes = prepare_dense(w3_dir, stage, index["weight_map"])
        w3_reader = W3BankReader(w3_dir)
        shard_path = stage / MIXED_SHARD
        try:
            with shard_path.open("xb") as out:
                write_header(out, header)
                data_start = out.tell()
                out.truncate(data_start + offset)
                with ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=init_worker,
                    initargs=(fp8_dir, lib, hc_weights, weighted),
                ) as pool:
                    for l in range(LAYERS):
                        gu_w2 = layer_formats[l]["gate_up"] == W2_FORMAT
                        dn_w2 = layer_formats[l]["down"] == W2_FORMAT
                        gu_name = tensor_name(l, True)
                        dn_name = tensor_name(l, False)
                        gu_off, _ = offsets[gu_name]
                        dn_off, _ = offsets[dn_name]

                        if not gu_w2:
                            out.seek(data_start + gu_off)
                            out.write(w3_reader.read_tensor(gu_name))
                        if not dn_w2:
                            out.seek(data_start + dn_off)
                            out.write(w3_reader.read_tensor(dn_name))

                        parts = []
                        if gu_w2:
                            parts.extend(["gate", "up"])
                        if dn_w2:
                            parts.append("down")
                        if parts:
                            for first in range(0, EXPERTS, workers * 2):
                                batch = [
                                    (l, e, parts)
                                    for e in range(first, min(EXPERTS, first + workers * 2))
                                ]
                                for rl, e, enc in pool.map(encode_w2_expert, batch):
                                    assert rl == l
                                    if gu_w2:
                                        out.seek(data_start + gu_off + e * 2 * W2_PROJ_BYTES)
                                        out.write(enc["gate"])
                                        out.write(enc["up"])
                                    if dn_w2:
                                        out.seek(data_start + dn_off + e * W2_PROJ_BYTES)
                                        out.write(enc["down"])
                        tag = (
                            f"{'W2' if gu_w2 else 'W3'}/{'W2' if dn_w2 else 'W3'}"
                        )
                        print(f"Layer {l + 1:2d}/{LAYERS} [{tag}] done", flush=True)
        finally:
            w3_reader.close()

        for l in range(LAYERS):
            for gate_up in (True, False):
                index["weight_map"][tensor_name(l, gate_up)] = MIXED_SHARD
        index.setdefault("metadata", {})["total_size"] = dense_bytes + offset
        save(stage / INDEX, index)
        save(stage / "config.json", config)
        provenance = {
            "format": "ION_W2_W3_MIXED",
            "mode": "rco" if rco_budget_gib is not None else "manual",
            "rco_budget_gib": rco_budget_gib,
            "weighted": weighted,
            "w3_layers": w3_set,
            "down_w3": down_w3,
            "layer_formats": layer_formats,
            "routed_weight_bytes": offset,
            "w3_source": w3_dir.name,
            "fp8_source": fp8_dir.name,
        }
        save(stage / "ion_quantization.json", provenance)
        stage.rename(dest_dir)
    print(f"Saved mixed checkpoint to {dest_dir}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fp8", type=Path)
    p.add_argument("w3", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--w3-layers", default="0,1,2,3,36,37,38,39")
    p.add_argument("--down-w3", action="store_true")
    p.add_argument(
        "--rco-budget-gib",
        type=float,
        default=None,
        help="Target routed-expert bank size in GiB using RCO sensitivity allocation",
    )
    p.add_argument(
        "--rco-reference",
        type=Path,
        default=None,
        help="Optional Ion config.json or GGUF file providing per-layer RCO bit allocation",
    )
    p.add_argument(
        "--weighted",
        action="store_true",
        help="Use analytic hc_norm / gate-up norm channel weighting during W2 fitting",
    )
    p.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 4)))
    p.add_argument("--compiler", default="g++")
    a = p.parse_args()
    w3_layers = [int(x) for x in a.w3_layers.split(",") if x.strip()]
    convert(
        a.fp8,
        a.w3,
        a.dest,
        w3_layers,
        a.down_w3,
        a.workers,
        a.compiler,
        rco_budget_gib=a.rco_budget_gib,
        rco_ref=a.rco_reference,
        weighted=a.weighted,
    )


if __name__ == "__main__":
    main()
