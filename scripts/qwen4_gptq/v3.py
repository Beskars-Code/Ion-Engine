
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from pack_qwen4_iq_experts import read_header
from pack_qwen4_mixed_experts import pack_w2_fragments
from pack_qwen4_w3_experts import E4M3, EXPERTS, HIDDEN, INTERMEDIATE, SOURCE_PREFIX, pack_fragments
from pack_qwen4_w3_v3_layers import DOWN_SEED, INPUT_SEED, splitmix64

SHARD = "ion-w2-w3-neuron-split-v3-experts.safetensors"
PREFIX = SOURCE_PREFIX + "{}.mlp.experts."
LEVELS = {
    2: np.array([[1, 3], [1, 4]], np.float32),
    3: np.array([[0.5, 1.5, 3, 6], [0.5, 4, 2, 6]], np.float32),
}

def bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32)

def rotation_signs(width, seed):
    return np.array([
        -1 if (splitmix64(seed ^ (i >> 6)) >> (i % 64)) & 1 else 1
        for i in range(width)
    ], dtype=np.float32)

SIGNS = {2048: rotation_signs(2048, INPUT_SEED), 64: rotation_signs(64, DOWN_SEED)}

def bank_bytes(split):
    return 278528 + 16384 * int(split)

def unpack_fragment(blob, rows, cols, bits, bank_scale):
    plane_bytes = bits * rows * cols // 8
    planes = np.frombuffer(blob[:plane_bytes], dtype="<u4").reshape(-1, bits, 32)
    if bits == 3:
        last = sum((planes[:, i] & 0x11111111) << i for i in range(3))
        words = np.stack([*(planes[:, i] >> 1 for i in range(3)), last], axis=1)
    else:
        words = np.stack([planes[:, 0], planes[:, 1], planes[:, 0] >> 2, planes[:, 1] >> 2], axis=1)
    codes = ((words[..., None] >> (np.arange(8, dtype=np.uint32) * 4)) & ((1 << bits) - 1)).astype(np.uint8)
    codes = codes.reshape(-1, 2, 2, 8, 4, 8).transpose(0, 2, 3, 1, 4, 5).reshape(-1, 16, 64)
    flags = np.frombuffer(blob[plane_bytes:], dtype=np.uint8).reshape(-1, 16)
    magnitude = LEVELS[bits][(flags >> 7)[..., None], codes & ((1 << (bits - 1)) - 1)]
    factor = E4M3[flags & 127] * bank_scale
    values = np.where(codes >> (bits - 1), -magnitude, magnitude) * factor[..., None]
    return values.reshape(rows // 16, cols // 64, 16, 64).transpose(0, 2, 1, 3).reshape(rows, cols)

def unpack_bank(blob, split, scale, down):
    split = int(split)
    shape = (HIDDEN, INTERMEDIATE) if down else (INTERMEDIATE, HIDDEN)
    axis = int(down)
    w3_bytes = split * 51200
    split_at = split * 64
    parts = []
    if split:
        dims = list(shape)
        dims[axis] = split_at
        parts.append(unpack_fragment(blob[:w3_bytes], *dims, 3, scale))
    if split < 8:
        dims = list(shape)
        dims[axis] -= split_at
        parts.append(unpack_fragment(blob[w3_bytes:], *dims, 2, scale))
    return np.concatenate(parts, axis=axis)

def pack_bank(codes, flags, split, down):
    pivot = split * 64
    if down:
        w3, w2 = codes[:, :pivot], codes[:, pivot:]
        f3, f2 = flags[:, :split], flags[:, split:]
    else:
        w3, w2 = codes[:pivot], codes[pivot:]
        f3, f2 = flags[:pivot], flags[pivot:]
    first = pack_fragments(w3, f3) if w3.size else b""
    second = pack_w2_fragments(w2, f2) if w2.size else b""
    return first + second

@dataclass(frozen=True)
class LayerBanks:
    splits: np.ndarray
    scales: np.ndarray
    gate_up: np.ndarray
    down: np.ndarray
    offsets: np.ndarray

    def expert(self, i):
        gate, up, down = self.offsets[i]
        sizes = [bank_bytes(s) for s in self.splits[i]]
        return (self.gate_up[gate:gate + sizes[0]], self.gate_up[up:up + sizes[1]],
                self.down[down:down + sizes[2]])

class Checkpoint:
    def __init__(self, root):
        self.root = root
        manifest = json.loads((root / "config.json").read_bytes())["ion_routed_experts"]
        if (manifest["version"], manifest["encoding"]) != (5, "ion_w2_w3_neuron_split_v3"):
            raise ValueError("Expected a version 5 neuron-split v3 checkpoint")
        self.path = root / SHARD
        with self.path.open("rb") as stream:
            self.spec = read_header(stream)
            self.start = stream.tell()

    def span(self, layer, suffix):
        lo, hi = self.spec[PREFIX.format(layer) + suffix]["data_offsets"]
        return self.start + lo, self.start + hi

    def tensor(self, name):
        start, end = self.spec[name]["data_offsets"]
        return np.memmap(self.path, mode="r", dtype=np.uint8, offset=self.start + start, shape=(end - start,))

    def layer(self, layer):
        def tensor(suffix):
            return self.tensor(PREFIX.format(layer) + suffix)

        splits = tensor("ion_splits").reshape(EXPERTS, 3)
        scales = tensor("ion_bank_scales").view("<f4").reshape(EXPERTS, 3)
        gu, down = tensor("ion_gate_up"), tensor("ion_down")
        sizes = 278528 + 16384 * splits.astype(np.int64)
        gu_ends, down_ends = np.cumsum(sizes[:, :2].sum(axis=1)), np.cumsum(sizes[:, 2])
        gate_starts = np.r_[0, gu_ends[:-1]]
        offsets = np.column_stack([gate_starts, gate_starts + sizes[:, 0], np.r_[0, down_ends[:-1]]])
        if (splits > 8).any() or gu_ends[-1] != len(gu) or down_ends[-1] != len(down):
            raise ValueError(f"Invalid v3 bank sizes at layer {layer}")
        if not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError(f"Invalid v3 bank scales at layer {layer}")
        return LayerBanks(splits, scales, gu, down, offsets)

    def assemble(self, destination, packs):
        if destination.exists() or destination.is_relative_to(self.root):
            raise ValueError("Choose a new destination outside the input checkpoint")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".ion-gptq-") as temp:
            stage = Path(temp) / "checkpoint"
            stage.mkdir()
            for source in self.root.rglob("*"):
                relative = source.relative_to(self.root)
                if any(part in (".git", ".cache") for part in relative.parts) or relative == Path(SHARD):
                    continue
                target = stage / relative
                if source.is_dir():
                    target.mkdir(exist_ok=True)
                else:
                    target.hardlink_to(source)
            self.assemble_shard(stage / SHARD, packs)
            stage.rename(destination)

    def assemble_shard(self, destination, packs):
        if destination.exists() or destination.is_relative_to(self.root):
            raise ValueError("Choose a new shard outside the input checkpoint")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".ion-routed-") as temporary:
            shard = Path(temporary) / SHARD
            shutil.copyfile(self.path, shard)
            with shard.open("r+b") as stream:
                for layer, pack in packs.items():
                    with pack.open("rb") as encoded:
                        for suffix in ("ion_bank_scales", "ion_gate_up", "ion_down"):
                            lo, hi = self.span(layer, suffix)
                            stream.seek(lo)
                            remaining = hi - lo
                            while remaining:
                                chunk = encoded.read(min(remaining, 8 << 20))
                                if not chunk:
                                    raise EOFError(pack)
                                stream.write(chunk)
                                remaining -= len(chunk)
                        if encoded.read(1):
                            raise ValueError(f"Extra bytes in {pack}")
            if shard.stat().st_size != self.path.stat().st_size:
                raise ValueError("Repacked expert shard has changed size")
            shard.rename(destination)
