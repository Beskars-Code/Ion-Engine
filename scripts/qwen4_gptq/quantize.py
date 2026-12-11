
import _ctypes
import ctypes
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.lapack import get_lapack_funcs
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

from pack_qwen4_w3_experts import E4M3, EXPERTS, HIDDEN, INTERMEDIATE, LAYERS
from qwen4_gptq.v3 import SIGNS, bf16, pack_bank, unpack_bank

INVERT_TRIANGULAR = get_lapack_funcs("trtri", dtype=np.float32)

class Capture:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            magic, layers, self.tokens, width, topk, _, _ = struct.unpack("<8s6I", stream.read(32))
        self.activation_bytes = self.tokens * HIDDEN * 2
        self.routing_bytes = self.tokens * 8 * 4
        self.stride = self.activation_bytes + 2 * self.routing_bytes
        if ((magic, layers, width, topk) != (b"IONCAL01", LAYERS, HIDDEN, 8)
                or self.tokens == 0 or self.path.stat().st_size != 32 + layers * self.stride):
            raise ValueError(f"Invalid calibration capture {path}")

    def layer(self, layer, encoder):
        data = np.memmap(self.path, mode="r", dtype=np.uint8, offset=32 + layer * self.stride, shape=(self.stride,))
        ids_start = self.activation_bytes
        route_start = ids_start + self.routing_bytes
        x = bf16(data[:ids_start].view("<u2").reshape(-1, HIDDEN))
        ids = data[ids_start:route_start].view("<u4").reshape(-1, 8)
        route = data[route_start:].view("<f4").reshape(-1, 8)
        if (not np.isfinite(x).all() or not np.isfinite(route).all() or (route < 0).any()
                or ((ids >= EXPERTS) & (route > 0)).any() or (route.sum(axis=1) <= 0).any()):
            raise ValueError(f"Invalid activations or routes at layer {layer}")
        weights = [np.where(ids == i, route, 0).sum(axis=1) for i in range(EXPERTS)]
        by_expert = [(np.flatnonzero(w), w[w > 0]) for w in weights]
        return encoder.rotate(x, HIDDEN), by_expert, np.square(route).sum(axis=1)

def gram(x, route):
    weighted = x * route[:, None]
    return (weighted.T @ weighted) / max(float(route @ route), 1e-20)

def inverse_factor(x, route, pooled, damp, prior_rows):
    width = x.shape[1]
    if not len(x) and pooled is None:
        return np.eye(width, dtype=np.float32)
    local = gram(x, route)
    mean = float(local.trace()) / width
    squared = np.square(route)
    effective = float(squared.sum()) ** 2 / max(float(squared @ squared), 1e-20)
    if pooled is not None:
        share = effective / (effective + prior_rows)
        local *= share
        local += pooled * ((1 - share) * (mean if mean > 0 else 1))
        mean = max(mean, 1e-12) if effective else 1
    else:
        damp += prior_rows / max(effective, 1)
    local.flat[::width + 1] += max(damp * mean, 1e-10)
    reversed_chol = cholesky(local[::-1, ::-1], lower=True, check_finite=False)
    inverse_chol, info = INVERT_TRIANGULAR(reversed_chol, lower=True, overwrite_c=True)
    if info:
        raise ValueError(f"Cannot invert Cholesky factor, LAPACK status {info}")
    return np.ascontiguousarray(inverse_chol[::-1, ::-1])

def normalize_rows(weights, columns):
    sample = weights[:, columns].copy()
    sample /= np.maximum(np.linalg.norm(sample, axis=1, keepdims=True), 1e-20)
    return sample

def match_neurons(reference, packed):
    for columns in (slice(None, None, 16), slice(None, None, 4)):
        score = sum(normalize_rows(approx, columns) @ normalize_rows(exact, columns).T
                    for approx, exact in zip(packed, reference, strict=True)) * 0.5
        permutation = score.argmax(axis=1)
        confidence = score[np.arange(INTERMEDIATE), permutation].min()
        if confidence > 0.65 and len(np.unique(permutation)) == INTERMEDIATE:
            return permutation, float(confidence)
    rows, permutation = linear_sum_assignment(score, maximize=True)
    confidence = score[rows, permutation].min()
    if confidence <= 0.65:
        raise ValueError(f"Cannot match baseline neuron order, minimum cosine {confidence:.3f}")
    return permutation, float(confidence)

def gated_hidden(projected):
    gate, up = np.split(projected, 2, axis=1)
    return gate * expit(gate) * up

def grouped_bits(split, rows, width, down):
    split = int(split)
    if down:
        columns = np.arange(width // 64)[None, :]
        return np.broadcast_to(2 + (columns < split), (rows, width // 64))
    neurons = np.arange(rows)[:, None]
    return np.broadcast_to(2 + (neurons < split * 64), (rows, width // 64))

class Encoder:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.encode_block = self.library.encode_gptq_block
        pointer = ctypes.c_void_p
        self.encode_block.argtypes = [pointer, ctypes.c_size_t, ctypes.c_size_t] + [pointer] * 6
        self.encode_block.restype = None
        self.encode_nvfp4_block = getattr(self.library, "encode_nvfp4_gptq_block", None)
        if self.encode_nvfp4_block is not None:
            self.encode_nvfp4_block.argtypes = [pointer, ctypes.c_size_t, ctypes.c_size_t] + [pointer] * 5
            self.encode_nvfp4_block.restype = None
        self.rotate_rows = self.library.rotate_gptq_rows
        self.rotate_rows.argtypes = [pointer, ctypes.c_size_t, ctypes.c_size_t, pointer]
        self.rotate_rows.restype = None

    def rotate(self, values, width):
        data = values.copy(order="C")
        self.rotate_rows(data.ctypes.data, data.size // width, width, SIGNS[width].ctypes.data)
        return data

    def close(self):
        if sys.platform == "win32":
            _ctypes.FreeLibrary(self.library._handle)

    def quantize(self, weights, bits, factor, bank_scales):
        rows, width = weights.shape
        group_size = 16 if bits is None else 64
        work = weights.copy()
        output = np.empty_like(weights)
        codes = np.empty((rows, width), np.uint8)
        flags = np.empty((rows, width // group_size), np.uint8)
        for start in range(0, width, 128):
            end = min(start + 128, width)
            block = np.ascontiguousarray(work[:, start:end])
            subfactor = np.ascontiguousarray(factor[start:end, start:end])
            error = np.empty_like(block)
            subcodes = np.empty(block.shape, np.uint8)
            first_group, end_group = start // group_size, end // group_size
            subflags = np.empty((rows, end_group - first_group), np.uint8)
            buffers = (subfactor.ctypes.data, bank_scales.ctypes.data, error.ctypes.data,
                       subcodes.ctypes.data, subflags.ctypes.data)
            if bits is None:
                self.encode_nvfp4_block(block.ctypes.data, rows, end - start, *buffers)
            else:
                bits_block = np.ascontiguousarray(bits[:, first_group:end_group], dtype=np.uint8)
                self.encode_block(block.ctypes.data, rows, end - start, bits_block.ctypes.data, *buffers)
            if end < width:
                work[:, end:] -= error @ factor[start:end, end:]
            output[:, start:end] = block
            codes[:, start:end] = subcodes
            flags[:, first_group:end_group] = subflags
        return output, codes, flags

    def expert_weights(self, i, banks, gu_words, down_words):
        splits, original_scales = banks.splits[i], banks.scales[i]
        blobs = banks.expert(i)
        baseline = tuple(unpack_bank(blob, split, scale, side == 2)
                         for side, (blob, split, scale) in enumerate(zip(blobs, splits, original_scales)))
        teacher_gu = self.rotate(bf16(gu_words[i]), HIDDEN).reshape(2, INTERMEDIATE, HIDDEN)
        order, confidence = match_neurons(teacher_gu, baseline[:2])
        teacher_gu = teacher_gu[:, order, :].reshape(2 * INTERMEDIATE, HIDDEN)
        teacher_down = self.rotate(bf16(down_words[i][:, order]), 64)
        return blobs, baseline, teacher_gu, teacher_down, confidence

    def expert(self, i, inputs):
        banks, gu_words, down_words, fit, heldout, pooled, damp, prior_rows = inputs
        splits = banks.splits[i]
        blobs, baseline, teacher_gu, teacher_down, confidence = self.expert_weights(i, banks, gu_words, down_words)
        fit_x, fit_routes, _ = fit
        tokens, route = fit_routes[i]
        routed = fit_x[tokens]
        gu_factor = inverse_factor(routed, route, pooled, damp, prior_rows)
        hidden = self.rotate(gated_hidden(routed @ teacher_gu.T), 64)
        down_factor = inverse_factor(hidden, route, None, damp, prior_rows / 4)

        gates = teacher_gu.reshape(2, INTERMEDIATE, HIDDEN)
        scales = np.array([bank_scale(bank) for bank in (*gates, teacher_down)], dtype="<f4")
        gu_bits = np.concatenate([grouped_bits(split, INTERMEDIATE, HIDDEN, False) for split in splits[:2]])
        down_bits = grouped_bits(splits[2], HIDDEN, INTERMEDIATE, True)
        gu_scales = E4M3[None, :127] * np.repeat(scales[:2], INTERMEDIATE)[:, None]
        gu_fit = self.quantize(teacher_gu, gu_bits, gu_factor, gu_scales)
        down_scales = np.broadcast_to(E4M3[None, :127] * scales[2], (HIDDEN, 127)).copy()
        down_fit = self.quantize(teacher_down, down_bits, down_factor, down_scales)
        gate_fit, up_fit = tuple(zip(*(np.split(value, 2, axis=0) for value in gu_fit)))
        packed = tuple(pack_bank(part[1], part[2], int(split), side == 2)
                       for side, (part, split) in enumerate(zip((gate_fit, up_fit, down_fit), splits)))
        if [len(blob) for blob in packed] != [len(blob) for blob in blobs]:
            raise ValueError(f"Repacked expert {i} has different bank sizes")
        if i == 0:
            for side, (blob, split, scale, part) in enumerate(zip(packed, splits, scales, (gate_fit, up_fit, down_fit))):
                np.testing.assert_array_equal(unpack_bank(blob, split, scale, side == 2), part[0])
        candidate = gate_fit[0], up_fit[0], down_fit[0]
        metrics, held_tokens, held_output = expert_metrics(self, baseline, candidate, (*gates, teacher_down), heldout, i)
        return scales, packed, metrics, confidence, len(tokens), held_tokens, held_output

def bank_scale(weights):
    return np.float32(max(float(np.abs(weights).max()), 1e-15) / (4 * 448))

def energy(values):
    return float(np.vdot(values.ravel(), values.ravel()))

def expert_metrics(encoder, baseline, candidate, teacher, heldout, i):
    result = {name: tuple(energy(v) for v in (truth, orig - truth, new - truth))
              for name, truth, orig, new in zip(("gate_weights", "up_weights", "down_weights"),
                                                teacher, baseline, candidate)}
    activations, routes, _ = heldout
    tokens, route = routes[i]
    x = activations[tokens]
    outputs = []
    for gate, up, down in (teacher, baseline, candidate):
        gu = np.concatenate([gate, up])
        projection = x @ gu.T
        hidden = encoder.rotate(gated_hidden(projection), 64)
        outputs.append((projection * route[:, None], (hidden @ down.T) * route[:, None]))
    for j, label in enumerate(("gate_up_projection", "expert_output")):
        truth, orig, new = (out[j] for out in outputs)
        result[label] = tuple(energy(v) for v in (truth, orig - truth, new - truth))
    return result, tokens, np.stack([out[1] for out in outputs])
