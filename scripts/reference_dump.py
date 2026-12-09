# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "torch>=2.5",
#   "safetensors>=0.4",
#   "tokenizers>=0.20",
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""Generate a seeded tiny Qwen4-MoE checkpoint and PyTorch golden activation dump.

Usage:
    uv run scripts/reference_dump.py --model-dir target/tiny-qwen4 --dump-dir target/dumps/tiny
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer as HfTokenizer

MASK64 = (1 << 64) - 1

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
]

# Simple ASCII/English byte-level BPE merges so the tiny tokenizer exercises real merges.
SAMPLE_MERGES = [
    ("t", "h"),
    ("th", "e"),
    ("i", "n"),
    ("e", "r"),
    ("a", "n"),
    ("r", "e"),
    ("o", "n"),
    ("a", "t"),
    ("e", "n"),
    ("i", "o"),
    ("io", "n"),
    ("s", "t"),
    ("e", "s"),
    ("o", "r"),
    ("t", "e"),
    ("a", "r"),
    ("a", "l"),
    ("i", "t"),
    ("l", "l"),
    ("H", "e"),
    ("He", "ll"),
    ("Hell", "o"),
    ("I", "on"),
    ("E", "n"),
    ("En", "g"),
    ("Eng", "in"),
    ("Engin", "e"),
    ("s", "p"),
    ("sp", "ar"),
    ("spar", "s"),
    ("spars", "e"),
    ("at", "t"),
    ("att", "en"),
    ("atten", "t"),
    ("attent", "ion"),
    ("Ġ", "t"),
    ("Ġt", "h"),
    ("Ġth", "e"),
    ("Ġ", "a"),
    ("Ġ", "i"),
    ("Ġ", "f"),
    ("Ġf", "r"),
    ("Ġfr", "o"),
    ("Ġfro", "m"),
    ("Ġ", "I"),
    ("ĠI", "on"),
    ("Ġ", "s"),
    ("Ġs", "p"),
    ("Ġsp", "ar"),
    ("Ġspar", "s"),
    ("Ġspars", "e"),
    ("Ġ", "at"),
    ("Ġat", "t"),
    ("Ġatt", "en"),
    ("Ġatten", "t"),
    ("Ġattent", "ion"),
    ("Ġ", "E"),
    ("ĠE", "x"),
    ("ĠEx", "p"),
    ("ĠExp", "l"),
    ("ĠExpl", "a"),
    ("ĠExpla", "in"),
    ("Ġ", "b"),
    ("Ġb", "r"),
    ("Ġbr", "i"),
    ("Ġbri", "e"),
    ("Ġbrie", "f"),
    ("Ġbrief", "l"),
    ("Ġbriefl", "y"),
    ("s", "y"),
    ("sy", "st"),
    ("syst", "e"),
    ("syste", "m"),
    ("u", "s"),
    ("us", "er"),
    ("a", "s"),
    ("as", "s"),
    ("ass", "i"),
    ("assi", "st"),
    ("assist", "an"),
    ("assistan", "t"),
]

def bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_tiny_tokenizer(vocab_size: int) -> Tuple[dict, Dict[str, int], List[Tuple[str, str]]]:
    b2u = bytes_to_unicode()
    vocab: Dict[str, int] = {}
    for b in range(256):
        vocab[b2u[b]] = b

    merges: List[Tuple[str, str]] = []
    next_id = 256
    for left, right in SAMPLE_MERGES:
        merged = left + right
        if left in vocab and right in vocab and merged not in vocab and next_id < vocab_size - len(SPECIAL_TOKENS):
            vocab[merged] = next_id
            merges.append((left, right))
            next_id += 1

    # Reserve stable high IDs for special tokens, padding intermediate unused slots.
    special_start = vocab_size - len(SPECIAL_TOKENS)
    for idx in range(next_id, special_start):
        vocab[f"<|unused_{idx}|>"] = idx

    added_tokens = []
    for offset, tok in enumerate(SPECIAL_TOKENS):
        tid = special_start + offset
        vocab[tok] = tid
        added_tokens.append(
            {
                "id": tid,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )

    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [f"{a} {b}" for a, b in merges],
        },
    }
    return tokenizer_json, vocab, merges


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def ple_row_id(t0: int, t1: int, t2: int, row_idx: int, num_entries: int) -> int:
    h = splitmix64(t0 & MASK64)
    h = splitmix64(h ^ (((t1 & MASK64) + 0x517CC1B727220A95) & MASK64))
    h = splitmix64(h ^ (((t2 & MASK64) + 0x94D049BB133111EB) & MASK64))
    h = splitmix64(h ^ (row_idx & MASK64))
    return h % num_entries


def build_config(preset: str, official_keys: bool) -> dict:
    vocab_size = 512 if preset == "tiny" else 4096
    eos_ids = [vocab_size - 1, vocab_size - 3]  # <|im_end|>, <|endoftext|>
    if preset == "wide":
        tc = {
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "vocab_size": vocab_size,
            "max_position_embeddings": 32768,
            "full_attention_interval": 4,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "eos_token_id": eos_ids,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "num_experts": 16,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "ple_layer": 2,
            "ple_num_entries": 2048,
            "ple_dim": 2048,
            "mtp_num_hidden_layers": 1,
        }
        hc_count, hc_lowrank = 4, 256
        idx_heads, idx_dim, idx_blk, idx_topk = 4, 128, 4, 16
        ple_rows = 16
    else:
        tc = {
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "vocab_size": vocab_size,
            "max_position_embeddings": 4096,
            "full_attention_interval": 4,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "eos_token_id": eos_ids,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "partial_rotary_factor": 0.25,
            "num_experts": 16,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "ple_layer": 2,
            "ple_num_entries": 1024,
            "ple_dim": 64,
            "mtp_num_hidden_layers": 1,
        }
        hc_count, hc_lowrank = 4, 16
        idx_heads, idx_dim, idx_blk, idx_topk = 2, 16, 4, 2
        ple_rows = 16

    if official_keys:
        tc["hc_count"] = hc_count
        tc["hc_lowrank"] = hc_lowrank
        tc["indexer_n_heads"] = idx_heads
        tc["indexer_head_dim"] = idx_dim
        tc["indexer_compress_ratio"] = idx_blk
        tc["indexer_budget"] = idx_blk * idx_topk
        tc["heads_per_ngram"] = ple_rows
    else:
        tc["hyper_branches"] = hc_count
        tc["hyper_rank"] = hc_lowrank
        tc["index_n_heads"] = idx_heads
        tc["index_head_dim"] = idx_dim
        tc["index_block_size"] = idx_blk
        tc["index_topk_blocks"] = idx_topk
        tc["ple_rows_per_token"] = ple_rows

    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": tc,
    }


def quantize_fp8_block128(weight: torch.Tensor, block: int = 128) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix to float8_e4m3fn + per-128x128 FP32 weight_scale_inv."""
    wf = weight.float()
    rows, cols = wf.shape
    sr = (rows + block - 1) // block
    sc = (cols + block - 1) // block
    scales = torch.empty((sr, sc), dtype=torch.float32)
    q = torch.empty((rows, cols), dtype=torch.float8_e4m3fn)
    deq = torch.empty((rows, cols), dtype=torch.float32)
    for r in range(sr):
        r0, r1 = r * block, min((r + 1) * block, rows)
        for c in range(sc):
            c0, c1 = c * block, min((c + 1) * block, cols)
            tile = wf[r0:r1, c0:c1]
            amax = float(tile.abs().max().item())
            scale_inv = max(amax / 448.0, 1e-12)
            scales[r, c] = scale_inv
            tile_q = torch.clamp(tile / scale_inv, -448.0, 448.0).to(torch.float8_e4m3fn)
            q[r0:r1, c0:c1] = tile_q
            deq[r0:r1, c0:c1] = tile_q.float() * scale_inv
    return q, scales, deq


def apply_fp8_format(
    cfg: dict, weights: Dict[str, torch.Tensor]
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Returns (saved_fp8_tensors, dequantized_bf16_reference_weights)."""
    cfg["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "activation_scheme": "dynamic",
    }
    saved: Dict[str, torch.Tensor] = {}
    ref_bf16: Dict[str, torch.Tensor] = {}
    for name, tensor in weights.items():
        # Quantize 2D linear projections + PLE table; keep embed_tokens, conv1d, norms, and F32 params as-is.
        is_quantizable = (
            tensor.ndim == 2
            and tensor.dtype == torch.bfloat16
            and not name.endswith("embed_tokens.weight")
            and not name.endswith("conv1d.weight")
        )
        if is_quantizable:
            q, scales, deq = quantize_fp8_block128(tensor, 128)
            saved[name] = q
            saved[f"{name}_scale_inv"] = scales
            ref_bf16[name] = deq
        else:
            saved[name] = tensor
            ref_bf16[name] = tensor
    return saved, ref_bf16


def make_bf16(gen: torch.Generator, shape: Tuple[int, ...], scale: float) -> torch.Tensor:
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)


def make_norm(gen: torch.Generator, dim: int) -> torch.Tensor:
    return (1.0 + 0.1 * torch.randn((dim,), generator=gen, dtype=torch.float32)).to(torch.bfloat16)


FP4_E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def fp4_quantize_nibble(vals: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP32 values into OCP FP4 E2M1 codes [0..15] and return (codes_uint8, deq_fp32)."""
    signs = (vals < 0).to(torch.uint8) << 3
    a = vals.abs()
    codes = torch.zeros_like(a, dtype=torch.uint8)
    codes = torch.where(a >= 0.25, torch.full_like(codes, 1), codes)
    codes = torch.where(a >= 0.75, torch.full_like(codes, 2), codes)
    codes = torch.where(a >= 1.25, torch.full_like(codes, 3), codes)
    codes = torch.where(a >= 1.75, torch.full_like(codes, 4), codes)
    codes = torch.where(a >= 2.50, torch.full_like(codes, 5), codes)
    codes = torch.where(a >= 3.50, torch.full_like(codes, 6), codes)
    codes = torch.where(a >= 5.00, torch.full_like(codes, 7), codes)
    nibs = signs | codes
    deq = FP4_E2M1_LEVELS[codes.long()] * torch.where(vals < 0, -1.0, 1.0)
    return nibs, deq


def quantize_nvfp4(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix to packed NVFP4 E2M1 + per-16 FP8 E4M3 scale + FP32 scale_2."""
    wf = weight.float()
    rows, cols = wf.shape
    assert cols % 16 == 0, f"NVFP4 requires cols divisible by 16 (got {cols})"
    global_amax = float(wf.abs().max().item())
    # Keep per-16 FP8 scales well inside E4M3 normal range.
    scale_2 = max(global_amax / (6.0 * 16.0), 1e-6)
    w_scaled = wf / scale_2

    groups = cols // 16
    w_g = w_scaled.reshape(rows, groups, 16)
    g_amax = w_g.abs().amax(dim=-1)
    g_scale_f32 = torch.clamp(g_amax / 6.0, min=1e-4, max=448.0)
    g_scale_fp8 = g_scale_f32.to(torch.float8_e4m3fn)
    g_scale_deq = g_scale_fp8.float().clamp(min=1e-6)

    nibs, deq_norm = fp4_quantize_nibble(w_g / g_scale_deq.unsqueeze(-1))
    nibs_flat = nibs.reshape(rows, cols)
    packed = (nibs_flat[:, 0::2] | (nibs_flat[:, 1::2] << 4)).contiguous()
    deq = (deq_norm * g_scale_deq.unsqueeze(-1) * scale_2).reshape(rows, cols).float()
    scale_2_tensor = torch.tensor([scale_2], dtype=torch.float32)
    return packed, g_scale_fp8.contiguous(), scale_2_tensor, deq


def apply_nvfp4_format(
    cfg: dict, weights: Dict[str, torch.Tensor]
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Quantizes 2D linear matrices (cols % 16 == 0) to NVFP4 and PLE table to FP8."""
    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
    }
    saved: Dict[str, torch.Tensor] = {}
    ref_bf16: Dict[str, torch.Tensor] = {}
    for name, tensor in weights.items():
        if name.endswith("engram.table.weight"):
            q, scales, deq = quantize_fp8_block128(tensor, 128)
            saved[name] = q
            saved[f"{name}_scale_inv"] = scales
            ref_bf16[name] = deq
            continue
        is_quantizable = (
            tensor.ndim == 2
            and tensor.dtype == torch.bfloat16
            and not name.endswith("embed_tokens.weight")
            and not name.endswith("conv1d.weight")
            and tensor.shape[1] % 16 == 0
        )
        if is_quantizable:
            packed, sc, sc2, deq = quantize_nvfp4(tensor)
            saved[name] = packed
            saved[f"{name}_scale"] = sc
            saved[f"{name}_scale_2"] = sc2
            ref_bf16[name] = deq
        else:
            saved[name] = tensor
            ref_bf16[name] = tensor
    return saved, ref_bf16


def quantize_awq_int4(weight: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix to group-128 unsigned INT4 (`qweight`, FP16 `scales`, U8 `qzeros`)."""
    wf = weight.float()
    rows, cols = wf.shape
    groups = (cols + group_size - 1) // group_size
    k_words = (cols + 7) // 8
    qweight = torch.zeros((rows, k_words), dtype=torch.int32)
    scales = torch.empty((rows, groups), dtype=torch.float16)
    qzeros = torch.empty((rows, groups), dtype=torch.uint8)
    deq = torch.empty((rows, cols), dtype=torch.float32)

    for g in range(groups):
        c0 = g * group_size
        c1 = min(c0 + group_size, cols)
        tile = wf[:, c0:c1]
        tmin = tile.amin(dim=-1)
        tmax = tile.amax(dim=-1)
        sc = torch.clamp((tmax - tmin) / 15.0, min=1e-6).to(torch.float16)
        sc_f = sc.float()
        zp = torch.clamp(torch.round(-tmin / sc_f), 0.0, 15.0).to(torch.uint8)
        q = torch.clamp(torch.round(tile / sc_f.unsqueeze(-1) + zp.float().unsqueeze(-1)), 0.0, 15.0).to(torch.int32)
        scales[:, g] = sc
        qzeros[:, g] = zp
        deq[:, c0:c1] = (q.float() - zp.float().unsqueeze(-1)) * sc_f.unsqueeze(-1)
        for c in range(c0, c1):
            w_idx = c >> 3
            shift = 4 * (c & 7)
            qweight[:, w_idx] |= (q[:, c - c0] & 0xF) << shift
    return qweight.contiguous(), scales.contiguous(), qzeros.contiguous(), deq


def apply_awq_format(
    cfg: dict, weights: Dict[str, torch.Tensor]
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    cfg["quantization_config"] = {
        "quant_method": "awq",
        "bits": 4,
        "group_size": 128,
    }
    saved: Dict[str, torch.Tensor] = {}
    ref_bf16: Dict[str, torch.Tensor] = {}
    for name, tensor in weights.items():
        is_quantizable = (
            tensor.ndim == 2
            and tensor.dtype == torch.bfloat16
            and name.endswith(".weight")
            and not name.endswith("embed_tokens.weight")
            and not name.endswith("engram.table.weight")
            and not name.endswith("conv1d.weight")
            and tensor.shape[1] % 8 == 0
        )
        if is_quantizable:
            base = name[: -len(".weight")]
            qw, sc, zp, deq = quantize_awq_int4(tensor, 128)
            saved[f"{base}.qweight"] = qw
            saved[f"{base}.scales"] = sc
            saved[f"{base}.qzeros"] = zp
            ref_bf16[name] = deq
        else:
            saved[name] = tensor
            ref_bf16[name] = tensor
    return saved, ref_bf16


def fake_quant_kv(x: torch.Tensor, kv_mode: str) -> torch.Tensor:
    """Simulates quantized QSA KV cache round-trip (`bf16`, `fp8`, or `nvfp4`) on `[kvh, hd]`."""
    if kv_mode == "bf16":
        return x.float()
    xf = x.float()
    if kv_mode == "fp8":
        amax = xf.abs().amax(dim=-1, keepdim=True)
        scale = torch.clamp(amax / 448.0, min=1e-12)
        q = torch.clamp(xf / scale, -448.0, 448.0).to(torch.float8_e4m3fn)
        return q.float() * scale
    # nvfp4: per-16 FP8 E4M3 scale + E2M1 nibble
    kvh, hd = xf.shape
    groups = hd // 16
    xg = xf.reshape(kvh, groups, 16)
    g_amax = xg.abs().amax(dim=-1)
    g_sc = torch.clamp(g_amax / 6.0, min=1e-5, max=448.0).to(torch.float8_e4m3fn).float().clamp(min=1e-6)
    _, deq = fp4_quantize_nibble(xg / g_sc.unsqueeze(-1))
    return (deq * g_sc.unsqueeze(-1)).reshape(kvh, hd)


def resolve_tc_fields(tc: dict) -> dict:
    out = dict(tc)
    out.setdefault("hyper_branches", tc.get("hc_count", 4))
    out.setdefault("hyper_rank", tc.get("hc_lowrank", 256))
    out.setdefault("index_n_heads", tc.get("indexer_n_heads", 4))
    out.setdefault("index_head_dim", tc.get("indexer_head_dim", 128))
    out.setdefault("index_block_size", tc.get("indexer_compress_ratio", 4))
    if "index_topk_blocks" not in out:
        out["index_topk_blocks"] = tc.get("indexer_budget", 512 * out["index_block_size"]) // out["index_block_size"]
    out.setdefault("ple_rows_per_token", tc.get("heads_per_ngram", 16))
    return out


def build_weights(cfg: dict, seed: int) -> Dict[str, torch.Tensor]:
    tc = resolve_tc_fields(cfg["text_config"])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    h = tc["hidden_size"]
    s_in = math.sqrt(64.0 / float(h))
    b = tc["hyper_branches"]
    r = tc["hyper_rank"]
    v = tc["vocab_size"]
    n_layers = tc["num_hidden_layers"]
    interval = tc["full_attention_interval"]

    w: Dict[str, torch.Tensor] = {}
    w["model.embed_tokens.weight"] = make_bf16(gen, (v, h), 0.15)
    w["model.engram.table.weight"] = make_bf16(gen, (tc["ple_num_entries"], tc["ple_dim"]), 0.1)

    for i in range(n_layers):
        p = f"model.layers.{i}"
        is_attn = (i + 1) % interval == 0

        # Mixer HyperConnections + norm
        w[f"{p}.input_layernorm.weight"] = make_norm(gen, h)
        w[f"{p}.mixer_hc.in_down.weight"] = make_bf16(gen, (r, b * h), 0.1 * s_in)
        w[f"{p}.mixer_hc.in_up.weight"] = make_bf16(gen, (b, r), 0.1 * s_in)
        w[f"{p}.mixer_hc.out_down.weight"] = make_bf16(gen, (r, h), 0.1 * s_in)
        w[f"{p}.mixer_hc.out_up.weight"] = make_bf16(gen, (b, r), 0.1 * s_in)

        if is_attn:
            qh = tc["num_attention_heads"]
            kvh = tc["num_key_value_heads"]
            hd = tc["head_dim"]
            ih = tc["index_n_heads"]
            idim = tc["index_head_dim"]
            w[f"{p}.self_attn.q_proj.weight"] = make_bf16(gen, (qh * hd, h), 0.12 * s_in)
            w[f"{p}.self_attn.k_proj.weight"] = make_bf16(gen, (kvh * hd, h), 0.12 * s_in)
            w[f"{p}.self_attn.v_proj.weight"] = make_bf16(gen, (kvh * hd, h), 0.12 * s_in)
            w[f"{p}.self_attn.q_norm.weight"] = make_norm(gen, hd)
            w[f"{p}.self_attn.k_norm.weight"] = make_norm(gen, hd)
            w[f"{p}.self_attn.index_q_proj.weight"] = make_bf16(gen, (ih * idim, h), 0.12 * s_in)
            w[f"{p}.self_attn.index_k_proj.weight"] = make_bf16(gen, (idim, h), 0.12 * s_in)
            w[f"{p}.self_attn.index_head_weights"] = (
                0.5 + 0.2 * torch.rand((ih,), generator=gen, dtype=torch.float32)
            )
            w[f"{p}.self_attn.o_proj.weight"] = make_bf16(gen, (h, qh * hd), 0.06 * s_in)
        else:
            qkh = tc["linear_num_key_heads"]
            vh = tc["linear_num_value_heads"]
            hd = tc["linear_key_head_dim"]
            ck = tc["linear_conv_kernel_dim"]
            qkv_dim = (2 * qkh + vh) * hd
            v_dim = vh * hd
            w[f"{p}.linear_attn.in_proj_qkv.weight"] = make_bf16(gen, (qkv_dim, h), 0.12 * s_in)
            w[f"{p}.linear_attn.in_proj_z.weight"] = make_bf16(gen, (v_dim, h), 0.12 * s_in)
            w[f"{p}.linear_attn.in_proj_ab.weight"] = make_bf16(gen, (2 * vh, h), 0.12 * s_in)
            w[f"{p}.linear_attn.conv1d.weight"] = make_bf16(gen, (qkv_dim, ck), 0.25)
            w[f"{p}.linear_attn.A_log"] = (
                -1.5 + 0.5 * torch.randn((vh,), generator=gen, dtype=torch.float32)
            )
            w[f"{p}.linear_attn.dt_bias"] = (
                -0.5 + 0.2 * torch.randn((vh,), generator=gen, dtype=torch.float32)
            )
            w[f"{p}.linear_attn.norm.weight"] = make_norm(gen, hd)
            w[f"{p}.linear_attn.out_proj.weight"] = make_bf16(gen, (h, v_dim), 0.06 * s_in)
        if i == tc["ple_layer"]:
            w[f"{p}.ple_proj.weight"] = make_bf16(gen, (h, tc["ple_dim"]), 0.05 * s_in)

        # FFN HyperConnections + norm
        w[f"{p}.post_attention_layernorm.weight"] = make_norm(gen, h)
        w[f"{p}.ffn_hc.in_down.weight"] = make_bf16(gen, (r, b * h), 0.1 * s_in)
        w[f"{p}.ffn_hc.in_up.weight"] = make_bf16(gen, (b, r), 0.1 * s_in)
        w[f"{p}.ffn_hc.out_down.weight"] = make_bf16(gen, (r, h), 0.1 * s_in)
        w[f"{p}.ffn_hc.out_up.weight"] = make_bf16(gen, (b, r), 0.1 * s_in)

        # MoE router + routed experts + shared expert
        n_exp = tc["num_experts"]
        inter = tc["moe_intermediate_size"]
        s_inter = tc["shared_expert_intermediate_size"]
        w[f"{p}.mlp.gate.weight"] = make_bf16(gen, (n_exp, h), 0.5 * s_in)
        for e in range(n_exp):
            w[f"{p}.mlp.experts.{e}.gate_up_proj.weight"] = make_bf16(gen, (2 * inter, h), 0.12 * s_in)
            w[f"{p}.mlp.experts.{e}.down_proj.weight"] = make_bf16(gen, (h, inter), 0.06 * s_in)
        if s_inter > 0:
            w[f"{p}.mlp.shared_expert.gate_up_proj.weight"] = make_bf16(gen, (2 * s_inter, h), 0.12 * s_in)
            w[f"{p}.mlp.shared_expert.down_proj.weight"] = make_bf16(gen, (h, s_inter), 0.06 * s_in)
            w[f"{p}.mlp.shared_expert_gate.weight"] = make_bf16(gen, (1, h), 0.15 * s_in)

    w["model.norm.weight"] = make_norm(gen, h)
    w["lm_head.weight"] = make_bf16(gen, (v, h), 0.15 * s_in)
    return w


def linear_bf16(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # FP32 accumulation, BF16 result, matching cuBLASLt CUBLAS_COMPUTE_32F with CUDA_R_16BF.
    return torch.matmul(x.float(), weight.float().t()).to(torch.bfloat16)


def rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(torch.bfloat16)


def apply_partial_rope(x: torch.Tensor, positions: List[int], rope_dim: int, theta: float) -> torch.Tensor:
    # x: [T, heads, head_dim]
    out = x.float().clone()
    half = rope_dim // 2
    freqs = torch.tensor(
        [1.0 / (theta ** (2.0 * j / rope_dim)) for j in range(half)],
        dtype=torch.float32,
    )
    for t, pos in enumerate(positions):
        angles = pos * freqs
        cos = torch.cos(angles).unsqueeze(0)
        sin = torch.sin(angles).unsqueeze(0)
        x1 = out[t, :, :half].clone()
        x2 = out[t, :, half:rope_dim].clone()
        out[t, :, :half] = x1 * cos - x2 * sin
        out[t, :, half:rope_dim] = x1 * sin + x2 * cos
    return out.to(torch.bfloat16)


class ReferenceState:
    def __init__(self, tc: dict):
        self.tc = tc
        self.n_layers = tc["num_hidden_layers"]
        self.interval = tc["full_attention_interval"]
        self.token_history: List[int] = []
        self.gdn_conv: Dict[int, torch.Tensor] = {}
        self.gdn_state: Dict[int, torch.Tensor] = {}
        self.qsa_k: Dict[int, List[torch.Tensor]] = {}
        self.qsa_v: Dict[int, List[torch.Tensor]] = {}
        self.qsa_idx_k: Dict[int, List[torch.Tensor]] = {}

        qkh = tc["linear_num_key_heads"]
        vh = tc["linear_num_value_heads"]
        hd = tc["linear_key_head_dim"]
        ck = tc["linear_conv_kernel_dim"]
        qkv_dim = (2 * qkh + vh) * hd

        for i in range(self.n_layers):
            if (i + 1) % self.interval == 0:
                self.qsa_k[i] = []
                self.qsa_v[i] = []
                self.qsa_idx_k[i] = []
            else:
                self.gdn_conv[i] = torch.zeros((qkv_dim, ck - 1), dtype=torch.bfloat16)
                self.gdn_state[i] = torch.zeros((vh, hd, hd), dtype=torch.float32)


def hyperconn_in(
    stream: torch.Tensor,
    norm_w: torch.Tensor,
    in_down: torch.Tensor,
    in_up: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    # stream: [T, B, H]
    t, b, h = stream.shape
    flat = stream.reshape(t, b * h)
    hid = F.silu(linear_bf16(flat, in_down).float()).to(torch.bfloat16)
    alpha = torch.softmax(linear_bf16(hid, in_up).float(), dim=-1)  # [T, B]
    mixed = (stream.float() * alpha.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    return rmsnorm_bf16(mixed, norm_w, eps)


def hyperconn_out(
    stream: torch.Tensor,
    y: torch.Tensor,
    out_down: torch.Tensor,
    out_up: torch.Tensor,
) -> torch.Tensor:
    # stream: [T, B, H], y: [T, H]
    hid = F.silu(linear_bf16(y, out_down).float()).to(torch.bfloat16)
    beta = 2.0 * torch.sigmoid(linear_bf16(hid, out_up).float())  # [T, B]
    return (stream.float() + beta.unsqueeze(-1) * y.float().unsqueeze(1)).to(torch.bfloat16)


def forward_step(
    tokens: List[int],
    w: Dict[str, torch.Tensor],
    tc: dict,
    state: ReferenceState,
    capture: bool,
    kv_mode: str = "bf16",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    eps = tc["rms_norm_eps"]
    h = tc["hidden_size"]
    b = tc["hyper_branches"]
    n_layers = tc["num_hidden_layers"]
    interval = tc["full_attention_interval"]
    start_pos = len(state.token_history)
    state.token_history.extend(tokens)
    t_len = len(tokens)
    positions = list(range(start_pos, start_pos + t_len))

    dumps: Dict[str, torch.Tensor] = {}

    embed_table = w["model.embed_tokens.weight"]
    embed = embed_table[torch.tensor(tokens, dtype=torch.long)]  # [T, H] BF16
    if capture:
        dumps["embed"] = embed.float().clone()

    stream = embed.unsqueeze(1).expand(t_len, b, h).clone()  # [T, B, H]

    for i in range(n_layers):
        p = f"model.layers.{i}"
        is_attn = (i + 1) % interval == 0

        x_in = hyperconn_in(
            stream,
            w[f"{p}.input_layernorm.weight"],
            w[f"{p}.mixer_hc.in_down.weight"],
            w[f"{p}.mixer_hc.in_up.weight"],
            eps,
        )

        if is_attn:
            qh = tc["num_attention_heads"]
            kvh = tc["num_key_value_heads"]
            hd = tc["head_dim"]
            rope_dim = int(hd * tc["partial_rotary_factor"])
            ih = tc["index_n_heads"]
            idim = tc["index_head_dim"]
            blk_sz = tc["index_block_size"]
            max_blks = tc["index_topk_blocks"]

            q = linear_bf16(x_in, w[f"{p}.self_attn.q_proj.weight"]).reshape(t_len, qh, hd)
            k = linear_bf16(x_in, w[f"{p}.self_attn.k_proj.weight"]).reshape(t_len, kvh, hd)
            v_proj = linear_bf16(x_in, w[f"{p}.self_attn.v_proj.weight"]).reshape(t_len, kvh, hd)
            q = rmsnorm_bf16(q, w[f"{p}.self_attn.q_norm.weight"], eps)
            k = rmsnorm_bf16(k, w[f"{p}.self_attn.k_norm.weight"], eps)
            q = apply_partial_rope(q, positions, rope_dim, tc["rope_theta"])
            k = apply_partial_rope(k, positions, rope_dim, tc["rope_theta"])

            idx_q = linear_bf16(x_in, w[f"{p}.self_attn.index_q_proj.weight"]).reshape(t_len, ih, idim)
            idx_k = linear_bf16(x_in, w[f"{p}.self_attn.index_k_proj.weight"])  # [T, idim]
            idx_w = w[f"{p}.self_attn.index_head_weights"].float()  # [ih]

            for step in range(t_len):
                state.qsa_k[i].append(fake_quant_kv(k[step], kv_mode))
                state.qsa_v[i].append(fake_quant_kv(v_proj[step], kv_mode))
                state.qsa_idx_k[i].append(idx_k[step])

            all_k = torch.stack(state.qsa_k[i], dim=0).float()  # [S, kvh, hd]
            all_v = torch.stack(state.qsa_v[i], dim=0).float()  # [S, kvh, hd]
            all_idx_k = torch.stack(state.qsa_idx_k[i], dim=0).float()  # [S, idim]

            attn_out = torch.zeros((t_len, qh, hd), dtype=torch.bfloat16)
            kv_group = qh // kvh
            scale = 1.0 / math.sqrt(hd)

            for step, pos in enumerate(positions):
                seq_len = pos + 1
                num_blocks = (seq_len + blk_sz - 1) // blk_sz
                if num_blocks <= max_blks:
                    selected_blocks = list(range(num_blocks))
                else:
                    # Indexer score(pos, s) = sum_h w_h * relu(idx_q[step, h] . all_idx_k[s])
                    dots = torch.matmul(idx_q[step].float(), all_idx_k[:seq_len].t())  # [ih, seq_len]
                    tok_scores = (F.relu(dots) * idx_w.unsqueeze(-1)).sum(dim=0)  # [seq_len]
                    last_blk = num_blocks - 1
                    prior_scores = []
                    for blk in range(last_blk):
                        s0 = blk * blk_sz
                        s1 = min(s0 + blk_sz, seq_len)
                        prior_scores.append((float(tok_scores[s0:s1].max().item()), -blk, blk))
                    prior_scores.sort(reverse=True)
                    keep = [blk for _, _, blk in prior_scores[: max_blks - 1]]
                    keep.append(last_blk)
                    keep.sort()
                    selected_blocks = keep

                sel_positions: List[int] = []
                for blk in selected_blocks:
                    s0 = blk * blk_sz
                    s1 = min(s0 + blk_sz, seq_len)
                    sel_positions.extend(range(s0, s1))
                sel_idx = torch.tensor(sel_positions, dtype=torch.long)

                for head in range(qh):
                    kvh_idx = head // kv_group
                    qh_vec = q[step, head].float()  # [hd]
                    kh_mat = all_k[sel_idx, kvh_idx]  # [M, hd]
                    vh_mat = all_v[sel_idx, kvh_idx]  # [M, hd]
                    scores = torch.matmul(kh_mat, qh_vec) * scale
                    probs = torch.softmax(scores, dim=0)
                    attn_out[step, head] = torch.matmul(probs, vh_mat).to(torch.bfloat16)

            mixer_out = linear_bf16(attn_out.reshape(t_len, qh * hd), w[f"{p}.self_attn.o_proj.weight"])
        else:
            qkh = tc["linear_num_key_heads"]
            vh = tc["linear_num_value_heads"]
            hd = tc["linear_key_head_dim"]
            ck = tc["linear_conv_kernel_dim"]
            qk_dim = qkh * hd
            v_dim = vh * hd
            qkv_dim = 2 * qk_dim + v_dim
            v_per_qk = vh // qkh

            qkv_raw = linear_bf16(x_in, w[f"{p}.linear_attn.in_proj_qkv.weight"])  # [T, qkv_dim]
            z_raw = linear_bf16(x_in, w[f"{p}.linear_attn.in_proj_z.weight"]).reshape(t_len, vh, hd)
            ab_raw = linear_bf16(x_in, w[f"{p}.linear_attn.in_proj_ab.weight"]).float()  # [T, 2*vh]
            conv_w = w[f"{p}.linear_attn.conv1d.weight"].float()  # [qkv_dim, ck]
            a_log = w[f"{p}.linear_attn.A_log"].float()  # [vh]
            dt_bias = w[f"{p}.linear_attn.dt_bias"].float()  # [vh]
            gnorm_w = w[f"{p}.linear_attn.norm.weight"]

            conv_tail = state.gdn_conv[i]  # [qkv_dim, ck-1] BF16
            rec_s = state.gdn_state[i]  # [vh, hd, hd] F32
            q_scale = 1.0 / math.sqrt(hd)
            gdn_out = torch.zeros((t_len, vh, hd), dtype=torch.bfloat16)

            for step in range(t_len):
                x_step = qkv_raw[step]  # [qkv_dim] BF16
                window = torch.cat([conv_tail, x_step.unsqueeze(1)], dim=1).float()  # [qkv_dim, ck]
                conv_y = F.silu((window * conv_w).sum(dim=1)).to(torch.bfloat16)
                conv_tail = window[:, 1:].to(torch.bfloat16)

                q_vec = conv_y[:qk_dim].reshape(qkh, hd).float()
                k_vec = conv_y[qk_dim : 2 * qk_dim].reshape(qkh, hd).float()
                v_vec = conv_y[2 * qk_dim :].reshape(vh, hd).float()

                # L2 norm on Q and K per head
                q_vec = q_vec * torch.rsqrt(q_vec.pow(2).sum(dim=-1, keepdim=True) + eps) * q_scale
                k_vec = k_vec * torch.rsqrt(k_vec.pow(2).sum(dim=-1, keepdim=True) + eps)

                a_raw = ab_raw[step, :vh]
                b_raw = ab_raw[step, vh:]
                alpha = torch.exp(-torch.exp(a_log) * F.softplus(a_raw + dt_bias))  # [vh]
                beta = torch.sigmoid(b_raw)  # [vh]

                for head in range(vh):
                    qkh_idx = head // v_per_qk
                    qh_v = q_vec[qkh_idx]  # [hd]
                    kh_v = k_vec[qkh_idx]  # [hd]
                    vh_v = v_vec[head]  # [hd]

                    s_dec = alpha[head] * rec_s[head]  # [hd, hd]
                    v_pred = torch.matmul(s_dec, kh_v)  # [hd]
                    rec_s[head] = s_dec + beta[head] * torch.outer(vh_v - v_pred, kh_v)
                    o_h = torch.matmul(rec_s[head], qh_v).to(torch.bfloat16)
                    o_norm = rmsnorm_bf16(o_h, gnorm_w, eps).float() * F.silu(z_raw[step, head].float())
                    gdn_out[step, head] = o_norm.to(torch.bfloat16)

            state.gdn_conv[i] = conv_tail
            mixer_out = linear_bf16(gdn_out.reshape(t_len, v_dim), w[f"{p}.linear_attn.out_proj.weight"])

        if i == tc["ple_layer"] and tc["ple_num_entries"] > 0:
            ple_table = w["model.engram.table.weight"]
            ple_rows = tc["ple_rows_per_token"]
            ple_entries = tc["ple_num_entries"]
            gathered = torch.zeros((t_len, tc["ple_dim"]), dtype=torch.bfloat16)
            for step, pos in enumerate(positions):
                t0 = state.token_history[pos - 2] if pos >= 2 else 0
                t1 = state.token_history[pos - 1] if pos >= 1 else 0
                t2 = state.token_history[pos]
                acc = torch.zeros((tc["ple_dim"],), dtype=torch.float32)
                for r_idx in range(ple_rows):
                    rid = ple_row_id(t0, t1, t2, r_idx, ple_entries)
                    acc += ple_table[rid].float()
                gathered[step] = (acc / float(ple_rows)).to(torch.bfloat16)
            ple_delta = linear_bf16(gathered, w[f"{p}.ple_proj.weight"])
            mixer_out = (mixer_out.float() + ple_delta.float()).to(torch.bfloat16)

        if capture:
            dumps[f"layers.{i}.mixer_out"] = mixer_out.float().clone()

        stream = hyperconn_out(
            stream,
            mixer_out,
            w[f"{p}.mixer_hc.out_down.weight"],
            w[f"{p}.mixer_hc.out_up.weight"],
        )

        # MoE FFN
        x_ffn = hyperconn_in(
            stream,
            w[f"{p}.post_attention_layernorm.weight"],
            w[f"{p}.ffn_hc.in_down.weight"],
            w[f"{p}.ffn_hc.in_up.weight"],
            eps,
        )

        router_logits = linear_bf16(x_ffn, w[f"{p}.mlp.gate.weight"]).float()
        router_probs = torch.softmax(router_logits, dim=-1)
        topk = tc["num_experts_per_tok"]
        ffn_out = torch.zeros((t_len, h), dtype=torch.float32)

        for step in range(t_len):
            probs_row = router_probs[step]
            ranked = sorted(
                [(float(probs_row[e].item()), -e, e) for e in range(tc["num_experts"])],
                reverse=True,
            )[:topk]
            w_sum = sum(val for val, _, _ in ranked)
            x_tok = x_ffn[step : step + 1]
            for val, _, e_idx in ranked:
                gu = linear_bf16(x_tok, w[f"{p}.mlp.experts.{e_idx}.gate_up_proj.weight"])
                gate, up = gu.chunk(2, dim=-1)
                act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
                out_e = linear_bf16(act, w[f"{p}.mlp.experts.{e_idx}.down_proj.weight"]).float()
                ffn_out[step] += (val / w_sum) * out_e[0]

        if tc["shared_expert_intermediate_size"] > 0:
            s_gu = linear_bf16(x_ffn, w[f"{p}.mlp.shared_expert.gate_up_proj.weight"])
            s_gate, s_up = s_gu.chunk(2, dim=-1)
            s_act = (F.silu(s_gate.float()) * s_up.float()).to(torch.bfloat16)
            s_out = linear_bf16(s_act, w[f"{p}.mlp.shared_expert.down_proj.weight"]).float()
            s_scale = torch.sigmoid(linear_bf16(x_ffn, w[f"{p}.mlp.shared_expert_gate.weight"]).float())
            ffn_out = ffn_out + s_scale * s_out

        ffn_bf16 = ffn_out.to(torch.bfloat16)
        stream = hyperconn_out(
            stream,
            ffn_bf16,
            w[f"{p}.ffn_hc.out_down.weight"],
            w[f"{p}.ffn_hc.out_up.weight"],
        )

        if capture:
            dumps[f"layers.{i}.output"] = stream.float().mean(dim=1).to(torch.bfloat16).float().clone()

    collapsed = stream.float().mean(dim=1).to(torch.bfloat16)
    final_norm = rmsnorm_bf16(collapsed, w["model.norm.weight"], eps)
    logits = linear_bf16(final_norm, w["lm_head.weight"])
    if capture:
        dumps["final_norm"] = final_norm.float().clone()
        dumps["logits"] = logits.float().clone()
    return logits, dumps


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synthetic Qwen4 checkpoint and golden activation dump.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Output directory for synthetic checkpoint")
    parser.add_argument("--dump-dir", type=Path, required=True, help="Output directory for reference dump")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--preset", choices=["tiny", "wide"], default="tiny")
    parser.add_argument("--format", choices=["bf16", "fp8", "nvfp4", "awq"], default="bf16")
    parser.add_argument(
        "--official-keys",
        action="store_true",
        help="Emit official Qwen4 config aliases and model.language_model.* tensor prefix",
    )
    parser.add_argument(
        "--with-mtp",
        action="store_true",
        help="Include native Qwen4 MTP head weights (`mtp.*`) for M5 speculative decoding",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Hello from Ion-Engine!  Don't skip sparse attention.",
    )
    parser.add_argument("--greedy-steps", type=int, default=8)
    args = parser.parse_args()

    cfg = build_config(args.preset, args.official_keys)
    tc = resolve_tc_fields(cfg["text_config"])
    tokenizer_json, _, _ = build_tiny_tokenizer(tc["vocab_size"])
    base_weights = build_weights(cfg, args.seed)
    if args.with_mtp:
        cfg["text_config"]["num_nextn_predict_layers"] = 1
        h = tc["hidden_size"]
        s_in = math.sqrt(64.0 / float(h))
        mtp_gen = torch.Generator(device="cpu").manual_seed(args.seed + 999)
        base_weights["mtp.enorm.weight"] = make_norm(mtp_gen, h)
        base_weights["mtp.hnorm.weight"] = make_norm(mtp_gen, h)
        base_weights["mtp.eh_proj.weight"] = make_bf16(mtp_gen, (h, 2 * h), 0.1 * s_in)
        base_weights["mtp.shared_head.norm.weight"] = make_norm(mtp_gen, h)

    if args.format == "fp8":
        saved_weights, ref_weights = apply_fp8_format(cfg, base_weights)
        kv_mode = "fp8"
    elif args.format == "nvfp4":
        saved_weights, ref_weights = apply_nvfp4_format(cfg, base_weights)
        kv_mode = "nvfp4"
    elif args.format == "awq":
        saved_weights, ref_weights = apply_awq_format(cfg, base_weights)
        kv_mode = "bf16"
    else:
        saved_weights, ref_weights = base_weights, base_weights
        kv_mode = "bf16"

    if args.official_keys:
        prefixed: Dict[str, torch.Tensor] = {}
        for k, v in saved_weights.items():
            if k.startswith("model."):
                prefixed["model.language_model." + k[len("model."):]] = v
            else:
                prefixed[k] = v
        saved_weights = prefixed

    args.model_dir.mkdir(parents=True, exist_ok=True)
    (args.model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tok_path = args.model_dir / "tokenizer.json"
    tok_path.write_text(json.dumps(tokenizer_json, indent=2), encoding="utf-8")
    save_file(saved_weights, str(args.model_dir / "model.safetensors"))

    # Encode via the official HuggingFace tokenizers library from the serialized tokenizer.json.
    hf_tokenizer = HfTokenizer.from_file(str(tok_path))
    prompt_tokens = hf_tokenizer.encode(args.prompt, add_special_tokens=False).ids
    state = ReferenceState(tc)
    logits, dumps = forward_step(prompt_tokens, ref_weights, tc, state, capture=True, kv_mode=kv_mode)

    # Also record greedy autoregressive continuation tokens to verify stateful decode.
    greedy_next: List[int] = []
    next_tok = int(torch.argmax(logits[-1].float()).item())
    greedy_next.append(next_tok)
    for _ in range(max(0, args.greedy_steps - 1)):
        step_logits, _ = forward_step([next_tok], ref_weights, tc, state, capture=False, kv_mode=kv_mode)
        next_tok = int(torch.argmax(step_logits[-1].float()).item())
        greedy_next.append(next_tok)

    args.dump_dir.mkdir(parents=True, exist_ok=True)
    save_file(dumps, str(args.dump_dir / "activations.safetensors"))
    meta = {
        "model_id": f"{args.preset}-qwen4-{args.format}",
        "seed": args.seed,
        "dtype": args.format,
        "prompt_text": args.prompt,
        "prompt_tokens": prompt_tokens,
        "greedy_next_tokens": greedy_next,
    }
    (args.dump_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Wrote checkpoint to {args.model_dir} ({len(saved_weights)} tensors)")
    print(f"Wrote reference dump to {args.dump_dir} ({len(dumps)} tensors)")
    print(f"Prompt ({len(prompt_tokens)} tokens): {prompt_tokens}")
    print(f"Greedy next ({len(greedy_next)} tokens): {greedy_next}")


if __name__ == "__main__":
    main()
