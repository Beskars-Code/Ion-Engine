#!/usr/bin/env python3

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import subprocess
import sys
from pathlib import Path

HF_BASE = "https://huggingface.co"

def hf_resolve(repo: str, filename: str) -> str:
    """`repo` may pin a revision as `owner/name@revision`; the default is `main`."""
    name, _, revision = repo.partition("@")
    return f"{HF_BASE}/{name}/resolve/{revision or 'main'}/{filename}"

QWEN_IMAGE_21_FILES: list[tuple[str, str, str]] = [
    (
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
        "qwen-image-2.1-step90000-FP8-comfy.safetensors",
        "transformer/qwen-image-2.1-step90000-FP8-comfy.safetensors",
    ),
    (
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
        "chatrlabs-omni-turbo-4step-fp32.safetensors",
        "loras/chatrlabs-omni-turbo-4step-fp32.safetensors",
    ),
    (
        "Comfy-Org/Qwen-Image-2.1",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
    ),
    (
        "Comfy-Org/Qwen-Image-2.1",
        "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        "text_encoder/qwen3vl_8b_int8_convrot.safetensors",
    ),
    ("Qwen/Qwen-Image-2.1", "model_index.json", "model_index.json"),
    ("Qwen/Qwen-Image-2.1", "transformer/config.json", "transformer/config.json"),
    ("Qwen/Qwen-Image-2.1", "vae/config.json", "vae/config.json"),
    ("Qwen/Qwen-Image-2.1", "scheduler/scheduler_config.json", "scheduler/scheduler_config.json"),
    ("Qwen/Qwen-Image-2.1", "text_encoder/config.json", "text_encoder/config.json"),
    ("Qwen/Qwen-Image-2.1", "processor/tokenizer.json", "processor/tokenizer.json"),
    ("Qwen/Qwen-Image-2.1", "processor/tokenizer_config.json", "processor/tokenizer_config.json"),
    ("Qwen/Qwen-Image-2.1", "processor/preprocessor_config.json", "processor/preprocessor_config.json"),
    ("Qwen/Qwen-Image-2.1", "processor/vocab.json", "processor/vocab.json"),
    ("Qwen/Qwen-Image-2.1", "processor/merges.txt", "processor/merges.txt"),
]

MINIMAX_H3_FILES: list[tuple[str, str, str]] = [
    (
        "sfumato-ai/MiniMax-H3-NVFP4",
        "dit/minimax-h3-fl2va-nvfp4.safetensors",
        "transformer/minimax-h3-fl2va-nvfp4.safetensors",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "text_encoder/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "video_vae/minimax_h3_video_vae_fp16.safetensors",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "audio_vae/minimax_h3_audio_vae_fp32.safetensors",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
    ),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/model_index.json", "model_index.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/transformer/config.json", "transformer/config.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/text_encoder/config.json", "text_encoder/config.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/video_vae/config.json", "video_vae/config.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/video_vae/source/config.json", "video_vae/source_config.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/audio_vae/config.json", "audio_vae/config.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/audio_vae/metadata.json", "audio_vae/metadata.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/processor/tokenizer.json", "processor/tokenizer.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/processor/tokenizer_config.json", "processor/tokenizer_config.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/processor/preprocessor_config.json", "processor/preprocessor_config.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/processor/vocab.json", "processor/vocab.json"),
    ("MiniMaxAI/MiniMax-H3", "FL2VA/processor/merges.txt", "processor/merges.txt"),
]

FLUX2_KLEIN_9B_FILES: list[tuple[str, str, str]] = [
    ("unsloth/FLUX.2-klein-base-9B", "model_index.json", "model_index.json"),
    ("unsloth/FLUX.2-klein-base-9B", "scheduler/scheduler_config.json", "scheduler/scheduler_config.json"),
    ("unsloth/FLUX.2-klein-base-9B", "transformer/config.json", "transformer/config.json"),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    ),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    ),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    ),
    ("unsloth/FLUX.2-klein-base-9B", "text_encoder/config.json", "text_encoder/config.json"),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "text_encoder/model.safetensors.index.json",
        "text_encoder/model.safetensors.index.json",
    ),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "text_encoder/model-00001-of-00004.safetensors",
        "text_encoder/model-00001-of-00004.safetensors",
    ),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "text_encoder/model-00002-of-00004.safetensors",
        "text_encoder/model-00002-of-00004.safetensors",
    ),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "text_encoder/model-00003-of-00004.safetensors",
        "text_encoder/model-00003-of-00004.safetensors",
    ),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "text_encoder/model-00004-of-00004.safetensors",
        "text_encoder/model-00004-of-00004.safetensors",
    ),
    ("unsloth/FLUX.2-klein-base-9B", "vae/config.json", "vae/config.json"),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "vae/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ),
    ("unsloth/FLUX.2-klein-base-9B", "tokenizer/tokenizer.json", "tokenizer/tokenizer.json"),
    ("unsloth/FLUX.2-klein-base-9B", "tokenizer/tokenizer_config.json", "tokenizer/tokenizer_config.json"),
    ("unsloth/FLUX.2-klein-base-9B", "tokenizer/special_tokens_map.json", "tokenizer/special_tokens_map.json"),
    ("unsloth/FLUX.2-klein-base-9B", "tokenizer/vocab.json", "tokenizer/vocab.json"),
    ("unsloth/FLUX.2-klein-base-9B", "tokenizer/merges.txt", "tokenizer/merges.txt"),
]

IDEOGRAM_46_CONVERTED_REPO = "AcademiaSD/Ideogram4.6_weights"
IDEOGRAM_46_TRANSFORMER = "Ideogram-4.6-dev_transformer_bf16.safetensors"
IDEOGRAM_46_FILES: list[tuple[str, str, str]] = [
    (IDEOGRAM_46_CONVERTED_REPO, IDEOGRAM_46_TRANSFORMER, f"transformer/{IDEOGRAM_46_TRANSFORMER}"),
    (IDEOGRAM_46_CONVERTED_REPO, "LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL", "LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"),
    (IDEOGRAM_46_CONVERTED_REPO, "NOTICE", "NOTICE"),
    (
        "AcademiaSD/Ideogram-4.6-dev-NF4-for-LoRA-Training",
        "transformer/config.json",
        "transformer/config.json",
    ),
    (
        "Comfy-Org/Qwen-Image-2.1",
        "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        "text_encoder/qwen3vl_8b_int8_convrot.safetensors",
    ),
    ("Qwen/Qwen-Image-2.1", "text_encoder/config.json", "text_encoder/config.json"),
    ("Qwen/Qwen-Image-2.1", "processor/tokenizer.json", "processor/tokenizer.json"),
    ("Qwen/Qwen-Image-2.1", "processor/tokenizer_config.json", "processor/tokenizer_config.json"),
    ("unsloth/FLUX.2-klein-base-9B", "vae/config.json", "vae/config.json"),
    (
        "unsloth/FLUX.2-klein-base-9B",
        "vae/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ),
]

BLIP3D_REPO = "weikaih/BLIP-3D@a9b3ccab1b8f561a9d663f720315451ef87f2e51"
BLIP3D_QWEN_REPO = "Qwen/Qwen3-VL-2B-Instruct@89644892e4d85e24eaac8bacfd4f463576704203"
BLIP3D_DINO_REPO = "camenduru/dinov3-vitl16-pretrain-lvd1689m@3c276edd87d6f6e569ff0c4400e086807d0f3881"
TRELLIS2_REPO = "microsoft/TRELLIS.2-4B"
TRELLIS1_REPO = "microsoft/TRELLIS-image-large"
BIREFNET_REPO = "ZhengPeng7/BiRefNet@e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"

BLIP3D_FILES: list[tuple[str, str, str]] = [
    (BLIP3D_REPO, "config.json", "blip3d_config.json"),
    (BLIP3D_REPO, "ss_ema/config.json", "ss_flow/config.json"),
    (BLIP3D_REPO, "shape_ema/config.json", "shape_flow/config.json"),
    (BLIP3D_REPO, "tex_ema/config.json", "tex_flow/config.json"),
    (BLIP3D_QWEN_REPO, "config.json", "text_encoder/config.json"),
    (BLIP3D_QWEN_REPO, "preprocessor_config.json", "text_encoder/preprocessor_config.json"),
    (BLIP3D_QWEN_REPO, "chat_template.json", "text_encoder/chat_template.json"),
    (BLIP3D_QWEN_REPO, "tokenizer.json", "tokenizer/tokenizer.json"),
    (BLIP3D_QWEN_REPO, "tokenizer_config.json", "tokenizer/tokenizer_config.json"),
    (BLIP3D_QWEN_REPO, "vocab.json", "tokenizer/vocab.json"),
    (BLIP3D_QWEN_REPO, "merges.txt", "tokenizer/merges.txt"),
    (BLIP3D_DINO_REPO, "config.json", "image_encoder/config.json"),
    (BLIP3D_DINO_REPO, "preprocessor_config.json", "image_encoder/preprocessor_config.json"),
    (TRELLIS2_REPO, "pipeline.json", "trellis2_pipeline.json"),
    (TRELLIS2_REPO, "ckpts/shape_dec_next_dc_f16c32_fp16.json", "shape_decoder/config.json"),
    (TRELLIS2_REPO, "ckpts/tex_dec_next_dc_f16c32_fp16.json", "tex_decoder/config.json"),
    (TRELLIS1_REPO, "ckpts/ss_dec_conv3d_16l8_fp16.json", "ss_decoder/config.json"),
    (TRELLIS1_REPO, "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", "ss_decoder/model.safetensors"),
    (BLIP3D_REPO, "ss_ema/model.safetensors", "ss_flow/model.safetensors"),
    (BLIP3D_QWEN_REPO, "model.safetensors", "text_encoder/model.safetensors"),
    (TRELLIS2_REPO, "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors", "shape_decoder/model.safetensors"),
    (TRELLIS2_REPO, "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors", "tex_decoder/model.safetensors"),
    (BLIP3D_DINO_REPO, "model.safetensors", "image_encoder/model.safetensors"),
    (BLIP3D_REPO, "shape_ema/model.safetensors", "shape_flow/model.safetensors"),
    (BLIP3D_REPO, "tex_ema/model.safetensors", "tex_flow/model.safetensors"),
    (BIREFNET_REPO, "config.json", "background_remover/config.json"),
    (BIREFNET_REPO, "model.safetensors", "background_remover/model.safetensors"),
]


def write_pipeline_manifest(root: Path, manifest: dict) -> None:
    tmp = root / "ion_pipeline.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(root / "ion_pipeline.json")


def write_qwen_manifest(root: Path) -> None:
    manifest = {
        "schema_version": 1,
        "id": "qwen-image-2.1/ion-fp8",
        "kind": "image",
        "family": "qwen_image_21",
        "capabilities": ["text_to_image", "image_edit"],
        "defaults": {
            "width": 1024,
            "height": 1024,
            "steps": 4,
            "guidance_scale": 1.0,
            "lora": "turbo-4step",
        },
        "components": {
            "transformer": {
                "architecture": "QwenImage21Transformer2DModel",
                "config": "transformer/config.json",
                "weights": ["transformer/qwen-image-2.1-step90000-FP8-comfy.safetensors"],
                "quant": "fp8_e4m3_tensorwise",
            },
            "text_encoder": {
                "architecture": "Qwen3VLForConditionalGeneration",
                "config": "text_encoder/config.json",
                "weights": ["text_encoder/qwen3vl_8b_int8_convrot.safetensors"],
                "quant": "int8_convrot",
            },
            "vae": {
                "architecture": "AutoencoderKLQwenImage21",
                "config": "vae/config.json",
                "weights": ["vae/qwen_image_2.1_vae_bf16.safetensors"],
                "quant": "bf16",
            },
            "scheduler": {
                "architecture": "FlowMatchEulerDiscreteScheduler",
                "config": "scheduler/scheduler_config.json",
            },
            "tokenizer": {
                "path": "processor/tokenizer.json",
                "config": "processor/tokenizer_config.json",
            },
        },
        "loras": [
            {
                "name": "turbo-4step",
                "path": "loras/chatrlabs-omni-turbo-4step-fp32.safetensors",
                "default_steps": 4,
                "default_guidance": 1.0,
            }
        ],
    }
    write_pipeline_manifest(root, manifest)

def write_minimax_manifest(root: Path) -> None:
    manifest = {
        "schema_version": 1,
        "id": "minimax-h3/ion-fl2va-nvfp4",
        "kind": "video",
        "family": "minimax_h3",
        "capabilities": ["text_to_video", "image_to_video", "first_last_frame", "audio"],
        "defaults": {
            "width": 768,
            "height": 448,
            "frames": 49,
            "fps": 24,
            "steps": 4,
            "guidance_scale": 1.0,
            "audio": True,
            "lora": "turbo-4step",
        },
        "components": {
            "transformer": {
                "architecture": "MiniMaxH3DiTModel",
                "config": "transformer/config.json",
                "weights": ["transformer/minimax-h3-fl2va-nvfp4.safetensors"],
                "quant": "nvfp4_svdquant",
            },
            "text_encoder": {
                "architecture": "Qwen3VLForConditionalGeneration",
                "config": "text_encoder/config.json",
                "weights": ["text_encoder/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
                "quant": "nvfp4_awq",
                "num_layers_override": 50,
            },
            "video_vae": {
                "architecture": "MiniMaxH3VideoVAE",
                "config": "video_vae/config.json",
                "source_config": "video_vae/source_config.json",
                "weights": ["video_vae/minimax_h3_video_vae_fp16.safetensors"],
                "quant": "fp16",
            },
            "audio_vae": {
                "architecture": "MiniMaxH3AudioVAE",
                "config": "audio_vae/config.json",
                "weights": ["audio_vae/minimax_h3_audio_vae_fp32.safetensors"],
                "quant": "fp32",
            },
            "scheduler": {
                "architecture": "MiniMaxH3FlowMatchScheduler",
                "video_shift": 12.0,
                "audio_shift": 3.0,
            },
            "tokenizer": {
                "path": "processor/tokenizer.json",
                "config": "processor/tokenizer_config.json",
            },
        },
        "loras": [
            {
                "name": "turbo-4step",
                "path": "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                "default_steps": 4,
                "default_guidance": 1.0,
            }
        ],
    }
    write_pipeline_manifest(root, manifest)

def write_flux2_klein_manifest(root: Path) -> None:
    manifest = {
        "schema_version": 1,
        "id": "flux2-klein-base-9b/ion-bf16",
        "kind": "image",
        "family": "flux2_klein",
        "capabilities": ["text_to_image", "image_edit"],
        "defaults": {
            "width": 1024,
            "height": 1024,
            "steps": 28,
            "guidance_scale": 4.0,
        },
        "components": {
            "transformer": {
                "architecture": "Flux2Transformer2DModel",
                "config": "transformer/config.json",
                "weights": [
                    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                ],
                "quant": "bf16",
            },
            "text_encoder": {
                "architecture": "Qwen3ForCausalLM",
                "config": "text_encoder/config.json",
                "weights": [
                    "text_encoder/model-00001-of-00004.safetensors",
                    "text_encoder/model-00002-of-00004.safetensors",
                    "text_encoder/model-00003-of-00004.safetensors",
                    "text_encoder/model-00004-of-00004.safetensors",
                ],
                "quant": "bf16",
            },
            "vae": {
                "architecture": "AutoencoderKLFlux2",
                "config": "vae/config.json",
                "weights": ["vae/diffusion_pytorch_model.safetensors"],
                "quant": "bf16",
            },
            "scheduler": {
                "architecture": "FlowMatchEulerDiscreteScheduler",
                "config": "scheduler/scheduler_config.json",
            },
            "tokenizer": {
                "path": "tokenizer/tokenizer.json",
                "config": "tokenizer/tokenizer_config.json",
            },
        },
        "loras": [],
    }
    write_pipeline_manifest(root, manifest)


def blip3d_weights(folder: str, architecture: str, quant: str) -> dict:
    return {
        "architecture": architecture,
        "config": f"{folder}/config.json",
        "weights": [f"{folder}/model.safetensors"],
        "quant": quant,
    }


def write_blip3d_manifest(root: Path) -> None:
    manifest = {
        "schema_version": 1,
        "id": "blip-3d/ion-bf16",
        "kind": "mesh",
        "family": "blip3d",
        "capabilities": ["text_to_3d", "image_to_3d"],
        "defaults": {"steps": 24},
        "components": {
            "ss_flow": blip3d_weights("ss_flow", "SparseStructureFlowModel", "bf16"),
            "shape_flow": blip3d_weights("shape_flow", "SLatFlowModel", "bf16"),
            "tex_flow": blip3d_weights("tex_flow", "SLatFlowModel", "bf16"),
            "text_encoder": blip3d_weights("text_encoder", "Qwen3VLForConditionalGeneration", "bf16"),
            "image_encoder": blip3d_weights("image_encoder", "DINOv3ViTModel", "fp32"),
            "ss_decoder": blip3d_weights("ss_decoder", "SparseStructureDecoder", "fp16"),
            "shape_decoder": blip3d_weights("shape_decoder", "FlexiDualGridVaeDecoder", "fp16"),
            "tex_decoder": blip3d_weights("tex_decoder", "SparseUnetVaeDecoder", "fp16"),
            "background_remover": blip3d_weights("background_remover", "BiRefNet", "fp16"),
            "tokenizer": {
                "path": "tokenizer/tokenizer.json",
                "config": "tokenizer/tokenizer_config.json",
            },
        },
        "loras": [],
    }
    write_pipeline_manifest(root, manifest)

def convert_ideogram_transformer_config(root: Path) -> None:
    path = root / "transformer/config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["_class_name"] == "Ideogram4_6Transformer":
        return
    config["_class_name"] = "Ideogram4_6Transformer"
    config["num_heads"] = config.pop("num_attention_heads")
    config["emb_dim"] = config["num_heads"] * config.pop("attention_head_dim")
    config["adanln_dim"] = config.pop("adaln_dim")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def write_ideogram_manifest(root: Path) -> None:
    manifest = {
        "schema_version": 1,
        "id": "ideogram-4.6-dev/ion-bf16",
        "kind": "image",
        "family": "ideogram46",
        "capabilities": ["text_to_image", "image_edit"],
        "defaults": {
            "width": 1024,
            "height": 1024,
            "steps": 12,
            "guidance_scale": 1.0,
        },
        "components": {
            "transformer": {
                "architecture": "Ideogram4_6Transformer",
                "config": "transformer/config.json",
                "weights": [f"transformer/{IDEOGRAM_46_TRANSFORMER}"],
                "quant": "bf16",
            },
            "text_encoder": {
                "architecture": "Qwen3VLForConditionalGeneration",
                "config": "text_encoder/config.json",
                "weights": ["text_encoder/qwen3vl_8b_int8_convrot.safetensors"],
                "quant": "int8_convrot",
            },
            "vae": {
                "architecture": "AutoencoderKLFlux2",
                "config": "vae/config.json",
                "weights": ["vae/diffusion_pytorch_model.safetensors"],
                "quant": "bf16",
            },
            "tokenizer": {
                "path": "processor/tokenizer.json",
                "config": "processor/tokenizer_config.json",
            },
        },
        "loras": [],
    }
    tmp = root / "ion_pipeline.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(root / "ion_pipeline.json")

def download_file(url: str, dst: Path, quiet_progress: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    if dst.exists() and dst.stat().st_size > 0 and not part.exists():
        print(f"[skip] {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    print(f"[get ] {url} -> {dst}", flush=True)
    cmd = [
        "curl.exe",
        "-fSL",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "-C",
        "-",
        "-o",
        str(part),
        url,
    ]
    if quiet_progress:
        cmd.insert(2, "-sS")
    token = os.environ.get("HF_TOKEN")
    if token:
        cmd.extend(["-H", f"Authorization: Bearer {token}"])
    subprocess.run(cmd, check=True)
    part.replace(dst)
    print(f"[done] {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)

def download_batch(files: list[tuple[str, str, str]], root: Path, jobs: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if jobs <= 1:
        for repo, remote, rel in files:
            download_file(hf_resolve(repo, remote), root / rel, quiet_progress=False)
        return
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [
            pool.submit(download_file, hf_resolve(repo, remote), root / rel, True)
            for repo, remote, rel in files
        ]
        for fut in as_completed(futs):
            fut.result()

def main() -> int:
    parser = argparse.ArgumentParser(description="Download Ion-Engine image, video and 3D checkpoints")
    parser.add_argument("--root", type=Path, default=Path("Z:/models"))
    parser.add_argument(
        "--only",
        choices=[
            "all",
            "qwen-image-2.1",
            "minimax-h3",
            "flux2-klein-base-9b",
            "ideogram-4.6-dev",
            "blip-3d",
        ],
        default="all",
    )
    parser.add_argument("--jobs", type=int, default=4, help="Concurrent file downloads")
    args = parser.parse_args()

    if args.only in ("all", "qwen-image-2.1"):
        qwen_dir = args.root / "qwen-image-2.1" / "ion-fp8"
        download_batch(QWEN_IMAGE_21_FILES, qwen_dir, args.jobs)
        write_qwen_manifest(qwen_dir)

    if args.only in ("all", "minimax-h3"):
        h3_dir = args.root / "minimax-h3" / "ion-fl2va-nvfp4"
        download_batch(MINIMAX_H3_FILES, h3_dir, args.jobs)
        write_minimax_manifest(h3_dir)

    if args.only in ("all", "flux2-klein-base-9b"):
        flux_dir = args.root / "flux2-klein-base-9b" / "ion-bf16"
        download_batch(FLUX2_KLEIN_9B_FILES, flux_dir, args.jobs)
        write_flux2_klein_manifest(flux_dir)

    if args.only in ("all", "ideogram-4.6-dev"):
        ideogram_dir = args.root / "ideogram-4.6-dev" / "ion-bf16"
        download_batch(IDEOGRAM_46_FILES, ideogram_dir, args.jobs)
        convert_ideogram_transformer_config(ideogram_dir)
        write_ideogram_manifest(ideogram_dir)

    if args.only in ("all", "blip-3d"):
        blip_dir = args.root / "blip-3d" / "ion-bf16"
        download_batch(BLIP3D_FILES, blip_dir, args.jobs)
        write_blip3d_manifest(blip_dir)

    print("All requested downloads complete.", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
