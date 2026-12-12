# Ion-Engine

Local text, image, video, and 3D mesh inference in Rust and CUDA. `ion serve` hosts a model catalog over HTTP and SSE. The CLI, terminal chat, and Ion Studio connect to the same server.

## Quickstart

Build with Rust 1.85 or newer, an NVIDIA driver, CUDA 13.x with Blackwell targets, and the CUDA host compiler (MSVC on Windows, GCC on Linux). The Windows release build of Ion Studio also needs `fxc.exe` from the Windows SDK. Build only `ion-cli` for a server without the desktop app.

Run these commands in PowerShell from the repository root. Keep the server running in its own terminal.

```powershell
cargo build --release
.\target\release\ion.exe info
.\target\release\ion.exe serve --models-dir Z:/models --active qwen4-35b-a3b/ion-v1 --draft-model Z:/models/qwen4-35b-a3b/draft-dflash2-v1-nvfp4 --context 524288
```

```powershell
.\target\release\ion.exe chat
.\target\release\ion.exe ui
.\target\release\ion.exe image --model flux2-klein-base-9b/ion-fp8 --prompt "a red apple" -o out.png
.\target\release\ion.exe image --model qwen-image-2.1/ion-fp8 --input-image out.png --prompt "change the apple to green" -o edited.png
.\target\release\ion.exe video --model minimax-h3/ion-fl2va-nvfp4 --first-frame out.png --prompt "camera slowly orbits" -o clip.avi
.\target\release\ion.exe mesh --model blip-3d/ion-bf16 --prompt "a blue ceramic teapot" -o teapot.glb
```

On Linux, use `./target/release/ion` and substitute your models directory. Clients accept `--url` for a remote server. Use `--lazy` on the server to defer GPU loading until a request, and pass a model ID when you want a specific variant. DFlash2 exact verification is the default with `--draft-model`.

## Model catalog

The IDs below map to checkpoint folders under `Z:/models`. Recommended variants are per family. Pass the ID to pick a variant explicitly. The server uses the active model when its kind matches the request, otherwise it resolves a model of the requested kind from the catalog.

| Model ID | Quantization | Use |
| --- | --- | --- |
| `qwen4-35b-a3b/ion-v1` | NVFP4 dense weights, mixed W2/W3 v3 routed experts, FP8 PLE | Default for chat. Contains the original round-to-nearest (RTN) experts until the final gate, when the calibrated GPTQ experts take this ID. |
| `qwen4-35b-a3b/ion-v1-gptq` | Same v3 layout with calibrated GPTQ routed weights | Staging ID for the next default. |
| `qwen4-35b-a3b/ion-v1-rtn` | Original mixed W2/W3 v3 routed weights | Opt-in rollback ID after the final gate. |
| `qwen4-35b-a3b/ion-v1-hq` | Ten all-W3 routed layers, mixed W2/W3 v3 elsewhere | Opt-in selective precision variant. |
| `qwen4-35b-a3b/draft-dflash2-v1-nvfp4` | NVFP4 DFlash2 | Qwen4 speculative drafter. Supply its directory with `--draft-model`. |
| `flux2-klein-base-9b/ion-fp8` | Resident per-channel E4M3 DiT, INT8 ConvRot Qwen3, BF16 VAE | Recommended FLUX.2 variant for image generation and edits. |
| `flux2-klein-base-9b/ion-bf16` | BF16 DiT, Qwen3, and VAE | FLUX.2 BF16 reference and FP8 pack source. |
| `ideogram-4.6-dev/ion-bf16` | BF16 DiT and VAE, INT8 ConvRot Qwen3-VL | Recommended Ideogram variant for image generation and edits. |
| `ideogram-4.6-dev/ion-fp8` | Resident per-channel E4M3 DiT, INT8 ConvRot Qwen3-VL, BF16 VAE | Opt-in Ideogram variant. The tested terrarium composition shifted. |
| `qwen-image-2.1/ion-fp8` | Per-tensor E4M3 DiT, INT8 ConvRot Qwen3-VL, BF16 RGBA VAE | Default Qwen-Image variant for generation and edits, with a 4-step Turbo LoRA preset. |
| `minimax-h3/ion-fl2va-nvfp4` | NVFP4 SVDQuant DiT, NVFP4-AWQ Qwen3-VL, FP16 video VAE, FP32 audio VAE | Default MiniMax-H3 variant for video with optional audio and first/last frame conditioning. |
| `blip-3d/ion-bf16` | BF16 flows, Qwen3-VL-2B, DINOv3, BiRefNet, and TRELLIS decoders | Text, image, and multi-view to textured 3D mesh (GLB). |

### Generate a 3D asset with BLIP-3D

Download the [BLIP-3D weights](https://huggingface.co/weikaih/BLIP-3D) and their companion encoders and decoders once, then start Ion Studio. If a server is already running, restart it to refresh its catalog.

```powershell
python scripts/download_media_models.py --only blip-3d --root Z:/models
.\target\release\ion.exe ui --models-dir Z:/models
```

In **3D**, describe one object and click **Generate**. To reconstruct an object from photos, attach one to four photos of the same object and click **Reconstruct**. The views replace the prompt. Remove the last view to return to your draft. Drag the result to rotate it, scroll to zoom, and choose **Save GLB** to export it.

With the server running, the same reconstruction is available from the CLI.

```powershell
.\target\release\ion.exe mesh --model blip-3d/ion-bf16 --image front.png --image side.png --seed 0 --faces 200000 --texture-size 2048 -o object.glb
```

### Rebuild derived packs

Use new destinations outside the scanned model root. Keep the media builds on the source volume for hardlinks. The media packer writes the canonical `ion-fp8` ID into each rebuilt manifest.

- Run [`scripts/quantize_media_fp8.py`](scripts/quantize_media_fp8.py) once per BF16 media checkpoint. It takes the BF16 checkpoint and the new FP8 destination. It converts FLUX.2's Qwen3 encoder to INT8 ConvRot and reuses Ideogram's INT8 encoder.
- Run [`scripts/pack_qwen4_gptq_experts.py`](scripts/pack_qwen4_gptq_experts.py) with the original RTN pack, fit and held-out captures, a BF16 layer directory, an output checkpoint, and an evidence directory. It uses the pinned teacher for missing local tensors. The capture and packing recipe is in `Z:/ion-overnight/qtrack/report.md`.
- Run [`scripts/pack_qwen4_w3_v3_layers.py`](scripts/pack_qwen4_w3_v3_layers.py) with the same RTN pack and the original BF16 tensors saved as `teacher-layer-L-gu.bin` and `teacher-layer-L-down.bin` for each selected layer. Use `--layers 0 1 3 11 14 31 33 37 38 39` to reproduce `ion-v1-hq`.

```powershell
$models = 'Z:/models'
$evidence = 'Z:/ion-overnight'
$rebuild = 'Z:/ion-rebuild'
New-Item -ItemType Directory -Force $rebuild | Out-Null
$rtn = "$models/qwen4-35b-a3b/ion-v1" # Use ion-v1-rtn after the final gate.
uv run --no-project --with numpy scripts/quantize_media_fp8.py "$models/flux2-klein-base-9b/ion-bf16" "$rebuild/flux2-ion-fp8"
uv run --no-project --with numpy scripts/quantize_media_fp8.py "$models/ideogram-4.6-dev/ion-bf16" "$rebuild/ideogram-ion-fp8"
$env:RUSTFLAGS = '-C target-cpu=native'
uv run --no-project --with numpy --with scipy scripts/pack_qwen4_gptq_experts.py $rtn "$evidence/qtrack/fit.bin" "$evidence/qtrack/heldout.bin" "$evidence/t16" "$rebuild/qwen4-ion-v1-gptq" "$rebuild/qtrack-evidence" --threads 12
uv run --no-project --with numpy scripts/pack_qwen4_w3_v3_layers.py $rtn "$evidence/t16" "$rebuild/qwen4-ion-v1-hq" --layers 0 1 3 11 14 31 33 37 38 39
```

## Docs

- [Architecture](docs/architecture.md)
- [CUDA kernels](docs/kernels.md)
- [Benchmarks](docs/benchmarks.md#overnight-2026-12-11)
- [Ion Studio and TUI design](docs/design.md)
- [Roadmap](docs/roadmap.md)
