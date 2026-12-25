# Open-Source Image & Video Generation on AMD MI300X (`ROCm 10.2`)

Compatibility and speed test of four ungated `diffusers` pipelines in native `bfloat16` on **1× AMD Instinct MI300X (`191.7 GB` HBM3, `ROCm 10.2`, `torch 2.14.0+rocm10.2.0`)**, including exact runtime errors and fixes hit along the way.

> [!IMPORTANT]
> `xformers` is unavailable inside `rocm/vllm:latest`, but native PyTorch Flash SDPA (`torch.backends.cuda.flash_sdp_enabled() == True`) and `torch.compile` work cleanly out of the box on `gfx942`.

## Benchmark Results (`$1.99/GPU/hr`, Native `bfloat16`)

| Model | Type | Resolution / Frames | Load Time | Render Time | Peak VRAM | Est. Cost / Render | Status |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `stabilityai/stable-diffusion-xl-base-1.0` | Image | `1024×1024`, 30 steps | 8.3s | **2.02s** warm (14.74s cold) | 10.02 GB | $0.0011 | Out of the box |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Video | `832×480`, 33f, 25 steps | 15.3s | **11.95s** warm (27.97s cold) | 24.11 GB | $0.0066 | Out of the box (`torch.compile` OK) |
| `Lightricks/LTX-Video` | Video | `768×512`, 49f, 30 steps | 3.5s | **22.52s** | 19.36 GB | $0.0124 | Fixed via `pip install -U protobuf` |
| `THUDM/CogVideoX-5b` | Video | 49f, 30 steps | 8.3s | **102.74s** | 35.24 GB | $0.0568 | Fixed via `pip install -U protobuf` |

Rendered portfolio outputs (3 PNGs + 4 MP4 clips) are saved in [outputs/](outputs/), and raw timing JSONs live in [results/](results/).

## Visual Outputs (MI300X, Native `bfloat16`)

### SDXL Base 1.0 (`1024×1024`, 30 steps, `2.02s` warm)

| Cyber SOC Desk | GPU Monolith | Auckland Rain |
| :---: | :---: | :---: |
| ![SDXL Cyber SOC Desk](outputs/sdxl_cyber_soc_desk.png) | ![SDXL GPU Monolith](outputs/sdxl_gpu_monolith.png) | ![SDXL Auckland Rain](outputs/sdxl_auckland_rain.png) |

### Video Clips (`outputs/*.mp4`)

- [Wan2.1-T2V-1.3B default (`832×480`, 16fps, 33f, `2.06s`)](outputs/wan21_1.3b_default.mp4)
- [Wan2.1-T2V-1.3B bf16 VAE (`832×480`, 16fps, 33f, `2.06s` — identical SHA-256 to default)](outputs/wan21_1.3b_bf16vae.mp4)
- [LTX-Video (`768×512`, 24fps, 49f, `2.04s`)](outputs/ltx_video.mp4)
- [CogVideoX-5b (`720×480`, 8fps, 49f, `6.13s`)](outputs/cogvideox_5b.mp4)

## The `protobuf` / SentencePiece Bug That Broke T5 Video Models

Both `Lightricks/LTX-Video` and `THUDM/CogVideoX-5b` failed on the first pass with the identical error:

```text
Detected incompatible Protobuf Gencode/Runtime versions when loading sentencepiece_model.proto:
gencode 7.36.1 runtime 5.29.6. Runtime version cannot be older than the linked gencode version.
Falling back to TikToken extractor.
ValueError: Error parsing line b'\x0e' in .../tokenizer/spiece.model
```

**Root cause:** `sentencepiece` inside this container was compiled against protobuf gencode `7.36.1`, while the preinstalled Python runtime was older (`5.29.6`). When SentencePiece raised a version error, `transformers` fell back to the TikToken loader and failed parsing the binary `.model` file.

**Fix:** Run `pip install -U protobuf` (upgraded to `7.37.1`) inside an **ephemeral** `--rm` container so it does not conflict with `vllm`'s `grpcio-reflection` or `opentelemetry-proto` pins.

## Quick Start

```bash
chmod +x run_media_mi300x.sh
./run_media_mi300x.sh
```

> [!WARNING]
> Powering off a cloud GPU Droplet does not stop billing. Copy `outputs/` and `results/` locally, then destroy the Droplet immediately.
