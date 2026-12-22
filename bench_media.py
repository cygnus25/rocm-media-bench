#!/usr/bin/env python3
"""Open-Source Image & Video Generation Benchmark on AMD MI300X (ROCm 10.2).

Tests ungated Diffusers pipelines in native bfloat16 on 192 GB HBM3:
  1. Image: stabilityai/stable-diffusion-xl-base-1.0 (1024x1024, 30 steps)
  2. Video: Wan-AI/Wan2.1-T2V-1.3B-Diffusers (eager + fp32 vs bf16 VAE ablation)
  3. Video: Lightricks/LTX-Video (768x512, 49 frames, 30 steps)
  4. Video: THUDM/CogVideoX-5b (49 frames, 30 steps)

Saves real PNG/MP4 renders + compatibility & timing JSON (`results/media_bench.json`).
"""
from __future__ import annotations

import gc
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

OUT_DIR = Path("outputs")
RES_DIR = Path("results")

IMAGE_PROMPTS = [
    ("cyber_soc_desk", "Minimalist dark cybersecurity operations desk at night, glowing amber and blue network topology monitors, moody volumetric lighting, ultra-detailed architectural photography, 35mm lens"),
    ("auckland_rain", "Cinematic rainy night street in Auckland New Zealand, neon reflections on wet asphalt, Sky Tower glowing in misty clouds, blade runner atmosphere, photorealistic"),
    ("gpu_monolith", "Macro industrial photograph of an illuminated liquid-cooled AI compute server rack, matte black aluminum fins, subtle cyan fiber-optic glow, shallow depth of field"),
]

VIDEO_PROMPT = (
    "Slow cinematic dolly shot through a rain-slicked neon alley at night, gentle steam rising from grates, "
    "reflections rippling in puddles, soft bokeh city lights in the background, photorealistic, smooth motion"
)


def reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_gb() -> float:
    return round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0


def run_sdxl() -> dict[str, Any]:
    from diffusers import StableDiffusionXLPipeline

    rec: dict[str, Any] = {"model": "stabilityai/stable-diffusion-xl-base-1.0", "type": "image", "ok": False}
    reset_gpu()
    t0 = time.perf_counter()
    try:
        pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.bfloat16,
            variant="fp16",
            use_safetensors=True,
        ).to("cuda")
        load_s = round(time.perf_counter() - t0, 1)

        renders = []
        for idx, (slug, prompt) in enumerate(IMAGE_PROMPTS):
            gen = torch.Generator(device="cuda").manual_seed(42 + idx)
            ts = time.perf_counter()
            img = pipe(prompt=prompt, num_inference_steps=30, guidance_scale=7.0, height=1024, width=1024, generator=gen).images[0]
            dt = round(time.perf_counter() - ts, 2)
            out_path = OUT_DIR / f"sdxl_{slug}.png"
            img.save(out_path)
            renders.append({"file": out_path.name, "time_s": dt, "is_warmup": idx == 0})
            print(f"  [SDXL] {out_path.name} -> {dt}s")

        rec.update({
            "ok": True,
            "load_s": load_s,
            "peak_vram_gb": peak_vram_gb(),
            "renders": renders,
            "warm_avg_s": round(sum(r["time_s"] for r in renders[1:]) / max(1, len(renders) - 1), 2),
        })
        del pipe
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-1000:]
        print("  [SDXL] FAILED:", rec["error"])
    reset_gpu()
    return rec


def run_wan21() -> dict[str, Any]:
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video

    rec: dict[str, Any] = {"model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "type": "video", "ok": False}
    reset_gpu()
    t0 = time.perf_counter()
    try:
        pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", torch_dtype=torch.bfloat16)
        pipe.to("cuda")
        load_s = round(time.perf_counter() - t0, 1)

        # Pass 1: default VAE precision
        default_vae_dtype = str(pipe.vae.dtype)
        gen = torch.Generator(device="cuda").manual_seed(42)
        ts = time.perf_counter()
        frames = pipe(
            prompt=VIDEO_PROMPT,
            height=480, width=832,
            num_frames=33, num_inference_steps=25, guidance_scale=5.0,
            generator=gen,
        ).frames[0]
        dt_default = round(time.perf_counter() - ts, 2)
        p1 = OUT_DIR / "wan21_1.3b_default.mp4"
        export_to_video(frames, str(p1), fps=16)
        print(f"  [Wan2.1] {p1.name} (vae={default_vae_dtype}) -> {dt_default}s")

        # Pass 2: explicit bf16 VAE cast
        pipe.vae.to(torch.bfloat16)
        gen = torch.Generator(device="cuda").manual_seed(42)
        ts = time.perf_counter()
        frames_bf16 = pipe(
            prompt=VIDEO_PROMPT,
            height=480, width=832,
            num_frames=33, num_inference_steps=25, guidance_scale=5.0,
            generator=gen,
        ).frames[0]
        dt_bf16 = round(time.perf_counter() - ts, 2)
        p2 = OUT_DIR / "wan21_1.3b_bf16vae.mp4"
        export_to_video(frames_bf16, str(p2), fps=16)
        print(f"  [Wan2.1] {p2.name} (vae=bfloat16) -> {dt_bf16}s")

        # Pass 3: probe torch.compile compatibility (safe try/except!)
        compile_ok = False
        compile_note = ""
        try:
            pipe.transformer = torch.compile(pipe.transformer, mode="default")
            gen = torch.Generator(device="cuda").manual_seed(42)
            tc = time.perf_counter()
            _ = pipe(prompt=VIDEO_PROMPT, height=480, width=832, num_frames=17, num_inference_steps=4, guidance_scale=5.0, generator=gen).frames[0]
            compile_ok = True
            compile_note = f"succeeded ({time.perf_counter() - tc:.1f}s incl. compile warmup)"
        except Exception as ce:
            compile_note = f"failed: {type(ce).__name__}: {str(ce)[:220]}"
        print(f"  [Wan2.1] torch.compile probe -> {compile_note}")

        rec.update({
            "ok": True,
            "load_s": load_s,
            "peak_vram_gb": peak_vram_gb(),
            "default_vae_dtype": default_vae_dtype,
            "default_render_s": dt_default,
            "bf16_vae_render_s": dt_bf16,
            "torch_compile_ok": compile_ok,
            "torch_compile_note": compile_note,
            "files": [p1.name, p2.name],
        })
        del pipe
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-1000:]
        print("  [Wan2.1] FAILED:", rec["error"])
    reset_gpu()
    return rec


def run_ltx() -> dict[str, Any]:
    from diffusers import LTXPipeline
    from diffusers.utils import export_to_video

    rec: dict[str, Any] = {"model": "Lightricks/LTX-Video", "type": "video", "ok": False}
    reset_gpu()
    t0 = time.perf_counter()
    try:
        pipe = LTXPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=torch.bfloat16)
        pipe.to("cuda")
        load_s = round(time.perf_counter() - t0, 1)

        gen = torch.Generator(device="cuda").manual_seed(42)
        ts = time.perf_counter()
        frames = pipe(
            prompt=VIDEO_PROMPT,
            width=768, height=512,
            num_frames=49, num_inference_steps=30, guidance_scale=3.0,
            generator=gen,
        ).frames[0]
        dt = round(time.perf_counter() - ts, 2)
        out_path = OUT_DIR / "ltx_video.mp4"
        export_to_video(frames, str(out_path), fps=24)
        print(f"  [LTX-Video] {out_path.name} -> {dt}s")
        rec.update({"ok": True, "load_s": load_s, "peak_vram_gb": peak_vram_gb(), "render_s": dt, "files": [out_path.name]})
        del pipe
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-1000:]
        print("  [LTX-Video] FAILED:", rec["error"])
    reset_gpu()
    return rec


def run_cogvideox() -> dict[str, Any]:
    from diffusers import CogVideoXPipeline
    from diffusers.utils import export_to_video

    rec: dict[str, Any] = {"model": "THUDM/CogVideoX-5b", "type": "video", "ok": False}
    reset_gpu()
    t0 = time.perf_counter()
    try:
        pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-5b", torch_dtype=torch.bfloat16)
        pipe.to("cuda")
        pipe.vae.enable_tiling()
        load_s = round(time.perf_counter() - t0, 1)

        gen = torch.Generator(device="cuda").manual_seed(42)
        ts = time.perf_counter()
        frames = pipe(
            prompt=VIDEO_PROMPT,
            num_videos_per_prompt=1,
            num_inference_steps=30,
            num_frames=49,
            guidance_scale=6.0,
            generator=gen,
        ).frames[0]
        dt = round(time.perf_counter() - ts, 2)
        out_path = OUT_DIR / "cogvideox_5b.mp4"
        export_to_video(frames, str(out_path), fps=8)
        print(f"  [CogVideoX-5b] {out_path.name} -> {dt}s")
        rec.update({"ok": True, "load_s": load_s, "peak_vram_gb": peak_vram_gb(), "render_s": dt, "files": [out_path.name]})
        del pipe
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-1000:]
        print("  [CogVideoX-5b] FAILED:", rec["error"])
    reset_gpu()
    return rec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # Probe environment & xformers compatibility
    xformers_status = "not_installed"
    try:
        import xformers  # noqa: F401
        xformers_status = f"installed ({xformers.__version__})"
    except Exception as e:
        xformers_status = f"unavailable ({type(e).__name__})"

    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if torch.cuda.is_available() else 0.0,
        "xformers": xformers_status,
        "sdpa_flash_enabled": torch.backends.cuda.flash_sdp_enabled() if torch.cuda.is_available() else False,
        "assumed_hourly_rate_usd": 1.99,
    }
    print("=== Environment ===")
    print(json.dumps(meta, indent=2))

    results = []
    for name, fn in (("SDXL", run_sdxl), ("Wan2.1-1.3B", run_wan21), ("LTX-Video", run_ltx), ("CogVideoX-5b", run_cogvideox)):
        print(f"\n=== Running {name} ===")
        results.append(fn())

    report = {"meta": meta, "results": results}
    out_file = RES_DIR / "media_bench.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_file}")


if __name__ == "__main__":
    main()
