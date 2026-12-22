#!/usr/bin/env bash
set -euo pipefail

IMAGE="${ROCM_IMAGE:-rocm/vllm:latest}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE" outputs results

docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"

docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add=video --ipc=host \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$PWD:/work" -v "$HF_CACHE:/root/.cache/huggingface" \
  -w /work "$IMAGE" \
  bash -lc "pip install -q 'diffusers>=0.32' 'transformers>=4.48' accelerate sentencepiece imageio imageio-ffmpeg ftfy protobuf && python3 bench_media.py"

ls -lh outputs results
