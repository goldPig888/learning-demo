#!/usr/bin/env bash
# Serves PEAR-Fast at full precision on one 80 GB GPU (tested on an H100) at http://127.0.0.1:8000/v1.
# Needs vLLM in the active environment and the NVIDIA CUDA toolkit (nvcc), which vLLM uses to compile kernels.
#   scripts/serve_pear.sh [model folder or Hugging Face name]
set -euo pipefail
MODEL=${1:-mit-han-lab/Qwen3.8-27B-PEAR-Fast}
exec vllm serve "$MODEL" --served-model-name qwen3_8_27b --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --gpu-memory-utilization 0.90 --max-model-len 180000 --max-num-seqs 6 --enable-prefix-caching \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": {"count": 600, "width": 512, "height": 512}}'
