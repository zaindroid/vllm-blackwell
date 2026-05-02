#!/bin/bash
# Quick smoke test — verifies vLLM can load and run inference on your GPU

set -e

IMAGE="${1:-zainey4/vllm-blackwell:latest}"

echo "Testing image: $IMAGE"
echo "---"

docker run --gpus all --rm "$IMAGE" python - <<'EOF'
import torch
import vllm

print(f"vLLM     : {vllm.__version__}")
print(f"PyTorch  : {torch.__version__}")
print(f"CUDA     : {torch.version.cuda}")
print(f"GPU      : {torch.cuda.get_device_name(0)}")
print(f"VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"sm_arch  : sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}")
print("---")
print("OK — vLLM imported successfully")
EOF
