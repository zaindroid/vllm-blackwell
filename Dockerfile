# =============================================================================
# vllm-blackwell
# vLLM built from source for NVIDIA Blackwell GPUs (RTX 5090, sm_120)
#
# Maintainer : Zain Ul Haq <zainey4@gmail.com>
# vLLM       : 0.9.0.1
# PyTorch    : 2.9.1+cu128
# CUDA       : 12.8.1
# Python     : 3.10
# =============================================================================

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

LABEL maintainer="Zain Ul Haq <zainey4@gmail.com>" \
      description="vLLM 0.9.0.1 with native Blackwell (sm_120) support" \
      vllm.version="0.9.0.1" \
      cuda.version="12.8.1" \
      torch.version="2.9.1+cu128"

WORKDIR /workspace

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev \
    curl git build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python

# ── PyTorch with CUDA 12.8 (required for sm_120 / Blackwell) ─────────────────
RUN pip install --no-cache-dir \
    torch==2.9.1+cu128 \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cu128

# ── Build vLLM from source targeting Blackwell ───────────────────────────────
#
# Why source build?
# The official PyPI wheel does not include sm_120 CUDA kernels, which causes:
#   RuntimeError: CUDA error: no kernel image is available for execution on the device
#
# TORCH_CUDA_ARCH_LIST includes all modern arches + 12.0 (Blackwell)
# VLLM_FLASH_ATTN_VERSION=2 because Flash Attention 3 is not yet supported on Blackwell

ENV TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 12.0+PTX" \
    VLLM_FLASH_ATTN_VERSION=2 \
    MAX_JOBS=4

RUN git clone --depth 1 --branch v0.9.0.1 \
        https://github.com/vllm-project/vllm.git /tmp/vllm-src && \
    cd /tmp/vllm-src && \
    python use_existing_torch.py && \
    pip install --no-cache-dir -r requirements/build.txt && \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.9.0.1 \
        pip install --no-cache-dir --no-build-isolation . && \
    rm -rf /tmp/vllm-src

# ── Patch: transformers ≥ 4.51 already registers 'aimv2'; avoid duplicate ─────
RUN find /usr/local/lib -name "ovis.py" -path "*/vllm/*" -exec \
    sed -i 's/AutoConfig\.register("aimv2", AIMv2Config)/AutoConfig.register("aimv2", AIMv2Config, exist_ok=True)/' \
    {} \;

# ── Runtime environment ───────────────────────────────────────────────────────
#
# VLLM_USE_V1=0      — V1 engine's bundled flash_attn binary also lacks sm_120
# spawn start method — CUDA cannot be re-initialized in a forked subprocess

ENV VLLM_USE_V1=0 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

# Verify the install is importable
RUN python -c "import vllm; print('vllm', vllm.__version__, 'ready')"
