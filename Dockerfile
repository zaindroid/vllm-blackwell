# =============================================================================
# vllm-blackwell
# vLLM built from source for NVIDIA Blackwell GPUs (RTX 5090, sm_120)
#
# Maintainer : Zain Ul Haq <zainey4@gmail.com>
# vLLM       : 0.20.0
# PyTorch    : 2.9.1+cu128
# CUDA       : 12.8.1
# Python     : 3.10
# =============================================================================

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

LABEL maintainer="Zain Ul Haq <zainey4@gmail.com>" \
      description="vLLM 0.20.0 with native Blackwell (sm_120) support" \
      vllm.version="0.20.0" \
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
# vLLM 0.20.0 includes sm_120 in its arch list for CUDA 12.8+ builds,
# but the PyPI wheel is compiled on CUDA 13.0 — the sm_120 path in the
# wheel may not match our cu128 torch. Building from source guarantees
# all kernels are compiled for our exact torch+CUDA combination.
#
# VLLM_FLASH_ATTN_VERSION=2 because Flash Attention 3 is not yet supported on Blackwell

ENV TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 12.0+PTX" \
    VLLM_FLASH_ATTN_VERSION=2 \
    MAX_JOBS=4

RUN git clone --depth 1 --branch v0.20.0 \
        https://github.com/vllm-project/vllm.git /tmp/vllm-src && \
    cd /tmp/vllm-src && \
    python use_existing_torch.py && \
    pip install --no-cache-dir -r requirements/build.txt && \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.20.0 \
        pip install --no-cache-dir --no-build-isolation . && \
    rm -rf /tmp/vllm-src

# ── Runtime environment ───────────────────────────────────────────────────────
ENV VLLM_WORKER_MULTIPROC_METHOD=spawn

# Verify the install is importable
RUN python -c "import vllm; print('vllm', vllm.__version__, 'ready')"
