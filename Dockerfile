# RunPod serverless worker for baidu/Unlimited-OCR-2 (Transformers path).
# Ubuntu 22.04 ships Python 3.10, the version the model card tested with.
# Plain Ubuntu is enough: the torch wheel from PyPI bundles its own CUDA 13
# runtime libraries, and RunPod provides the GPU driver at run time.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# build-essential: the model's Triton kernels are compiled with gcc at run time.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev build-essential git libgl1 libglib2.0-0 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch version is the one on the model card. The PyPI wheel for 2.13.0 is the
# CUDA 13 build (the cu128 index has no 2.13.0), so hosts need a CUDA 13 driver.
RUN pip install --upgrade pip && \
    pip install torch==2.13.0 torchvision

COPY requirements.txt .
RUN pip install -r requirements.txt hf_transfer

# Weights are NOT baked in by default: RunPod's GitHub builder caps `docker build`
# at 30 minutes, and RunPod's model caching (endpoint "Model" field) serves them
# from /runpod-volume instead. Set BAKE_MODEL=1 only for a local build you push
# to a registry yourself.
ARG BAKE_MODEL=0
ARG MODEL_NAME=baidu/Unlimited-OCR-2
ENV MODEL_NAME=${MODEL_NAME}
RUN if [ "$BAKE_MODEL" = "1" ]; then \
        python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_NAME}')"; \
    fi

COPY handler.py .

CMD ["python", "-u", "handler.py"]
