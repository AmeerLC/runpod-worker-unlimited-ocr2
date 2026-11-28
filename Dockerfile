# RunPod serverless worker for baidu/Unlimited-OCR-2 (Transformers path).
# Ubuntu 22.04 ships Python 3.10, the version the model card tested with.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git libgl1 libglib2.0-0 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch version is the one on the model card. GUESS: the cu128 wheel index;
# if pip can't find torch==2.13.0 there, try cu126 or cu129.
RUN pip install --upgrade pip && \
    pip install torch==2.13.0 torchvision --index-url https://download.pytorch.org/whl/cu128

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
