# GPU environment for training, evaluation, and MLLM inference (any recent NVIDIA GPU).
#
#   docker build -t mplfood .
#
# CUDA_IMAGE and TORCH_INDEX select the CUDA version. The defaults (CUDA 12.8) need an NVIDIA driver that
# supports CUDA 12.8. For an older driver, pass a CUDA base image and the matching PyTorch wheel index
# (https://pytorch.org/get-started/previous-versions/ lists the CUDA builds of torch 2.11):
#   docker build -t mplfood --build-arg CUDA_IMAGE=nvidia/cuda:<version>-runtime-ubuntu22.04 \
#       --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu<version> .
ARG CUDA_IMAGE=nvidia/cuda:12.8.0-runtime-ubuntu22.04
FROM ${CUDA_IMAGE}
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip git libgl1 libglib2.0-0 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --index-url ${TORCH_INDEX} torch==2.11.0 torchvision==0.26.0
COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

# Caches go under the mounted repository so that model downloads are kept between runs.
ENV PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    HF_HOME=/workspace/.cache/huggingface \
    TORCH_HOME=/workspace/.cache/torch \
    YOLO_CONFIG_DIR=/tmp/Ultralytics
WORKDIR /workspace
CMD ["bash"]
