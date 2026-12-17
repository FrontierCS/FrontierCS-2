FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56

USER root
ARG DEBIAN_FRONTEND=noninteractive
# The source's packages less those that serve only its SSH runner.
RUN --mount=type=bind,source=fetch/apt_snapshot.sh,target=/context/fetch/apt_snapshot.sh \
    --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_snapshot.sh jammy 20261103T000000Z \
    && sh /context/fetch/apt_install.sh bash ca-certificates cmake ffmpeg g++-11 gcc-11 git make python3 python3-pip tar

RUN mkdir --parents /opt/frontier/models/Wan2.1-T2V-14B-Diffusers /opt/frontier/models/HunyuanVideo \
       /opt/frontier/models/torch/hub/checkpoints \
    && find /opt/frontier/models -type d -exec chmod 0555 {} + \
    && install --directory /opt/frontier/bin
ENV FRONTIER_MODEL_ROOT=/opt/frontier/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TORCH_HOME=/opt/frontier/models/torch
