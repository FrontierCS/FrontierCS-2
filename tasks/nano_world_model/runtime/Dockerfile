FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime@sha256:0a3b9fedefe1f61ac4d5a9de9015c0863db27ca0fde2d4e37e6268147980b726

USER root
ARG DEBIAN_FRONTEND=noninteractive
# Two packages have only an sdist, built with the base's setuptools and wheel and no build isolation.
COPY pins/requirements.txt /tmp/requirements.txt
RUN --mount=type=bind,source=fetch/apt_snapshot.sh,target=/context/fetch/apt_snapshot.sh \
    --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_snapshot.sh jammy 20261103T000000Z \
    && sh /context/fetch/apt_install.sh bash ca-certificates git libseccomp2 python3 python3-pip tar \
    && pip3 install --no-cache-dir --require-hashes --no-build-isolation --no-deps --requirement /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && python3 -c 'import torch; assert torch.__version__.startswith("2.4.1"), torch.__version__' \
    && install --directory /opt/frontier \
    && printf '#!/bin/sh\nexec %s "$@"\n' "$(python3 -c 'import sys; print(sys.executable)')" > /opt/frontier/runtime-python \
    && chmod 0555 /opt/frontier/runtime-python

# Each GPU runner holds the models here read-only, as assets.
RUN mkdir --parents /opt/frontier/models/point-maze /opt/frontier/models/sd-vae /opt/frontier/models/torch \
    && chmod 0555 /opt/frontier/models /opt/frontier/models/point-maze /opt/frontier/models/sd-vae \
       /opt/frontier/models/torch
ENV FRONTIER_MODEL_ROOT=/opt/frontier/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME=/opt/frontier/models/torch
