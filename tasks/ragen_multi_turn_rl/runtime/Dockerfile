FROM hiyouga/verl:ngc-th2.6.0-cu120-vllm0.8.2@sha256:41dc66525bd551be71cb8abe9c1dd8e93c6bc1620c335038bc256ac4cbc09beb

USER root
ARG DEBIAN_FRONTEND=noninteractive
# `gym` has only an sdist, so the build tools install first and it builds without build isolation.
COPY pins/build-requirements.txt pins/requirements.txt /tmp/
RUN --mount=type=bind,source=fetch/apt_snapshot.sh,target=/context/fetch/apt_snapshot.sh \
    --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_snapshot.sh jammy 20261103T000000Z \
    && sh /context/fetch/apt_install.sh bash ca-certificates git python3 python3-pip tar \
    && PIP_BREAK_SYSTEM_PACKAGES=1 pip3 install --no-cache-dir --disable-pip-version-check --require-hashes \
       --only-binary=:all: --no-deps --requirement /tmp/build-requirements.txt \
    && PIP_BREAK_SYSTEM_PACKAGES=1 pip3 install --no-cache-dir --disable-pip-version-check --require-hashes \
       --no-build-isolation --no-deps --requirement /tmp/requirements.txt \
    && rm /tmp/build-requirements.txt /tmp/requirements.txt \
    && install --directory /opt/frontier \
    && ln --symbolic "$(command -v python3)" /opt/frontier/runtime-python

# Each GPU runner holds the model here read-only, as an asset.
RUN mkdir --parents /opt/frontier/models/qwen2.5-0.5b-instruct \
    && chmod 0555 /opt/frontier/models /opt/frontier/models/qwen2.5-0.5b-instruct
ENV FRONTIER_MODEL_ROOT=/opt/frontier/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
