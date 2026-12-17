FROM nvidia/cuda@sha256:0a1cb6e7bd047a1067efe14efdf0276352d5ca643dfd77963dab1a4f05a003a4 AS runtime

USER root
ARG DEBIAN_FRONTEND=noninteractive
RUN --mount=type=bind,source=fetch/apt_snapshot.sh,target=/context/fetch/apt_snapshot.sh \
    --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_snapshot.sh jammy 20261103T000000Z \
    && sh /context/fetch/apt_install.sh ca-certificates git python3 python3-dev python3-pip tar

# zstandard is for the shared verifier.
COPY docker/dependency-base/dependencies /opt/frontier/dependencies
COPY docker/dependency-base/runtime-layer.lock docker/dependency-base/SHA256SUMS /opt/frontier/dependencies/
COPY pins/requirements.txt /opt/frontier/dependencies/zstandard.lock
RUN pip3 install --no-cache-dir --require-hashes --only-binary=:all: --no-deps \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        --requirement /opt/frontier/dependencies/runtime-layer.lock \
        --requirement /opt/frontier/dependencies/zstandard.lock

RUN cd / && sha256sum --check --strict /opt/frontier/dependencies/SHA256SUMS \
    && chmod --recursive a+rX,a-w /opt/frontier/dependencies

ENV FRONTIER_MODEL_ROOT=/opt/frontier/models TORCH_HOME=/opt/frontier/models/torch \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PIP_DISABLE_PIP_VERSION_CHECK=1
RUN ln --symbolic "$(command -v python3)" /opt/frontier/runtime-python \
    && /opt/frontier/runtime-python -c 'import torch, torchvision, torch_fidelity, diffusers, zstandard; assert torch.__version__ == "2.6.0+cu124", torch.__version__'
