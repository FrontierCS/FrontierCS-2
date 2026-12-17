FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56 AS common

USER root
ARG DEBIAN_FRONTEND=noninteractive
RUN --mount=type=bind,source=fetch/apt_snapshot.sh,target=/context/fetch/apt_snapshot.sh \
    --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_snapshot.sh jammy 20261103T000000Z \
    && sh /context/fetch/apt_install.sh git \
    && install --directory --owner=65532 --group=65532 /frontier \
    && useradd --uid 65532 --user-group --no-create-home --home-dir /frontier --shell /bin/sh frontier-verifier

RUN --mount=type=bind,source=pins/requirements.txt,target=/context/pins/requirements.txt \
    python3 -m pip install --no-cache-dir --require-hashes --only-binary=:all: --no-deps --requirement /context/pins/requirements.txt

LABEL org.opencontainers.image.title="FrontierCS2 verifier ivf_pq_gpu_kernel_optimization" \
      dev.frontier.problem-id="ivf_pq_gpu_kernel_optimization"

RUN ln --symbolic /pumpkin/out /frontier/output

COPY --from=task-tools --chmod=0444 /verifier/*.py /lib/edit_scope.py /lib/isolate.py \
    /lib/install_frontier_pth.py /opt/frontier/
COPY --chmod=a+rX,a-w repo /opt/frontier/task/pristine
COPY --chmod=a+rX,a-w generated/judge/config.yaml /opt/frontier/task/config.yaml
COPY --chmod=0444 generated/verifier/verifier.json /opt/frontier/verifier.json
COPY --chmod=a+rX,a-w datasets/train.json datasets/eval.json /opt/frontier/datasets/
RUN ln --symbolic "$(command -v python3)" /opt/frontier/runtime-python \
    && /opt/frontier/runtime-python /opt/frontier/install_frontier_pth.py /opt/frontier \
    && /opt/frontier/runtime-python -c 'import torch, zstandard, h5py' \
    && printf '#!/bin/sh\nexec /opt/frontier/runtime-python /opt/frontier/verify.py "$@"\n' > /opt/frontier/verifier \
    && chmod 0555 /opt/frontier /opt/frontier/verifier \
    && chmod a-w /opt/frontier/datasets /opt/frontier/task /opt/frontier/task/pristine

ENV HOME=/frontier PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /frontier

# The hidden workloads stay out of every layer of the train judge's image.
FROM common AS judge-train
COPY judge /judge
COPY train/scoring_config.json /judge/scoring_config.json
RUN echo "e4d5daf7c52da3f6d90ec9dfc5c7126d948c797d1de391a964d04907d51d4c23  /judge/scoring_config.json" | sha256sum --check --strict - \
    && ! grep --recursive --quiet --extended-regexp '2026091302|sift_q1k_np|sift_q10k|k1024' /judge

FROM common AS train
COPY --chmod=a+rX,a-w --from=judge-train /judge /opt/frontier/task
USER 65532:65532

FROM common AS eval
COPY --chmod=a+rX,a-w judge /opt/frontier/task
USER 65532:65532
