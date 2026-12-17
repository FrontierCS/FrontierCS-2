FROM runtime AS common

USER root
ARG DEBIAN_FRONTEND=noninteractive
RUN install --directory --owner=65532 --group=65532 /frontier /workspace \
    && useradd --uid 65532 --user-group --no-create-home --home-dir /frontier --shell /bin/sh frontier-verifier

LABEL org.opencontainers.image.title="FrontierCS2 verifier representation_frechet_loss" \
      dev.frontier.problem-id="representation_frechet_loss"

RUN ln --symbolic /pumpkin/out /frontier/output

COPY --from=task-tools --chmod=0444 /verifier/*.py /lib/edit_scope.py /lib/isolate.py \
    /lib/install_frontier_pth.py /opt/frontier/
COPY --chmod=a+rX,a-w repo /opt/frontier/task/pristine
COPY --chmod=a+rX,a-w generated/judge/config.yaml /opt/frontier/task/config.yaml
COPY --chmod=0444 generated/verifier/verifier.json /opt/frontier/verifier.json
COPY --chmod=a+rX,a-w datasets/train.json datasets/eval.json /opt/frontier/datasets/
RUN /opt/frontier/runtime-python /opt/frontier/install_frontier_pth.py /opt/frontier \
    && /opt/frontier/runtime-python -c 'import torch, torchvision, timm, zstandard, scipy, yaml' \
    && printf '#!/bin/sh\nexec /opt/frontier/runtime-python /opt/frontier/verify.py "$@"\n' > /opt/frontier/verifier \
    && chmod 0555 /opt/frontier /opt/frontier/verifier \
    && chmod a-w /opt/frontier/datasets /opt/frontier/task /opt/frontier/task/pristine

ENV HOME=/frontier PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /frontier

# The final workloads' seeds stay out of every layer of the train judge's image.
FROM common AS judge-train
COPY judge /judge
COPY train/ /judge/
RUN echo "0d14aad785f42c3317c5352fb036bb817fb5b067c98bff2bd39295af409f957d  /judge/judge_deps/workloads.json" | sha256sum --check --strict - \
    && ! grep --recursive --quiet --extended-regexp '62869|83423|103997|73553|94109|114691|final-[0-9]' /judge

FROM common AS train
COPY --chmod=a+rX,a-w --from=judge-train /judge /opt/frontier/task
USER 65532:65532

FROM common AS eval
COPY --chmod=a+rX,a-w judge /opt/frontier/task
USER 65532:65532
