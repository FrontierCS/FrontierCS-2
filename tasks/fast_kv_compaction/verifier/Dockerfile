FROM runtime AS common

USER root
ARG DEBIAN_FRONTEND=noninteractive

RUN install --directory --owner=65532 --group=65532 /frontier \
    && useradd --uid 65532 --user-group --no-create-home --home-dir /frontier --shell /bin/sh frontier-verifier

LABEL org.opencontainers.image.title="FrontierCS2 verifier fast_kv_compaction" \
      dev.frontier.problem-id="fast_kv_compaction"

RUN ln --symbolic /pumpkin/out /frontier/output \
    && install --directory --owner=65532 --group=65532 /workspace

COPY --from=task-tools /verifier/*.py /lib/edit_scope.py /lib/isolate.py /lib/install_frontier_pth.py \
    /verifier-lease/fcs2_verifier_gpu.py /opt/frontier/
COPY --chmod=a+rX,a-w repo /opt/frontier/task/pristine
COPY --chmod=a+rX,a-w reference.patch /opt/frontier/task/reference.patch
COPY --chmod=a+rX,a-w generated/judge/config.yaml /opt/frontier/task/config.yaml
COPY generated/verifier/verifier.json /opt/frontier/verifier.json
COPY datasets/train.json datasets/eval.json /opt/frontier/datasets/
RUN /opt/frontier/runtime-python /opt/frontier/install_frontier_pth.py /opt/frontier \
    && /opt/frontier/runtime-python -c 'import isolate, zstandard, torch, vllm, transformers' \
    && printf '#!/bin/sh\nexec /opt/frontier/runtime-python /opt/frontier/verify.py "$@"\n' > /opt/frontier/verifier \
    && chmod 0444 /opt/frontier/verifier.json /opt/frontier/*.py \
    && chmod 0555 /opt/frontier /opt/frontier/verifier \
    && chmod --recursive a+rX,a-w /opt/frontier/datasets \
    && chmod a-w /opt/frontier/task /opt/frontier/task/pristine

ENV HOME=/frontier PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /frontier

# The final suite's articles stay out of every layer of the train judge's image.
FROM common AS judge-train
COPY judge /judge
COPY train/trim.py /trim.py
RUN /opt/frontier/runtime-python /trim.py /judge \
    && echo "c665b4ae70145064b5425add9dea8f8aa0292930cb2ae1c2088045a5b16fa022  /judge/evaluator.py" | sha256sum --check --strict - \
    && echo "6d61bf840f1ab1622ea8c29b03f5727c6a3408eac7ccbfdfbfc1bc6f0f5d111b  /judge/data/quality_subset.jsonl" | sha256sum --check --strict - \
    && echo "954175b05974dcda4540066cdb1c3c6017e09e3ae056633cee9a093fc710f4b6  /judge/targets/manifest.json" | sha256sum --check --strict -

FROM common AS train
COPY --chmod=a+rX,a-w --from=judge-train /judge /opt/frontier/task
USER 65532:65532

FROM common AS eval
COPY --chmod=a+rX,a-w judge /opt/frontier/task
USER 65532:65532
