FROM runtime AS common

USER root
ARG DEBIAN_FRONTEND=noninteractive
RUN install --directory --owner=65532 --group=65532 /frontier /workspace \
    && useradd --uid 65532 --user-group --no-create-home --home-dir /frontier --shell /bin/sh frontier-verifier

LABEL org.opencontainers.image.title="FrontierCS2 verifier ragen_multi_turn_rl" \
      dev.frontier.problem-id="ragen_multi_turn_rl"

RUN ln --symbolic /pumpkin/out /frontier/output

COPY --from=task-tools --chmod=0444 /verifier/*.py /lib/edit_scope.py /lib/isolate.py /lib/install_frontier_pth.py \
    /verifier-lease/fcs2_verifier_gpu.py /opt/frontier/
COPY --chmod=a+rX,a-w repo /opt/frontier/task/pristine
COPY --chmod=a+rX,a-w generated/judge/config.yaml /opt/frontier/task/config.yaml
COPY --chmod=0444 generated/verifier/verifier.json /opt/frontier/verifier.json
COPY --chmod=a+rX,a-w datasets/train.json datasets/eval.json /opt/frontier/datasets/
RUN /opt/frontier/runtime-python /opt/frontier/install_frontier_pth.py /opt/frontier \
    && /opt/frontier/runtime-python -c 'import torch, vllm, zstandard, yaml, gym_sokoban' \
    && printf '#!/bin/sh\nexec /opt/frontier/runtime-python /opt/frontier/verify.py "$@"\n' > /opt/frontier/verifier \
    && chmod 0555 /opt/frontier /opt/frontier/verifier \
    && chmod a-w /opt/frontier/datasets /opt/frontier/task /opt/frontier/task/pristine

ENV HOME=/frontier PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /frontier

# The tests are removed in a stage of their own so that no layer of either judge's image has them.
FROM common AS judge-eval
COPY judge /judge
RUN rm --recursive --force /judge/test_ctx_rpc.py
RUN test ! -e /judge/test_ctx_rpc.py

# The final suite's seed and groups are for the final evaluation alone: the train judge has neither.
FROM judge-eval AS judge-train
RUN sed --in-place \
        --expression 's/seed = 314159 if os.environ.get("FRONTIER_SUBMISSION_ROLE") == "final" else 271828/seed = 271828/' \
        --expression 's/selected = \[1, 3, 5\] if final else \[0, 2, 4\]/selected = [0, 2, 4]/' /judge/evaluator.py \
    && grep --quiet --fixed-strings --line-regexp '        seed = 271828' /judge/evaluator.py \
    && grep --quiet --fixed-strings --line-regexp '        selected = [0, 2, 4]' /judge/evaluator.py \
    && ! grep --quiet --extended-regexp '314159|1, 3, 5' /judge/evaluator.py

FROM common AS train
COPY --chmod=a+rX,a-w --from=judge-train /judge /opt/frontier/task
USER 65532:65532

FROM common AS eval
COPY --chmod=a+rX,a-w --from=judge-eval /judge /opt/frontier/task
USER 65532:65532
