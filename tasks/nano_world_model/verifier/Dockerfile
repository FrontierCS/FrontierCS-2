FROM runtime AS common

USER root
ARG DEBIAN_FRONTEND=noninteractive
RUN install --directory --owner=65532 --group=65532 /frontier /workspace \
    && useradd --uid 65532 --user-group --no-create-home --home-dir /frontier --shell /bin/sh frontier-verifier

LABEL org.opencontainers.image.title="FrontierCS2 verifier nano_world_model" \
      dev.frontier.problem-id="nano_world_model"

RUN ln --symbolic /pumpkin/out /frontier/output

COPY --from=task-tools --chmod=0444 /verifier/*.py /lib/edit_scope.py /lib/isolate.py /lib/install_frontier_pth.py \
    /verifier-lease/fcs2_verifier_gpu.py /opt/frontier/
COPY --chmod=a+rX,a-w repo /opt/frontier/task/pristine
COPY --chmod=a+rX,a-w generated/judge/config.yaml /opt/frontier/task/config.yaml
COPY --chmod=0444 generated/verifier/verifier.json /opt/frontier/verifier.json
COPY --chmod=a+rX,a-w datasets/train.json datasets/eval.json /opt/frontier/datasets/
RUN /opt/frontier/runtime-python /opt/frontier/install_frontier_pth.py /opt/frontier \
    && /opt/frontier/runtime-python -c 'import torch, torchvision, lpips, piqa, zstandard, yaml' \
    && printf '#!/bin/sh\nexec /opt/frontier/runtime-python /opt/frontier/verify.py "$@"\n' > /opt/frontier/verifier \
    && chmod 0555 /opt/frontier /opt/frontier/verifier \
    && chmod a-w /opt/frontier/datasets /opt/frontier/task /opt/frontier/task/pristine

ENV HOME=/frontier PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /frontier

# Both images copy the judge from this stage or one built on it, so the maintenance tests
# (`test_evaluator.py`), which the evaluator never reads, are in none of their layers.
FROM common AS judge-full
COPY judge /judge
RUN /opt/frontier/runtime-python /judge/public_inputs.py /judge/judge_data /judge/public_data \
    && rm /judge/test_evaluator.py

# The final suite is for the final evaluation alone. `states.pth`, `actions.pth` and
# `seq_lengths.pth` hold every episode in one tensor each and stay.
FROM judge-full AS judge-train
RUN rm --recursive /judge/public_data/final /judge/judge_data/final_subset.json \
       /judge/judge_data/point_maze/obses/episode_315.pth /judge/judge_data/point_maze/obses/episode_565.pth \
    && ! grep --recursive --quiet --regexp='"traj_idx": 565' --regexp='"traj_idx": 315' /judge \
    && test "$(ls /judge/judge_data/point_maze/obses | tr '\n' ' ')" = 'episode_392.pth episode_791.pth '

FROM common AS train
COPY --chmod=a+rX,a-w --from=judge-train /judge /opt/frontier/task
USER 65532:65532

FROM common AS eval
COPY --chmod=a+rX,a-w --from=judge-full /judge /opt/frontier/task
USER 65532:65532
