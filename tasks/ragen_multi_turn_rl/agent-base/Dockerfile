FROM runtime

USER root
ARG DEBIAN_FRONTEND=noninteractive
RUN useradd --uid 1000 --user-group --no-create-home --home-dir /workspace --shell /bin/bash ubuntu \
    && install --directory --owner=1000 --group=1000 /workspace

LABEL org.opencontainers.image.title="FrontierCS2 task ragen_multi_turn_rl" \
      dev.frontier.problem-id="ragen_multi_turn_rl"

COPY --chmod=0555 gpu/task_runtime.py /opt/frontier/task-runtime
RUN /opt/frontier/runtime-python /opt/frontier/task-runtime --snapshot

# Only the solver-visible tree: the evaluator, reference and final suite stay in the verifier's image.
COPY --from=task-tools --chmod=0555 /agent/bin/make_submission.sh /agent/bin/prepare_workspace.sh /frontier/task/bin/
COPY --from=task-tools --chmod=0444 /agent/bin/fcs2_submission.py /lib/edit_scope.py /frontier/task/bin/
COPY --chmod=0444 generated/agent/submission-policy.json /frontier/task/bin/
COPY --chmod=a+rX,a-w --from=readme /README.md /frontier/task/README.md
COPY --chmod=a+rX,a-w repo /frontier/task/repo
RUN ln --symbolic /frontier/task/bin/prepare_workspace.sh /frontier/task/prepare_workspace.sh \
    && ln --symbolic /frontier/task/bin/make_submission.sh /frontier/task/make_submission.sh

USER 1000:1000
ENV HOME=/workspace TMPDIR=/workspace PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /workspace
