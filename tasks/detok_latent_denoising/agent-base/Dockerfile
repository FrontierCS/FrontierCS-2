# A mode change in a later layer would store every file again, so modes are set in this stage.
FROM runtime AS starter
USER root
# Only the solver-visible tree: the evaluator, reference and suites stay in the verifier's image.
COPY --from=task-tools /agent/bin/ /lib/edit_scope.py /frontier/task/bin/
COPY generated/agent/submission-policy.json /frontier/task/bin/submission-policy.json
COPY --from=readme /README.md /frontier/task/README.md
COPY repo /frontier/task/repo
RUN --mount=type=bind,from=task-tools,source=/agent-permissions.sh,target=/agent-permissions.sh \
    ln --symbolic /frontier/task/bin/prepare_workspace.sh /frontier/task/prepare_workspace.sh \
    && ln --symbolic /frontier/task/bin/make_submission.sh /frontier/task/make_submission.sh \
    && sh /agent-permissions.sh '*.sh'

FROM runtime

USER root
ARG DEBIAN_FRONTEND=noninteractive
# The starter's `frontier-bench.sh` runs `python`, which the image names `python3` only.
RUN install --directory --owner=1000 --group=1000 /workspace \
    && ln --symbolic /usr/bin/python3 /usr/local/bin/python \
    && useradd --uid 1000 --user-group --no-create-home --home-dir /workspace --shell /bin/bash ubuntu

LABEL org.opencontainers.image.title="FrontierCS2 task detok_latent_denoising" \
      dev.frontier.problem-id="detok_latent_denoising"

# A `COPY` of a directory drops its own mode, so /frontier is copied to keep /frontier/task's.
COPY --from=starter /frontier /frontier

USER 1000:1000
ENV HOME=/workspace TMPDIR=/workspace PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /workspace
