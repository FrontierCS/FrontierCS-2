FROM runtime

USER root
# The submission tools run `/usr/bin/python3`; this base's Python is at /usr/local/bin.
RUN ln --symbolic /usr/local/bin/python3 /usr/bin/python3 \
    && useradd --uid 1000 --user-group --no-create-home --home-dir /workspace --shell /bin/bash ubuntu \
    && install --directory --owner=1000 --group=1000 /workspace

LABEL org.opencontainers.image.title="FrontierCS2 task flow_opd" \
      dev.frontier.problem-id="flow_opd"

# Only the solver-visible tree: the evaluator, reference, workloads and corpora stay in the verifier's image.
COPY --from=task-tools --chmod=0555 /agent/bin/make_submission.sh /agent/bin/prepare_workspace.sh /frontier/task/bin/
COPY --from=task-tools --chmod=0444 /agent/bin/fcs2_submission.py /lib/edit_scope.py /frontier/task/bin/
COPY --chmod=a+rX,a-w generated/agent/submission-policy.json /frontier/task/bin/submission-policy.json
COPY --chmod=a+rX,a-w --from=readme /README.md /frontier/task/README.md
COPY --chmod=a+rX,a-w repo /frontier/task/repo
RUN ln --symbolic /frontier/task/bin/prepare_workspace.sh /frontier/task/prepare_workspace.sh \
    && ln --symbolic /frontier/task/bin/make_submission.sh /frontier/task/make_submission.sh \
    && chmod a-w /frontier/task /frontier/task/bin /frontier/task/repo

USER 1000:1000
ENV HOME=/workspace TMPDIR=/workspace PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /workspace
