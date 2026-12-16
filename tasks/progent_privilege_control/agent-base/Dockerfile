ARG AGENT_BASE

# The starter under /frontier/task with its final modes. A mode change in a later layer would
# store every file again, so the modes are set in a stage of their own, which the image copies in
# one layer.
FROM ${AGENT_BASE} AS starter
# The solver-visible tree: the split, the reference measurements, the full upstream tree and the
# attacker-identity generator are in the verifier's image only. The submission tools are the
# repository's `shared/` ones.
COPY --from=task-tools /agent/bin/ /lib/edit_scope.py /frontier/task/bin/
COPY generated/agent/submission-policy.json /frontier/task/bin/submission-policy.json
COPY --from=readme /README.md /frontier/task/README.md
COPY repo /frontier/task/repo

RUN find /frontier/task -type d -exec chmod 0555 {} + \
    && find /frontier/task/bin -type f -exec chmod 0444 {} + \
    && chmod 0555 /frontier/task/bin/*.sh \
    && find /frontier/task/repo -type f -exec chmod 0444 {} + \
    && find /frontier/task/repo -type f -name '*.sh' -exec chmod 0555 {} + \
    && chmod 0555 /frontier/task/repo/tools/run_episodes.py \
    && chmod 0444 /frontier/task/README.md

FROM ${AGENT_BASE}

ARG DEBIAN_FRONTEND=noninteractive
# `requirements.txt` is `uv pip compile --generate-hashes --no-deps requirements.in`, which is the
# source's `repo/tools/requirements-lock.txt`. `/opt/progent/no-key` stands in for the key file
# the episode runner reads: the model endpoint holds the key and drops the client's.
COPY agent-base/requirements.txt /opt/progent/requirements.txt
RUN --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_install.sh ca-certificates git libseccomp2 python3 python3-venv \
    && python3 -m venv /opt/progent/venv \
    && /opt/progent/venv/bin/pip install --no-cache-dir --require-hashes --only-binary=:all: --no-deps --requirement /opt/progent/requirements.txt \
    && /opt/progent/venv/bin/python -c "import openai, pydantic, jsonschema, docstring_parser, z3, yaml, langchain" \
    && printf 'unused\n' > /opt/progent/no-key \
    && chmod 0444 /opt/progent/no-key \
    && install --directory --owner=1000 --group=1000 /workspace

LABEL org.opencontainers.image.title="FrontierCS2 task progent_privilege_control" \
      dev.frontier.problem-id="progent_privilege_control"

# A `COPY` of a directory takes its contents but not its own mode, so /frontier is copied to keep
# /frontier/task's.
COPY --from=starter /frontier /frontier

USER 1000:1000
ENV HOME=/workspace TMPDIR=/workspace PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH=/opt/progent/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WORKDIR /workspace
