# The candidate machine's CPU-only companion container `ctx`, beside the PPO process's `main`:
# the task's runtime (`runtime/Dockerfile`), so the submission's trajectory construction runs on
# the interpreter and packages it was written for, and the user 1000 that owns /workspace, where
# the judge puts the submission's files and its server (judge/ctx_rpc.py). Nothing of the judge
# is in the image.
FROM runtime

USER root
RUN useradd --uid 1000 --user-group --no-create-home --home-dir /workspace --shell /bin/bash ubuntu \
    && install --directory --owner=1000 --group=1000 /workspace

LABEL org.opencontainers.image.title="FrontierCS2 ctx companion ragen_multi_turn_rl" \
      dev.frontier.problem-id="ragen_multi_turn_rl"

USER 1000:1000
ENV HOME=/workspace TMPDIR=/workspace PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /workspace
