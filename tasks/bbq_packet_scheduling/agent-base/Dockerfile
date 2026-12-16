ARG AGENT_BASE

# The starter under /frontier/task with its final modes. A mode change in a later layer would
# store every file again, so the modes are set in a stage of their own, which the image copies in
# one layer.
FROM ${AGENT_BASE} AS starter
# The solver-visible tree, and nothing else: the evaluator, reference and held-out cases are in
# the verifier's image only. The repository's submission tools replace the base's.
COPY --from=task-tools /agent/bin/ /lib/edit_scope.py /frontier/task/bin/
COPY generated/agent/submission-policy.json /frontier/task/bin/submission-policy.json
COPY --from=readme /README.md /frontier/task/README.md
COPY repo /frontier/task/repo
RUN --mount=type=bind,from=task-tools,source=/agent-permissions.sh,target=/agent-permissions.sh \
    sh /agent-permissions.sh '*.sh'

FROM ${AGENT_BASE}

ARG DEBIAN_FRONTEND=noninteractive
# The task's Python packages, as the source pins them, with the packages they need, each file
# pinned by SHA-256 (`requirements.in` is the source's list; `requirements.txt` is `uv pip
# compile --generate-hashes` of it, which `pip` installs under `--require-hashes`).
ENV YOWASP_CACHE_DIR=/opt/yowasp-cache
COPY agent-base/requirements.txt /tmp/requirements.txt
# The task's packages, from the same Ubuntu 24.04 snapshot, then its Python packages, the `sv2v`
# release the source fetches (its archive and its binary each checked against a SHA-256) and the
# Yosys cache warmed to /opt/yowasp-cache. The agent runs as uid 1000, the base image's `ubuntu`,
# which owns /workspace. The `verilator` wheel leaves
# `CFG_CXXFLAGS_PCH_I` empty in verilated.mk, so a design split into several C++ files fails to
# compile; the `sed` sets it to `-include`.
RUN --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_install.sh bubblewrap build-essential ca-certificates git python-is-python3 python3 python3-pip \
    && PIP_BREAK_SYSTEM_PACKAGES=1 pip3 install --no-cache-dir --require-hashes --only-binary=:all: --no-deps --requirement /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && sed -i 's/^CFG_CXXFLAGS_PCH_I = $/CFG_CXXFLAGS_PCH_I = -include/' /usr/local/lib/python3.12/dist-packages/verilator/include/verilated.mk \
    && grep -qx 'CFG_CXXFLAGS_PCH_I = -include' /usr/local/lib/python3.12/dist-packages/verilator/include/verilated.mk \
    && python3 -c 'import hashlib, io, pathlib, urllib.request, zipfile; data = urllib.request.urlopen("https://github.com/zachjs/sv2v/releases/download/v0.0.13/sv2v-Linux.zip", timeout=120).read(); assert hashlib.sha256(data).hexdigest() == "552799a1d76cd177b9b4cc63a3e77823a3d2a6eb4ec006569288abeff28e1ff8"; binary = zipfile.ZipFile(io.BytesIO(data)).read("sv2v-Linux/sv2v"); assert hashlib.sha256(binary).hexdigest() == "b80a8ac6212aa72a196d9d6129cda35f16dbfa799ec61848c46321f845b6b635"; path = pathlib.Path("/usr/local/bin/sv2v"); path.write_bytes(binary); path.chmod(0o555)' \
    && sv2v --version \
    && yowasp-yosys -V \
    && chmod --recursive a+rX /opt/yowasp-cache \
    && install --directory --owner=1000 --group=1000 /workspace

LABEL org.opencontainers.image.title="FrontierCS2 task bbq_packet_scheduling" \
      dev.frontier.problem-id="bbq_packet_scheduling"

# A `COPY` of a directory takes its contents but not its own mode, so /frontier is copied to keep
# /frontier/task's.
COPY --from=starter /frontier /frontier

USER 1000:1000
ENV HOME=/workspace TMPDIR=/workspace PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /workspace
