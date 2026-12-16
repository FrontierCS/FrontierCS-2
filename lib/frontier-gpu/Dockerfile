# Outside /workspace, which the agent's sandbox fills at its start.
FROM agent-base
COPY --chmod=0555 frontier_gpu.py /opt/frontier/candidate/bin/frontier-gpu
# `COPY` gives created directories its `--chmod` mode and the image runs as the agent, so no `RUN`
# can fix them later: `a+rX,a-w` makes the skill 0444 and its directories 0755.
COPY --chmod=a+rX,a-w SKILL.md /opt/frontier/candidate/skills/frontier-gpu/SKILL.md
