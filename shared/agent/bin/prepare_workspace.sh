#!/bin/sh
# Copy the read-only starter into a git repository for make_submission.sh to diff.
set -eu

destination=${1:-/workspace/repo}
case "$destination" in
  /workspace/*) ;;
  *) echo "destination must be below /workspace" >&2; exit 2 ;;
esac
if [ -e "$destination" ]; then
  echo "destination already exists: $destination" >&2
  exit 2
fi

cp -a /frontier/task/repo "$destination"
chmod -R u+rwX "$destination"
git -C "$destination" init --quiet
git -C "$destination" config user.name frontier-task-baseline
git -C "$destination" config user.email frontier-task-baseline@invalid
git -C "$destination" add --all
git -C "$destination" commit --quiet --message baseline
# make_submission.sh diffs against this, so later commits still count.
git -C "$destination" update-ref refs/frontier/baseline HEAD
install -d -m 0700 /workspace/payload
printf '%s\n' "$destination"
