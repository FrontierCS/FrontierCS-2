#!/bin/sh
# Makes a build that clones `https://github.com/<repository>` by tag get the pinned commit, by
# redirecting GitHub system-wide to local mirrors.
#
#     git_mirror.sh PINS MIRROR_DIRECTORY
#
# PINS has a line `<owner>/<repository> <tag> <commit>` for each repository.
set -eu
pins=$1
mirror=$2
while read -r repository tag commit; do
    git init --quiet --bare "$mirror/$repository"
    git -C "$mirror/$repository" fetch --quiet --depth 1 "https://github.com/$repository" "$commit"
    test "$(git -C "$mirror/$repository" rev-parse FETCH_HEAD)" = "$commit"
    git -C "$mirror/$repository" tag "$tag" "$commit"
done < "$pins"
git config --system "url.file://$mirror/.insteadOf" https://github.com/
