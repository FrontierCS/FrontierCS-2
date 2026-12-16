#!/bin/sh
#     apt_install.sh PACKAGE...
#
# The snapshot archive fails some requests with server errors, more than apt's own retries ride
# out, so the update and the download are retried as a whole before installing offline.
set -eu
retry() { for attempt in $(seq 30); do "$@" && return; sleep 5; done; return 1; }
retry apt-get update --error-on=any
retry apt-get install --yes --no-install-recommends --download-only "$@"
apt-get install --yes --no-install-recommends --no-download "$@"
rm --recursive --force /var/lib/apt/lists/*
