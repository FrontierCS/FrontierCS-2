#!/bin/sh
# Downloads pinned files so that a build which would fetch them finds them in place.
#
#     download.sh PINS DIRECTORY
#
# PINS has a line `<sha256> <url> <path>` for each file, saved at DIRECTORY/<path>.
set -eu
pins=$1
directory=$2
while read -r sha256 url path; do
    mkdir -p "$directory/$(dirname "$path")"
    curl --fail --silent --show-error --location --retry 5 --output "$directory/$path" "$url"
    echo "$sha256  $directory/$path" | sha256sum --check --strict --quiet -
done < "$pins"
