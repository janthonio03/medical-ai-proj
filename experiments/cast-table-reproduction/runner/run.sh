#!/usr/bin/env bash
set -euo pipefail
umask 077
project=/nas2/data/janthonio03/maip
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ "$(pwd -P)" == "$project"/slake-decoding-* ]]
sha256sum --quiet -c SHA256SUMS
export CAST_SPATIAL_SOURCE="$project/cast-spatial-slake-full"
source "$CAST_SPATIAL_SOURCE/runtime_env.sh"
exec "$project/cast-rebuild/.envs/cast-phi/bin/python" -B -u submit.py "$@"
