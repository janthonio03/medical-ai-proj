#!/usr/bin/env bash
set -euo pipefail
umask 077
case "${SLURMD_NODENAME:-}" in
    ariel-v[6-9]|ariel-v1[0-2]) ;;
    *) printf 'Unexpected Ariel node %s\n' "${SLURMD_NODENAME:-unset}" >&2; exit 2 ;;
esac
sha256sum --quiet -c SHA256SUMS
export CAST_SPATIAL_SOURCE=/nas2/data/janthonio03/maip/cast-spatial-slake-full
source "$CAST_SPATIAL_SOURCE/runtime_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
exec "$1" -B -u submit.py worker "$2"
