#!/usr/bin/env bash
set -euo pipefail
umask 077
case "${SLURMD_NODENAME:-}" in
  ariel-v[6-9]|ariel-v1[0-2]) ;;
  *) printf '%s\n' "Unexpected Ariel node: ${SLURMD_NODENAME:-unset}" >&2; exit 2 ;;
esac
sha256sum --quiet -c SHA256SUMS
source ./runtime_env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
exec "$1" -B -u full.py worker "$2"
