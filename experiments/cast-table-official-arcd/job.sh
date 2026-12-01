#!/usr/bin/env bash
set -euo pipefail
case "${SLURMD_NODENAME:-}" in
  ariel-v[6-9]|ariel-v1[0-2]) ;;
  *) echo "Unexpected Ariel node: ${SLURMD_NODENAME:-unset}" >&2; exit 1 ;;
esac
[[ ${SLURM_JOB_PARTITION:-} == debug_ugrad ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/work/cache/huggingface"
export TMPDIR="$PWD/work/tmp"
mkdir -p "$HF_HOME" "$TMPDIR"
exec /nas2/data/janthonio03/maip/cast-rebuild/.envs/cast-phi/bin/python -B ariel.py worker "$1" "$2" "$SLURM_ARRAY_TASK_ID"
