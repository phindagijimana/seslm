#!/bin/bash
# One QLoRA learning-rate run on the SLURM interactive partition.
#   src/phase4_interactive.sh 1e-4 gpu:l40s.24g:1
#   src/phase4_interactive.sh 2e-4 gpu:l40s.24g:1 --max-steps 1 --limit 4
set -euo pipefail
cd "$(dirname "$0")/.."
LR="${1:?learning rate, 1e-4 or 2e-4}"
GRES="${2:?gres, for example gpu:l40s.24g:1}"
shift 2
mkdir -p results/phase4/lr_select/logs
TAG="${LR//\//-}"
LOCK="results/phase4/lr_select/${TAG}.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another ${LR} run holds ${LOCK}" >&2
  exit 0
fi
exec srun \
  --partition=interactive \
  --gres="$GRES" \
  --cpus-per-task=4 \
  --mem=20G \
  --time=08:00:00 \
  --job-name="seslm-p4-${TAG}" \
  --output="results/phase4/lr_select/logs/${TAG}-%j.out" \
  --error="results/phase4/lr_select/logs/${TAG}-%j.err" \
  env TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
  python3 src/phase4_qlora.py --lr "$LR" "$@"
