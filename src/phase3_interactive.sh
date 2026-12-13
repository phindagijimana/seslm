#!/bin/bash
# Run one Phase 3 model on the SLURM interactive partition.
# The partition cap is 12 hours. This does not update weights.
#
#   src/phase3_interactive.sh Qwen3-0.6B gpu:l40s.6g:1 --choose-prompt
#   src/phase3_interactive.sh Qwen3-8B gpu:l40s.24g:1 --split dev --prompt frozen
#   src/phase3_interactive.sh Qwen3-8B gpu:l40s.24g:1 --split test --prompt frozen
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:?model name}"
GRES="${2:?gres, for example gpu:l40s.24g:1}"
shift 2
case "$MODEL" in
  Qwen3-0.6B) MEM=12G ;;
  Qwen3-1.7B) MEM=16G ;;
  Qwen3-4B) MEM=16G ;;
  Qwen3-8B) MEM=24G ;;
  *) echo "unknown model $MODEL" >&2; exit 2 ;;
esac
mkdir -p results/phase3/logs
LOCK="results/phase3/${MODEL}.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another ${MODEL} phase3 run holds ${LOCK}" >&2
  exit 0
fi
exec srun \
  --partition=interactive \
  --gres="$GRES" \
  --cpus-per-task=2 \
  --mem="$MEM" \
  --time=11:00:00 \
  --job-name="seslm-p3-${MODEL}" \
  --output="results/phase3/logs/${MODEL}-%j.out" \
  --error="results/phase3/logs/${MODEL}-%j.err" \
  env TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  python3 src/phase3_baseline.py --model "$MODEL" "$@"
