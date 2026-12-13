#!/bin/bash
# Wait for the frozen learning rate, then start the next Phase 4 arms.
# Arm B at 1.7B is the winning shuffled run. This launches arm B at 8B
# and arm D at 1.7B. Arm C and Phase 5 stay waiting.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/phase4/logs
echo "waiting for results/phase4/lr_select/LR.txt"
while [ ! -f results/phase4/lr_select/LR.txt ]; do
  sleep 60
done
echo "frozen rate:"
cat results/phase4/lr_select/LR.txt
python3 src/phase4_arm.py --point-arm-b

launch() {
  local model="$1"
  local arm="$2"
  local mem="$3"
  local tag
  tag="$(echo "$model" | tr '[:upper:]' '[:lower:]')-arm${arm}"
  local lock="results/phase4/${tag}.lock"
  exec 9>"$lock"
  if ! flock -n 9; then
    echo "another ${tag} run holds ${lock}" >&2
    return 0
  fi
  srun \
    --partition=interactive \
    --gres=gpu:l40s.24g:1 \
    --cpus-per-task=4 \
    --mem="$mem" \
    --time=11:00:00 \
    --job-name="seslm-${tag}" \
    --output="results/phase4/logs/${tag}-%j.out" \
    --error="results/phase4/logs/${tag}-%j.err" \
    env TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
    python3 src/phase4_arm.py --model "$model" --arm "$arm"
}

launch Qwen3-8B B 24G &
launch Qwen3-1.7B D 20G &
wait
