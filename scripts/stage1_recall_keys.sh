#!/usr/bin/env bash
# Recall (with start token) + keys over every recalled fact, for each model.
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS=(${MODELS:-Qwen/Qwen2.5-1.5B ibm-granite/granite-3.1-2b-base Qwen/Qwen2.5-7B mistralai/Mistral-7B-v0.1})
for M in "${MODELS[@]}"; do
  uv run python -m platogym.recall --model "$M" 2>&1 | grep -E "recalled|Error|Traceback" || true
done
for M in "${MODELS[@]}"; do
  uv run python -m platogym.keys --model "$M" 2>&1 | grep -E -- "->|Error|Traceback" || true
done
