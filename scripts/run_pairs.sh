#!/usr/bin/env bash
# Full pipeline for the model pairs below: splits -> keys -> swaps (both directions,
# plain rotation and outlier-masked rotation). Assumes data/facts.jsonl and recall files exist.
set -euo pipefail
cd "$(dirname "$0")/.."

PAIRS=(
  "Qwen/Qwen2.5-1.5B ibm-granite/granite-3.1-2b-base 8"
  "mistralai/Mistral-7B-v0.1 Qwen/Qwen2.5-7B 6"
)
quiet() { grep -v -e Warn -e Redirects -e Loading -e clean_up -e '%|' || true; }

for pair in "${PAIRS[@]}"; do
  read -r A B GRID <<<"$pair"
  a=${A##*/}; b=${B##*/}; S="${a}__${b}"
  echo "=== $S ==="
  uv run python -m platogym.splits --models "$a" "$b" 2>&1 | quiet
  for M in "$A" "$B"; do uv run python -m platogym.keys --model "$M" --split "$S" 2>&1 | quiet; done
  for dir in "$A $B" "$B $A"; do
    read -r D R <<<"$dir"
    for ratio in 0 20; do
      echo "--- ${D##*/} -> ${R##*/}  outlier-ratio=$ratio"
      uv run python -m platogym.swap --donor "$D" --recipient "$R" --split "$S" \
        --outlier-ratio "$ratio" --outlier-fill mean --grid-points "$GRID" 2>&1 | quiet
    done
  done
done
