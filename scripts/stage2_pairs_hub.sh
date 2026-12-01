#!/usr/bin/env bash
# Splits (3 seeds) -> pairwise swaps (layer search on seed 0; seeds 1-2 reuse those layers) -> 4-model hub (3 seeds).
# Assumes stage1 (recall + keys with start token) is done.
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=(0 1 2)
PAIRS=(
  "Qwen/Qwen2.5-1.5B ibm-granite/granite-3.1-2b-base 8"
  "mistralai/Mistral-7B-v0.1 Qwen/Qwen2.5-7B 6"
)
HUB=(Qwen2.5-1.5B granite-3.1-2b-base Qwen2.5-7B Mistral-7B-v0.1)
quiet() { grep -v -e Warn -e Redirects -e Loading -e clean_up -e '%|' -e '^  la=' || true; }
sfx() { [ "$1" = 0 ] && echo "" || echo "__s$1"; }

for s in "${SEEDS[@]}"; do
  uv run python -m platogym.splits --models "${HUB[@]}" --name hub4 --seed "$s" | grep -v relations
  for pair in "${PAIRS[@]}"; do
    read -r A B _ <<<"$pair"
    uv run python -m platogym.splits --models "${A##*/}" "${B##*/}" --seed "$s" | grep -v relations
  done
done

for pair in "${PAIRS[@]}"; do
  read -r A B GRID <<<"$pair"
  S="${A##*/}__${B##*/}"
  for dir in "$A $B" "$B $A"; do
    read -r D R <<<"$dir"
    for s in "${SEEDS[@]}"; do
      out="runs/${D##*/}__to__${R##*/}$(sfx "$s").json"
      [ -f "$out" ] && continue
      echo "--- ${D##*/} -> ${R##*/} seed $s"
      if [ "$s" = 0 ]; then
        LAYERS=()
      else
        LAYERS=(--layers $(python3 -c "import json;d=json.load(open('runs/${D##*/}__to__${R##*/}.json'))['layers'];print(d['donor'],d['recipient'])"))
      fi
      uv run python -m platogym.swap --donor "$D" --recipient "$R" --split "$S$(sfx "$s")" --seed "$s" \
        --grid-points "$GRID" ${LAYERS[@]+"${LAYERS[@]}"} 2>&1 | quiet | grep -E 'best val|"rotation"|"self_swap"|"masked_rotation"|->|Error|Traceback' || true
    done
  done
done

for s in "${SEEDS[@]}"; do
  echo "--- hub seed $s"
  uv run python -m platogym.hub --split hub4 --seed "$s" 2>&1 | quiet | grep -E ' -> |Error|Traceback' || true
done
