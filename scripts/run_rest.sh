#!/usr/bin/env bash
# Everything after stage 1, in order (GPU jobs run one at a time): pairs + hub, fix comparison, prediction.
set -uo pipefail
cd "$(dirname "$0")/.."
echo "== stage2 $(date +%T)"; ./scripts/stage2_pairs_hub.sh
echo "== compare_fixes $(date +%T)"; PLATOGYM_NO_START=1 PYTHONPATH=. uv run python scripts/compare_fixes.py 2>&1 | grep -E '^\{|Error|Traceback'
echo "== predict_layers $(date +%T)"; PYTHONPATH=. uv run python scripts/predict_layers.py 2>&1 | grep -E '^\{|Error|Traceback'
echo "== predict_transfer $(date +%T)"; PYTHONPATH=. uv run python scripts/predict_transfer.py 2>&1 | grep -vE 'Warn|Loading|%\|'
echo "== done $(date +%T)"
