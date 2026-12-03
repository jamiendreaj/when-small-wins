#!/bin/bash
# All twelve frontier runs: 3 models x 2 prompt styles x 2 labels, 1,000 tickets each.
set -u
cd "$(dirname "$0")/.."
PY=./.venv/bin/python
for label in type queue; do
  for model in claude-haiku-5-5 claude-sonnet-5-5 claude-opus-5-5; do
    for style in plain examples; do
      echo ""
      echo "=============================================================="
      echo "RUN  $model | $style | $label | $(date '+%H:%M:%S')"
      echo "=============================================================="
      $PY src/arm45_api.py --label "$label" --model "$model" --style "$style" \
          --n 1000 --workers 8 --latency-sample 40 || echo "RUN FAILED: $model $style $label"
    done
  done
done
echo ""
echo "ALL RUNS FINISHED $(date '+%H:%M:%S')"
