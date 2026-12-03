#!/bin/bash
set -u
cd "$(dirname "$0")/.."
PY=./.venv/bin/python
for label in type queue; do
  for model in claude-sonnet-5-5 claude-opus-5-5; do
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
