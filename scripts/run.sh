#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1

for batch in 8 16 32; do
  env/bin/python scripts/simplify_gutenberg.py --limit 64 --split train \
    --batch-size "$batch" --output-dir "runs/gutenberg_bench/$batch"
done