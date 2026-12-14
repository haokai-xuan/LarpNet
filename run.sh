for batch in 8 16 32; do
  env/bin/python simplify_gutenberg.py --limit 64 --split train \
    --batch-size "$batch" --output-dir "data/gutenberg_bench/$batch"
done