from datasets import load_dataset
from pathlib import Path
import json

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "wikilarge"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

dataset = load_dataset("eilamc14/wikilarge-clean")

train = dataset["train"].shuffle(seed=42).select(range(50_000))

with open(OUTPUT_DIR / "train.jsonl", "w", encoding="utf-8") as f:
    for row in train:
        example = {
            "input": row["target"],
            "target": row["source"]
        }
        f.write(json.dumps(example, ensure_ascii=False) + "\n")

print(f"Saved {len(train)} examples.")