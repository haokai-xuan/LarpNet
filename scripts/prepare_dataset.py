import json
import random
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASETS = ("wikilarge", "3lf", "informal_standard_english")


def input_key(line):
    return " ".join(json.loads(line)["input"].casefold().split())


def main():
    rng = random.Random(42)
    datasets = {
        name: (DATA_DIR / "raw" / name / "train.jsonl").read_text(encoding="utf-8").splitlines()
        for name in DATASETS
    }
    keys = {name: [input_key(line) for line in rows] for name, rows in datasets.items()}
    counts = Counter(key for dataset_keys in keys.values() for key in dataset_keys)
    for name, rows in datasets.items():
        validation_size = round(len(rows) * 0.05)
        eligible = [index for index, key in enumerate(keys[name]) if counts[key] == 1]
        validation = set(rng.sample(eligible, validation_size))
        destination = DATA_DIR / "final" / name
        destination.mkdir(parents=True, exist_ok=True)
        with (
            (destination / "train.jsonl").open("w", encoding="utf-8") as train,
            (destination / "validation.jsonl").open("w", encoding="utf-8") as val,
        ):
            for index, row in enumerate(rows):
                output = val if index in validation else train
                output.write(row + "\n")
        print(f"{name}: {len(rows) - validation_size:,} train + {validation_size:,} validation")


if __name__ == "__main__":
    main()
