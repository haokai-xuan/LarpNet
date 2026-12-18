import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from datasets import load_dataset

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
DATASETS = (
    ("stellahj/3lf", "3lf", "informal", "formal"),
    (
        "Bendang/Informal-Standard-English-Corpus",
        "informal_standard_english",
        "informal_english",
        "normalized_english",
    ),
)


def main():
    for dataset_id, directory, input_column, target_column in DATASETS:
        train = load_dataset(dataset_id, split="train")
        destination = OUTPUT_DIR / directory / "train.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)

        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as output:
            temporary_path = Path(output.name)
            try:
                for row in train:
                    example = {"input": row[input_column], "target": row[target_column]}
                    output.write(json.dumps(example, ensure_ascii=False) + "\n")
                output.close()
                temporary_path.replace(destination)
            finally:
                temporary_path.unlink(missing_ok=True)

        print(f"Saved {len(train):,} pairs to {destination}")


if __name__ == "__main__":
    main()
