import json
from pathlib import Path

FINAL = Path(__file__).resolve().parents[1] / "data" / "final"


def main():
    datasets = sorted(FINAL.glob("*/train.jsonl"))
    if not datasets:
        raise FileNotFoundError(f"No datasets found under {FINAL}")

    for split, output in (("train", "train"), ("validation", "val")):
        count = 0
        with (FINAL / f"{output}.jsonl").open("w", encoding="utf-8") as out:
            for train_path in datasets:
                with train_path.with_name(f"{split}.jsonl").open(encoding="utf-8") as rows:
                    for line in rows:
                        row = json.loads(line)
                        pair = {"source": row["input"], "target": row["target"]}
                        out.write(json.dumps(pair, ensure_ascii=False) + "\n")
                        count += 1
        print(f"{output}: {count:,}")


if __name__ == "__main__":
    main()
