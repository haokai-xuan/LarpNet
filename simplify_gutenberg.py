import argparse
import json
from contextlib import ExitStack
from itertools import batched, islice
from pathlib import Path

from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
SPLITS = ("train", "validation")
PROMPT = """Rewrite the sentence below in natural, everyday English.
Simplify sophisticated vocabulary, archaic expressions, idioms, and complex grammar.
Preserve the meaning, tense, emotional tone, ambiguity, and factual details.
Do not summarize, add information, or omit details. Return only the rewrite.

{target}"""


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def main():
    parser = argparse.ArgumentParser(description="Generate everyday English for Gutenberg targets.")
    parser.add_argument("--limit", type=int, help="Maximum number of new pairs to generate")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "splits" / "gutenberg")
    parser.add_argument("--split", choices=SPLITS, help="Generate pairs for only this split")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")

    splits = (args.split,) if args.split else SPLITS
    paths = {split: args.output_dir / f"{split}.jsonl" for split in splits}
    completed = {
        row["id"] for path in paths.values() if path.exists() for row in read_rows(path)
    }
    pending = (
        row for row in read_rows(DATA_DIR / "gutenberg_targets.jsonl")
        if row["split"] in splits and row["id"] not in completed
    )
    rows = list(islice(pending, args.limit)) if args.limit is not None else list(pending)
    if not rows:
        print("All selected targets already have pairs.")
        return

    try:
        from mlx_lm import batch_generate, load
    except ModuleNotFoundError as error:
        if error.name != "mlx_lm":
            raise
        parser.exit(1, "Install MLX-LM first with: env/bin/python -m pip install mlx-lm\n")

    model, tokenizer = load(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, tqdm(total=len(rows), unit="pair", desc="Gutenberg") as progress:
        outputs = {
            split: stack.enter_context(path.open("a", encoding="utf-8"))
            for split, path in paths.items()
        }
        for batch in batched(rows, args.batch_size):
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": PROMPT.format(target=row["target"])}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                for row in batch
            ]
            results = batch_generate(model, tokenizer, prompts, max_tokens=128, verbose=False)
            for row, rewrite in zip(batch, results.texts, strict=True):
                rewrite = rewrite.strip()
                if not rewrite:
                    tqdm.write(f"Skipped empty rewrite for {row['id']}")
                else:
                    output = outputs[row["split"]]
                    output.write(json.dumps(dict(row, input=rewrite), ensure_ascii=False) + "\n")
                    output.flush()
                progress.update()


if __name__ == "__main__":
    main()
