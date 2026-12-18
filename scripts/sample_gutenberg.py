import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

from books import BOOKS, QUOTAS

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BOUNDARY = re.compile(r"(?im)^\*{3}\s*(START|END) OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*$")
SENTENCE_BREAK = re.compile(r"""([.!?]+[”’"']?)(?:\s+|$)(?=[“"‘']?[A-Z]|$)""")
ABBREVIATION = re.compile(r"(?i)\b(?:Mr|Mrs|Ms|Dr|St|Prof|Rev|Etc|[A-Z])\.$")
WORD = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*")
HEADING = re.compile(r"^(?:(?:chapter|book|part|act)\s+[IVXLCDM\d]+\b|contents\b)", re.I)
METADATA = re.compile(r"^(?:transcribed|produced|proofread|illustrated)\b|https?://|\S+@\S+", re.I)


def body(path, book_id):
    text = path.read_text(encoding="utf-8-sig")
    markers = list(BOUNDARY.finditer(text))
    start = next((marker.end() for marker in markers if marker[1] == "START"), None)
    end = next((marker.start() for marker in markers if marker[1] == "END"), None)
    if start is None:
        raise ValueError(f"Missing Gutenberg start marker in {path.name}")
    text = text[start:end]
    if book_id == 844:
        cues = list(re.finditer(r"(?m)^([A-Z][A-Z ]+)\.\s*$", text))
        text = "\n\n".join(
            text[cue.end():next_cue.start()]
            for cue, next_cue in zip(cues, cues[1:])
        ) + ("\n\n" + text[cues[-1].end():] if cues else "")
    return re.sub(r"\[[^\[\]]*\]", " ", text)


def candidates(text):
    for block in re.split(r"\n\s*\n", text):
        paragraph = " ".join(block.split())
        if not paragraph or paragraph.isupper() or HEADING.match(paragraph) or METADATA.search(paragraph):
            continue
        start = 0
        for match in SENTENCE_BREAK.finditer(paragraph):
            sentence = paragraph[start:match.end(1)].strip()
            if ABBREVIATION.search(sentence):
                continue
            start = match.end()
            words = WORD.findall(sentence)
            if 10 <= len(words) <= 45 and re.match(r"""^[“"‘']?[A-Z]""", sentence):
                yield sentence, words


def draw(pools, count, rng):
    weights = {book_id: math.sqrt(len(rows)) for book_id, rows in pools.items()}
    while pools and count:
        book_id = rng.choices(list(pools), weights=list(weights.values()))[0]
        yield pools[book_id].pop()
        count -= 1
        if not pools[book_id]:
            del pools[book_id]
            del weights[book_id]


def main():
    parser = argparse.ArgumentParser(description="Sample literary targets from Gutenberg.")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "processed" / "gutenberg_targets.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-style", type=int, default=None)
    args = parser.parse_args()
    if args.limit_per_style is not None and args.limit_per_style < 2:
        parser.error("--limit-per-style must be at least 2")
    rng = random.Random(args.seed)
    seen = set()
    selected = []
    remaining_train = {}
    shortfall = 0

    for style, authors in BOOKS.items():
        pools = {}
        for books in authors.values():
            for book_id, title in books.items():
                path = DATA_DIR / "raw" / "gutenberg" / f"{book_id}_{title}.txt"
                ranked = []
                for sentence, words in candidates(body(path, book_id)):
                    key = " ".join(word.casefold() for word in words)
                    if key in seen:
                        continue
                    seen.add(key)
                    # Mild preference for varied syntax and vocabulary.
                    weight = 1 + 0.3 * ("," in sentence) + 0.4 * (any(c in sentence for c in ";:—"))
                    weight += 0.3 * (sum(len(word) >= 9 for word in words) >= 2)
                    ranked.append((rng.random() ** (1 / weight), {
                        "id": hashlib.sha256(f"{book_id}:{key}".encode()).hexdigest()[:24],
                        "book_id": book_id, "style": style, "target": sentence,
                    }))
                if ranked:
                    ranked.sort(key=lambda item: item[0])
                    pools[book_id] = [row for _, row in ranked]

        quota = min(QUOTAS[style], args.limit_per_style or QUOTAS[style])
        validation_quota = max(1, round(quota * 0.05))
        if len(pools) < 2:
            raise ValueError(f"Need at least two books with eligible targets for {style}")
        validation_book = min(
            pools, key=lambda book_id: (
                len(pools[book_id]) < validation_quota, abs(len(pools[book_id]) - validation_quota)
            )
        )
        validation = list(draw({validation_book: pools.pop(validation_book)}, validation_quota, rng))
        train = list(draw(pools, quota - len(validation), rng))
        remaining_train.update(pools)
        shortfall += quota - len(train) - len(validation)
        selected.extend(dict(row, split="train") for row in train)
        selected.extend(dict(row, split="validation") for row in validation)
        print(f"{style}: {len(train):,} train + {len(validation):,} validation / {quota:,} requested")

    if shortfall:
        backfill = list(draw(remaining_train, shortfall, rng))
        selected.extend(dict(row, split="train") for row in backfill)
        print(f"Backfilled {len(backfill):,} / {shortfall:,} targets from other training books")

    rng.shuffle(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for row in selected:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(selected):,} targets to {args.output}")


if __name__ == "__main__":
    main()
