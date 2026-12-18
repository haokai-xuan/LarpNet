import json
import random
from collections import deque

from tqdm import tqdm

from simplify_gutenberg import (
    SPLITS,
    load_generator,
    parse_args,
    read_rows,
)

SIZES = {
    "train": 4750,
    "validation": 250,
}

SEED = 42
TOPICS = """
laundry baking soccer libraries rent concerts weddings roommates gardening
photography exams commutes birthdays hiking swimming groceries camping
haircuts neighbours dogs cats museums skiing leftovers coffee bicycles
airports volunteering chess rehearsals plumbing furniture deadlines
karaoke restaurants deliveries traffic festivals painting recycling
siblings movies books knitting fishing parking gyms thunderstorms
podcasts taxes dancing shoes shopping shifts tickets recipes sleep
vacations interviews tutoring repairs buses picnics homework baseball
schedules cleaning pottery trains hotels puzzles music games beaches
""".split()

CATEGORIES = [
    "Everyday casual conversation",
    "Internet slang and abbreviations",
    "Profanity and frustration",
    "Humor, irony, and sarcasm",
    "Emotional and interpersonal expressions",
    "Informal grammar and unconventional spelling",
    "Colloquial idioms and figurative expressions",
    "Complaints and disagreements",
    "Excitement and enthusiasm",
    "Uncertainty and hesitation",
]

PROMPT = """
Write a realistic casual English message and rewrite it in polished English.
Use one or two sentences each. Preserve meaning, tone, intensity and perspective.
Keep the rewrite close in length. Do not embellish or add details.

Examples:

{"input": "ngl that dude has no clue what he's talking about", "target": "I must confess, one cannot help but observe that the gentleman in question appears to be labouring under a most extraordinary misapprehension."}
{"input": "oh great, now i gotta deal with this bullshit too", "target": "I do believe this is precisely the sort of tiresome nonsense one might have hoped to be spared, and yet here one stands, obliged to endure it all the same."}
{"input": "he's been kissing everyone's ass just to get ahead", "target": "I do believe the fellow has been engaging in the most frightfully obsequious flattery of simply everyone, all in the service of advancing his own station."}
""".strip()

FORMAT = """
Return only one valid JSON object with two nonempty strings named "input" and "target".
Do not use Markdown or include any additional text.
""".strip()

EXAMPLE_INPUTS = [
    "ngl that dude has no clue what he's talking about",
    "oh great, now i gotta deal with this bullshit too",
    "he's been kissing everyone's ass just to get ahead",
]


def normalize(text):
    return " ".join(text.casefold().split())


def build_prompt(rng):
    category = rng.choice(CATEGORIES)

    return (
        f"{PROMPT}\n\n"
        f"Focus on the following category: {category}.\n\n"
        f"Choose a specific situation involving {rng.choice(TOPICS)}.\n\n"
        f"{FORMAT}"
    )


def parse_pair(text, seen):
    try:
        pair = json.loads(text.strip())
    except ValueError:
        return None

    if not isinstance(pair, dict):
        return None

    if not all(
        isinstance(pair.get(k), str) and pair[k].strip()
        for k in ("input", "target")
    ):
        return None

    source = pair["input"].strip()
    target = pair["target"].strip()

    source_key = normalize(source)
    target_key = normalize(target)

    # Reject duplicate inputs and unchanged rewrites.
    if source_key in seen or source_key == target_key:
        return None

    seen.add(source_key)

    return {
        "input": source,
        "target": target,
    }


def main():
    parser, args = parse_args(
        "Generate synthetic colloquial/literary pairs.",
        "synthetic_pairs",
    )

    rng = random.Random(SEED)

    paths = {
        split: args.output_dir / f"{split}.jsonl"
        for split in SPLITS
    }

    # Load existing pairs for resume and deduplication.
    existing = [
        row
        for path in paths.values()
        if path.exists()
        for row in read_rows(path)
    ]

    seen = {
        normalize(row["input"])
        for row in existing
    }

    # Prevent few-shot examples from entering the dataset.
    seen.update(normalize(text) for text in EXAMPLE_INPUTS)

    completed = {
        row["id"]
        for row in existing
    }

    # Determine which pairs still need to be generated.
    pending = [
        (split, f"synthetic-{split}-{i}")
        for split in SPLITS
        if not args.split or split == args.split
        for i in range(SIZES[split])
        if f"synthetic-{split}-{i}" not in completed
    ][:args.limit]

    if not pending:
        print("All selected pairs already generated.")
        return

    print(f"Existing pairs: {len(existing):,}")
    print(f"Pending pairs: {len(pending):,}")
    print(f"Batch size: {args.batch_size}")

    generate = load_generator(parser, args)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rejected = 0

    with tqdm(
        total=len(pending),
        desc="Synthetic colloquial",
        unit="pair",
    ) as progress:

        remaining = deque(pending)
        while remaining:
            count = min(args.batch_size, len(remaining))
            prompts = [build_prompt(rng) for _ in range(count)]
            responses = generate(prompts, sample=True)

            for text in responses:
                if not remaining:
                    break

                pair = parse_pair(text, seen)

                if pair is None:
                    rejected += 1
                    continue

                split, row_id = remaining.popleft()

                row = {
                    "id": row_id,
                    "split": split,
                    **pair,
                }

                with paths[split].open(
                    "a",
                    encoding="utf-8",
                ) as output:
                    output.write(
                        json.dumps(
                            row,
                            ensure_ascii=False,
                        ) + "\n"
                    )

                progress.update()
                progress.set_postfix(
                    rejected=rejected,
                    refresh=False,
                )

    print("\nGeneration complete.")
    print(f"Generated pairs: {len(pending):,}")
    print(f"Rejected responses: {rejected:,}")


if __name__ == "__main__":
    main()
