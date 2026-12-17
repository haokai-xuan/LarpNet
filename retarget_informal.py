import random

from simplify_gutenberg import DATA_DIR, generate_pairs, read_rows

SOURCE_DIR = DATA_DIR / "splits" / "informal_standard_english"
SIZES = {"train": 9500, "validation": 500}

# Paste your prompt here. Keep {input} where the informal text should appear.
PROMPT = """
Rewrite the following text in sophisticated, eloquent literary English.
Elevate the vocabulary, grammatical structures, and expressions to produce refined, expressive prose reminiscent of classical literature.
Preserve the original meaning, tense, perspective, emotional tone, intensity, ambiguity, and factual details.
Interpret slang, abbreviations, colloquialisms, and informal expressions according to their intended meaning. Preserve humor, sarcasm, frustration, affection, and hostility where present.
Use sophisticated vocabulary and varied sentence structures naturally. Archaic expressions, figurative language, and rhetorical devices may be used where appropriate, but avoid forced ornamentation, excessive verbosity, and unnatural language.
Do not summarize, explain, introduce new information, or invent motivations or circumstances. Do not unnecessarily soften or intensify the original sentiment.
Examples:
Original: Are you angry with me. What happen dear
Rewrite: Might one enquire, my dear, whether you are vexed with me — and whatever, pray, has transpired?
Original: the way my anxiety creates scenarios that'll never happen
Rewrite: One must confess, it is most extraordinary how one's anxieties conjure the most frightfully elaborate scenarios that shall, in all likelihood, never come to pass.
Original: Lovely smell on this bus and it ain't tobacco...
Rewrite: One must confess, one's nostrils are most agreeably tantalised by a fragrance upon this omnibus most extraordinary — and I do believe it is decidedly not of the tobacco variety.
Return only the rewritten text.
{input}"""


def sample_rows(splits):
    for split in splits:
        rows = read_rows(SOURCE_DIR / f"{split}.jsonl")
        # Sample each split independently so --split and resumed runs agree.
        indices = random.Random(42).sample(range(len(rows)), SIZES[split])
        for index in indices:
            yield {
                "id": f"informal-{split}-{index}",
                "split": split,
                "input": rows[index]["input"],
            }


def main():
    generate_pairs(
        "Rewrite informal English in sophisticated English.",
        "informal_sophisticated_english",
        sample_rows,
        PROMPT, source="input", destination="target",
    )


if __name__ == "__main__":
    main()
