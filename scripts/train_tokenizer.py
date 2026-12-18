import json
from pathlib import Path

import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "final"
MODEL_PREFIX = ROOT / "tokenizer" / "larpnet"


def training_sentences():
    for path in sorted(SPLITS_DIR.glob("*/train.jsonl")):
        with path.open(encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line)
                # Embedded line breaks would split entries in the text vocabulary.
                for field in ("input", "target"):
                    yield " ".join(row[field].splitlines())


def main():
    MODEL_PREFIX.parent.mkdir(exist_ok=True)
    spm.SentencePieceTrainer.train(
        sentence_iterator=training_sentences(),
        model_prefix=str(MODEL_PREFIX),
        model_type="bpe",
        vocab_size=8000,
        byte_fallback=True,
        character_coverage=1.0,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
    )


if __name__ == "__main__":
    main()
