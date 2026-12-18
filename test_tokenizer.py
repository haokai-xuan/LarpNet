import sentencepiece as spm

from train_tokenizer import MODEL_PREFIX

EXAMPLES = {
    "Ordinary": "I left my keys on the kitchen table.",
    "Literary": "At dusk, a veil of mist descended upon the moor.",
    "Informal": "lol idk, wanna grab pizza later?",
    "Misspelled": "I defintely left my umbrela at the libary.",
    "Unicode": "Café  東京 — 🪐",
}


def test_tokenizer():
    tokenizer = spm.SentencePieceProcessor(model_file=str(MODEL_PREFIX.with_suffix(".model")))
    assert tokenizer.vocab_size() == 8000
    assert tokenizer.pad_id() == 0
    assert tokenizer.unk_id() == 1
    assert tokenizer.bos_id() == 2
    assert tokenizer.eos_id() == 3

    for category, sentence in EXAMPLES.items():
        ids = tokenizer.encode(sentence, out_type=int)
        pieces = tokenizer.encode(sentence, out_type=str)
        decoded = tokenizer.decode(ids)
        print(f"{category}: {sentence}")
        print("Pieces:", pieces)
        print("IDs:", ids)
        print("Decoded:", decoded, end="\n\n")
        assert decoded == sentence
        assert tokenizer.unk_id() not in ids
        assert tokenizer.id_to_piece(ids) == pieces


if __name__ == "__main__":
    test_tokenizer()
