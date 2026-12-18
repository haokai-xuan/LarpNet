
import json

import sentencepiece as spm
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from .config import MAX_SRC_LEN, MAX_TGT_LEN, PAD_ID, BATCH_SIZE


class LarpDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.pairs = []

        with open(path, encoding="utf-8") as f:
            for line in f:
                pair = json.loads(line)

                src = tokenizer.encode(
                    pair["source"], add_bos=True, add_eos=True
                )
                tgt = tokenizer.encode(
                    pair["target"], add_bos=True, add_eos=True
                )

                if len(src) > MAX_SRC_LEN or len(tgt) > MAX_TGT_LEN:
                    continue

                self.pairs.append((
                    torch.tensor(src, dtype=torch.long),
                    torch.tensor(tgt, dtype=torch.long),
                ))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def collate_fn(batch):
    src, tgt = zip(*batch)

    src_lengths = torch.tensor(
        [len(s) for s in src], dtype=torch.long
    )

    src = pad_sequence(
        src, batch_first=True, padding_value=PAD_ID
    )
    tgt = pad_sequence(
        tgt, batch_first=True, padding_value=PAD_ID
    )

    tgt_input = tgt[:, :-1]
    tgt_labels = tgt[:, 1:]

    return src, src_lengths, tgt_input, tgt_labels


def create_dataloaders(train_path, val_path, tokenizer_path):
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(tokenizer_path)
    )

    train_dataset = LarpDataset(train_path, tokenizer)
    val_dataset = LarpDataset(val_path, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader
