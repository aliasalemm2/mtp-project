"""Reproducible data pipeline: WikiText-2 (raw), GPT-2 tokenizer, fixed blocks.

Splits are the OFFICIAL wikitext-2-raw-v1 train/validation/test splits, so they
are identical for every model. Text is tokenized, concatenated, and cut into
non-overlapping blocks of `block_size` tokens (no padding => mask is all ones,
but we still return attention_mask/labels so masking logic is exercised).
"""
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1")


class Blocks(Dataset):
    def __init__(self, ids: torch.Tensor, block_size: int):
        n = (len(ids) // block_size) * block_size
        self.x = ids[:n].view(-1, block_size)

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, i):
        x = self.x[i]
        return {
            "input_ids": x,
            "attention_mask": torch.ones_like(x),
            "labels": x.clone(),  # UNshifted; shifting is done inside mtp_loss
        }


def build_splits(tok_name: str = "gpt2", block_size: int = 256):
    tok = AutoTokenizer.from_pretrained(tok_name)
    raw = load_dataset(*DATASET)
    splits = {}
    for s in ("train", "validation", "test"):
        text = "\n\n".join(t for t in raw[s]["text"] if t.strip())
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        splits[s] = Blocks(ids, block_size)
    return tok, splits


def make_loader(ds, batch_size, shuffle, seed):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, drop_last=shuffle)
