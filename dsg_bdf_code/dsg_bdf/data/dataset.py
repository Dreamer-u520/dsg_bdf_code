# -*- coding: utf-8 -*-
"""PyTorch Dataset wrappers and collation for the multimodal samples."""
import torch
from torch.utils.data import Dataset


class PatternDataset(Dataset):
    """Adapter over SyntheticPatternDataset or any list-like sample source."""

    def __init__(self, source):
        self.source = source

    def __len__(self):
        return len(self.source)

    def __getitem__(self, idx):
        s = self.source[idx]
        return {
            "token_ids": torch.tensor(s["token_ids"], dtype=torch.long),
            "text_mask": torch.tensor(s["text_mask"], dtype=torch.float32),
            "image": torch.tensor(s["image"], dtype=torch.float32),
            "structure": torch.tensor(s["structure"], dtype=torch.float32),
            "structure_label": torch.tensor(s["structure_label"], dtype=torch.long),
            "theme_label": torch.tensor(s["theme_label"], dtype=torch.long),
            "text": s["text"],
        }


def collate_patterns(batch):
    out = {k: [] for k in batch[0].keys()}
    for item in batch:
        for k, v in item.items():
            out[k].append(v)
    out["token_ids"] = torch.stack(out["token_ids"])
    out["text_mask"] = torch.stack(out["text_mask"])
    out["image"] = torch.stack(out["image"])
    out["structure"] = torch.stack(out["structure"])
    out["structure_label"] = torch.stack(out["structure_label"])
    out["theme_label"] = torch.stack(out["theme_label"])
    out["text"] = [t for t in out["text"]]
    return out
