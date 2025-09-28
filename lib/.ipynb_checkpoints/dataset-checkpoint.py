# lib/dataset.py
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List


class ChunkedDataset(Dataset):
    """
    Dataset that splits all input texts into fixed-length chunks for language modeling.
    Each chunk is padded to `max_length`. Suitable for causal LM training.
    """
    def __init__(self, texts: List[str], tokenizer, max_length: int = 1024):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chunks = []

        for text in texts:
            tokens = tokenizer.encode(text, add_special_tokens=False)
            for i in range(0, len(tokens), max_length):
                chunk = tokens[i:i + max_length]
                if len(chunk) < max_length:
                    chunk += [tokenizer.pad_token_id] * (max_length - len(chunk))
                input_ids = torch.tensor(chunk, dtype=torch.long)
                attention_mask = (input_ids != tokenizer.pad_token_id).long()
                self.chunks.append({
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                })

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        return self.chunks[idx]


def load_texts_from_dir(data_dir: str) -> List[str]:
    texts = []
    data_path = Path(data_dir)
    for txt_file in data_path.glob("*.txt"):
        try:
            with open(txt_file, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    texts.append(content)
        except Exception as e:
            print(f"⚠️ Skipping {txt_file}: {e}")
    return texts
