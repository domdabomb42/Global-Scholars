import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

from .core import TweetDataset, model_for, tokenizer_for


def predict(frame, model_path, binary, max_length=128, batch_size=16, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = tokenizer_for(str(model_path))
    model = model_for(str(model_path), 2 if binary else 4).to(device).eval()
    ds = TweetDataset(frame, tokenizer, binary, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer))
    output = []
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            batch.pop('labels')
            batch = {k: v.to(device) for k, v in batch.items()}
            output.append(torch.softmax(model(**batch).logits.float(), dim=-1).cpu().numpy())
    if device == 'cuda': torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return np.concatenate(output), {'seconds': elapsed, 'tweets_per_second': len(frame) / elapsed,
                                    'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda' else 0}
