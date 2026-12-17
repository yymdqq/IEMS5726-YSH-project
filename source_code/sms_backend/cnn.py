"""Compact TextCNN with randomly initialized, trainable embeddings."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 64,
                 channels: int = 64, dropout: float = .5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embedding_dim, channels, k) for k in (3, 4, 5)])
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(channels * 3, 1)

    def forward(self, token_ids):
        embedded = self.embedding(token_ids).transpose(1, 2)
        features = [torch.relu(conv(embedded)).amax(dim=2) for conv in self.convs]
        return self.output(self.dropout(torch.cat(features, dim=1))).squeeze(1)


def make_loader(encoded, labels, batch_size: int, shuffle: bool = False, seed: int = 42):
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(torch.as_tensor(encoded, dtype=torch.long),
                            torch.as_tensor(labels, dtype=torch.float32))
    # num_workers=0 is intentional: reliable in Windows PowerShell and notebooks.
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, generator=generator)


@torch.inference_mode()
def score_loader(model, loader, device, criterion=None,
                 description: str = "Evaluating", show_progress: bool = True):
    model.eval()
    chunks, loss_sum, samples = [], 0., 0
    iterator = tqdm(loader, desc=description, unit="batch", leave=False,
                    dynamic_ncols=True, disable=not show_progress)
    for inputs, labels in iterator:
        inputs, labels = inputs.to(device), labels.to(device)
        logits = model(inputs)
        if criterion is not None:
            loss_sum += float(criterion(logits, labels).item()) * len(labels)
        samples += len(labels)
        chunks.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(chunks), (loss_sum / samples if criterion is not None else None)
