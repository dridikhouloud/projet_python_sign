# tests/test_data.py
import torch
import numpy as np
from src.dataset import load_npz, create_dataloaders

def test_load_npz():
    X, y, labels = load_npz("src/data/leapgest_preproc.npz")

    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert len(X) == len(y)
    assert X.shape[1] == 3  # (C, H, W)
    assert isinstance(labels, dict)

def test_create_dataloaders():
    X, y, _ = load_npz("src/data/leapgest_preproc.npz")
    train_loader, val_loader = create_dataloaders(X, y, batch_size=8)

    X_batch, y_batch = next(iter(train_loader))

    assert isinstance(X_batch, torch.Tensor)
    assert isinstance(y_batch, torch.Tensor)
    assert X_batch.shape[0] == 8
