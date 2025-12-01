# src/dataset.py
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

def load_npz(path):
    """
    Charge les données prétraitées depuis un fichier NPZ.
    """
    data = np.load(path, allow_pickle=True)
    X = data["X"].astype("float32") / 255.0
    y = data["y"]

    # Reorder dimensions: (N, H, W, C) -> (N, C, H, W)
    X = np.transpose(X, (0, 3, 1, 2))
    return X, y, data["label2idx"].item()


def create_dataloaders(X, y, batch_size=32, val_split=0.2):
    """
    Crée les DataLoaders PyTorch (train & validation).
    """
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=42, stratify=y
    )

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    return train_loader, val_loader
