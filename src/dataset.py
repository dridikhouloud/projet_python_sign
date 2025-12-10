# src/dataset.py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


def load_npz(path):
    """
    Charge les données prétraitées depuis un fichier NPZ.
    """
    data = np.load(path, allow_pickle=True)
    X = data["X"].astype("float32") / 255.0
    y = data["y"]

    # (N, H, W, C) -> (N, C, H, W)
    X = np.transpose(X, (0, 3, 1, 2))

    return X, y, data["label2idx"].item()


# ✅ Dataset lazy (IMPORTANT)
class GestureDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),   # pas de copie massive
            torch.tensor(self.y[idx], dtype=torch.long)
        )


def create_dataloaders(X, y, batch_size=32, val_split=0.2):
    """
    DataLoaders memory-safe
    """
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=val_split,
        stratify=y,
        random_state=42
    )

    train_ds = GestureDataset(X_train, y_train)
    val_ds = GestureDataset(X_val, y_val)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        pin_memory=True
    )

    return train_loader, val_loader
