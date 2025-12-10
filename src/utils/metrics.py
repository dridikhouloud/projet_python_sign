# src/utils/metrics.py
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def classification_metrics(y_true, y_pred):
    """
    Calcule plusieurs métriques robustes
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro"),
        "recall": recall_score(y_true, y_pred, average="macro"),
        "f1": f1_score(y_true, y_pred, average="macro"),
    }


def compute_confusion(y_true, y_pred):
    """
    Matrice de confusion (utile dashboard)
    """
    return confusion_matrix(y_true, y_pred)


def confidence_score(logits):
    """
    Retourne la confiance max softmax
    """
    probs = torch.softmax(logits, dim=1)
    return torch.max(probs, dim=1).values.detach().cpu().numpy()
