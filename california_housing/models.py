"""Modelos para California Housing."""
import torch.nn as nn


def crear_mlp(n_features: int, hidden: int = 64) -> nn.Sequential:
    """MLP de dos capas ocultas con ReLU; salida: 1 precio (en 100k USD)."""
    return nn.Sequential(
        nn.Linear(n_features, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
    )
