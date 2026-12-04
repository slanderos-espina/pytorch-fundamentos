"""Entrena el MLP en California Housing y lo compara con los baselines.

Uso, desde la raíz del repo:
    python -m california_housing.train                 # solo validación
    python -m california_housing.train --seed 1        # otra semilla del modelo
    python -m california_housing.train --test          # test: SOLO al final
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from california_housing.data import cargar_datos, dividir_y_normalizar
from california_housing.models import crear_mlp

RAIZ = Path(__file__).resolve().parents[1]   # carpeta del repo


def evaluar(model, loader, loss_fn):
    """Pérdida promedio sobre un loader, sin gradiente."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for xb, yb in loader:
            total += loss_fn(model(xb), yb).item() * len(xb)
    return total / len(loader.dataset)


def entrenar(model, optimizer, loss_fn, train_loader, val_loader, epocas, cada=5):
    """Bucle por minilotes; devuelve la historia de pérdidas por época."""
    hist = {"train": [], "val": []}
    for epoch in range(epocas):
        model.train()
        suma = 0.0
        for xb, yb in train_loader:
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            suma += loss.item() * len(xb)
        hist["train"].append(suma / len(train_loader.dataset))
        hist["val"].append(evaluar(model, val_loader, loss_fn))
        if epoch % cada == 0 or epoch == epocas - 1:
            print(f"época {epoch:3d} | train MSE {hist['train'][-1]:.3f} "
                  f"| val MSE {hist['val'][-1]:.3f}")
    return hist


def metricas(y_true, y_pred):
    """MAE, RMSE y R² en NumPy."""
    err = y_pred - y_true
    mae = np.abs(err).mean()
    rmse = np.sqrt((err**2).mean())
    r2 = 1 - (err**2).sum() / ((y_true - y_true.mean())**2).sum()
    return mae, rmse, r2


def con_intercepto(X):
    """Agrega una columna de unos para el intercepto de lstsq."""
    return np.hstack([X.numpy(), np.ones((len(X), 1))])


def main():
    parser = argparse.ArgumentParser(description="MLP en California Housing")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42, help="semilla del modelo (la división siempre usa 42)")
    parser.add_argument("--data-dir", type=Path, default=RAIZ / "data" / "california")
    parser.add_argument("--test", action="store_true", help="evaluar también en test (solo al final)")
    args = parser.parse_args()

    datos = dividir_y_normalizar(cargar_datos(args.data_dir))
    X_tr, y_tr = datos["train"]
    X_va, y_va = datos["val"]
    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=256, shuffle=False)

    torch.manual_seed(args.seed)
    model = crear_mlp(X_tr.shape[1], args.hidden)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    entrenar(model, optimizer, loss_fn, train_loader, val_loader, args.epochs)

    ytr = y_tr.numpy()
    coef, *_ = np.linalg.lstsq(con_intercepto(X_tr), ytr, rcond=None)
    model.eval()
    print(f"\n{'conjunto':<10}{'modelo':<16}{'MAE':>7}{'RMSE':>7}{'R²':>7}")
    for split in ["val", "test"] if args.test else ["val"]:
        X, y = datos[split]
        with torch.no_grad():
            pred_mlp = model(X).numpy()
        preds = {"media": np.full_like(y.numpy(), ytr.mean()),
                 "lineal (lstsq)": con_intercepto(X) @ coef,
                 "MLP": pred_mlp}
        for nombre, pred in preds.items():
            mae, rmse, r2 = metricas(y.numpy(), pred)
            print(f"{split:<10}{nombre:<16}{mae:>7.3f}{rmse:>7.3f}{r2:>7.3f}")


if __name__ == "__main__":
    main()
