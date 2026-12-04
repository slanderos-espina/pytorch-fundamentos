"""Descarga, carga, división y normalización de California Housing."""
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd
import torch

URL = "https://ndownloader.figshare.com/files/5976036"   # el mismo archivo que usa sklearn
COLS = ["longitude", "latitude", "housing_median_age", "total_rooms",
        "total_bedrooms", "population", "households", "median_income",
        "median_house_value"]
FEATURES = ["median_income", "housing_median_age", "ave_rooms", "ave_bedrms",
            "population", "ave_occup", "latitude", "longitude"]


def cargar_datos(data_dir: Path) -> pd.DataFrame:
    """Descarga (solo la primera vez), lee el CSV y agrega variables por hogar."""
    archivo = data_dir / "CaliforniaHousing" / "cal_housing.data"
    if not archivo.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        tgz = data_dir / "cal_housing.tgz"
        urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as tar:
            tar.extractall(data_dir, filter="data")
    df = pd.read_csv(archivo, header=None, names=COLS)
    df["ave_rooms"] = df["total_rooms"] / df["households"]
    df["ave_bedrms"] = df["total_bedrooms"] / df["households"]
    df["ave_occup"] = df["population"] / df["households"]
    return df


def dividir_y_normalizar(df: pd.DataFrame, seed: int = 42) -> dict:
    """División aleatoria 70/15/15 y normalización con estadísticas SOLO de train."""
    X = torch.tensor(df[FEATURES].values, dtype=torch.float32)
    y = torch.tensor(df["median_house_value"].values / 100_000,
                     dtype=torch.float32).unsqueeze(1)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(X), generator=g)
    n_train, n_val = int(0.70 * len(X)), int(0.15 * len(X))
    tr, va, te = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

    mean, std = X[tr].mean(dim=0), X[tr].std(dim=0)
    return {
        "train": ((X[tr] - mean) / std, y[tr]),
        "val": ((X[va] - mean) / std, y[va]),
        "test": ((X[te] - mean) / std, y[te]),
    }
