"""Particiones estratificadas y DataLoaders"""
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.config import BATCH_SIZE, SEED, TEST_SIZE, VAL_SIZE


def make_splits(y, seed=SEED, test_size=TEST_SIZE, val_size=VAL_SIZE):
    """Primero reserva TEST; del resto reserva VAL. Ambas estratificadas por ID.

    Resultado aproximado: 60 % TRAIN, 15 % VAL, 25 % TEST.
    Devuelve un dict con los índices de cada partición.
    """
    indices = np.arange(len(y))
    idx_dev, idx_test = train_test_split(
        indices, test_size=test_size, stratify=y, random_state=seed)
    idx_train, idx_val = train_test_split(
        idx_dev, test_size=val_size, stratify=y[idx_dev], random_state=seed)

    splits = {"train": idx_train, "val": idx_val, "test": idx_test}
    check_splits(splits, y)
    return splits


def check_splits(splits, y):
    """Sin índices repetidos y con las mismas identidades en las tres particiones."""
    tr, va, te = (set(splits[k]) for k in ("train", "val", "test"))
    assert not (tr & va or tr & te or va & te), "Hay índices repetidos entre particiones"
    ids = [set(np.unique(y[splits[k]])) for k in ("train", "val", "test")]
    assert ids[0] == ids[1] == ids[2], "Alguna identidad falta en una partición"


def save_splits(splits, path):
    """Guarda los índices en .npz (se hace antes de entrenar, PPT Paso 1)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **splits)
    return path


def load_splits(path):
    data = np.load(path)
    return {k: data[k] for k in ("train", "val", "test")}


def get_splits(y, path, seed=SEED):
    """Carga las particiones si ya existen; si no, las crea y las guarda.

    Así todos los métodos y semillas usan exactamente los mismos índices.
    """
    path = Path(path)
    if path.exists():
        splits = load_splits(path)
        check_splits(splits, y)
        return splits
    splits = make_splits(y, seed)
    save_splits(splits, path)
    return splits


def make_loader(X, y, indices, batch_size=BATCH_SIZE, shuffle=False, seed=SEED):
    """DataLoader de imágenes y etiquetas para un conjunto de índices."""
    ds = TensorDataset(torch.from_numpy(X[indices]), torch.from_numpy(y[indices]))
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)