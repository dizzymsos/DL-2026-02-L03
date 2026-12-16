"""Códigos faciales z para los clasificadores

1. Congelar el encoder (eval + sin gradientes) y extraer z de cada partición.
2. Calcular media y desviación por coordenada SOLO con TRAIN.
3. Normalizar TRAIN, VAL y TEST con esas mismas estadísticas.
"""
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEED
from src.utils import load_checkpoint, save_checkpoint

STD_EPS = 1e-8   # evita dividir por cero si una coordenada no varía


def freeze(model):
    """Encoder congelado: modo eval y sin gradientes en ningún parámetro."""
    model.eval()
    model.requires_grad_(False)
    return model


@torch.no_grad()
def extract_codes(model, loader, device):
    """Devuelve z [N, d] y las etiquetas [N], en el mismo orden del loader.

    Usa model.encode(x): en el CVAE es mu, en CAE y CAAE es la salida del encoder.
    El loader debe tener shuffle=False para conservar el orden de las muestras.
    """
    model.eval()
    zs, ys = [], []
    for x, y in loader:
        zs.append(model.encode(x.to(device)).cpu())
        ys.append(y)
    return torch.cat(zs), torch.cat(ys)


def fit_normalizer(z_train):
    """Media y desviación por coordenada, calculadas solo con TRAIN."""
    mean = z_train.mean(dim=0)
    std = z_train.std(dim=0).clamp_min(STD_EPS)
    return mean, std


def normalize(z, mean, std):
    return (z - mean) / std


def prepare_codes(model, loaders, device):
    """Congela el encoder, extrae z de cada partición y normaliza con TRAIN.

    `loaders` es un dict como {"train": ..., "val": ..., "test": ...}
    (todos con shuffle=False).
    """
    freeze(model)
    raw = {split: extract_codes(model, loader, device) for split, loader in loaders.items()}
    mean, std = fit_normalizer(raw["train"][0])
    codes = {split: {"z": normalize(z, mean, std), "y": y} for split, (z, y) in raw.items()}
    return codes, mean, std


def save_codes(path, codes, mean, std, indices=None):
    """Guarda códigos normalizados, etiquetas, estadísticas y orden de muestras (Paso 3)."""
    content = {"codes": codes, "mean": mean, "std": std}
    if indices is not None:
        content["indices"] = {k: torch.as_tensor(v) for k, v in indices.items()}
    return save_checkpoint(path, **content)


def load_codes(path):
    data = load_checkpoint(path)
    return data["codes"], data["mean"], data["std"]


def make_code_loader(z, y, batch_size, shuffle=False, seed=SEED):
    """DataLoader de códigos [B, d]; el clasificador agrega el canal ([B, 1, d])."""
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(z, y), batch_size=batch_size,
                      shuffle=shuffle, generator=gen)