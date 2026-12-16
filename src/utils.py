"""Utilidades generales: semillas, dispositivo, parametros y checkpoints."""
import random
from pathlib import Path
import numpy as np
import torch

def set_seed(seed: int) -> None:
    """Fija las semillas de Python, NumPy y PyTorch"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Usa GPU si esta disponible; si no, CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """Cantidad de parametros del modelo"""
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)


def save_checkpoint(path, **content) -> Path:
    """Guarda un diccionario con pesos, configuracion, normalizacion, etc"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(content, path)
    return path


def load_checkpoint(path, device="cpu") -> dict:
    """Carga un checkpoint propio. Solo cargar archivos de confianza."""
    return torch.load(path, map_location=device, weights_only=True)