"""Carga de bases y particiones."""
from src.data.lfw import load_lfw
from src.data.olivetti import load_olivetti
from src.data.splits import get_splits, load_splits, make_loader, make_splits, save_splits

_LOADERS = {"olivetti": load_olivetti, "lfw": load_lfw}


def load_dataset(name):
    """Devuelve X [N, 1, 64, 64] e y [N] de la base indicada ('olivetti' o 'lfw')."""
    if name not in _LOADERS:
        raise ValueError(f"Base desconocida: {name}. Opciones: {list(_LOADERS)}")
    return _LOADERS[name]()
