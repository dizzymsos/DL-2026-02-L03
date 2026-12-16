"""Carga de Olivetti"""
from sklearn.datasets import fetch_olivetti_faces

from src.config import DATASET_DIR, IMG_SIZE


def load_olivetti(data_home=DATASET_DIR):
    """Devuelve X [400, 1, 64, 64] float32 en [0, 1] e y [400] int64 (IDs 0..39).

    La primera vez descarga la base en `data_home` (necesita Internet).
    """
    faces = fetch_olivetti_faces(data_home=str(data_home), shuffle=False)
    X = faces.images.astype("float32")[:, None, :, :]   # agrega el canal
    y = faces.target.astype("int64")

    assert X.shape[1:] == (1, IMG_SIZE, IMG_SIZE)
    assert 0 <= X.min() <= X.max() <= 1
    assert len(X) == len(y)
    return X, y
